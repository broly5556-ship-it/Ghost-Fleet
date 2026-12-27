"""Data contracts passed between Ghost Fleet subsystems.

Conventions that hold everywhere:

* every datetime is timezone-aware and stored in UTC (naive datetimes are rejected);
* latitude/longitude are WGS84 degrees, distances are metres, speeds are knots;
* pixel coordinates are ``(row, col)`` floats where ``(0.0, 0.0)`` is the outer corner of the
  top-left pixel, so the centre of that pixel is ``(0.5, 0.5)``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

UtcDatetime = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]
Latitude = Annotated[float, Field(ge=-90, le=90)]
Longitude = Annotated[float, Field(ge=-180, le=180)]
LatLon = tuple[Latitude, Longitude]
Mmsi = Annotated[str, Field(pattern=r"^\d{9}$")]


class Contract(BaseModel):
    """Immutable base model that rejects unknown fields and NaN/inf."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class OrbitDirection(StrEnum):
    ASCENDING = "ASCENDING"
    DESCENDING = "DESCENDING"


class DetectorKind(StrEnum):
    YOLO = "yolo"
    CFAR = "cfar"


class MatchCategory(StrEnum):
    MATCHED_LEGAL = "MATCHED_LEGAL"
    SUSPECTED_GHOST = "SUSPECTED_GHOST"
    DARK_EVENT_CORROBORATED = "DARK_EVENT_CORROBORATED"
    AIS_ONLY = "AIS_ONLY"
    """AIS track with no radar hull. ``Reason`` says whether radar should have seen it."""
    INCONCLUSIVE = "INCONCLUSIVE"
    """Unmatched radar target that fails a ghost criterion. ``Reason`` says which."""


class Reason(StrEnum):
    """Why a target is INCONCLUSIVE or an AIS track is AIS_ONLY."""

    COASTAL = "COASTAL"
    """On land or inside the coastal buffer, where buildings and piers look like ships."""
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    FIXED_STRUCTURE = "FIXED_STRUCTURE"
    """A known platform or turbine, or something that never moves between images."""
    POSSIBLE_AIS_MATCH = "POSSIBLE_AIS_MATCH"
    """An unpaired AIS ship with an uncertain position could have been here."""
    BESIDE_MATCHED_SHIP = "BESIDE_MATCHED_SHIP"
    """So close to a matched ship that it is probably a part or a reflection of it."""
    OUTSIDE_IMAGE = "OUTSIDE_IMAGE"
    NOT_SEEN = "NOT_SEEN"
    """In open water inside the image, but no hull. Too small for radar, or a false position."""


GHOST_CATEGORIES = frozenset({MatchCategory.SUSPECTED_GHOST, MatchCategory.DARK_EVENT_CORROBORATED})


class TimeWindow(Contract):
    """Closed UTC interval."""

    start: UtcDatetime
    end: UtcDatetime

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end < self.start:
            raise ValueError("window end is before its start")
        return self

    @classmethod
    def around(cls, moment: datetime, before: timedelta, after: timedelta) -> Self:
        return cls(start=moment - before, end=moment + after)

    def contains(self, other: TimeWindow) -> bool:
        return self.start <= other.start and other.end <= self.end


class BoundingBox(Contract):
    """WGS84 box. Boxes that cross the antimeridian must be split by the caller."""

    west: Longitude
    south: Latitude
    east: Longitude
    north: Latitude

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.west >= self.east:
            raise ValueError(
                "west must be less than east; split boxes that cross the antimeridian into two"
            )
        if self.south >= self.north:
            raise ValueError("south must be less than north")
        return self

    @property
    def centroid(self) -> LatLon:
        return (self.south + self.north) / 2, (self.west + self.east) / 2

    def as_tuple(self) -> tuple[float, float, float, float]:
        """``(west, south, east, north)``, the order GeoJSON and STAC use."""
        return self.west, self.south, self.east, self.north

    def contains(self, other: BoundingBox) -> bool:
        return (
            self.west <= other.west
            and self.south <= other.south
            and self.east >= other.east
            and self.north >= other.north
        )

    def intersects(self, other: BoundingBox) -> bool:
        return (
            self.west < other.east
            and other.west < self.east
            and self.south < other.north
            and other.south < self.north
        )

    def to_geojson(self) -> dict[str, Any]:
        w, s, e, n = self.as_tuple()
        return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


class SARScene(Contract):
    """One georeferenced Sentinel-1 raster and the metadata needed to interpret it."""

    scene_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    is_synthetic: bool = False
    platform: str | None = None

    acquisition_start_utc: UtcDatetime
    acquisition_end_utc: UtcDatetime
    orbit_direction: OrbitDirection
    platform_heading_deg: float | None = Field(default=None, ge=0, lt=360)
    incidence_angle_deg: float | None = Field(default=None, gt=0, lt=90)

    crs: str = Field(pattern=r"^EPSG:\d+$")
    transform: tuple[float, float, float, float, float, float]
    """Affine ``(a, b, c, d, e, f)``: ``x = a*col + b*row + c``, ``y = d*col + e*row + f``."""
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pixel_size_x_m: float = Field(gt=0)
    pixel_size_y_m: float = Field(gt=0)
    bounds_wgs84: BoundingBox

    bands: tuple[str, ...] = ("VV", "VH")
    backscatter: str = "SIGMA0_ELLIPSOID"
    """Radiometric convention. Values are always linear power, never decibels."""
    valid_data_fraction: float = Field(gt=0, le=1)
    """Share of pixels inside the radar swath. No ship can be found in the remainder."""
    raster_path: Path

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.acquisition_end_utc < self.acquisition_start_utc:
            raise ValueError("acquisition end is before its start")
        a, b, _, d, e, _ = self.transform
        if a * e - b * d == 0:
            raise ValueError("affine transform is not invertible")
        return self

    @property
    def t_sar(self) -> datetime:
        """Midpoint of the acquisition: the single instant AIS tracks are compared at."""
        return self.acquisition_start_utc + self.acquisition_duration / 2

    @property
    def acquisition_duration(self) -> timedelta:
        return self.acquisition_end_utc - self.acquisition_start_utc


class PixelBox(Contract):
    """Axis-aligned box in full-scene pixel coordinates."""

    row_min: float = Field(ge=0)
    col_min: float = Field(ge=0)
    row_max: float
    col_max: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.row_max <= self.row_min or self.col_max <= self.col_min:
            raise ValueError("pixel box has no area")
        return self

    @property
    def center(self) -> tuple[float, float]:
        return (self.row_min + self.row_max) / 2, (self.col_min + self.col_max) / 2


class SARDetection(Contract):
    """One physical radar target, georeferenced."""

    detection_id: str = Field(min_length=1)
    scene_id: str = Field(min_length=1)
    detector: DetectorKind
    confidence: float = Field(ge=0, le=1)

    pixel_box: PixelBox
    lat: Latitude
    lon: Longitude
    corners: tuple[LatLon, LatLon, LatLon, LatLon]
    """Box corners as ``(lat, lon)``, clockwise from the top-left pixel corner."""

    length_m: float = Field(gt=0)
    width_m: float = Field(gt=0)
    on_land: bool = False
    distance_to_shore_m: float | None = Field(default=None, ge=0)


class AISRecord(Contract):
    """One normalised AIS position."""

    mmsi: Mmsi
    timestamp_utc: UtcDatetime
    lat: Latitude
    lon: Longitude
    sog_knots: float | None = Field(default=None, ge=0, lt=102.3)
    cog_deg: float | None = Field(default=None, ge=0, lt=360)
    vessel_length_m: float | None = Field(default=None, gt=0)
    flag: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    vessel_type: str | None = None

    source: str = Field(min_length=1)
    position_uncertainty_m: float = Field(default=0, ge=0)
    """Extra position error from the source itself, such as gridding. Zero for raw pings."""
    timestamp_uncertainty_s: float = Field(default=0, ge=0)
    """The true time is within this many seconds of ``timestamp_utc``. Zero for raw pings."""


class PositionMethod(StrEnum):
    INTERPOLATED = "INTERPOLATED"
    """Between a position before the radar pass and one after it."""
    EXTRAPOLATED = "EXTRAPOLATED"
    """Carried forward or back from the nearest position, using speed and course."""


class AISPosition(Contract):
    """Where one AIS ship was at ``t_SAR``."""

    mmsi: Mmsi
    lat: Latitude
    lon: Longitude
    sog_knots: float | None = Field(default=None, ge=0)
    cog_deg: float | None = Field(default=None, ge=0, lt=360)
    method: PositionMethod
    ping_age_s: float = Field(ge=0)
    """Time between ``t_SAR`` and the nearest AIS position."""
    source_uncertainty_m: float = Field(default=0, ge=0)
    """Error of the source itself, such as gridding. Zero for raw pings."""
    vessel_length_m: float | None = Field(default=None, gt=0)
    flag: str | None = None
    vessel_type: str | None = None


class MatchResult(Contract):
    """Verdict for one SAR detection, or for one AIS track that no detection explains."""

    scene_id: str = Field(min_length=1)
    category: MatchCategory

    detection_id: str | None = None
    mmsi: Mmsi | None = None
    """MMSI paired with the hull (MATCHED_LEGAL) or of the unseen track (AIS_ONLY)."""

    ais_lat_at_t_sar: Latitude | None = None
    ais_lon_at_t_sar: Longitude | None = None
    """True position. Radar draws a moving ship elsewhere, and ``distance_m`` allows for that."""
    distance_m: float | None = Field(default=None, ge=0)
    match_radius_m: float | None = Field(default=None, gt=0)

    dark_event_mmsi: Mmsi | None = None
    """Vessel that went silent near this hull. A lead to investigate, not an identification."""
    ais_gap_minutes: float | None = Field(default=None, ge=0)

    ghost_risk_score: float | None = Field(default=None, ge=0, le=100)
    risk_factors: dict[str, float] = Field(default_factory=dict)
    """Points each factor contributed. They sum to ``ghost_risk_score``."""
    zones: tuple[str, ...] = ()
    """Protected areas and economic zones the target is in."""
    reason: Reason | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        category = self.category
        if (category is MatchCategory.AIS_ONLY) == (self.detection_id is not None):
            raise ValueError("detection_id is required for every category except AIS_ONLY")

        needs_mmsi = category in {MatchCategory.MATCHED_LEGAL, MatchCategory.AIS_ONLY}
        if needs_mmsi != (self.mmsi is not None):
            raise ValueError("mmsi must be set for MATCHED_LEGAL and AIS_ONLY, and only for them")

        if category is MatchCategory.MATCHED_LEGAL:
            if self.distance_m is None or self.match_radius_m is None:
                raise ValueError("MATCHED_LEGAL needs distance_m and match_radius_m")
            if self.distance_m > self.match_radius_m:
                raise ValueError("matched pair is farther apart than its match radius")

        is_dark = category is MatchCategory.DARK_EVENT_CORROBORATED
        if is_dark != (self.dark_event_mmsi is not None and self.ais_gap_minutes is not None):
            raise ValueError(
                "dark_event_mmsi and ais_gap_minutes belong to DARK_EVENT_CORROBORATED"
            )

        if (category in {MatchCategory.INCONCLUSIVE, MatchCategory.AIS_ONLY}) != (
            self.reason is not None
        ):
            raise ValueError("reason must be set for INCONCLUSIVE and AIS_ONLY, and only for them")

        if (category in GHOST_CATEGORIES) != (self.ghost_risk_score is not None):
            raise ValueError("ghost_risk_score must be set for ghost categories, and only for them")
        if self.ghost_risk_score is not None and (
            abs(sum(self.risk_factors.values()) - self.ghost_risk_score) > 0.01
        ):
            raise ValueError("risk_factors must sum to ghost_risk_score")
        return self
