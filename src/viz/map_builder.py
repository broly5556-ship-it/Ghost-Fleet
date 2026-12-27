"""Draws an analysis on an interactive map, saved as one HTML file.

Leaflet and the radar image are inside the file, so it opens without an internet connection.
Only the satellite background outside the radar image is loaded from the web.
"""

from __future__ import annotations

import base64
import html
import warnings
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import branca.element
import folium
import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio
import shapely
import xyzservices.providers
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from shapely.geometry import box

from src.contracts import LatLon, MatchCategory, Reason
from src.geo import latlon_to_pixel, pad_bbox, pixel_to_latlon
from src.matching.zones import ZoneKind
from src.pipeline.exporters import Record, records, summary_table
from src.pipeline.runner import Analysis
from src.vision.preprocess import normalize_db, to_db

_VENDOR = Path(__file__).parent / "vendor"
_WEB_MERCATOR = "EPSG:3857"
_LAND_AROUND_M = 90_000.0
_MAX_CLOSE_UPS = 300
_CLOSE_UP_M = 1_600.0

GREEN, RED, AMBER, BLUE = "#2fbf71", "#ff3b4e", "#f5b83d", "#4da3ff"
_ZONE_COLOURS = {ZoneKind.MPA: "#3ad6c5", ZoneKind.EEZ: "#c9a2ff"}

_SPECIAL = {ord(character): f"&#{ord(character)};" for character in "\\`${}%"}

_REASONS = {
    Reason.COASTAL: "On or very close to land",
    Reason.LOW_CONFIDENCE: "Not clearly a ship",
    Reason.FIXED_STRUCTURE: "Platform or other fixed object",
    Reason.POSSIBLE_AIS_MATCH: "Could be a ship whose AIS position is too old to be sure",
    Reason.BESIDE_MATCHED_SHIP: "Probably part of the matched ship beside it",
    Reason.OUTSIDE_IMAGE: "Outside the radar image",
    Reason.NOT_SEEN: "On AIS, but radar shows nothing here",
}
_FACTORS = {
    "confidence": "Clearly a ship",
    "length": "Length",
    "distance_from_shore": "Far from shore",
    "went_dark": "A ship went dark nearby",
    "protected_area": "In a protected area",
    "economic_zone": "In an economic zone",
    "beyond_ais_reception": "Out of reach of AIS receivers",
}


@cache
def _vendored(name: str, media_type: str) -> str:
    content = base64.b64encode((_VENDOR / name).read_bytes()).decode()
    return f"data:{media_type};base64,{content}"


def _offline_map() -> folium.Map:
    """A Folium map with its libraries in the page instead of on a web server."""
    empty = folium.Map(tiles=None, prefer_canvas=True, zoom_control="bottomright")
    empty.default_js = [
        ("leaflet", _vendored("leaflet.js", "text/javascript")),
        ("jquery", _vendored("jquery.slim.min.js", "text/javascript")),
    ]
    empty.default_css = [("leaflet_css", _vendored("leaflet.css", "text/css"))]
    return empty


def build_map(analysis: Analysis, max_image_pixels: int = 2400) -> folium.Map:
    """Build the map. The radar image is shrunk to ``max_image_pixels`` on its longest side."""
    scene = analysis.scene
    title = f"Ghost Fleet: {scene.t_sar:%d %B %Y, %H:%M} UTC"
    page = branca.element.Figure(title=title)
    result = _offline_map()
    result.add_to(page)
    for name, height in (("land", 230), ("radar", 250), ("zones", 270)):
        folium.map.CustomPane(name, z_index=height).add_to(result)

    rows = records(summary_table(analysis))
    of = {category: [r for r in rows if r["category"] == category] for category in MatchCategory}
    suspects = [row for row in rows if "ghost_risk_score" in row]
    # In the order the list of layers shows them.
    markers = _add_suspects(analysis, suspects, result)
    _add_matched(of[MatchCategory.MATCHED_LEGAL], result)
    _add_inconclusive(of[MatchCategory.INCONCLUSIVE], result)
    _add_ais_only(of[MatchCategory.AIS_ONLY], result)
    _add_zones(analysis, result)
    _add_radar(analysis, result, max_image_pixels)
    _add_land(analysis, result)
    folium.TileLayer(
        xyzservices.providers.NASAGIBS.BlueMarble.url,
        name="Satellite background (needs internet)",
        attr='Background: <a href="https://earthdata.nasa.gov/gibs">NASA GIBS</a>',
        overlay=True,
        max_native_zoom=8,
        max_zoom=18,
    ).add_to(result)

    folium.LayerControl(collapsed=False, position="topright").add_to(result)
    # In the body, so that it comes after Leaflet's own style.
    page.html.add_child(folium.Element(_STYLE + _panel(analysis, suspects)), name="ghost_fleet")
    result.add_child(_SuspectList(markers))
    bounds = scene.bounds_wgs84
    result.fit_bounds([(bounds.south, bounds.west), (bounds.north, bounds.east)])
    return result


def save_map(analysis: Analysis, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    page = build_map(analysis).get_root().render()
    path.write_text(page, encoding="utf-8", newline="\n")
    return path


# --- Background ------------------------------------------------------------------------------


def _add_land(analysis: Analysis, target: folium.Map) -> None:
    if analysis.land.geometry.is_empty:
        return
    crs = analysis.land.crs
    area = pad_bbox(analysis.scene.bounds_wgs84, _LAND_AROUND_M).as_tuple()
    land = gpd.GeoSeries([analysis.land.geometry.simplify(30)], crs=crs).to_crs("EPSG:4326")
    clipped = land.make_valid().clip(area)
    if clipped.empty:
        return
    folium.GeoJson(
        clipped.to_json(),
        name="Land",
        pane="land",
        interactive=False,
        style_function=lambda _: {
            "color": "#7d8a80", "weight": 1, "fillColor": "#3b453e", "fillOpacity": 0.5,
        },
    ).add_to(target)  # fmt: skip


def _add_radar(analysis: Analysis, target: folium.Map, max_pixels: int) -> None:
    scene = analysis.scene
    image, bounds = radar_image(scene.raster_path, max_pixels)
    credit = f"Contains modified Copernicus Sentinel data {scene.t_sar.year}"
    group = folium.FeatureGroup(name="Radar image")
    folium.raster_layers.ImageOverlay(
        _png(image),
        bounds=[(bounds[1], bounds[0]), (bounds[3], bounds[2])],
        pane="radar",
        opacity=0.9,
        attribution=None if scene.is_synthetic else credit,
    ).add_to(group)
    corners = [(0, 0), (0, scene.width), (scene.height, scene.width), (scene.height, 0)]
    folium.Polygon(
        [pixel_to_latlon(scene, row, col) for row, col in corners],
        color="#ffffff", weight=1.5, dash_array="6 5", fill=False, interactive=False,
        pane="zones",
    ).add_to(group)  # fmt: skip
    group.add_to(target)


def radar_image(
    path: Path, max_pixels: int
) -> tuple[npt.NDArray[np.uint8], tuple[float, float, float, float]]:
    """The VV band as a grey picture for a web map.

    Returns grey and transparency bands, and ``(west, south, east, north)``. Web maps stretch a
    picture evenly in Web Mercator, so it has to be drawn in that projection. A picture of the
    UTM raster would put ships up to hundreds of metres from their markers.
    """
    with rasterio.open(path) as raster:
        area = transform_bounds(raster.crs, _WEB_MERCATOR, *raster.bounds, densify_pts=21)
        wide, high = area[2] - area[0], area[3] - area[1]
        longest = min(max_pixels, max(raster.width, raster.height))
        width = max(1, round(longest * wide / max(wide, high)))
        height = max(1, round(longest * high / max(wide, high)))
        with WarpedVRT(
            raster, crs=_WEB_MERCATOR, transform=from_bounds(*area, width, height),
            width=width, height=height, resampling=Resampling.average, nodata=np.nan,
        ) as warped:  # fmt: skip
            power = warped.read(1).astype(np.float32)
    grey = normalize_db(to_db(power))
    visible = np.where(np.isfinite(power), 255, 0).astype(np.uint8)
    west, south, east, north = transform_bounds(_WEB_MERCATOR, "EPSG:4326", *area)
    return np.stack([grey, visible]), (west, south, east, north)


def _close_up(raster: rasterio.DatasetReader, analysis: Analysis, at: LatLon) -> str:
    """A full-resolution picture of the radar around one place."""
    row, col = latlon_to_pixel(analysis.scene, *at)
    size = max(16, round(_CLOSE_UP_M / analysis.scene.pixel_size_x_m))
    window = Window(round(col) - size // 2, round(row) - size // 2, size, size)
    power = raster.read(1, window=window, boundless=True, fill_value=np.nan)
    return _png(normalize_db(to_db(power))[None])


def _png(bands: npt.NDArray[np.uint8]) -> str:
    count, height, width = bands.shape
    with warnings.catch_warnings(), MemoryFile() as memory:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with memory.open(
            driver="PNG", width=width, height=height, count=count, dtype="uint8"
        ) as image:
            image.write(bands)
        return "data:image/png;base64," + base64.b64encode(memory.read()).decode()


def _add_zones(analysis: Analysis, target: folium.Map) -> None:
    around = box(*pad_bbox(analysis.scene.bounds_wgs84, 2 * _LAND_AROUND_M).as_tuple())
    labels = {ZoneKind.MPA: "Protected areas", ZoneKind.EEZ: "Economic zones"}
    for kind, label in labels.items():
        colour = _ZONE_COLOURS[kind]
        group = folium.FeatureGroup(name=_legend(colour, label, "area"))
        for zone in analysis.zones:
            nearby = shapely.intersection(zone.area, around).simplify(0.001)
            if zone.kind is not kind or nearby.is_empty:
                continue
            folium.GeoJson(
                gpd.GeoSeries([nearby], crs="EPSG:4326").to_json(),
                pane="zones",
                style_function=lambda _, colour=colour: {
                    "color": colour, "weight": 2, "dashArray": "2 6",
                    "fillColor": colour, "fillOpacity": 0.06,
                },
                tooltip=_text(zone.name),
            ).add_to(group)  # fmt: skip
        if group._children:
            group.add_to(target)


# --- Ships -----------------------------------------------------------------------------------


def _add_matched(rows: list[Record], target: folium.Map) -> None:
    group = folium.FeatureGroup(name=_legend(GREEN, f"Matched with AIS ({len(rows)})"))
    for row in rows:
        _line([_ais(row), _hull(row)], color=GREEN, weight=2).add_to(group)
        folium.CircleMarker(_ais(row), radius=2, color=GREEN, fill=True, fill_opacity=1).add_to(
            group
        )
        _dot(row, _hull(row), GREEN, 6, "Matched ship").add_to(group)
    group.add_to(target)


def _add_inconclusive(rows: list[Record], target: folium.Map) -> None:
    group = folium.FeatureGroup(name=_legend(AMBER, f"Inconclusive ({len(rows)})"))
    for row in rows:
        _dot(row, _hull(row), AMBER, 4, "Inconclusive").add_to(group)
    group.add_to(target)


def _add_ais_only(rows: list[Record], target: folium.Map) -> None:
    group = folium.FeatureGroup(name=_legend(BLUE, f"On AIS only ({len(rows)})"))
    for row in rows:
        _dot(row, _ais(row), BLUE, 3, "On AIS only").add_to(group)
    group.add_to(target)


def _add_suspects(
    analysis: Analysis, rows: list[Record], target: folium.Map
) -> list[tuple[folium.Marker, folium.FeatureGroup]]:
    group = folium.FeatureGroup(name=_legend(RED, f"Suspected ghosts ({len(rows)})"))
    markers = []
    with rasterio.open(analysis.scene.raster_path) as raster:
        for number, row in enumerate(rows, start=1):
            picture = _close_up(raster, analysis, _hull(row)) if number <= _MAX_CLOSE_UPS else None
            dark = row["category"] == MatchCategory.DARK_EVENT_CORROBORATED
            if dark:
                seen = last_seen(analysis, row["dark_event_mmsi"])
                line = _line([seen, _hull(row)], color=RED, weight=2, dash_array="4 6")
                line.add_to(group)
                folium.CircleMarker(
                    seen, radius=4, color=RED, fill=False,
                    tooltip=f"Last AIS position of {_text(row['dark_event_mmsi'])}",
                ).add_to(group)  # fmt: skip
            shape = "gf-ghost gf-dark" if dark else "gf-ghost"
            heading = f"Suspect {number}: " + ("ship went dark" if dark else "no AIS")
            marker = folium.Marker(
                _hull(row),
                icon=folium.DivIcon(
                    html=f'<span class="{shape}"><b>{number}</b></span>',
                    icon_size=(26, 26),
                    icon_anchor=(13, 13),
                    class_name="gf-icon",
                ),
                popup=folium.Popup(_details(heading, RED, row, picture), max_width=300),
                tooltip=f"Suspect {number}, risk {row['ghost_risk_score']:.0f}",
                alt=f"Suspect {number}",
            )
            marker.add_to(group)
            markers.append((marker, group))
    group.add_to(target)
    return markers


def last_seen(analysis: Analysis, mmsi: str) -> LatLon:
    """Last position a ship sent before the radar pass."""
    ais = analysis.ais[analysis.ais["mmsi"] == mmsi]
    earlier = ais[ais["timestamp_utc"] <= pd.Timestamp(analysis.scene.t_sar)]
    last = earlier.sort_values("timestamp_utc").iloc[-1]
    return float(last["lat"]), float(last["lon"])


def _line(points: list[LatLon], **style: Any) -> folium.PolyLine:
    return folium.PolyLine(points, **style)  # type: ignore[no-untyped-call]


def _hull(row: Record) -> LatLon:
    return row["lat"], row["lon"]


def _ais(row: Record) -> LatLon:
    return row["ais_lat"], row["ais_lon"]


def _dot(row: Record, at: LatLon, colour: str, radius: int, heading: str) -> folium.CircleMarker:
    return folium.CircleMarker(
        at,
        radius=radius,
        color=colour,
        weight=2,
        fill=True,
        fill_opacity=0.25,
        popup=folium.Popup(_details(heading, colour, row), max_width=300),
    )


def _details(heading: str, colour: str, row: Record, picture: str | None = None) -> str:
    """The text of a popup."""
    get = row.get
    lines: list[tuple[str, str | None]] = [
        ("Why", _REASONS[Reason(row["reason"])] if "reason" in row else None),
        ("Position", _position(_hull(row) if "lat" in row else _ais(row))),
        ("Time", f"{pd.Timestamp(row['acquired_at']):%Y-%m-%d %H:%M:%S} UTC"),
        ("Length on radar", _number(get("length_m"), "m")),
        ("Confidence", _number(get("confidence", 0) * 100, "%") if "confidence" in row else None),
        ("Distance to shore", _number(get("distance_to_shore_m", 0) / 1000, "km", 1)
         if "distance_to_shore_m" in row else None),
        ("MMSI", get("mmsi")),
        ("Flag", get("flag")),
        ("Type", get("vessel_type")),
        ("Length on AIS", _number(get("vessel_length_m"), "m")),
        ("Speed", _number(get("sog_knots"), "knots", 1)),
        ("Course", _number(get("cog_deg"), "°")),
        ("Age of AIS position", _number(get("ais_age_s"), "s")),
        ("Off by", f"{row['distance_m']:.0f} m (up to {row['match_radius_m']:.0f} m allowed)"
         if "distance_m" in row else None),
        ("Went dark", f"{get('dark_event_mmsi')}, silent for {row['ais_gap_minutes'] / 60:.1f} h"
         if "dark_event_mmsi" in row else None),
        ("Inside", get("zones")),
    ]  # fmt: skip
    body = "".join(
        f"<tr><th>{label}</th><td>{_text(value)}</td></tr>" for label, value in lines if value
    )
    image = (
        f'<img src="{picture}" alt="Radar close-up, 1.6 km wide" width="120">' if picture else ""
    )
    score = ""
    if "ghost_risk_score" in row:
        factors: Mapping[str, float] = row["risk_factors"]
        points = "".join(
            f"<tr><th>{_text(_FACTORS.get(name, name))}</th><td>{value:+.1f}</td></tr>"
            for name, value in factors.items()
        )
        total = f"<b>{row['ghost_risk_score']:.0f}</b> of 100<br>risk points"
        score = (
            f'<div class="gf-top">{image}<p class="gf-score">{total}</p></div>'
            f'<table class="gf-points">{points}</table>'
        )
    return (
        f'<div class="gf-popup"><h2 style="border-color:{colour}">{_text(heading)}</h2>'
        f"{score}<table>{body}</table></div>"
    )


def _position(at: LatLon) -> str:
    lat, lon = at
    return f"{abs(lat):.5f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.5f}° {'E' if lon >= 0 else 'W'}"


def _number(value: float | None, unit: str, decimals: int = 0) -> str | None:
    if value is None:
        return None
    space = "" if unit in {"%", "°"} else " "
    return f"{value:,.{decimals}f}{space}{unit}"


def _text(value: object) -> str:
    """Make text from outside safe to put in the page.

    AIS names and types are typed in by crews. Folium runs popups through Jinja templates, so
    text in double braces would run as Python here. It then puts them in JavaScript template
    strings, where backticks, backslashes and dollar signs have a meaning too.
    """
    return html.escape(str(value)).translate(_SPECIAL)


# --- Page ------------------------------------------------------------------------------------


def _legend(colour: str, label: str, shape: str = "dot") -> str:
    return f'<i class="gf-{shape}" style="--c:{colour}"></i>{_text(label)}'


def _panel(analysis: Analysis, suspects: list[Record]) -> str:
    scene, funnel = analysis.scene, analysis.funnel
    notice = (
        '<p class="gf-notice">Invented practice data. None of these ships exist.</p>'
        if scene.is_synthetic
        else ""
    )
    items = "".join(
        f'<li><button type="button" data-suspect="{index}"><span>{_position(_hull(row))}</span>'
        f"<span>{row['length_m']:.0f} m</span><b>{row['ghost_risk_score']:.0f}</b></button></li>"
        for index, row in enumerate(suspects)
    )
    listing = (
        '<p class="gf-head"><span>Position</span><span>Length</span><b>Risk</b></p>'
        f"<ol>{items}</ol>"
        if suspects
        else "<p>No suspects in this image.</p>"
    )
    return f"""
<details class="gf-panel" open>
  <summary>Ghost Fleet</summary>
  <p>Radar image of {scene.t_sar:%d %B %Y, %H:%M} UTC</p>
  {notice}
  <p>{funnel["raw"]} radar targets: {funnel["matched"]} matched with AIS,
     {funnel["inconclusive"]} inconclusive, <strong>{funnel["ghosts"]} suspected</strong></p>
  {listing}
  <p class="gf-small">A suspect is a lead, not proof. Click one to go there.</p>
</details>"""


class _SuspectList(folium.MacroElement):
    """Makes the list in the panel move the map to a suspect."""

    _template = folium.template.Template("""
        {% macro script(this, kwargs) %}
        (function () {
          var suspects = [{% for marker, group in this.markers %}
            [{{ marker.get_name() }}, {{ group.get_name() }}],{% endfor %}];
          document.querySelectorAll("[data-suspect]").forEach(function (button) {
            button.addEventListener("click", function () {
              var pair = suspects[Number(button.dataset.suspect)];
              var map = {{ this._parent.get_name() }};
              if (map.getSize().x <= 700) { button.closest("details").open = false; }
              if (!map.hasLayer(pair[1])) { pair[1].addTo(map); }
              map.setView(pair[0].getLatLng(), Math.max(map.getZoom(), 12), { animate: false });
              pair[0].getPopup().options.autoPanPaddingTopLeft = [10, 55];  // Below the panel.
              pair[0].openPopup();
            });
          });
        })();
        {% endmacro %}
        """)

    def __init__(self, markers: list[tuple[folium.Marker, folium.FeatureGroup]]) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self._name = "SuspectList"
        self.markers = markers


_STYLE = """<style>
.gf-panel, .leaflet-control-layers, .leaflet-popup-content-wrapper, .leaflet-popup-tip {
  background: #111a24 !important; color: #e8eef4; border: 0; border-radius: 8px;
  font: 13px/1.45 system-ui, sans-serif;
}
.leaflet-container { background: #0b1219; }
.leaflet-container a.leaflet-popup-close-button { color: #e8eef4; }
.leaflet-control-layers { padding: 10px 12px !important; }
.leaflet-control-layers label { margin: 3px 0; display: block; }
.leaflet-control-layers-separator { border-color: #33414f; }
.gf-panel {
  position: absolute; top: 10px; left: 10px; z-index: 1000; width: 270px; padding: 10px 14px;
  max-height: calc(100% - 40px); overflow: auto; box-sizing: border-box;
  box-shadow: 0 1px 6px #0008;
}
.gf-panel summary { font-size: 16px; font-weight: 600; cursor: pointer; }
.gf-panel p { margin: 6px 0; }
.gf-panel ol { list-style: none; margin: 0; padding: 0; }
.gf-panel button, .gf-head {
  display: grid; grid-template-columns: 1fr 52px 34px; gap: 6px; width: 100%;
  font: inherit; font-variant-numeric: tabular-nums; text-align: left; box-sizing: border-box;
}
.gf-panel button {
  background: none; color: inherit; border: 0; border-top: 1px solid #263442;
  padding: 7px 4px; cursor: pointer;
}
.gf-panel button:hover { background: #1d2a37; }
.gf-panel button:focus-visible { outline: 2px solid #4da3ff; outline-offset: -2px; }
.gf-head { color: #a9b7c4; padding: 0 4px; }
.gf-panel button b { color: #ff8490; text-align: right; }
.gf-head b { font-weight: 400; text-align: right; }
.gf-panel button span:nth-child(2), .gf-head span:nth-child(2) { text-align: right; }
.gf-notice { background: #f5b83d; color: #1a1405; padding: 5px 8px; border-radius: 5px; }
.gf-small { color: #a9b7c4; font-size: 12px; }
.gf-dot, .gf-area { display: inline-block; width: 10px; height: 10px; margin: 0 6px 0 2px;
  border: 2px solid var(--c); border-radius: 50%; box-sizing: border-box; }
.gf-area { border-style: dotted; border-radius: 2px; }
.gf-popup h2 { font-size: 15px; margin: 0 0 8px; padding-left: 8px; border-left: 4px solid; }
.gf-top { display: flex; align-items: center; gap: 14px; margin-bottom: 6px; }
.gf-top img { image-rendering: pixelated; border-radius: 5px; }
.gf-popup table { border-collapse: collapse; width: 100%; }
.gf-popup th { font-weight: 400; color: #a9b7c4; text-align: left; padding: 2px 10px 2px 0;
  vertical-align: top; }
.gf-popup td { padding: 2px 0; }
.gf-popup { min-width: 250px; }
.gf-points { margin-bottom: 8px; border-bottom: 1px solid #33414f; }
.gf-popup .gf-points td { text-align: right; font-variant-numeric: tabular-nums; }
.gf-popup .gf-score { margin: 0; }
.gf-score b { font-size: 26px; color: #ff8490; }
.gf-ghost {
  position: relative; display: grid; place-items: center; width: 26px; height: 26px;
  border-radius: 50%; background: #d51f35; color: #fff; border: 2px solid #fff;
  box-sizing: border-box; font: 12px system-ui, sans-serif;
}
.gf-dark { border-radius: 6px; }
.gf-ghost::before {
  content: ""; position: absolute; inset: -2px; border-radius: inherit; background: #ff3b4e;
  z-index: -1; animation: gf-pulse 1.8s ease-out infinite;
}
@keyframes gf-pulse { from { transform: scale(1); opacity: .75; }
  to { transform: scale(2.6); opacity: 0; } }
@media (prefers-reduced-motion: reduce) {
  .gf-ghost::before { animation: none; transform: scale(1.5); opacity: .35; }
}
@media (max-width: 700px) {
  .gf-panel { right: 10px; width: auto; max-height: 34%; }
  .leaflet-top.leaflet-right { top: auto; right: auto; left: 0; bottom: 45px; }
  .leaflet-control-layers { font-size: 12px; opacity: .9; }
}
</style>"""
