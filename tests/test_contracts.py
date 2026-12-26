from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.contracts import AISRecord, BoundingBox, MatchCategory, MatchResult, Reason, TimeWindow

T = datetime(2026, 3, 15, 12, tzinfo=UTC)


def test_datetimes_are_converted_to_utc_and_naive_ones_rejected() -> None:
    local = datetime(2026, 3, 15, 7, tzinfo=timezone(timedelta(hours=-5)))
    assert TimeWindow(start=local, end=T).start == T
    assert TimeWindow(start=local, end=T).start.tzinfo is UTC
    with pytest.raises(ValidationError):
        TimeWindow(start=datetime(2026, 3, 15), end=T)


@pytest.mark.parametrize(
    "box",
    [
        {"west": 179, "south": 0, "east": -179, "north": 1},
        {"west": 0, "south": 1, "east": 1, "north": 0},
        {"west": 0, "south": 0, "east": 1, "north": 91},
    ],
)
def test_invalid_boxes_are_rejected(box: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        BoundingBox(**box)


@pytest.mark.parametrize(
    "bad", [{"mmsi": "12345"}, {"lat": 91}, {"cog_deg": 360}, {"sog_knots": 102.3}, {"extra": 1}]
)
def test_ais_record_is_strict(bad: dict[str, object]) -> None:
    good = {"mmsi": "200000001", "timestamp_utc": T, "lat": 0, "lon": 0, "source": "test"}
    AISRecord.model_validate(good)
    with pytest.raises(ValidationError):
        AISRecord.model_validate(good | bad)


def test_match_result_accepts_each_category() -> None:
    MatchResult(scene_id="s", category=MatchCategory.MATCHED_LEGAL, detection_id="d",
                mmsi="200000001", distance_m=300, match_radius_m=500)  # fmt: skip
    MatchResult(scene_id="s", category=MatchCategory.AIS_ONLY, mmsi="200000001",
                reason=Reason.NOT_SEEN)  # fmt: skip
    MatchResult(scene_id="s", category=MatchCategory.INCONCLUSIVE, detection_id="d",
                reason=Reason.COASTAL)  # fmt: skip
    MatchResult(scene_id="s", category=MatchCategory.SUSPECTED_GHOST, detection_id="d",
                ghost_risk_score=70, risk_factors={"confidence": 40, "length": 30})  # fmt: skip
    MatchResult(scene_id="s", category=MatchCategory.DARK_EVENT_CORROBORATED, detection_id="d",
                dark_event_mmsi="200000009", ais_gap_minutes=180,
                ghost_risk_score=90, risk_factors={"dark": 90})  # fmt: skip


@pytest.mark.parametrize(
    "bad",
    [
        {"category": "MATCHED_LEGAL", "detection_id": "d"},
        {"category": "MATCHED_LEGAL", "detection_id": "d", "mmsi": "200000001",
         "distance_m": 600, "match_radius_m": 500},
        {"category": "SUSPECTED_GHOST", "detection_id": "d"},
        {"category": "SUSPECTED_GHOST", "detection_id": "d", "mmsi": "200000001",
         "ghost_risk_score": 0},
        {"category": "SUSPECTED_GHOST", "detection_id": "d", "ghost_risk_score": 50,
         "risk_factors": {"length": 10}},
        {"category": "DARK_EVENT_CORROBORATED", "detection_id": "d", "ghost_risk_score": 0},
        {"category": "AIS_ONLY", "detection_id": "d", "mmsi": "200000001", "reason": "NOT_SEEN"},
        {"category": "AIS_ONLY", "mmsi": "200000001"},
        {"category": "INCONCLUSIVE", "detection_id": "d"},
        {"category": "SUSPECTED_GHOST", "detection_id": "d", "ghost_risk_score": 0,
         "reason": "COASTAL"},
    ],
)  # fmt: skip
def test_contradictory_match_results_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MatchResult.model_validate({"scene_id": "s"} | bad)
