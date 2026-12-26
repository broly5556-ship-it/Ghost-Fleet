from __future__ import annotations

import numpy as np
import pytest

from src.vision.preprocess import lee_filter, normalize_db, to_db, to_network_image


def sea(shape: tuple[int, int] = (200, 200), level: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (level * rng.gamma(4.4, 1 / 4.4, shape)).astype(np.float32)


def test_decibels() -> None:
    db = to_db(np.array([1.0, 0.01, 0.0, -1.0, np.nan]))

    np.testing.assert_allclose(db[:4], [0, -20, -60, -60], atol=1e-5)
    assert np.isnan(db[4])


def test_a_small_boat_stays_clearly_brighter_than_speckle() -> None:
    power = sea()
    power[100:102, 100:102] = 0.4

    image = normalize_db(to_db(power))

    assert image.dtype == np.uint8
    # Percentiles alone would paint the brightest speckle the same white as the boat.
    boat, speckle = image[100:102, 100:102].min(), np.percentile(np.delete(image, 100, 0), 99.9)
    assert boat > speckle + 25


def test_missing_data_is_grey_not_black_or_white() -> None:
    power = sea()
    power[:, :50] = np.nan

    image = normalize_db(to_db(power))

    assert len(np.unique(image[:, :50])) == 1
    assert image[0, 0] == pytest.approx(np.median(image[:, 50:]), abs=1)
    assert not normalize_db(np.full((4, 4), np.nan, np.float32)).any()


def test_network_image_ignores_calibration() -> None:
    vv, vh = sea(level=0.02), sea(level=0.004)

    image = to_network_image(vv, vh)

    assert image.shape == (200, 200, 3)
    np.testing.assert_allclose(to_network_image(vv * 1.7, vh * 1.7), image, atol=1)


def test_lee_filter_calms_the_sea_and_keeps_a_15_m_boat() -> None:
    power = sea()
    power[100:102, 100] = 0.6
    power[0, 0] = np.nan

    smooth = lee_filter(power)

    assert smooth[20:80, 20:80].std() < 0.5 * power[20:80, 20:80].std()
    assert smooth[20:80, 20:80].mean() == pytest.approx(power[20:80, 20:80].mean(), rel=0.05)
    assert smooth[100:102, 100].min() > 0.9 * 0.6
    assert np.isnan(smooth[0, 0]) and np.isfinite(smooth[0, 1])
