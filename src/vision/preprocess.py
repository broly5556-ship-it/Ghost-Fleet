"""Radar pixel values: decibels, 8-bit images for the neural network, and speckle."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import uniform_filter

FloatImage = npt.NDArray[np.float32]
ByteImage = npt.NDArray[np.uint8]
Mask = npt.NDArray[np.bool_]

DB_FLOOR = 1e-6
"""Smallest linear power converted to dB (-60 dB, far below the Sentinel-1 noise floor)."""


def to_db(power: npt.NDArray[Any]) -> FloatImage:
    """Linear power to decibels. NaN stays NaN, and zero or negative power becomes -60 dB."""
    return np.asarray(10 * np.log10(np.maximum(power, DB_FLOOR)), np.float32)


def normalize_db(
    db: FloatImage,
    low_percentile: float = 1.0,
    high_percentile: float = 99.9,
    min_range_db: float = 30.0,
) -> ByteImage:
    """Stretch a dB image to 0-255 by percentile clipping. Pixels without data become mid-sea grey.

    Ships fill far less than 0.1 % of an open-sea chip, so percentiles alone would clip them to
    the same white as ordinary bright speckle. ``min_range_db`` keeps the scale wide enough for a
    ship to stand out. Because the scale starts from the chip's own dark end, the result does not
    depend on radiometric calibration, and training images need not be calibrated like scenes.
    """
    known = np.isfinite(db)
    if not known.any():
        return np.zeros(db.shape, np.uint8)
    low, middle, high = np.percentile(db[known], [low_percentile, 50, high_percentile])
    high = max(high, low + min_range_db)
    filled = np.where(known, db, middle)
    return np.asarray(np.clip((filled - low) / (high - low), 0, 1) * 255 + 0.5, np.uint8)


def to_network_image(vv: FloatImage, vh: FloatImage) -> ByteImage:
    """Linear VV and VH power to the three-channel image YOLO is trained and run on.

    Channels are VV, VH and their mean. The training notebook uses this same function, so the
    network never sees a different kind of image in use than in training.
    """
    vv_image, vh_image = normalize_db(to_db(vv)), normalize_db(to_db(vh))
    mean = ((vv_image.astype(np.uint16) + vh_image) // 2).astype(np.uint8)
    return np.dstack([vv_image, vh_image, mean])


def lee_filter(power: FloatImage, looks: float = 4.4, size: int = 5) -> FloatImage:
    """Reduce speckle in linear power without erasing small ships.

    The Lee filter averages only where the local variation is what speckle alone would cause.
    Around a ship the variation is far higher, so those pixels are left almost untouched. A
    plain mean or median filter would spread out or delete a boat only two pixels long.

    Neither detector needs it: CFAR models speckle in its threshold, and YOLO learns it from
    unfiltered training images. It is for looking at images and for trying other detectors.
    """
    known = np.isfinite(power)
    weight = np.maximum(uniform_filter(known.astype(np.float64), size), 1e-9)
    values = np.where(known, power, 0).astype(np.float64)
    mean = uniform_filter(values, size) / weight
    variance = np.maximum(uniform_filter(values**2, size) / weight - mean**2, 0)
    speckle = mean**2 / looks
    gain = np.clip((variance - speckle) / np.maximum(variance, 1e-30), 0, 1)
    return np.where(known, mean + gain * (values - mean), np.nan).astype(np.float32)
