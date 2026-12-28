"""Compare the two vignetting centres stored in M3M files on a real flight.

Averaged over many photos, the ground becomes nearly uniform, so whatever
brightness pattern is left after correction is mostly uncorrected vignetting.
The centre that leaves the flatter average is the better one for that camera.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from m3m_radcal.exposure import normalize_to_radiance
from m3m_radcal.io_geotiff import read_raw_image
from m3m_radcal.metadata import M3MImageMetadata
from m3m_radcal.vignette import (
    VignetteCenter,
    apply_vignette_center,
    apply_vignetting,
)

# The two stored centres; PER_BAND only chooses between them.
_STORED = (VignetteCenter.OPTICAL, VignetteCenter.CAMERA)
_GRID = 12  # rows and columns of averaging blocks


@dataclass(frozen=True, slots=True)
class VignetteComparison:
    band: str
    n_images: int
    unevenness_pct: dict[VignetteCenter, float]  # std of block means / mean

    @property
    def flatter(self) -> VignetteCenter:
        return min(self.unevenness_pct, key=lambda c: self.unevenness_pct[c])


def _block_means(image: np.ndarray) -> np.ndarray:
    h, w = (s // _GRID * _GRID for s in image.shape)
    blocks = image[:h, :w].reshape(_GRID, h // _GRID, _GRID, w // _GRID)
    return np.asarray(blocks.mean(axis=(1, 3)))


def compare_centers(
    images: Sequence[M3MImageMetadata], max_images: int = 60
) -> list[VignetteComparison]:
    """Return one comparison per band, using up to max_images evenly spread photos."""
    results = []
    for band in dict.fromkeys(m.band_name for m in images):
        group = [m for m in images if m.band_name == band]
        sample = group[:: max(1, len(group) // max_images)][:max_images]
        total = {c: np.zeros((_GRID, _GRID)) for c in _STORED}
        for md in sample:
            radiance = normalize_to_radiance(read_raw_image(md.file_path), md)
            scale = float(np.median(radiance)) or 1.0
            for c in _STORED:
                corrected = apply_vignetting(radiance, apply_vignette_center(md, c))
                total[c] += _block_means(corrected) / scale
        results.append(
            VignetteComparison(
                band=band,
                n_images=len(sample),
                unevenness_pct={
                    c: float(100 * t.std() / t.mean()) for c, t in total.items()
                },
            )
        )
    return results
