"""Does the same ground get the same reflectance everywhere and throughout a flight?

Survey photos overlap, so most ground is photographed several times. Each photo is
laid out on the ground from its GPS position, height and heading, and photos of the
same band are compared where they overlap. The ground cancels out, which leaves what
the calibration did not remove: changing light, vignetting, and the effect of seeing
plants from another angle.

The layout assumes flat ground at take-off height and a camera pointing straight
down. The median over a large shared area is used, so an error of a metre or so in
the layout has little effect.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from m3m_radcal.qa_photos import Photo

# Project tolerance for ground that has not changed (docs/VALIDATION.md).
TOLERANCE = 0.02
# Photos this far apart in time come from different flight lines.
REVISIT_SECONDS = 60.0
# Below this correlation the layout failed (or the ground has no pattern to match).
MIN_MATCH = 0.5

_MIN_OVERLAP = 0.25  # share of a photo's blocks that the other photo also covers
_MAX_TILT = 10.0  # degrees away from straight down
_MIN_HEIGHT = 5.0  # metres; below this it is a panel photo, not a survey photo
_MIN_REVISITS = 40
_JACKKNIFE_GROUPS = 10
_MIN_FRAMES = 10


@dataclass(frozen=True, slots=True)
class Overlaps:
    """All overlapping photo pairs of one band; the first photo is the earlier one."""

    n_photos: int
    first: np.ndarray  # index into the band's photos
    second: np.ndarray
    gap_s: np.ndarray
    difference: np.ndarray  # later minus earlier, median over the shared ground
    level: float  # median reflectance, to express differences in percent
    duration_s: float
    match: float  # median correlation of the two photos over the shared ground
    drift: float  # change of unchanged ground over the whole flight, NaN if unknown
    drift_error: float  # standard error of drift
    adjusted: np.ndarray  # revisit differences without direction and angle effects

    @property
    def typical(self) -> float:
        return _median(np.abs(self.difference))

    @property
    def within_95(self) -> float:
        d = np.abs(self.difference)
        return float(np.percentile(d, 95)) if d.size else math.nan

    @property
    def revisits(self) -> np.ndarray:
        """Mask of the pairs taken on different flight lines."""
        return self.gap_s >= REVISIT_SECONDS

    @property
    def revisit_typical(self) -> float:
        return _median(np.abs(self.difference[self.revisits]))

    @property
    def reliable(self) -> bool:
        """Whether the photos really show the same ground where they should."""
        return self.match >= MIN_MATCH

    def photo_offsets(self) -> np.ndarray:
        """Per photo, how much brighter it is than its neighbours over shared ground."""
        offsets = np.full(self.n_photos, np.nan)
        who = np.concatenate([self.first, self.second])
        value = np.concatenate([-self.difference, self.difference])
        for i in np.unique(who):
            offsets[i] = np.median(value[who == i])
        return offsets


@dataclass(frozen=True, slots=True)
class Frame:
    """The average photo of one band; flat if nothing depends on frame position."""

    blocks: np.ndarray  # percent above or below the frame's mean
    corner_pct: float  # corners relative to the centre
    n_photos: int


def usable(photos: Sequence[Photo]) -> list[Photo]:
    """Photos that can be laid out on the ground, in time order."""
    return sorted(
        (
            p
            for p in photos
            if p.height >= _MIN_HEIGHT and abs(p.pitch + 90.0) <= _MAX_TILT
        ),
        key=lambda p: p.time,
    )


def compare_overlaps(photos: Sequence[Photo]) -> Overlaps | None:
    """Compare every overlapping pair of one band. ``photos`` must be ``usable``."""
    if len(photos) < 2:
        return None
    layouts = [_ground_layout(p) for p in photos]
    centre = np.array([(p.east, p.north) for p in photos])
    reach = np.array([_reach(p) for p in photos])
    first, second, gaps, differences, matches = [], [], [], [], []
    for i, a in enumerate(photos):
        distance = np.hypot(*(centre[i + 1 :] - centre[i]).T)
        near = np.flatnonzero(distance < reach[i] + reach[i + 1 :]) + i + 1
        for j in near.tolist():
            b = photos[j]
            seen = _look_up(b, layouts[i])
            both = np.isfinite(seen) & np.isfinite(a.blocks)
            if both.mean() < _MIN_OVERLAP:
                continue
            x, y = a.blocks[both], seen[both]
            first.append(i)
            second.append(j)
            gaps.append((b.time - a.time).total_seconds())
            differences.append(float(np.median(y - x)))
            if x.std() > 0 and y.std() > 0:
                matches.append(float(np.corrcoef(x, y)[0, 1]))
    if not first:
        return None
    duration = (photos[-1].time - photos[0].time).total_seconds()
    pairs = np.array(first), np.array(second)
    gap, difference = np.array(gaps), np.array(differences)
    slope, error, adjusted = _drift_per_second(photos, *pairs, gap, difference)
    return Overlaps(
        n_photos=len(photos),
        first=pairs[0],
        second=pairs[1],
        gap_s=gap,
        difference=difference,
        level=_median(np.array([p.median for p in photos])),
        duration_s=duration,
        match=_median(np.array(matches)),
        drift=slope * duration,
        drift_error=error * duration,
        adjusted=adjusted,
    )


def average_frame(photos: Sequence[Photo]) -> Frame | None:
    """Average many photos so the ground evens out and frame effects remain."""
    use = [p for p in photos if p.median > 0]
    if len(use) < _MIN_FRAMES:
        return None
    mean = np.nanmean([p.blocks / p.median for p in use], axis=0)
    rows, cols = mean.shape
    r, c = rows // 6, cols // 6
    corners = np.nanmean(
        [mean[:r, :c], mean[:r, -c:], mean[-r:, :c], mean[-r:, -c:]]
    )
    middle = np.nanmean(mean[rows // 3 : -(rows // 3), cols // 3 : -(cols // 3)])
    return Frame(
        blocks=100.0 * (mean / np.nanmean(mean) - 1.0),
        corner_pct=float(100.0 * (corners / middle - 1.0)),
        n_photos=len(use),
    )


def _block_metres(p: Photo) -> tuple[float, float]:
    rows, cols = p.blocks.shape
    ground = p.height / p.focal_px  # metres per pixel
    return (p.size_px[0] // rows) * ground, (p.size_px[1] // cols) * ground


def _reach(p: Photo) -> float:
    """Distance from the centre of the footprint to its corner."""
    dy, dx = _block_metres(p)
    return 0.5 * math.hypot(p.blocks.shape[0] * dy, p.blocks.shape[1] * dx)


def _ground_layout(p: Photo) -> tuple[np.ndarray, np.ndarray]:
    """East and north of every block centre. The top of the photo faces its yaw."""
    rows, cols = p.blocks.shape
    dy, dx = _block_metres(p)
    right = (np.arange(cols) - (cols - 1) / 2) * dx
    ahead = ((rows - 1) / 2 - np.arange(rows))[:, None] * dy
    s, c = math.sin(math.radians(p.yaw)), math.cos(math.radians(p.yaw))
    return p.east + right * c + ahead * s, p.north - right * s + ahead * c


def _look_up(p: Photo, ground: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The photo's block at each ground position, NaN outside its footprint."""
    rows, cols = p.blocks.shape
    dy, dx = _block_metres(p)
    e, n = ground[0] - p.east, ground[1] - p.north
    s, c = math.sin(math.radians(p.yaw)), math.cos(math.radians(p.yaw))
    col = np.rint((e * c - n * s) / dx + (cols - 1) / 2).astype(int)
    row = np.rint((rows - 1) / 2 - (e * s + n * c) / dy).astype(int)
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    found = np.full(e.shape, np.nan)
    found[inside] = p.blocks[row[inside], col[inside]]
    return found


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else math.nan


def _drift_per_second(
    photos: Sequence[Photo],
    first: np.ndarray,
    second: np.ndarray,
    gap: np.ndarray,
    difference: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Slope of difference against time gap, its standard error, and the differences
    of the revisits with everything but the time effect taken out.

    Three other things make neighbouring lines differ and can look like drift, so
    they are fitted together with it:

    - flight direction: the sun sensor leans with the drone, and lines alternate;
    - a slope across the frame fixed to the ground, from the sun's angle. A survey
      moves steadily one way, so this always has the same sign;
    - a slope across the frame fixed to the camera, from uneven vignetting.
    """
    use = gap >= REVISIT_SECONDS
    if np.count_nonzero(use) < _MIN_REVISITS:
        return math.nan, math.nan, difference[use]
    i, j, y = first[use], second[use], difference[use]
    yaw = np.radians([p.yaw for p in photos])
    c, s = np.cos(yaw), np.sin(yaw)
    east = np.array([p.east for p in photos])
    north = np.array([p.north for p in photos])
    de, dn = east[j] - east[i], north[j] - north[i]
    terms = np.column_stack([
        gap[use],
        c[j] - c[i],
        s[j] - s[i],
        de,
        dn,
        de * (c[i] + c[j]) - dn * (s[i] + s[j]),
        de * (s[i] + s[j]) + dn * (c[i] + c[j]),
    ])
    scale = np.abs(terms).max(axis=0)
    # A term that never varies (all lines one way, say) has nothing to explain.
    terms = terms[:, scale > 1e-6] / scale[scale > 1e-6]

    fit = _robust_fit(terms, y)
    slope = fit[0] / scale[0]
    adjusted = y - terms[:, 1:] @ fit[1:]
    # Pairs share photos and light, so whole stretches of the flight are left out
    # in turn to see how much the answer depends on each (delete-group jackknife).
    group = i * _JACKKNIFE_GROUPS // len(photos)
    without = np.array([
        _robust_fit(terms[group != g], y[group != g])[0] / scale[0]
        for g in np.unique(group)
        if np.count_nonzero(group != g) >= _MIN_REVISITS // 2
    ])
    n = without.size
    if n < 3:
        return math.nan, math.nan, y
    error = math.sqrt((n - 1) / n * float(np.sum((without - without.mean()) ** 2)))
    return float(slope), error, adjusted


def _robust_fit(terms: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares that limits the pull of outliers (Huber weights)."""
    weight = np.ones(y.size)
    fit = np.zeros(terms.shape[1])
    for _ in range(25):
        root = np.sqrt(weight)
        fit = np.linalg.lstsq(terms * root[:, None], y * root, rcond=1e-6)[0]
        size = np.abs(y - terms @ fit)
        limit = 1.345 * 1.4826 * float(np.median(size))
        if limit <= 0:
            break
        weight = np.minimum(1.0, limit / np.maximum(size, 1e-12))
    return np.asarray(fit)
