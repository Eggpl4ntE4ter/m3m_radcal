from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from matplotlib.path import Path as MplPath

from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.exposure import normalize_to_radiance
from m3m_radcal.io_geotiff import read_raw_image
from m3m_radcal.irradiance import normalize_by_irradiance
from m3m_radcal.metadata import read_metadata
from m3m_radcal.vignette import apply_vignetting

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PanelCertificate:
    """Sentera (or other) panel reflectance values per band."""

    panel_serial: str
    calibration_date: str  # ISO date YYYY-MM-DD
    reflectance: dict[str, float]  # keys must match M3M XMP:BandName values

    @classmethod
    def from_yaml(cls, path: Path) -> PanelCertificate:
        """Load panel certificate from a YAML file.

        Required keys: panel_serial, calibration_date, reflectance (dict).
        Reflectance keys must match the band names in your TIFF files
        (e.g. "Green", "Red", "RedEdge", "NIR").
        """
        with path.open() as fh:
            data: dict[str, Any] = yaml.safe_load(fh)
        try:
            return cls(
                panel_serial=str(data["panel_serial"]),
                calibration_date=str(data["calibration_date"]),
                reflectance={k: float(v) for k, v in data["reflectance"].items()},
            )
        except KeyError as exc:
            raise CalibrationError(
                f"Panel certificate {path.name} missing required field: {exc}"
            ) from exc
        except (TypeError, ValueError) as exc:
            raise CalibrationError(
                f"Panel certificate {path.name} has invalid reflectance value: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class PanelCapture:
    """A single panel image (one band) with ROI and computed relative reflectance."""

    image_path: Path
    band: str
    capture_time: datetime
    roi_polygon: list[tuple[int, int]]  # pixel coordinates (x, y)
    mean_relative_reflectance: float    # after pipeline Steps 1-5
    std_relative_reflectance: float
    n_pixels_used: int                  # pixel count after outlier rejection


def extract_panel_roi(
    panel_image_path: Path,
    roi_polygon: list[tuple[int, int]] | None = None,
    interactive: bool = False,
) -> PanelCapture:
    """Extract panel ROI and compute mean relative reflectance (Steps 1-5).

    Resolution order for the ROI polygon:
    1. Use roi_polygon if provided.
    2. Load from a sidecar JSON (same directory, ``<stem>_roi.json``).
    3. Auto-detect via ArUco marker (DICT_6X6_100) then brightness-threshold
       fallback; saves result to sidecar for future runs.
    4. If interactive=True, open a matplotlib window to draw the polygon
       and save the result to the sidecar for future runs.
    5. Raise CalibrationError if none of the above succeeds.

    Outlier rejection: drops pixels outside median +/- 2 x MAD.
    """
    metadata = read_metadata(panel_image_path)
    raw = read_raw_image(panel_image_path)

    if roi_polygon is None:
        sidecar = _sidecar_path(panel_image_path)
        if sidecar.exists():
            roi_polygon = _load_sidecar(sidecar)
            logger.info("Loaded ROI sidecar: %s", sidecar)
        else:
            roi_polygon = _auto_roi(raw)
            if roi_polygon is not None:
                _save_sidecar(sidecar, roi_polygon, metadata.utc_at_exposure)
                logger.info("Auto-detected ROI saved: %s", sidecar)
            elif interactive:
                roi_polygon = _interactive_roi(panel_image_path)
                _save_sidecar(sidecar, roi_polygon, metadata.utc_at_exposure)
                logger.info("Saved ROI sidecar: %s", sidecar)
            else:
                raise CalibrationError(
                    f"No ROI polygon provided, auto-detection failed, and no sidecar "
                    f"found at {sidecar}. Run m3m-radcal extract-panel-roi to draw "
                    "manually, or install opencv-contrib-python for auto-detection."
                )

    # Pipeline Steps 1-5: black level → exposure → vignetting → DLS2
    radiance = normalize_to_radiance(raw, metadata)
    devigged = apply_vignetting(radiance, metadata)
    rel_refl = normalize_by_irradiance(devigged, metadata)

    mask = _polygon_mask(rel_refl.shape, roi_polygon)
    roi_pixels = rel_refl[mask]

    if roi_pixels.size == 0:
        raise CalibrationError(
            f"ROI polygon contains no pixels in {panel_image_path.name}. "
            "Check that the coordinates are within the image bounds."
        )

    keep = _mad_filter(roi_pixels)
    clean = roi_pixels[keep]

    if clean.size == 0:
        raise CalibrationError(
            f"All ROI pixels rejected by outlier filter in {panel_image_path.name}."
        )

    return PanelCapture(
        image_path=panel_image_path,
        band=metadata.band_name,
        capture_time=metadata.utc_at_exposure,
        roi_polygon=roi_polygon,
        mean_relative_reflectance=float(np.mean(clean)),
        std_relative_reflectance=float(np.std(clean)),
        n_pixels_used=int(clean.size),
    )


def compute_rho(
    panel_capture: PanelCapture,
    panel_certificate: PanelCertificate,
) -> float:
    """Return rho_band = R_panel / mean_relative_reflectance.

    R_panel comes from the certificate for the capture's band.
    Raises CalibrationError if the band is not in the certificate.
    """
    band = panel_capture.band
    if band not in panel_certificate.reflectance:
        raise CalibrationError(
            f"Band {band!r} not found in panel certificate "
            f"(available: {sorted(panel_certificate.reflectance)}). "
            "Check that the YAML reflectance keys match your TIFF band names."
        )
    return panel_certificate.reflectance[band] / panel_capture.mean_relative_reflectance


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sidecar_path(image_path: Path) -> Path:
    """Return the ROI sidecar JSON path (<stem>_roi.json next to the image)."""
    return image_path.with_name(image_path.stem + "_roi.json")


def _polygon_mask(
    shape: tuple[int, int],
    polygon: list[tuple[int, int]],
) -> np.ndarray:
    """Return a (height x width) bool mask with True inside the polygon.

    Polygon coordinates are (x, y) in pixel space (column, row).
    """
    height, width = shape
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    points = np.c_[x_grid.ravel(), y_grid.ravel()]
    path = MplPath([(float(x), float(y)) for x, y in polygon])
    return path.contains_points(points).reshape(height, width)


def _mad_filter(values: np.ndarray, k: float = 2.0) -> np.ndarray:
    """Return a boolean mask keeping values within k * MAD of the median.

    If MAD is zero (all values identical), keeps everything.
    """
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad == 0.0:
        return np.ones(values.shape, dtype=bool)
    return np.abs(values - median) <= k * mad


def _load_sidecar(sidecar_path: Path) -> list[tuple[int, int]]:
    """Load polygon coordinates from a ROI sidecar JSON."""
    with sidecar_path.open() as fh:
        data: dict[str, Any] = json.load(fh)
    try:
        polygon: list[tuple[int, int]] = [
            (int(pt[0]), int(pt[1])) for pt in data["roi_polygon"]
        ]
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise CalibrationError(
            f"Malformed ROI sidecar {sidecar_path.name}: {exc}"
        ) from exc
    if len(polygon) < 3:
        raise CalibrationError(
            f"ROI sidecar {sidecar_path.name} has fewer than 3 vertices "
            f"({len(polygon)} found)."
        )
    return polygon


def _save_sidecar(
    sidecar_path: Path,
    polygon: list[tuple[int, int]],
    capture_time: datetime,
) -> None:
    """Write a ROI sidecar JSON including capture_time for provenance."""
    payload = {
        "capture_time": capture_time.isoformat(),
        "roi_polygon": [[x, y] for x, y in polygon],
        "created_utc": datetime.now(tz=UTC).isoformat(),
    }
    sidecar_path.write_text(json.dumps(payload, indent=2))


def _interactive_roi(image_path: Path) -> list[tuple[int, int]]:
    """Open a matplotlib window for the user to draw a polygon ROI.

    Spawns a subprocess (_roi_worker) so the TkAgg event loop runs on its own
    main thread, independent of any parent thread context (e.g. Gradio worker
    pool). Raises CalibrationError if the window is closed with fewer than 3
    vertices.
    """
    import json
    import subprocess
    import sys
    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".json", delete=False, mode="w", encoding="utf-8"
    ) as fh:
        fh.write("[]")
        result_path = Path(fh.name)

    try:
        frozen = getattr(sys, "frozen", False)
        if frozen:
            # Frozen exe: re-invoke self with the hidden worker flag.
            cmd = [sys.executable, "--_roi-worker", str(image_path), str(result_path)]
        else:
            cmd = [sys.executable, "-m", "m3m_radcal._roi_worker",
                   str(image_path), str(result_path)]

        subprocess.run(cmd, check=False)
        vertices_raw: list[list[float]] = json.loads(
            result_path.read_text(encoding="utf-8")
        )
    finally:
        result_path.unlink(missing_ok=True)

    if len(vertices_raw) < 3:
        raise CalibrationError(
            "Interactive ROI cancelled or completed with fewer than 3 vertices."
        )
    return [(round(v[0]), round(v[1])) for v in vertices_raw]


# ---------------------------------------------------------------------------
# Auto ROI detection (ArUco primary, brightness-threshold fallback)
# ---------------------------------------------------------------------------

# Sentera panel uses a 6×6 ArUco grid marker; confirmed by detect_panel_marker.py.
_ARUCO_DICT_ID = 100006  # cv2.aruco.DICT_6X6_100 — set as int to avoid importing cv2 here


def _to_uint8(raw: np.ndarray) -> np.ndarray:
    """Contrast-stretch a raw uint16 array to uint8 via 1st/99th percentile."""
    arr = raw.astype(np.float32)
    p1 = float(np.percentile(arr, 1))
    p99 = float(np.percentile(arr, 99))
    if p99 <= p1:
        p1, p99 = float(arr.min()), float(arr.max())
    if p99 <= p1:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - p1) / (p99 - p1) * 255.0, 0.0, 255.0).astype(np.uint8)


def _auto_roi(raw: np.ndarray) -> list[tuple[int, int]] | None:
    """Try ArUco detection then brightness-threshold to locate calibration surface.

    Returns None (rather than raising) so the caller can fall back to
    interactive drawing.  Logs a warning if both methods fail.
    """
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        logger.debug("cv2 unavailable; skipping auto ROI detection")
        return None

    gray_u8 = _to_uint8(raw)
    roi = _aruco_roi(gray_u8) or _threshold_roi(gray_u8)
    if roi is None:
        logger.warning(
            "Auto ROI detection failed. "
            "Run m3m-radcal extract-panel-roi to draw manually."
        )
    return roi


def _aruco_roi(gray_u8: np.ndarray) -> list[tuple[int, int]] | None:
    """Locate the calibration surface using the panel's ArUco marker as an anchor.

    Detects the marker, excludes its area, then finds the largest bright
    high-solidity region in the remainder — that region is the calibration surface.
    Returns an inset axis-aligned rectangle as four (x, y) corners, or None.
    """
    import cv2  # noqa: PLC0415

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_100)
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 0.5
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray_u8)

    if ids is None:
        logger.debug("ArUco: no marker detected in DICT_6X6_100")
        return None

    # corners[0] shape: (1, 4, 2) — outer corners of the first detected marker
    marker_pts = corners[0].reshape(4, 2).astype(np.float32)
    logger.debug("ArUco: detected marker id=%d", int(ids.flatten()[0]))

    # Exclusion zone: marker bounding box + 20 % of marker diagonal as padding
    h, w = gray_u8.shape
    diag = float(np.linalg.norm(marker_pts[0] - marker_pts[2]))
    pad = max(10, int(diag * 0.20))
    ex1 = max(0, int(marker_pts[:, 0].min()) - pad)
    ex2 = min(w, int(marker_pts[:, 0].max()) + pad)
    ey1 = max(0, int(marker_pts[:, 1].min()) - pad)
    ey2 = min(h, int(marker_pts[:, 1].max()) + pad)

    excl = np.zeros((h, w), dtype=np.uint8)
    excl[ey1:ey2, ex1:ex2] = 255

    # Otsu-threshold for bright regions, then subtract the marker exclusion zone
    _, bright = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    calib_mask = cv2.bitwise_and(bright, cv2.bitwise_not(excl))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    calib_mask = cv2.morphologyEx(calib_mask, cv2.MORPH_CLOSE, kernel)
    calib_mask = cv2.morphologyEx(calib_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(calib_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        logger.debug("ArUco: no bright region found after excluding marker")
        return None

    marker_area = float(
        cv2.contourArea(marker_pts.reshape(4, 1, 2).astype(np.int32))
    )
    min_area = max(marker_area * 1.5, h * w * 0.01)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity >= 0.75:
            candidates.append((area, cnt))

    if not candidates:
        logger.debug("ArUco: no candidates passed area/solidity filter")
        return None

    best = max(candidates, key=lambda t: t[0])[1]
    x, y, bw, bh = cv2.boundingRect(best)
    inset_x = max(5, int(bw * 0.08))
    inset_y = max(5, int(bh * 0.08))
    logger.info(
        "ArUco ROI: bbox=(%d,%d,%d,%d) inset=(%d,%d)", x, y, bw, bh, inset_x, inset_y
    )
    return [
        (x + inset_x,      y + inset_y),
        (x + bw - inset_x, y + inset_y),
        (x + bw - inset_x, y + bh - inset_y),
        (x + inset_x,      y + bh - inset_y),
    ]


def _threshold_roi(gray_u8: np.ndarray) -> list[tuple[int, int]] | None:
    """Fallback: find the calibration surface via Otsu threshold + contour filter.

    Used when ArUco detection fails (e.g. different panel, marker occluded).
    Selects the largest bright region with high solidity (≥ 0.75).
    Returns an inset axis-aligned rectangle as four (x, y) corners, or None.
    """
    import cv2  # noqa: PLC0415

    h, w = gray_u8.shape

    _, bright = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    cleaned = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = h * w * 0.005  # at least 0.5 % of image
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity >= 0.75:
            candidates.append((area, cnt))

    if not candidates:
        logger.debug("Threshold ROI: no candidates passed area/solidity filter")
        return None

    best = max(candidates, key=lambda t: t[0])[1]
    x, y, bw, bh = cv2.boundingRect(best)
    inset_x = max(5, int(bw * 0.08))
    inset_y = max(5, int(bh * 0.08))
    logger.info(
        "Threshold ROI: bbox=(%d,%d,%d,%d) inset=(%d,%d)", x, y, bw, bh, inset_x, inset_y
    )
    return [
        (x + inset_x,      y + inset_y),
        (x + bw - inset_x, y + inset_y),
        (x + bw - inset_x, y + bh - inset_y),
        (x + inset_x,      y + bh - inset_y),
    ]
