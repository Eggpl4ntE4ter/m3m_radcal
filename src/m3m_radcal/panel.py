from __future__ import annotations

import importlib.util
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
from m3m_radcal.metadata import M3MImageMetadata, read_metadata
from m3m_radcal.vignette import apply_vignette_center, apply_vignetting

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
    metadata: M3MImageMetadata | None = None,
    initial_polygon: list[tuple[int, int]] | None = None,
) -> PanelCapture:
    """Extract panel ROI and compute mean relative reflectance (Steps 1-5).

    Resolution order for the ROI polygon:
    1. Use roi_polygon if provided.
    2. Load from a sidecar JSON (same directory, ``<stem>_roi.json``).
    3. Detect the panel's ArUco marker (needs opencv-contrib-python).
    4. If interactive=True, open a matplotlib window to draw the polygon.
    5. Raise CalibrationError if none of the above succeeds.

    A polygon from 3 or 4 is saved to the sidecar for future runs.

    metadata, if already read, saves an exiftool call.  initial_polygon is shown
    as a starting outline in the interactive window (e.g. the previous band's).

    Outlier rejection: drops pixels outside median +/- 2 x MAD.
    """
    metadata = metadata or apply_vignette_center(read_metadata(panel_image_path))
    raw = read_raw_image(panel_image_path)

    if roi_polygon is None:
        sidecar = _sidecar_path(panel_image_path)
        if sidecar.exists():
            roi_polygon = _load_sidecar(sidecar)
            logger.info("Loaded ROI sidecar: %s", sidecar)
        else:
            roi_polygon = detect_panel_outline(raw)
            if roi_polygon is None and interactive:
                roi_polygon = draw_panel_outline(panel_image_path, initial_polygon)
            if roi_polygon is None:
                raise CalibrationError(
                    f"No saved outline at {sidecar} and no panel marker was found. "
                    "Run m3m-radcal extract-panel-roi to draw it. Automatic "
                    "detection needs opencv-contrib-python."
                )
            _save_sidecar(sidecar, roi_polygon, metadata.utc_at_exposure)
            logger.info("Saved ROI sidecar: %s", sidecar)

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
    mask = np.zeros((height, width), dtype=bool)
    # Only test pixels inside the polygon's bounding box: a panel covers well
    # under 1% of a 5 MP frame.
    xs, ys = zip(*polygon, strict=True)
    x0, x1 = max(0, int(min(xs)) - 1), min(width, int(max(xs)) + 2)
    y0, y1 = max(0, int(min(ys)) - 1), min(height, int(max(ys)) + 2)
    if x0 >= x1 or y0 >= y1:
        return mask
    x_grid, y_grid = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64)
    )
    path = MplPath([(float(x), float(y)) for x, y in polygon])
    inside = path.contains_points(np.c_[x_grid.ravel(), y_grid.ravel()])
    mask[y0:y1, x0:x1] = inside.reshape(x_grid.shape)
    return mask


def _mad_filter(values: np.ndarray, k: float = 2.0) -> np.ndarray:
    """Return a boolean mask keeping values within k * MAD of the median.

    If MAD is zero (all values identical), keeps everything.
    """
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad == 0.0:
        return np.ones(values.shape, dtype=bool)
    keep: np.ndarray = np.abs(values - median) <= k * mad
    return keep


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


def _interactive_roi(
    image_path: Path, initial_polygon: list[tuple[int, int]] | None = None
) -> list[tuple[int, int]]:
    """Open a matplotlib window for the user to draw a polygon ROI.

    Spawns a subprocess (_roi_worker) so the TkAgg event loop runs on its own
    main thread, independent of any parent thread context (e.g. Gradio worker
    pool). Raises CalibrationError if the window is closed with fewer than 3
    vertices.
    """
    import subprocess
    import sys
    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".json", delete=False, mode="w", encoding="utf-8"
    ) as fh:
        # The worker reads its starting outline from here and overwrites it.
        json.dump({"initial": initial_polygon or []}, fh)
        result_path = Path(fh.name)

    try:
        frozen = getattr(sys, "frozen", False)
        if frozen:
            # Frozen exe: re-invoke self with the hidden worker flag.
            cmd = [sys.executable, "--_roi-worker", str(image_path), str(result_path)]
        else:
            cmd = [sys.executable, "-m", "m3m_radcal._roi_worker",
                   str(image_path), str(result_path)]

        if sys.platform == "win32":
            # Let the drawing window take the keyboard from the app window, so
            # Enter works without clicking first. -1 is ASFW_ANY.
            import ctypes

            ctypes.windll.user32.AllowSetForegroundWindow(-1)
        subprocess.run(cmd, check=False)
        answer = json.loads(result_path.read_text(encoding="utf-8"))
        # Still a dict means the window was closed without confirming.
        vertices_raw: list[list[float]] = answer if isinstance(answer, list) else []
    finally:
        result_path.unlink(missing_ok=True)

    if len(vertices_raw) < 3:
        raise CalibrationError(
            "The window closed before the outline was finished (fewer than 3 corners)."
        )
    return [(round(v[0]), round(v[1])) for v in vertices_raw]


# ---------------------------------------------------------------------------
# Auto ROI detection (ArUco marker; brightness only suggests a starting outline)
# ---------------------------------------------------------------------------

# Sentera panel uses a 6×6 ArUco grid marker (cv2.aruco.DICT_6X6_100).
# scripts/visualize_panel_roi.py draws what is detected on a photo.


def _to_uint8(raw: np.ndarray) -> np.ndarray:
    """Contrast-stretch a raw uint16 array to uint8 via 1st/99th percentile."""
    arr = raw.astype(np.float32)
    p1 = float(np.percentile(arr, 1))
    p99 = float(np.percentile(arr, 99))
    if p99 <= p1:
        p1, p99 = float(arr.min()), float(arr.max())
    if p99 <= p1:
        return np.zeros(arr.shape, dtype=np.uint8)
    result: np.ndarray = np.clip(
        (arr - p1) / (p99 - p1) * 255.0, 0.0, 255.0
    ).astype(np.uint8)
    return result


def detect_panel_outline(raw: np.ndarray) -> list[tuple[int, int]] | None:
    """Find the calibration target by the panel's ArUco marker, or return None.

    Returns None if OpenCV is not installed or no marker is visible.
    """
    if importlib.util.find_spec("cv2") is None:
        return None
    return _aruco_roi(_to_uint8(raw))


def draw_panel_outline(
    image_path: Path, initial_polygon: list[tuple[int, int]] | None = None
) -> list[tuple[int, int]]:
    """Open the drawing window, starting from initial_polygon if given.

    Otherwise it starts from the brightest solid region. That is only a guess: it
    also finds bright ground in photos with no panel, so it is never used unseen.
    """
    if initial_polygon is None and importlib.util.find_spec("cv2") is not None:
        initial_polygon = _threshold_roi(_to_uint8(read_raw_image(image_path)))
    return _interactive_roi(image_path, initial_polygon)


# Calibration target rectangle, expressed in marker-relative coordinates:
# corner = marker_top_left + a * u + b * v, where u is the marker's top edge
# vector (top-left -> top-right) and v is its left edge vector (top-left ->
# bottom-left). The Sentera panel prints a gray reflectance target directly
# below the marker. These fractions were fitted to one outline: the 8 sidecars in
# m3m_validation/2025-08-01_Pulses (4 bands, pre + post) all hold the same polygon,
# which overlaps the target's black rim in NIR and RedEdge. They are not 8
# independent measurements, so check the ROI on other panel sessions.
_TARGET_TEMPLATE: tuple[tuple[float, float], ...] = (
    (0.35, 1.60),
    (0.90, 1.60),
    (0.90, 2.05),
    (0.35, 2.05),
)


def _aruco_roi(gray_u8: np.ndarray) -> list[tuple[int, int]] | None:
    """Locate the calibration target using the panel's ArUco marker as an anchor.

    The target is a fixed gray rectangle printed directly below the marker on
    the panel card, so its position is computed in marker-relative coordinates
    (see _TARGET_TEMPLATE) rather than searched for independently. Returns
    None if no marker is detected.
    """
    import cv2

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_100)
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 0.5
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray_u8)

    # OpenCV 4 returns ids=None when nothing is found; OpenCV 5 an empty array.
    if ids is None or len(ids) == 0:
        logger.debug("ArUco: no marker detected in DICT_6X6_100")
        return None

    # corners[0] shape: (1, 4, 2) — outer corners of the first detected marker,
    # ordered top-left, top-right, bottom-right, bottom-left.
    marker_pts = corners[0].reshape(4, 2).astype(np.float64)
    logger.debug("ArUco: detected marker id=%d", int(ids.flatten()[0]))

    top_left, top_right, _bottom_right, bottom_left = marker_pts
    u = top_right - top_left
    v = bottom_left - top_left

    h, w = gray_u8.shape
    polygon = [
        (
            int(np.clip(round(top_left[0] + a * u[0] + b * v[0]), 0, w - 1)),
            int(np.clip(round(top_left[1] + a * u[1] + b * v[1]), 0, h - 1)),
        )
        for a, b in _TARGET_TEMPLATE
    ]
    logger.info("ArUco ROI (marker-relative): %s", polygon)
    return polygon


def _threshold_roi(gray_u8: np.ndarray) -> list[tuple[int, int]] | None:
    """Guess the calibration surface via Otsu threshold + contour filter.

    Suggests a starting outline when ArUco detection fails (e.g. different panel,
    marker occluded).
    Selects the largest bright region with high solidity (≥ 0.75).
    Returns an inset axis-aligned rectangle as four (x, y) corners, or None.
    """
    import cv2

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
        "Threshold ROI: bbox=(%d,%d,%d,%d) inset=(%d,%d)",
        x, y, bw, bh, inset_x, inset_y,
    )
    return [
        (x + inset_x,      y + inset_y),
        (x + bw - inset_x, y + inset_y),
        (x + bw - inset_x, y + bh - inset_y),
        (x + inset_x,      y + bh - inset_y),
    ]
