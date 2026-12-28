"""Diagnostic script: visualize the auto-detected panel ROI vs. a sidecar ROI.

Runs the ArUco-based auto ROI detection (m3m_radcal.panel._aruco_roi) on a
panel capture and draws:
  - the detected ArUco marker outline (yellow)
  - the marker's exclusion zone (dashed gray)
  - the auto-detected calibration-surface ROI (green)
  - the existing `<stem>_roi.json` sidecar ROI, if present (magenta)

so you can confirm the auto ROI lands on the calibration surface next to the
fiducial marker, not on the marker itself.

Usage:
    python scripts/visualize_panel_roi.py <panel_image.TIF> [--out annotated.png]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from m3m_radcal.io_geotiff import read_raw_image
from m3m_radcal.panel import _aruco_roi, _to_uint8


def _load_sidecar_roi(image_path: Path) -> list[tuple[int, int]] | None:
    sidecar = image_path.with_name(image_path.stem + "_roi.json")
    if not sidecar.exists():
        return None
    data = json.loads(sidecar.read_text())
    return [(int(x), int(y)) for x, y in data["roi_polygon"]]


def _detect_marker(gray_u8: np.ndarray) -> tuple[np.ndarray | None, int | None]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_100)
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 0.5
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray_u8)
    if ids is None or len(ids) == 0:
        return None, None
    return corners[0].reshape(4, 2).astype(np.int32), int(ids.flatten()[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Panel capture TIFF")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output annotated PNG (default: <image_stem>_roi_check.png next to input)",
    )
    args = parser.parse_args()

    if not args.image.exists():
        print(f"ERROR: file not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    out_path: Path = args.out or args.image.with_name(
        args.image.stem + "_roi_check.png"
    )

    raw = read_raw_image(args.image)
    gray_u8 = _to_uint8(raw)
    bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

    marker_pts, marker_id = _detect_marker(gray_u8)
    if marker_pts is None:
        print("No ArUco marker detected.")
    else:
        print(f"Marker id={marker_id} corners={marker_pts.tolist()}")
        cv2.polylines(
            bgr, [marker_pts], isClosed=True, color=(0, 255, 255), thickness=3
        )
        cv2.putText(
            bgr,
            f"marker id={marker_id}",
            (int(marker_pts[:, 0].min()), int(marker_pts[:, 1].min()) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        h, w = gray_u8.shape
        diag = float(np.linalg.norm(marker_pts[0] - marker_pts[2]))
        pad = max(10, int(diag * 0.20))
        ex1 = max(0, int(marker_pts[:, 0].min()) - pad)
        ex2 = min(w, int(marker_pts[:, 0].max()) + pad)
        ey1 = max(0, int(marker_pts[:, 1].min()) - pad)
        ey2 = min(h, int(marker_pts[:, 1].max()) + pad)
        cv2.rectangle(bgr, (ex1, ey1), (ex2, ey2), (160, 160, 160), 2)

    auto_roi = _aruco_roi(gray_u8)
    if auto_roi is None:
        print("Auto ROI: NOT DETECTED")
    else:
        print(f"Auto ROI polygon: {auto_roi}")
        pts = np.array(auto_roi, dtype=np.int32)
        cv2.polylines(bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(
            bgr,
            "auto ROI",
            (cx - 30, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    sidecar_roi = _load_sidecar_roi(args.image)
    if sidecar_roi is None:
        print("Sidecar ROI: none found")
    else:
        print(f"Sidecar ROI polygon: {sidecar_roi}")
        pts = np.array(sidecar_roi, dtype=np.int32)
        cv2.polylines(bgr, [pts], isClosed=True, color=(255, 0, 255), thickness=2)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(
            bgr,
            "sidecar ROI",
            (cx - 30, cy + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_path), bgr)
    print(f"\nSaved annotated image -> {out_path}")


if __name__ == "__main__":
    main()
