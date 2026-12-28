"""Diagnostic script: detect ArUco/AprilTag markers in an M3M panel capture.

Usage:
    python scripts/detect_panel_marker.py <panel_image.TIF> [--out annotated.png]

Tries every common dictionary and reports which ones detect a marker and with
what ID.  Saves an annotated PNG overlaying detected corners on the image.

Requires: opencv-contrib-python  (pip install opencv-contrib-python)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio

# Dictionaries to probe, in rough order of likelihood for calibration panels.
DICTIONARIES: list[tuple[str, int]] = [
    ("DICT_4X4_50", cv2.aruco.DICT_4X4_50),
    ("DICT_4X4_100", cv2.aruco.DICT_4X4_100),
    ("DICT_4X4_250", cv2.aruco.DICT_4X4_250),
    ("DICT_5X5_50", cv2.aruco.DICT_5X5_50),
    ("DICT_5X5_100", cv2.aruco.DICT_5X5_100),
    ("DICT_6X6_50", cv2.aruco.DICT_6X6_50),
    ("DICT_6X6_100", cv2.aruco.DICT_6X6_100),
    ("DICT_ARUCO_ORIGINAL", cv2.aruco.DICT_ARUCO_ORIGINAL),
    ("DICT_APRILTAG_16h5", cv2.aruco.DICT_APRILTAG_16h5),
    ("DICT_APRILTAG_25h9", cv2.aruco.DICT_APRILTAG_25h9),
    ("DICT_APRILTAG_36h11", cv2.aruco.DICT_APRILTAG_36h11),
    ("DICT_APRILTAG_36h10", cv2.aruco.DICT_APRILTAG_36h10),
]


def load_as_uint8(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a 16-bit single-band TIFF and return (uint8_gray, float32_norm).

    uint8_gray: contrast-stretched to full 0-255 range, suitable for ArUco.
    float32_norm: linearly scaled to [0, 1] using the 1st/99th percentile
                  stretch, suitable for the annotated output image.
    """
    with rasterio.open(path) as ds:
        raw: np.ndarray = ds.read(1).astype(np.float32)

    p1, p99 = float(np.percentile(raw, 1)), float(np.percentile(raw, 99))
    if p99 <= p1:
        p1, p99 = float(raw.min()), float(raw.max())

    stretched = np.clip((raw - p1) / (p99 - p1), 0.0, 1.0)
    uint8 = (stretched * 255).astype(np.uint8)
    return uint8, stretched


def try_dictionary(
    gray: np.ndarray,
    dict_id: int,
    params: cv2.aruco.DetectorParameters,
) -> tuple[list[np.ndarray], list[int]]:
    """Return (corners_list, ids_list) for detected markers, or empty lists."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return [], []
    return list(corners), [int(i) for i in ids.flatten()]


def annotate(
    gray_norm: np.ndarray,
    detections: list[tuple[str, list[np.ndarray], list[int]]],
) -> np.ndarray:
    """Draw detected marker corners on a colour version of the image."""
    bgr = cv2.cvtColor((gray_norm * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    colours = [
        (0, 255, 0),  # green
        (0, 128, 255),  # orange
        (255, 0, 128),  # pink
        (255, 255, 0),  # cyan
    ]

    for colour_idx, (dict_name, corners_list, ids) in enumerate(detections):
        colour = colours[colour_idx % len(colours)]
        for corner_set, marker_id in zip(corners_list, ids, strict=True):
            pts = corner_set.reshape(4, 2).astype(np.int32)
            cv2.polylines(bgr, [pts], isClosed=True, color=colour, thickness=3)
            for pt in pts:
                cv2.circle(bgr, tuple(pt), 6, colour, -1)
            cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
            label = f"{dict_name} id={marker_id}"
            cv2.putText(
                bgr,
                label,
                (cx - 10, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colour,
                2,
                cv2.LINE_AA,
            )

    return bgr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Panel capture TIFF")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output annotated PNG (default: <image_stem>_aruco.png next to input)",
    )
    args = parser.parse_args()

    if not args.image.exists():
        print(f"ERROR: file not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    out_path: Path = args.out or args.image.with_name(args.image.stem + "_aruco.png")

    print(f"Loading: {args.image.name}")
    gray_u8, gray_norm = load_as_uint8(args.image)
    print(
        f"  Image shape: {gray_u8.shape[1]}x{gray_u8.shape[0]}"
        "  dtype: uint8 (stretched)"
    )

    # Slightly relaxed detection params to handle imperfect aerial photography.
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 10
    params.minMarkerPerimeterRate = 0.02  # allow smaller markers
    params.maxMarkerPerimeterRate = 0.5

    print(f"\nTrying {len(DICTIONARIES)} dictionaries ...\n")

    found: list[tuple[str, list[np.ndarray], list[int]]] = []

    for dict_name, dict_id in DICTIONARIES:
        corners_list, ids = try_dictionary(gray_u8, dict_id, params)
        if ids:
            tag = "DETECTED"
            found.append((dict_name, corners_list, ids))
        else:
            tag = "      --"
        id_str = f"  ids={ids}" if ids else ""
        print(f"  {tag}  {dict_name}{id_str}")

    print()
    if found:
        print(f"SUCCESS: {len(found)} dictionary/ies detected markers.")
        for dict_name, _, ids in found:
            print(f"  {dict_name}  ->  marker ids: {ids}")
    else:
        print("No markers detected in any dictionary.")
        print("Suggestions:")
        print("  - Try the other band images for the same panel capture.")
        print(
            "  - The marker may need a higher-contrast band "
            "(Red or NIR often works best)."
        )
        print("  - If the panel was photographed at an oblique angle, perspective")
        print("    distortion may prevent detection — use a near-nadir shot.")

    print(f"\nSaving annotated image -> {out_path}")
    if found:
        annotated = annotate(gray_norm, found)
    else:
        # Still save a contrast-stretched version so you can inspect visually.
        annotated = cv2.cvtColor((gray_norm * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cv2.putText(
            annotated,
            "No markers detected",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_path), annotated)
    print("Done.")


if __name__ == "__main__":
    main()
