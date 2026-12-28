from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio

from m3m_radcal.batch import (
    Check,
    Flight,
    Level,
    calibrate_flight,
    check_flight,
    load_flight,
)
from m3m_radcal.calibration import CalibrationMode, calibrate_image
from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.export import export_one_uint16
from m3m_radcal.metadata import read_metadata
from m3m_radcal.panel import PanelCertificate
from m3m_radcal.vignette import VignetteCenter, apply_vignette_center

pytestmark = pytest.mark.integration

_T0 = datetime(2025, 6, 11, 22, 0, 0)
_CERT = PanelCertificate("SN1", datetime.now().date().isoformat(), {"NIR": 0.1049})
_XMP_SIZE = 8192


def _clone(source: Path, path: Path, when: datetime, **attrs: str) -> Path:
    """Copy the real NIR sample with different XMP attributes, same byte layout."""
    raw = source.read_bytes()
    start = raw.index(b"<?xpacket begin")
    xmp = raw[start : start + _XMP_SIZE].decode()
    attrs = {"UTCAtExposure": when.isoformat(), "CaptureUUID": path.stem, **attrs}
    for name, value in attrs.items():
        xmp, n = re.subn(rf'(drone-dji:{name}=")[^"]*', rf"\g<1>{value}", xmp)
        assert n == 1
    end = xmp.rindex("<?xpacket end")
    head, tail = (
        xmp[:end].rstrip().encode() + b"\n",
        xmp[end:].encode().rstrip(b"\0 \n"),
    )
    packet = head + b" " * (_XMP_SIZE - len(head) - len(tail)) + tail
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw[:start] + packet + raw[start + _XMP_SIZE :])
    return path


@pytest.fixture
def flight_dirs(tmp_path: Path, sample_nir_tiff: Path) -> dict[str, Path]:
    # The bare soil strip near x=1950 is the most even area in the sample frame.
    roi = json.dumps(
        {"roi_polygon": [[1900, 150], [1960, 150], [1960, 210], [1900, 210]]}
    )
    for name, minutes in (("pre", 0), ("post", 20)):
        photo = _clone(
            sample_nir_tiff, tmp_path / name / "p.TIF", _T0 + timedelta(minutes=minutes)
        )
        photo.with_name("p_roi.json").write_text(roi)
    for i in range(3):
        _clone(
            sample_nir_tiff,
            tmp_path / "raw" / f"f{i}.TIF",
            _T0 + timedelta(minutes=5 + i),
        )
    return {k: tmp_path / k for k in ("raw", "pre", "post", "out")}


def _load(d: dict[str, Path], mode: CalibrationMode = CalibrationMode.HYBRID) -> Flight:
    return load_flight(d["raw"], mode, _CERT, d["pre"], d["post"])


def _fails(checks: list[Check]) -> list[str]:
    return [c.text for c in checks if c.level is Level.FAIL]


@pytest.mark.parametrize("mode", list(CalibrationMode))
def test_batch_matches_single_image_path(
    flight_dirs: dict[str, Path], mode: CalibrationMode
) -> None:
    """The fast path must give exactly the pixels of the one-image path."""
    flight = _load(flight_dirs, mode)
    webodm = flight_dirs["out"] / "u16"
    outcomes = list(calibrate_flight(flight, flight_dirs["out"], uint16_dir=webodm))
    assert [o.error for o in outcomes] == ["", "", ""]

    single = flight_dirs["out"] / "single.tif"
    calibrate_image(
        flight_dirs["raw"] / "f1.TIF",
        single,
        mode,
        _CERT,
        flight.pre.captures.get("NIR"),
        flight.post.captures.get("NIR"),
    )
    exported = flight_dirs["out"] / "exported.tif"
    export_one_uint16(single, exported)
    for fast, slow in ((flight_dirs["out"], single), (webodm, exported)):
        with rasterio.open(fast / "f1_REFL.TIF") as a, rasterio.open(slow) as b:
            np.testing.assert_array_equal(a.read(1), b.read(1))
            assert a.nodata == b.nodata


def test_good_flight_has_no_failures(flight_dirs: dict[str, Path]) -> None:
    assert _fails(check_flight(_load(flight_dirs), flight_dirs["out"])) == []


def test_swapped_panel_folders_are_caught(flight_dirs: dict[str, Path]) -> None:
    d = {**flight_dirs, "pre": flight_dirs["post"], "post": flight_dirs["pre"]}
    assert "swapped" in _fails(check_flight(_load(d)))[0]


def test_missing_outline_is_caught(flight_dirs: dict[str, Path]) -> None:
    (flight_dirs["post"] / "p_roi.json").unlink()
    text = _fails(check_flight(_load(flight_dirs)))[0]
    assert "after" in text
    assert "need an outline" in text


def test_one_corrupt_file_does_not_stop_the_flight(
    flight_dirs: dict[str, Path],
) -> None:
    (flight_dirs["raw"] / "broken.TIF").write_bytes(b"not a tiff")
    flight = _load(flight_dirs)
    assert len(flight.images) == 3
    assert any("broken.TIF" in c.text for c in check_flight(flight))


def test_invalid_sun_sensor_blocks_hybrid_but_not_panel_only(
    flight_dirs: dict[str, Path], sample_nir_tiff: Path
) -> None:
    _clone(
        sample_nir_tiff,
        flight_dirs["raw"] / "f0.TIF",
        _T0 + timedelta(minutes=5),
        LS_status="0",
    )
    assert "USB dongle" in _fails(check_flight(_load(flight_dirs)))[0]
    assert _fails(check_flight(_load(flight_dirs, CalibrationMode.PANEL_ONLY))) == []


def test_template_certificate_is_rejected(flight_dirs: dict[str, Path]) -> None:
    flight = _load(flight_dirs)
    flight.certificate = PanelCertificate(
        "REPLACE_WITH_YOUR_SERIAL", "YYYY-MM-DD", {"NIR": 0.485}
    )
    assert "example values" in _fails(check_flight(flight))[0]


def test_uneven_outline_warns(flight_dirs: dict[str, Path]) -> None:
    (flight_dirs["pre"] / "p_roi.json").write_text(
        json.dumps(
            {"roi_polygon": [[900, 700], [1200, 700], [1200, 1000], [900, 1000]]}
        )
    )
    assert any("uneven" in c.text for c in check_flight(_load(flight_dirs)))


def test_output_into_flight_folder_is_rejected(flight_dirs: dict[str, Path]) -> None:
    assert _fails(check_flight(_load(flight_dirs), flight_dirs["raw"]))


def test_one_failed_image_does_not_stop_the_rest(flight_dirs: dict[str, Path]) -> None:
    flight = _load(flight_dirs)
    (flight_dirs["raw"] / "f1.TIF").unlink()
    outcomes = list(calibrate_flight(flight, flight_dirs["out"]))
    assert len(outcomes) == 3
    assert [o.path.name for o in outcomes if o.error] == ["f1.TIF"]


def test_cancel_starts_no_new_images(flight_dirs: dict[str, Path]) -> None:
    cancel = threading.Event()
    cancel.set()
    assert (
        list(calibrate_flight(_load(flight_dirs), flight_dirs["out"], cancel=cancel))
        == []
    )


def test_camera_vignette_centre_applies_to_panels_too(
    flight_dirs: dict[str, Path],
) -> None:
    flight = load_flight(
        flight_dirs["raw"],
        CalibrationMode.HYBRID,
        _CERT,
        flight_dirs["pre"],
        flight_dirs["post"],
        center=VignetteCenter.CAMERA,
    )
    used = [
        *flight.images,
        *flight.pre.metadata.values(),
        *flight.post.metadata.values(),
    ]
    assert {round(m.vignetting_center_x) for m in used} == {1334}


@pytest.mark.parametrize(
    ("band", "expected"),
    [("Green", 1296), ("Red", 1296), ("RedEdge", 1334), ("NIR", 1334)],
)
def test_default_centre_depends_on_band(
    sample_nir_tiff: Path, band: str, expected: int
) -> None:
    md = replace(read_metadata(sample_nir_tiff), band_name=band)
    assert round(apply_vignette_center(md).vignetting_center_x) == expected
    # Green and Red must stay exactly as they were with DJI's centre.
    unchanged = apply_vignette_center(md) == apply_vignette_center(
        md, VignetteCenter.OPTICAL
    )
    assert unchanged is (expected == 1296)


def test_default_centre_is_the_same_for_flight_and_panels(
    flight_dirs: dict[str, Path],
) -> None:
    flight = _load(flight_dirs)
    used = [
        *flight.images,
        *flight.pre.metadata.values(),
        *flight.post.metadata.values(),
    ]
    assert {round(m.vignetting_center_x) for m in used} == {1334}


def test_missing_camera_centre_fails_loudly(sample_nir_tiff: Path) -> None:
    md = replace(read_metadata(sample_nir_tiff), camera_vignetting_center=None)
    with pytest.raises(CalibrationError, match="optical"):
        apply_vignette_center(md)


def test_dls_only_needs_no_certificate(flight_dirs: dict[str, Path]) -> None:
    flight = load_flight(flight_dirs["raw"], CalibrationMode.DLS_ONLY)
    assert _fails(check_flight(flight)) == []
    with pytest.raises(CalibrationError):
        flight.mode = CalibrationMode.HYBRID
        next(calibrate_flight(flight, flight_dirs["out"]))
