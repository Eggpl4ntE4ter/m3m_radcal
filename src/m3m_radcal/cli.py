from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import typer
from tqdm import tqdm

from m3m_radcal.calibration import CalibrationMode, CalibrationResult, calibrate_image
from m3m_radcal.export import export_uint16_batch, split_orthomosaic_bands
from m3m_radcal.metadata import read_metadata, read_metadata_batch_lenient
from m3m_radcal.panel import (
    PanelCapture,
    PanelCertificate,
    _save_sidecar,
    _sidecar_path,
    extract_panel_roi,
)

app = typer.Typer(
    name="m3m-radcal",
    help="Convert DJI Mavic 3M multispectral TIFFs to surface reflectance GeoTIFFs.",
    add_completion=False,
)

# Short-code → M3M XMP:BandName mapping (DJI Mavic 3M band names)
_BAND_CODES: dict[str, str] = {
    "G": "Green",
    "R": "Red",
    "RE": "RedEdge",
    "NIR": "NIR",
}

_DEFAULT_WORKERS: int = max(1, (os.cpu_count() or 2) // 2)


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------


@app.command()
def calibrate(
    input_dir: Path = typer.Argument(..., help="Directory of raw M3M TIFFs."),
    output_dir: Path = typer.Argument(..., help="Output dir for calibrated TIFFs."),
    panel_config: Path | None = typer.Option(
        None, "--panel-config", help="Panel certificate YAML file."
    ),
    panel_pre: Path | None = typer.Option(
        None, "--panel-pre",
        help="Directory with pre-flight panel TIFFs + ROI sidecars (one per band).",
    ),
    panel_post: Path | None = typer.Option(
        None, "--panel-post",
        help="Directory with post-flight panel TIFFs + ROI sidecars (one per band).",
    ),
    mode: CalibrationMode = typer.Option(
        CalibrationMode.HYBRID, "--mode", help="Calibration mode."
    ),
    bands: str = typer.Option(
        "G,R,RE,NIR", "--bands",
        help="Comma-separated band codes to process (G, R, RE, NIR).",
    ),
    workers: int = typer.Option(
        _DEFAULT_WORKERS, "--workers", help="Parallel worker processes.",
    ),
    qa_report: Path | None = typer.Option(
        None, "--qa-report", help="Write a QA PDF report to this path.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Validate inputs and list images without writing output.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging."),
) -> None:
    """Calibrate a directory of raw M3M TIFFs to surface reflectance."""
    _configure_logging(verbose)

    # Mode-specific required args
    needs_panel = mode in (CalibrationMode.PANEL_ONLY, CalibrationMode.HYBRID)
    if needs_panel:
        missing = [
            name
            for name, val in [
                ("--panel-config", panel_config),
                ("--panel-pre", panel_pre),
                ("--panel-post", panel_post),
            ]
            if val is None
        ]
        if missing:
            typer.echo(
                f"Error: {mode.value} mode requires {', '.join(missing)}.", err=True
            )
            raise typer.Exit(1)

    # Parse band filter
    allowed_bands = _parse_bands(bands)
    if not allowed_bands:
        typer.echo(
            f"Error: no recognised bands in {bands!r}. Use codes: G, R, RE, NIR.",
            err=True,
        )
        raise typer.Exit(1)

    # Load panel certificate
    certificate: PanelCertificate | None = None
    if panel_config is not None:
        try:
            certificate = PanelCertificate.from_yaml(panel_config)
            typer.echo(
                f"Panel: {certificate.panel_serial}  ({certificate.calibration_date})"
            )
        except Exception as exc:
            typer.echo(f"Error loading panel config: {exc}", err=True)
            raise typer.Exit(1) from exc

    # Load panel captures (keyed by band name)
    pre_captures: dict[str, PanelCapture] = {}
    post_captures: dict[str, PanelCapture] = {}
    if panel_pre is not None and panel_post is not None:
        try:
            pre_captures = _load_panel_captures(panel_pre)
            post_captures = _load_panel_captures(panel_post)
        except Exception as exc:
            typer.echo(f"Error loading panel captures: {exc}", err=True)
            raise typer.Exit(1) from exc
        typer.echo(
            f"Pre-panel bands:  {sorted(pre_captures)}\n"
            f"Post-panel bands: {sorted(post_captures)}"
        )

    # Discover flight TIFFs
    typer.echo(f"Scanning {input_dir} …")
    try:
        tiff_pairs = _discover_tiffs(input_dir, allowed_bands)
    except Exception as exc:
        typer.echo(f"Error scanning {input_dir}: {exc}", err=True)
        raise typer.Exit(1) from exc
    if not tiff_pairs:
        typer.echo(f"No matching TIFFs found in {input_dir}.", err=True)
        raise typer.Exit(1)
    typer.echo(f"Found {len(tiff_pairs)} image(s).")

    if dry_run:
        for raw_path, band in tiff_pairs:
            out = _output_path(output_dir, raw_path)
            typer.echo(f"  [dry-run] {raw_path.name}  ({band})  ->  {out.name}")
        typer.echo("Dry-run complete — no files written.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build work list (skip images missing a panel for their band)
    work: list[_WorkItem] = []
    for raw_path, band in tiff_pairs:
        pre = pre_captures.get(band)
        post = post_captures.get(band)
        if needs_panel and (pre is None or post is None):
            typer.echo(
                f"  Warning: no panel captures for band {band!r} — "
                f"skipping {raw_path.name}",
                err=True,
            )
            continue
        work.append(
            _WorkItem(
                raw_path=raw_path,
                output_path=_output_path(output_dir, raw_path),
                mode=mode,
                panel_certificate=certificate,
                panel_pre=pre,
                panel_post=post,
            )
        )

    if not work:
        typer.echo("No images remain after filtering — nothing to do.", err=True)
        raise typer.Exit(1)

    results: list[CalibrationResult] = []
    errors = 0

    with tqdm(total=len(work), unit="img", desc="Calibrating") as pbar:
        if workers == 1:
            for item in work:
                try:
                    results.append(_calibrate_one(item))
                except Exception as exc:
                    logging.getLogger(__name__).error(
                        "Failed %s: %s", item.raw_path.name, exc
                    )
                    errors += 1
                finally:
                    pbar.update(1)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(_calibrate_one, item): item for item in work}
                for fut in as_completed(fut_map):
                    item = fut_map[fut]
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        logging.getLogger(__name__).error(
                            "Failed %s: %s", item.raw_path.name, exc
                        )
                        errors += 1
                    finally:
                        pbar.update(1)

    suspect = sum(1 for r in results if r.attitude_suspect)
    typer.echo(
        f"Done: {len(results)} succeeded, {errors} failed, {suspect} attitude-suspect."
    )
    if qa_report is not None:
        typer.echo(f"Generating QA report ->{qa_report}")
        try:
            from m3m_radcal.qa import generate_qa_report
            generate_qa_report(
                calibrated_dir=output_dir,
                output_path=qa_report,
                results=results,
                panel_certificate=certificate,
                pre_captures=pre_captures,
                post_captures=post_captures,
                mode=mode,
            )
            typer.echo(f"QA report saved: {qa_report}")
        except Exception as exc:
            typer.echo(f"Warning: QA report failed: {exc}", err=True)


# ---------------------------------------------------------------------------
# extract-panel-roi
# ---------------------------------------------------------------------------


@app.command(name="extract-panel-roi")
def extract_panel_roi_cmd(
    panel_image: Path = typer.Argument(..., help="Panel TIFF to extract ROI from."),
    save_roi: Path | None = typer.Option(
        None, "--save-roi",
        help="Save ROI JSON to this path (default: <stem>_roi.json next to the image).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Interactively draw a panel ROI and save it as a JSON sidecar."""
    _configure_logging(verbose)

    if not panel_image.exists():
        typer.echo(f"Error: {panel_image} does not exist.", err=True)
        raise typer.Exit(1)

    capture = extract_panel_roi(panel_image, interactive=True)

    sidecar = save_roi if save_roi is not None else _sidecar_path(panel_image)
    _save_sidecar(sidecar, capture.roi_polygon, capture.capture_time)

    typer.echo(f"ROI saved: {sidecar}")
    typer.echo(
        f"Band: {capture.band}  |  "
        f"Pixels used: {capture.n_pixels_used}  |  "
        f"Mean rel. refl.: {capture.mean_relative_reflectance:.5f}"
    )


# ---------------------------------------------------------------------------
# export-uint16
# ---------------------------------------------------------------------------


@app.command(name="export-uint16")
def export_uint16_cmd(
    input_dir: Path = typer.Argument(
        ..., help="Directory of Float32 *_REFL.TIF calibrated images."
    ),
    output_dir: Path = typer.Argument(..., help="Output directory for UInt16 TIFFs."),
    workers: int = typer.Option(
        _DEFAULT_WORKERS, "--workers", help="Parallel worker threads."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging."),
) -> None:
    """Convert Float32 reflectance TIFFs to UInt16 for WebODM compatibility.

    Scales 0.0-1.0 -> 0-65535. Values outside [0, 1] are clipped.
    NODATA is mapped to 0. Filenames, georeferencing, and XMP are preserved.

    WARNING: This conversion is lossy (~0.0015% quantisation error).
    Use only when your WebODM installation cannot accept Float32 inputs.
    The Float32 outputs from 'calibrate' are the authoritative products.
    """
    _configure_logging(verbose)

    if not input_dir.is_dir():
        typer.echo(f"Error: {input_dir} is not a directory.", err=True)
        raise typer.Exit(1)

    typer.echo(
        "WARNING: UInt16 export is lossy. Use Float32 outputs wherever possible.",
        err=True,
    )
    typer.echo(f"Scanning {input_dir} for *_REFL.TIF files …")

    succeeded, failed = export_uint16_batch(input_dir, output_dir, workers=workers)

    if succeeded == 0 and failed == 0:
        typer.echo("No *_REFL.TIF files found — nothing to do.", err=True)
        raise typer.Exit(1)

    typer.echo(f"Done: {succeeded} exported, {failed} failed.")
    if failed:
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# fix-band-order
# ---------------------------------------------------------------------------


@app.command(name="fix-band-order")
def fix_band_order_cmd(
    orthomosaic: Path = typer.Argument(
        ..., help="Multi-band WebODM orthomosaic to split into named bands."
    ),
    output_dir: Path = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Output directory. Defaults to the same directory as the input.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging."),
) -> None:
    """Split a multi-band WebODM orthomosaic into named single-band GeoTIFFs.

    Prompts for the name of each band (e.g. NIR, Red, RedEdge, Green), then
    writes one file per band named <orthomosaic_stem>_<band_name>.tif.
    Georeferencing (CRS, transform, nodata) is preserved in every output.

    Example — fix a 3-band NIR/RE/R orthomosaic where bands arrived in
    alphabetical order (NIR=1, R=2, RE=3):

        m3m-radcal fix-band-order odm_orthophoto.tif

        Band 1 name: NIR
        Band 2 name: Red
        Band 3 name: RedEdge
    """
    _configure_logging(verbose)

    if not orthomosaic.exists():
        typer.echo(f"Error: {orthomosaic} does not exist.", err=True)
        raise typer.Exit(1)

    import rasterio as _rio  # already a dep; local import avoids top-level cost

    with _rio.open(orthomosaic) as src:
        band_count = src.count

    typer.echo(f"Orthomosaic: {orthomosaic.name}  ({band_count} band(s))")
    typer.echo("")

    band_names: list[str] = []
    for i in range(1, band_count + 1):
        name = typer.prompt(f"  Band {i} name (e.g. NIR, Red, RedEdge, Green)")
        band_names.append(name.strip())

    typer.echo("")
    typer.echo("Mapping:")
    out = output_dir or orthomosaic.parent
    for i, name in enumerate(band_names, 1):
        typer.echo(f"  Band {i}  ->  {orthomosaic.stem}_{name}.tif")

    if not typer.confirm("\nProceed?"):
        raise typer.Exit(0)

    outputs = split_orthomosaic_bands(orthomosaic, band_names, out)

    typer.echo(f"\nWrote {len(outputs)} file(s) to {out}:")
    for p in outputs:
        typer.echo(f"  {p.name}")


# ---------------------------------------------------------------------------
# qa
# ---------------------------------------------------------------------------


@app.command()
def qa(
    calibrated_dir: Path = typer.Argument(
        ..., help="Directory of *_REFL.TIF calibrated images to assess."
    ),
    output: Path = typer.Option(
        Path("qa_report.pdf"), "--output", "-o", help="Output PDF path."
    ),
    panel_config: Path | None = typer.Option(
        None, "--panel-config", help="Panel certificate YAML (optional)."
    ),
    panel_pre: Path | None = typer.Option(
        None, "--panel-pre", help="Pre-flight panel folder (optional)."
    ),
    panel_post: Path | None = typer.Option(
        None, "--panel-post", help="Post-flight panel folder (optional)."
    ),
    mode: CalibrationMode = typer.Option(
        CalibrationMode.HYBRID, "--mode", help="Calibration mode used."
    ),
    sample_every: int = typer.Option(
        5, "--sample-every", help="Sample every N-th TIFF for histograms."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate a QA PDF report for a calibrated image directory."""
    _configure_logging(verbose)

    if not calibrated_dir.is_dir():
        typer.echo(f"Error: {calibrated_dir} is not a directory.", err=True)
        raise typer.Exit(1)

    from m3m_radcal.qa import generate_qa_report

    certificate: PanelCertificate | None = None
    if panel_config is not None:
        try:
            certificate = PanelCertificate.from_yaml(panel_config)
        except Exception as exc:
            typer.echo(f"Error loading panel config: {exc}", err=True)
            raise typer.Exit(1) from exc

    pre_captures: dict[str, PanelCapture] = {}
    post_captures: dict[str, PanelCapture] = {}
    if panel_pre is not None:
        try:
            pre_captures = _load_panel_captures(panel_pre)
        except Exception as exc:
            typer.echo(f"Error loading pre-flight panel: {exc}", err=True)
            raise typer.Exit(1) from exc
    if panel_post is not None:
        try:
            post_captures = _load_panel_captures(panel_post)
        except Exception as exc:
            typer.echo(f"Error loading post-flight panel: {exc}", err=True)
            raise typer.Exit(1) from exc

    typer.echo(f"Generating QA report ->{output}")
    try:
        generate_qa_report(
            calibrated_dir=calibrated_dir,
            output_path=output,
            panel_certificate=certificate,
            pre_captures=pre_captures,
            post_captures=post_captures,
            mode=mode,
            sample_every=sample_every,
        )
        typer.echo(f"Done: {output}")
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


# ---------------------------------------------------------------------------
# gui
# ---------------------------------------------------------------------------


@app.command()
def gui(
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Don't open a browser window automatically."
    ),
) -> None:
    """Launch the Gradio desktop GUI."""
    try:
        from m3m_radcal.gui import launch
    except ImportError as exc:
        typer.echo(
            f"Error: could not import Gradio ({exc}).\n"
            "Install it with:  pip install gradio>=4.20",
            err=True,
        )
        raise typer.Exit(1) from exc
    launch(open_browser=not no_browser)


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


@app.command()
def inspect(
    image_path: Path = typer.Argument(..., help="M3M TIFF to inspect."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Print all parsed XMP/EXIF metadata for one M3M TIFF."""
    _configure_logging(verbose)

    if not image_path.exists():
        typer.echo(f"Error: {image_path} does not exist.", err=True)
        raise typer.Exit(1)

    try:
        md = read_metadata(image_path)
    except Exception as exc:
        typer.echo(f"Error reading metadata: {exc}", err=True)
        raise typer.Exit(1) from exc

    rtk_s = str(md.rtk_flag) if md.rtk_flag is not None else "n/a"
    typer.echo("\n".join([
        f"File:              {md.file_path.name}",
        f"Capture UUID:      {md.capture_uuid}",
        f"Band:              {md.band_name} (sensor index {md.sensor_index})",
        f"Wavelength:        {md.central_wavelength_nm} nm  FWHM {md.bandwidth_fwhm_nm} nm",  # noqa: E501
        f"Capture time:      {md.utc_at_exposure.isoformat()}",
        f"GPS:               {md.gps_lat:+.7f} lat  {md.gps_lon:+.7f} lon"
        f"  {md.gps_altitude_m:.1f} m ASL  RTK flag {rtk_s}",
        f"Gimbal:            roll {md.gimbal_roll:+.1f}  pitch {md.gimbal_pitch:+.1f}"
        f"  yaw {md.gimbal_yaw:+.1f}",
        f"Flight attitude:   roll {md.flight_roll:+.1f}  pitch {md.flight_pitch:+.1f}"
        f"  yaw {md.flight_yaw:+.1f}",
        f"Exposure:          {md.exposure_time_us} us  gain {md.sensor_gain:.4f}"
        f"  pCam {md.sensor_gain_adjustment:.6f}",
        f"Black level:       {md.black_level}  bits {md.bits_per_sample}",
        f"DLS2 irradiance:   {md.irradiance:.3f}",
        f"Sun sensor:        roll {md.sun_sensor_roll:+.1f}"
        f"  pitch {md.sun_sensor_pitch:+.1f}  yaw {md.sun_sensor_yaw:+.1f}",
        f"Image size:        {md.width} x {md.height} px",
        f"Focal length:      {md.calibrated_focal_length_px:.1f} px",
        "Vignetting centre: "
        f"({md.vignetting_center_x:.2f}, {md.vignetting_center_y:.2f})",
        f"Vignetting coeffs: {md.vignetting_coefficients}",
    ]))


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _parse_bands(bands_str: str) -> set[str]:
    """Convert comma-separated short-codes to M3M band names."""
    names: set[str] = set()
    for code in (c.strip().upper() for c in bands_str.split(",")):
        if code in _BAND_CODES:
            names.add(_BAND_CODES[code])
    return names


def _output_path(output_dir: Path, raw_path: Path) -> Path:
    return output_dir / (raw_path.stem + "_REFL" + raw_path.suffix)


def _discover_tiffs(
    directory: Path, allowed_bands: set[str]
) -> list[tuple[Path, str]]:
    """Return (path, band_name) pairs for flight TIFFs matching allowed_bands.

    Uses a single batched exiftool call for efficiency on large directories.
    Files ending in _REFL are skipped (already calibrated). Files whose
    metadata cannot be parsed (e.g. non-M3M TIFFs) are reported and skipped
    rather than aborting the whole scan.
    """
    candidates = sorted(
        p for p in directory.glob("*.TIF") if not p.stem.endswith("_REFL")
    )
    if not candidates:
        return []
    parsed, failures = read_metadata_batch_lenient(candidates)
    for path, reason in failures:
        typer.echo(f"  Warning: skipping {path.name}: {reason}", err=True)
    return [
        (md.file_path, md.band_name)
        for md in parsed
        if md.band_name in allowed_bands
    ]


def _load_panel_captures(directory: Path) -> dict[str, PanelCapture]:
    """Discover panel TIFFs with ROI sidecars, return {band_name: PanelCapture}.

    Expects one TIFF + sidecar (<stem>_roi.json) per band in the directory.
    """
    captures: dict[str, PanelCapture] = {}
    for tiff in sorted(directory.glob("*.TIF")):
        sidecar = tiff.with_name(tiff.stem + "_roi.json")
        if not sidecar.exists():
            continue
        capture = extract_panel_roi(tiff)  # auto-discovers sidecar
        captures[capture.band] = capture
    return captures


@dataclass
class _WorkItem:
    raw_path: Path
    output_path: Path
    mode: CalibrationMode
    panel_certificate: PanelCertificate | None
    panel_pre: PanelCapture | None
    panel_post: PanelCapture | None


def _calibrate_one(item: _WorkItem) -> CalibrationResult:
    """Worker function submitted to the thread pool for one image."""
    return calibrate_image(
        raw_image_path=item.raw_path,
        output_path=item.output_path,
        mode=item.mode,
        panel_certificate=item.panel_certificate,
        panel_pre=item.panel_pre,
        panel_post=item.panel_post,
    )


if __name__ == "__main__":
    app()
