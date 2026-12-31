# CLAUDE.md — m3m_radcal project conventions

This file gives Claude Code persistent context for working on this project. Claude Code reads this automatically on session start.

## Project summary
A Python CLI tool that converts raw DJI Mavic 3M multispectral TIFFs into surface reflectance GeoTIFFs ready for WebODM orthomosaic processing. Calibration uses DJI's documented per-image math plus a Sentera Calibrated Reflectance Panel for absolute scaling.

The full specification is in `docs/SPEC.md`. Read it before making non-trivial changes.

## Working principles

**Read the spec first.** `docs/SPEC.md` is authoritative. If something seems wrong in the spec, raise it as a question rather than silently deviating. Many decisions in the spec exist for a reason that may not be obvious.

**Cite DJI guide equations in code.** Every formula in `calibration.py`, `vignette.py`, `exposure.py`, `irradiance.py` should have a comment like `# DJI Eq. 9` linking to the equation number in the Mavic 3M Image Processing Guide. This makes verification straightforward.

**One module at a time.** The spec lists an implementation order in §12. Follow it. Each module gets tests before moving on. Commit between modules.

**Validate visually.** Vignetting and reflectance look right or wrong on inspection. After implementing vignette and calibration, always open a sample output in QGIS and confirm:
- Corner darkening is removed (vignette).
- Vegetation NIR ≈ 0.4–0.7, Red ≈ 0.05–0.15 (calibration).
- Bare soil ≈ 0.20–0.35 across bands.

## Environment

- Python: 3.12+
- Dependency manager: `uv` (preferred) or `pip`; dependencies are in `pyproject.toml` (`pip install -e ".[dev,aruco]"`).
- Linting/formatting: `ruff` (with `--select=ALL` minus the noisy ones).
- Type checking: `mypy --strict` for `src/`, regular `mypy` for tests.
- Testing: `pytest` with `pytest-cov`. Aim for >80% coverage on calibration math; lower on CLI/IO is fine.
- System dependency: `exiftool` must be installed system-wide. Document install steps in README.

## Code style

- `from __future__ import annotations` at the top of every module.
- Use `pathlib.Path`, never `os.path` strings.
- Use `dataclass(frozen=True, slots=True)` for value objects (metadata, panel captures, etc.).
- Type hints everywhere. Use `typing.NewType` for things like `Reflectance = NewType("Reflectance", float)` where it adds clarity.
- Errors: raise specific exception types (`MetadataError`, `CalibrationError`) — not generic `Exception` or `ValueError` for domain errors.
- Logging: use `logging` module, not `print`. Configure in `cli.py` only.

## Testing data

- Real M3M TIFFs live in `tests/data/`. They're committed to the repo because reproducibility matters more than repo size for this project.
- Synthetic test data goes in `tests/conftest.py` as fixtures.
- If you need to add a new sample image to test a specific case, document the source in a comment in the test that uses it.

## Pitfalls to avoid

1. **Do not use EXIF `ExposureTime` (it's in seconds).** Use XMP `drone-dji:ExposureTime` (microseconds). They differ by 1e6×.
2. **Do not start exiftool (or any process) per image.** It cost more time than the calibration maths. Use the metadata `batch.load_flight` already read.
3. **Do not assume vignetting polynomial sign convention.** Verify by visual inspection. The DJI guide is authoritative but real metadata can have surprising sign conventions (see docs/SPEC.md §10 open question 1).
4. **Do not modify input files.** Inputs are read-only. All outputs go to a separate directory.
5. **Do not skip pre/post panel captures in `panel-only` or `hybrid` modes.** They are required. Fail loudly with a clear error message if they're missing.
6. **Do not claim the M3M produces absolute reflectance from DLS2 alone.** It produces relative values. The community has observed this (1-3% reflectance for vegetation when using DLS-only). Panel correction is required for absolute reflectance.
7. **Do not rename input files.** The spec is explicit about preserving DJI's default filenames and adding a `_REFL` suffix on output.

## When to ask vs. when to act

**Act without asking** when:
- Implementing the next module from §12 of the spec.
- Adding tests for code you just wrote.
- Fixing a bug that's clearly within spec.
- Updating docs to match implementation.

**Ask before acting** when:
- A spec decision seems wrong on closer inspection.
- An open question from §10 of the spec needs resolution.
- A dependency you want to add isn't listed in §11.
- Cross-validation against ODM/Pix4D shows a discrepancy.

## Git workflow

- Branch per module: `feat/metadata`, `feat/vignette`, etc.
- Commit messages: imperative mood, < 72 chars subject, body for context.
- One PR per module. Don't combine modules in a single PR.
- Run `ruff check`, `mypy`, `pytest` before opening a PR. Fix everything before merging.

## When confused, do this

1. Re-read the relevant section of `docs/SPEC.md`.
2. Read the DJI Image Processing Guide section for the relevant equation.
3. If still unclear, look at OpenDroneMap's `multispectral.py` for how they handle it.
4. If still unclear, ask Theodore in chat with a specific question and the relevant context.
