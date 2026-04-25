from __future__ import annotations


class MetadataError(Exception):
    """Raised when required XMP/EXIF metadata is missing or malformed."""


class CalibrationError(Exception):
    """Raised when calibration inputs are invalid or inconsistent."""
