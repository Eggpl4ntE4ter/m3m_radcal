"""Copy EXIF from a raw M3M TIFF to a calibrated one without starting exiftool.

ODM reads GPS from the EXIF GPS IFD, and rasterio does not copy EXIF IFDs.
Starting exiftool once per image cost more time than the calibration maths, so
the few tags ODM needs are transplanted directly: the camera make/model/time
tags, the Exif IFD (focal length, capture time) and the GPS IFD are appended to
the output file and linked from a rewritten IFD0.  Pixel data is not touched.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import BinaryIO, NamedTuple

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
_EXIF_IFD = 34665
_GPS_IFD = 34853
_PLAIN_TAGS = (271, 272, 305, 306)  # Make, Model, Software, DateTime
# MakerNote and Interoperability hold file-absolute offsets that cannot be moved.
_UNMOVABLE = {37500, 40965}


class ExifCopyError(Exception):
    """The files are not in the simple form this module handles."""


class _Entry(NamedTuple):
    type: int
    n_values: int
    data: bytes  # full value, or the 4 raw bytes of a sub-IFD pointer


def _read_exact(fh: BinaryIO, offset: int, size: int) -> bytes:
    fh.seek(offset)
    data = fh.read(size)
    if len(data) != size:
        raise ExifCopyError("truncated TIFF structure")
    return data


def _first_ifd_offset(fh: BinaryIO) -> int:
    header = _read_exact(fh, 0, 8)
    if header[:4] != b"II*\x00":
        raise ExifCopyError("not a little-endian classic TIFF")
    return int(struct.unpack("<I", header[4:])[0])


def _read_ifd(fh: BinaryIO, offset: int) -> tuple[dict[int, _Entry], bytes]:
    """Return ({tag: entry}, raw next-IFD pointer)."""
    n = struct.unpack("<H", _read_exact(fh, offset, 2))[0]
    raw = _read_exact(fh, offset + 2, n * 12 + 4)
    entries: dict[int, _Entry] = {}
    for i in range(n):
        tag, typ, count = struct.unpack_from("<HHI", raw, i * 12)
        value = raw[i * 12 + 8 : i * 12 + 12]
        size = _TYPE_SIZE.get(typ)
        if size is None:
            continue
        if size * count > 4:
            value = _read_exact(fh, struct.unpack("<I", value)[0], size * count)
        entries[tag] = _Entry(typ, count, value)
    return entries, raw[-4:]


def _pack_ifd(entries: dict[int, _Entry], next_ifd: bytes, at: int) -> bytes:
    """Serialise an IFD and its out-of-line values for file offset ``at``."""
    head = struct.pack("<H", len(entries))
    blob = b""
    blob_at = at + 2 + 12 * len(entries) + 4
    for tag in sorted(entries):  # TIFF requires ascending tags
        e = entries[tag]
        if len(e.data) > 4:
            value = struct.pack("<I", blob_at + len(blob))
            blob += e.data + b"\0" * (len(e.data) % 2)
        else:
            value = e.data.ljust(4, b"\0")
        head += struct.pack("<HHI", tag, e.type, e.n_values) + value
    return head + next_ifd + blob


def copy_exif(src: Path, dst: Path) -> None:
    """Transplant camera, Exif and GPS tags from ``src`` into ``dst`` in place.

    Raises ExifCopyError (leaving ``dst`` unchanged) if either file is not a
    little-endian classic TIFF or ``src`` has no GPS IFD.
    """
    with src.open("rb") as fh:
        source, _ = _read_ifd(fh, _first_ifd_offset(fh))
        if _GPS_IFD not in source:
            raise ExifCopyError("source has no GPS IFD")
        subs: dict[int, dict[int, _Entry]] = {}
        for pointer in (_EXIF_IFD, _GPS_IFD):
            if pointer in source:
                offset = struct.unpack("<I", source[pointer].data)[0]
                sub, _ = _read_ifd(fh, offset)
                subs[pointer] = {t: e for t, e in sub.items() if t not in _UNMOVABLE}

    with dst.open("r+b") as fh:
        ifd0, next_ifd = _read_ifd(fh, _first_ifd_offset(fh))
        ifd0.update({t: source[t] for t in _PLAIN_TAGS if t in source})
        fh.seek(0, 2)
        start = fh.tell()
        at = start + start % 2
        payload = b"\0" * (at - start)
        for pointer, sub in subs.items():
            block = _pack_ifd(sub, b"\0\0\0\0", at)
            ifd0[pointer] = _Entry(4, 1, struct.pack("<I", at))
            payload += block
            at += len(block)
        fh.write(payload + _pack_ifd(ifd0, next_ifd, at))
        fh.flush()
        # Switching the header pointer last keeps the file valid if interrupted.
        fh.seek(4)
        fh.write(struct.pack("<I", at))
