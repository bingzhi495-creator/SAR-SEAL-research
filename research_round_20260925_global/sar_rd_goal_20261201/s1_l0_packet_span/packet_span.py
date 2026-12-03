"""Locate a UTC packet window using Sentinel-1 Level-0 ancillary files only."""
import argparse
from bisect import bisect_left
from datetime import datetime, timedelta, timezone
from itertools import accumulate
import json
from math import isfinite
from pathlib import Path
import struct


ANNOTATION = struct.Struct(">HIHHIHHHH4x")
INDEX = struct.Struct(">ddIIQB3x")
EPOCH_ANNOTATION = datetime(2000, 1, 1, tzinfo=timezone.utc)
EPOCH_INDEX = datetime(1950, 1, 1, tzinfo=timezone.utc)
US_PER_DAY = 86_400_000_000
PRIMARY_BYTES = 6
SECONDARY_BYTES = 62


def microseconds(delta):
    return delta.days * US_PER_DAY + delta.seconds * 1_000_000 + delta.microseconds


def utc(value):
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.utcoffset() != timedelta(0):
        raise ValueError("Use an explicit UTC time")
    return instant


def read_annotations(data):
    if not data or len(data) % ANNOTATION.size != 0:
        raise ValueError("Annotation data length is not a multiple of 26 bytes")
    times, sizes, missing = [], [], []
    for days, milliseconds, micros, _, _, _, encoded_length, frames, absent in ANNOTATION.iter_unpack(data):
        if milliseconds >= 86_400_000 or micros >= 1000:
            raise ValueError("Unsupported annotation UTC fields")
        when = days * US_PER_DAY + milliseconds * 1000 + micros
        size = PRIMARY_BYTES + encoded_length + 1
        if size < PRIMARY_BYTES + SECONDARY_BYTES or size % 4:
            raise ValueError("Annotated ISP length violates SAR packet protocol")
        if absent > frames:
            raise ValueError("Missing frames exceed the annotated frame count")
        if times and times[-1] > when:
            raise ValueError("Annotation sensing times are not ordered")
        times.append(when)
        sizes.append(size)
        missing.append(absent)
    return times, sizes, missing


def verify_index(data, times, sizes, offsets):
    if len(data) < 2 * INDEX.size or len(data) % INDEX.size:
        raise ValueError("Expected at least two complete 36-byte index entries")
    rows = list(INDEX.iter_unpack(data))
    positions = [r[3] for r in rows]
    number_base = positions[0]
    if number_base not in (0, 1) or positions[-1] != len(times) - 1 + number_base:
        raise ValueError("Index anchors must include first and last ISP")
    if any(p > q for p, q in zip(positions, positions[1:])):
        raise ValueError("Index packet numbers are not ordered")
    epoch_difference = microseconds(EPOCH_ANNOTATION - EPOCH_INDEX)
    for mjd, delta_ms, length, number, offset, variable in rows:
        i = number - number_base
        if not isfinite(mjd) or not isfinite(delta_ms) or variable not in (0, 1):
            raise ValueError("Invalid index fields")
        if offsets[i] != offset:
            raise ValueError(f"Annotation packet lengths disagree with index byte anchor at ISP {i}")
        if (length != 0 or variable == 0) and length != sizes[i]:
            raise ValueError(f"Index packet length mismatch at ISP {i}")
        # A double near MJD1950~27,000 resolves well below a microsecond.
        anchor_time = round(mjd * US_PER_DAY) - epoch_difference
        if abs(anchor_time - times[i]) > 1000:
            raise ValueError(f"Annotation and index UTC disagree by over 1 ms at ISP {i}")
    return len(rows), number_base


def plan_span(index, annotation, total, start, stop):
    """Return the inclusive byte range for sensing times in the UTC interval [start, stop)."""
    if total <= 0:
        raise ValueError("Measurement object size must be positive")
    if start.utcoffset() != timedelta(0) or stop.utcoffset() != timedelta(0) or start >= stop:
        raise ValueError("Expected an increasing, explicitly UTC interval")
    times, sizes, missing = read_annotations(annotation)
    offsets = list(accumulate(sizes, initial=0))
    if offsets[-1] != total:
        raise ValueError("Annotation content does not reconstruct the supplied measurement object size")
    anchors, number_base = verify_index(index, times, sizes, offsets)
    first, end = [bisect_left(times, microseconds(t - EPOCH_ANNOTATION)) for t in (start, stop)]
    if first == end:
        raise ValueError("Requested time window has no annotated packets")
    invalid = sum(v > 0 for v in missing[first:end])
    return {
        "first_packet_zero_based": first, "last_packet_zero_based": end - 1,
        "packet_count": end - first, "packet_count_in_object": len(times),
        "verified_index_anchors": anchors, "index_packet_number_base": number_base,
        "requested_utc_half_open": [start.isoformat(), stop.isoformat()],
        "first_and_last_packet_utc": [(EPOCH_ANNOTATION + timedelta(microseconds=times[i])).isoformat()
                                      for i in (first, end - 1)],
        "packets_with_missing_transfer_frames": invalid,
        "echo_integrity": "incomplete_transfer_frames" if invalid else "no_missing_frames_in_annotation",
        "byte_range_inclusive": [offsets[first], offsets[end] - 1],
        "span_bytes": offsets[end] - offsets[first], "measurement_object_bytes": total,
        "waveform_read_by_planner_bytes": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--annotation", type=Path, required=True)
    p.add_argument("--measurement-bytes", type=int, required=True)
    p.add_argument("--start-utc", type=utc, required=True)
    p.add_argument("--stop-utc", type=utc, required=True)
    a = p.parse_args()
    result = plan_span(a.index.read_bytes(), a.annotation.read_bytes(), a.measurement_bytes, a.start_utc, a.stop_utc)
    print(json.dumps(result, indent=2, allow_nan=False))
