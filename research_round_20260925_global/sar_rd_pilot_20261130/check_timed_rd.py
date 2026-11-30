"""Test preservation of time indices on published Maya4 complex RC blocks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np


FIXED_BLOCKS = (20, 40, 80)
SIDE = 256
WINDOW = 64
HOP = 32


def read_public_rc_chunk(path):
    raw = path.read_bytes()
    version, _, flags, item_size, data_bytes, _, compressed_bytes = struct.unpack("<BBBBIII", raw[:16])
    if (version != 2 or not flags & 2 or item_size != 16
            or data_bytes != SIDE * SIDE * 16 or compressed_bytes != len(raw)
            or len(raw) != data_bytes + 16):
        raise ValueError("expected a full Blosc memcpy complex128 chunk")
    array = np.frombuffer(raw, dtype="<c16", offset=16).reshape(SIDE, SIDE)
    if not np.isfinite(array).all() or not np.any(array):
        raise ValueError("missing or invalid RC block")
    return array, sha256(raw).hexdigest()


def power_fft(array):
    return abs(np.fft.fft(array, axis=0, norm="ortho"))**2


def timed_spectra(array):
    taper = np.hanning(WINDOW)[:, None]
    starts = range(0, SIDE, HOP)
    index = np.arange(WINDOW)
    return np.stack([power_fft(array[(start + index) % SIDE] * taper) for start in starts])


def relative_error(first, second):
    return float(np.linalg.norm(first - second) / np.linalg.norm(first))


def compare_block(array):
    moved = np.roll(array, HOP, axis=0)
    whole_error = relative_error(power_fft(array), power_fft(moved))
    anchored = timed_spectra(array)
    moved_anchored = timed_spectra(moved)
    same_time_error = relative_error(anchored, moved_anchored)
    recovered_error = relative_error(anchored, np.roll(moved_anchored, -1, axis=0))
    errors = [relative_error(anchored, np.roll(moved_anchored, -shift, axis=0))
              for shift in range(len(anchored))]
    if whole_error > 1e-12 or recovered_error > 1e-12 or int(np.argmin(errors)) != 1:
        raise ValueError("controlled time-shift invariant violated")
    return {"full_window_power_error": whole_error, "same_time_local_power_error": same_time_error,
            "recentered_local_power_error": recovered_error,
            "best_temporal_shift_in_hops": int(np.argmin(errors))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for column_block in FIXED_BLOCKS:
        path = args.chunks / f"rc_87_{column_block}.chunk"
        array, digest = read_public_rc_chunk(path)
        rows.append({"chunk": f"rc/c/87/{column_block}", "sha256": digest, **compare_block(array)})
    result = {
        "status": "EXECUTED_CONTROLLED_SHIFT_OF_MEASURED_PUBLIC_RC",
        "public_product": "s1c-s1-raw-s-vv-20250328t052810-20250328t052835-001637-002a0d.zarr",
        "acquisitions": 1,
        "target_labels": 0,
        "training_updates": 0,
        "block_shape": [SIDE, SIDE],
        "azimuth_axis": 0,
        "window_rows": WINDOW,
        "hop_rows": HOP,
        "injected_circular_shift_rows": HOP,
        "taper": "Hann",
        "wraparound": "artificial circular control, not an operational window",
        "numpy_version": np.__version__,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
