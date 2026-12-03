"""Check the isolated waveform-derived bundle without a second download."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from read_group25 import CAP, GROUP, HERE, STARTS, WIDTH


def verify(scratch, receipt):
    run = json.loads(receipt.read_bytes())
    with np.load(scratch, allow_pickle=False) as a:
        rc, times = a["rc"], a["pulse_utc_s"]
        a0, relative = a["pulse_utc_origin_s"], a["pulse_utc_offset_s"]
        fs, pri, delay = float(a["fs_hz"]), float(a["pri"]), a["delay_s"]
        assert int(a["raw_group"]) == GROUP
        assert a["window_start_rows"].tolist() == list(STARTS)
        assert rc.shape == tuple(run["rc_shape"]) and rc.dtype == np.complex64
        assert rc.shape[:2] == times.shape == relative.shape == (len(STARTS), WIDTH)
        assert np.all(np.isfinite(rc)) and np.all(np.abs(rc).max(axis=(1, 2)) > 0)
        np.testing.assert_array_equal(times, a0[:, None] + relative)
        np.testing.assert_array_equal(a["pulse_rows"], np.asarray(STARTS)[:, None] + np.arange(WIDTH))
        assert np.max(abs(np.diff(relative) - pri)) < 2.e-5
        np.testing.assert_allclose(np.diff(delay), 1/fs, rtol=0, atol=1.e-17)
        for t, w in zip(times, run["windows"], strict=True):
            measured = [datetime.fromisoformat(w[k]).timestamp() for k in ("first_utc", "last_utc")]
            np.testing.assert_allclose(t[[0, -1]], measured, rtol=0, atol=1.e-6)
        p = [abs(np.fft.fft(window.astype(complex)*a["hann_unit_norm"][:, None],
                           norm="ortho", axis=0))**2 for window in rc]
        energy_error = max(abs(np.sum(v) - np.sum(abs(z.astype(complex)*a["hann_unit_norm"][:, None])**2))
                           / np.sum(v) for z, v in zip(rc, p, strict=True))
        assert energy_error < 1.e-12
    assert sum(w["clean_echo_bytes"] for w in run["windows"]) == run["compressed_waveform_bytes"] <= CAP
    return dict(group=GROUP, matrix_shape=rc.shape, window_count=len(STARTS),
                maximum_saved_bundle_parseval_relative_error=float(energy_error),
                clock_endpoints_match_metadata=True, byte_receipt_consistent=True,
                additional_waveform_download_bytes=0, reference_read=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--receipt", type=Path, default=HERE/"measurement.json")
    args = parser.parse_args()
    (HERE/"verification.json").write_text(json.dumps(verify(args.scratch, args.receipt), indent=2)+"\n",
                                          encoding="utf-8")
