"""Reproduce the saved spectrum from isolated RC, without additional public transfers."""
import argparse
import json
from pathlib import Path

import numpy as np

from read_five_windows import STARTS
from signal_math import doppler

HERE = Path(__file__).resolve().parent


def run(central, five):
    with np.load(central, allow_pickle=False) as a, np.load(five, allow_pickle=False) as b:
        j = STARTS.index(673)
        assert b["window_start_rows"].tolist() == list(STARTS)
        assert b["rc"].shape == (len(STARTS), 64, a["rc"].shape[1])
        for k in ("rc", "pulse_utc_s", "pulse_utc_origin_s", "pulse_utc_offset_s", "pulse_rows"):
            np.testing.assert_array_equal(a[k], b[k][j])
        for k in ("fs_hz", "pri", "swst", "rank", "tau_origin_s", "delay_s", "slant_range_m",
                  "doppler_hz", "hann_unit_norm"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(b["pulse_utc_s"],
                                      b["pulse_utc_origin_s"][:, None] + b["pulse_utc_offset_s"])
        exact_rc_power = abs(doppler(a["rc"].astype(np.complex128), a["hann_unit_norm"]))**2
        quantized_error = np.max(abs(exact_rc_power - a["rd_power"])) / np.max(a["rd_power"])
        max_pri_error = np.max(abs(np.diff(b["pulse_utc_offset_s"], axis=1) - a["pri"]))
        assert quantized_error < 1.e-6 and max_pri_error < 2.e-5
        assert np.isfinite(b["rc"]).all()
        matrix_shape = list(b["rc"].shape)
    central_receipt = json.loads((HERE / "measurement.json").read_bytes())
    windows = json.loads((HERE / "five_windows.json").read_bytes())
    assert windows["rc_shape"] == matrix_shape
    assert central_receipt["received_bytes"]["clean_echo"] == windows["windows"][j]["clean_echo_bytes"]
    assert sum(w["clean_echo_bytes"] for w in windows["windows"]) == windows["unique_compressed_waveform_bytes"]
    assert (windows["cumulative_waveform_bytes"] == windows["unique_compressed_waveform_bytes"]
            + windows["previous_retry_waveform_bytes"] <= windows["cumulative_waveform_byte_limit"])
    return dict(central_rc_exact_inside_five=True, matrix_shape=matrix_shape,
                central_rd_replay_error_relative_to_peak=float(quantized_error),
                max_packet_pri_time_error_s=float(max_pri_error),
                waveform_bytes_fetched_in_verification=0,
                no_ground_truth_accessed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("central", type=Path)
    parser.add_argument("five", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "verification.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.central, args.five), indent=2) + "\n", encoding="utf-8")
