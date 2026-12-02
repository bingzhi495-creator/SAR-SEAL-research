"""Read a real centered 256-pulse aperture at the existing fixed candidate sites."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_pulse_mamba"))
from pulse_input import join, scan, tokens
from axis_features import model

PULSES = 256
ITEMS = PULSES // 2
CENTRAL = slice(48, 80)
DAYS = ("20200724", "20200824", "20200910")


def verify(data, day):
    filename = f"{day}_features.npz"
    scopes = ("train", "full") if day == DAYS[0] else ("full", "sub")
    report = {}
    with (
        np.load(data / HERE.name / filename, allow_pickle=False) as wide,
        np.load(data / "west_pulse_mamba" / filename, allow_pickle=False) as short,
    ):
        assert set(wide.files) == set(short.files)
        for scope in scopes:
            def key(k):
                return f"{scope}_{k}"

            np.testing.assert_array_equal(wide[key("calls")], short[key("calls")])
            np.testing.assert_array_equal(wide[key("prior_center")], short[key("prior_center")])
            broad_support, short_support = wide[key("measured")], short[key("measured")]
            assert np.all(~broad_support | short_support)
            wide_nominal, short_nominal = wide[key("nominal")], short[key("nominal")]
            np.testing.assert_array_equal(wide_nominal, broad_support & short_nominal)
            features = wide[key("features")]
            assert features.shape == (len(broad_support), ITEMS, 6) and features.dtype == np.float32
            assert not np.any(features[~broad_support])
            central = features[broad_support, CENTRAL]
            np.testing.assert_array_equal(central, short[key("features")][broad_support])
            report[scope] = dict(
                candidates=len(broad_support), measured_short64=int(short_support.sum()),
                measured_true256=int(broad_support.sum()),
                measured_in_256_nominal_center=int(wide_nominal.sum()),
                fallback_to_original=int((~broad_support).sum()),
                central_64_values_compared=central.size,
                central_64_max_abs_difference=0.0,
            )
    model.prior.HERE = HERE
    model.prior.put(f"pulse_input_verification_{day}.json", dict(
        contiguous_observed_pulses=PULSES, samples_per_item=2, items=ITEMS,
        channels=6, source_values_shared_between_short_and_long=True,
        central_short_item_ordinals_zero_based_inclusive=[CENTRAL.start, CENTRAL.stop-1],
        scopes=report,
    ))
    print(f"{day} verification", report, flush=True)


def run(data, day):
    (data / HERE.name).mkdir(exist_ok=True)
    scan(data, day, HERE, (ITEMS, 6), tokens, (ITEMS, 3), join,
         write_audit=False, pulse_count=PULSES)
    verify(data, day)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("day", choices=DAYS)
    args = parser.parse_args()
    run(args.data, args.day)

