"""Check the shared short arm against its previous independently saved replay."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DAYS = ("20200719", "20200724", "20200824", "20200910")


def sorted_xy(x):
    return x[np.lexsort((x[:, 2], x[:, 1]))]


def run(data):
    before = data/"west_pulse_mamba"
    after = data/HERE.name
    maps = {}
    old_train = json.loads((HERE.parent/"west_pulse_mamba"/"training.json").read_bytes())
    new_train = json.loads((HERE/"training.json").read_bytes())
    assert old_train["trained_roles"] == new_train["trained_roles"]
    assert old_train["reference_threshold"] == new_train["reference_threshold"]
    for seed in old_train["seeds"]:
        for metric in ("parameters", "initial_loss", "final_update_loss"):
            previous = old_train["architectures"]["mamba"][str(seed)][metric]
            current = new_train["architectures"]["short64"][str(seed)][metric]
            assert abs(previous-current) <= 1e-7
    for day in DAYS:
        tracks = {}
        for kind, suffix in (("full", ""), ("sub", "_sub")) if day in DAYS[2:] else (("full",""),):
            name = f"{day}{suffix}_calls.npz"
            with (np.load(before/name, allow_pickle=False) as prev,
                  np.load(after/name, allow_pickle=False) as new):
                np.testing.assert_array_equal(prev["ordinary"], new["ordinary"])
                original = sorted_xy(new["ordinary"])
                s1 = sorted_xy(prev["mamba"])
                s2 = sorted_xy(new["short64"])
            np.testing.assert_array_equal(original[:, 1:], s1[:, 1:])
            np.testing.assert_array_equal(original[:, 1:], s2[:, 1:])
            if day == DAYS[0]:
                np.testing.assert_array_equal(s2, original)
                take = np.ones(len(original), bool)
                lost = 0
            else:
                with (np.load(after/f"{day}_features.npz", allow_pickle=False) as a,
                      np.load(before/f"{day}_features.npz", allow_pickle=False) as b):
                    pairs = a[kind+"_calls"]
                    sort = np.lexsort((pairs[:, 2], pairs[:, 1]))
                    np.testing.assert_array_equal(pairs[sort], original)
                    take = a[kind+"_measured"][sort]
                    old_support = b[kind+"_measured"][sort]
                    assert not np.any(take & ~old_support)
                    lost = int(old_support.sum() - take.sum())
                np.testing.assert_array_equal(s2[~take], original[~take])
            error = float(np.max(abs(s1[take, 0] - s2[take, 0]))) if take.any() else 0.
            assert error < 1e-6
            tracks[kind] = dict(old_and_new_calls=len(original), common_compared=int(take.sum()),
                                reduced_support=lost, difference=error)
        maps[day] = tracks
    record = dict(prior_short_training_metrics_exact_within_1e_7=True,
                  common_short_replay=maps,
                  original_fallback_unchanged=True, unchanged_candidate_sites=True)
    (HERE/"short_compatibility.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    run(cli.parse_args().data)

