"""Independently replay an existing release and reconcile all reported support partitions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiment import RAW, audit, calibrate, evaluate, read_bank, save

EXTRA = ("duplicate", "explicit_nonship", "unmatched")


def check_extraction(data):
    scopes_by_day = {"20200719": ("full",), "20200724": ("train", "full"),
                     "20200824": ("full", "sub"), "20200910": ("full", "sub")}
    result = {}
    for day, scopes in scopes_by_day.items():
        result[day] = {}
        for scope in scopes:
            calls, tensor, measured, nominal = read_bank(data, day, scope)
            np.testing.assert_array_equal(measured[:, 0], measured[:, 1])
            above = calls[:, 0] >= RAW
            counts = dict(candidates=len(calls), measured_by_width=measured.sum(0).tolist(),
                          nominal_by_width=nominal.sum(0).tolist(), at_original_cut=int(above.sum()),
                          original_cut_measured_by_width=measured[above].sum(0).tolist())
            if day != "20200719":
                long = measured[:, 2]
                disjoint = audit.ordinary(data / "west_disjoint_consensus_rank" / f"{day}_features.npz")
                nested = audit.ordinary(data / "west_nested_rd_rerank" / f"{day}_features.npz")
                with np.load(disjoint, allow_pickle=False) as a, np.load(nested, allow_pickle=False) as b:
                    np.testing.assert_array_equal(a[f"{scope}_calls"], calls)
                    np.testing.assert_array_equal(a[f"{scope}_measured"], long)
                    np.testing.assert_array_equal(a[f"{scope}_nominal"], nominal[:, 2])
                    errors = [float(np.max(abs(tensor[long, 0, 0] - a[f"{scope}_features"][long, 0]))),
                              float(np.max(abs(tensor[long, 1, 0][:, [1, 3]] -
                                               b[f"{scope}_features"][long, 1][:, [1, 3]]))),
                              float(np.max(abs(tensor[long, 2, 0] - a[f"{scope}_features"][long, 1])))]
                assert max(errors) <= 1e-6
                counts["previous_256_support_matches"] = True
                counts["common_fraction_max_abs_error"] = errors
            result[day][scope] = counts
    return result


def verify(data, project, release):
    with TemporaryDirectory(prefix="nora_rd_window_replay_") as folder:
        folder = Path(folder)
        files = [release / name for name in ("lock.json", "results.json")]
        actual = [folder / path.name for path in files]
        calibrate(data, project, actual[0])
        evaluate(data, project, *actual)
        for stored, replay in zip(files, actual, strict=True):
            assert stored.read_bytes() == replay.read_bytes(), stored
    record = json.loads(files[1].read_bytes())
    lock_digest = sha256(files[0].read_bytes()).hexdigest()
    assert record["lock_sha256"] == lock_digest
    reconciled = 0
    for domain in record["scopes"].values():
        assert domain["extra_budget"] == int(domain["area_km2"] // 1000)
        for method in domain["methods"].values():
            for mode, per_day in method["by_support"].items():
                point = method["locked"][mode]
                marks = Counter()
                for by_window in per_day.values():
                    for counts in by_window.values():
                        marks.update(counts)
                assert marks == Counter(point["breakdown"])
                assert point["tp"] == marks["tp"]
                fp = sum(marks[name] for name in EXTRA)
                assert point["fp"] == fp
                accepted = (5 * marks["tp"] >= 4 * domain["known_ships"] and
                            marks["tp"] >= 9 * fp and fp <= domain["extra_budget"])
                assert point["accepted"] == accepted
                reconciled += 1
    checks = check_extraction(data)
    save(release / "verification.json", dict(two_step_replay_byte_identical=True,
                                            extraction=checks,
                                            reconciled_support_and_metrics=reconciled,
                                            lock_sha256=lock_digest,
                                            replay_sha256=sha256(files[1].read_bytes()).hexdigest(),
                                            official_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("release", type=Path, default=Path(__file__).resolve().parent, nargs="?")
    args = cli.parse_args()
    verify(args.data, args.project, args.release)
