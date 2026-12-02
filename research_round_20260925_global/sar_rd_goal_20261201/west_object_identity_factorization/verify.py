"""Repeat the early locks and historical replay without saving coefficients or samples."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from study import HERE, audit, calibrate, replay, save


def verify(data, project):
    names = ("lock.json","common_amplitude_lock.json","results.json")
    with TemporaryDirectory(prefix="rd_factorization_verify_") as name:
        temp = Path(name)
        base, secondary, late = (temp/n for n in names)
        calibrate(data,project,base)
        calibrate(data,project,secondary,common_only=True)
        replay(data,project,base,late,secondary)
        for key in names:
            assert (temp/key).read_bytes() == (HERE/key).read_bytes(), key
    original, common, observed = (audit.read(HERE/key) for key in names)
    for key, name in (("lock_sha256", names[0]), ("common_lock_sha256", names[1])):
        assert observed[key] == sha256((HERE/name).read_bytes()).hexdigest()
    checked = 0
    for scope in observed["scopes"].values():
        base = scope["methods"]["original"]["shared_baseline_thresholds"]["high_recall"]
        for method in scope["methods"].values():
            for result in list(method["shared_baseline_thresholds"].values())+list(method["own_early_working_points"].values()):
                assert result is None or not result["accepted"]
                checked += 1
            changes = method["turnover_at_own_high_recall_against_original"]
            if changes is not None:
                actual = method["own_early_working_points"]["cal_recall80"]
                assert sum(v["retained"]+v["lost"] for v in changes.values()) == base["tp"]
                assert sum(v["retained"]+v["recovered"] for v in changes.values()) == actual["tp"]
                assert sum(v["extra_retained"]+v["extra_removed"] for v in changes.values()) == base["fp"]
                assert sum(v["extra_retained"]+v["extra_added"] for v in changes.values()) == actual["fp"]
    return dict(independent_full_replay_byte_identical=True, locked_cutoffs_verified=True,
                fixed_result_records_checked=checked, no_parameters_or_candidate_arrays_written=True,
                formal_confirmation_scored=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    save(HERE/"verification.json",verify(a.data,a.project))

