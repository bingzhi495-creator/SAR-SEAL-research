"""Hold all scores, masks and budgets fixed; change only the proposal condition."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"candidate_suppression_scale"))
import external as ex

DAY = "20241026"
CACHE = ex.DATA/HERE.name
MODES = ("z3","raw3","all_positive")


def prepare():
    CACHE.mkdir(exist_ok=True,parents=True)
    earlier = ex.read(ex.CACHE/f"receipt_{DAY}.json")
    counts = {}
    files = {}
    for mode in MODES:
        raw, meta = ex.scan(DAY,mode)
        score = raw[:,-1]
        ids = ex.suppress(raw,score,240)
        emitted = ex.loc_score(raw,ids,score)
        if mode == "z3":
            previous = ex.CACHE/f"peaks_{DAY}.npz"
            assert ex.sha(previous) == earlier["sha256"]
            with np.load(previous) as orig:
                np.testing.assert_array_equal(orig["hard240"],emitted)
        dest = CACHE/f"peaks_{mode}.npy"
        np.save(dest,emitted)
        files[mode] = ex.sha(dest)
        counts[mode] = dict(before=len(raw),emitted=len(emitted))
    ex.save(HERE/"blind.json",dict(date=DAY,used_references=False,groups=len(meta["groups"]),
                                   area_km2=meta["combined_exposure_km2"], native_cells=meta["summed_searched_native_cells"],
                                   low=earlier["low"],medium=earlier["medium"],counts=counts,sha256=files))


def score(run_peer):
    reg = ex.read(HERE/"blind.json")
    for mode in MODES:
        assert ex.sha(CACHE/f"peaks_{mode}.npy") == reg["sha256"][mode]
    if run_peer:
        receipt = ex.read(ex.CACHE/f"receipt_{DAY}.json")
        assert ex.sha(ex.CACHE/f"peaks_{DAY}.npz") == receipt["sha256"]
    refs = ex.ordinary_references(DAY)
    counts = {}
    for mode in MODES:
        arr = np.load(CACHE/f"peaks_{mode}.npy")
        counts[mode] = ex.evaluate(arr,refs,reg)
    assert counts["z3"]["all"]["by_association_radius_m"]["240"]["matches"] == 5
    assert counts["z3"]["low"]["by_association_radius_m"]["240"]["matches"] == 0
    ex.save(HERE/"results.json",dict(date=DAY,reference=len(refs),blind_sha256=ex.sha(HERE/"blind.json"),
                                      counts=counts,true_whole_sea_precision=None,true_false_alarm_density=None))
    if run_peer:
        ex.save(ex.CACHE/f"counts_{DAY}.json",ex.score(DAY,receipt,refs))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","score"))
    parser.add_argument("--score-suppression-in-same-pass",action="store_true")
    args=parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        score(args.score_suppression_in_same_pass)
