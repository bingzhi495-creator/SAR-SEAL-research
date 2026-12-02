"""Verify score thresholds, mutual location overlap, score order and counts without reference positions."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
import compare


def main():
    root = Path(__file__).resolve().parent
    reg = compare.ex.read(root/"blind.json")
    scores = compare.ex.read(root/"results.json")
    previous = compare.ex.read(root.parent/"candidate_suppression_scale/external.json")["dates"][compare.DAY]["methods"]["hard240"]
    assert scores["blind_sha256"] == compare.ex.sha(root/"blind.json")
    baseline = np.load(compare.CACHE/"peaks_z3.npy")[:,:3]
    checked = {}
    for mode in compare.MODES:
        file = compare.CACHE/f"peaks_{mode}.npy"
        assert compare.ex.sha(file) == reg["sha256"][mode]
        arr = np.load(file)
        assert np.isfinite(arr).all() and np.all(np.diff(arr[:,-1])<=0) and arr[:,-1].min()>0
        assert not cKDTree(arr[:,1:3]).query_pairs(240)
        record = {}
        for rule, n in (("low",56),("medium",280),("z4",np.count_nonzero(arr[:,-1]>=4)),("all",len(arr))):
            row = scores["counts"][mode][rule]
            assert n == row["alarms"]
            for radius in ("120","200","240"):
                m = row["by_association_radius_m"][radius]
                assert m["matches"] + m["misses"] == scores["reference"]
                assert m["matches"] + m["unassociated"] == n
                if mode == "z3":
                    assert previous[rule]["by_association_radius_m"][radius] == m
            if rule in ("low","medium"):
                record[rule] = len(set(map(tuple,baseline[:n])) & set(map(tuple,arr[:n,:3])))
        checked[mode] = record
    result = dict(full_archives_and_receipt_reproduced=True,no_pair_at_or_within_240m_after_suppression=True,
                  descending_finite_positive_scores=True,denominators_reconciled=True,
                  original_counts_match_suppression_replay_all_four_settings_three_gates=True,
                  same_burst_locations_shared_with_z_extrema_at_fixed_budget=checked)
    (root/"verification.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
