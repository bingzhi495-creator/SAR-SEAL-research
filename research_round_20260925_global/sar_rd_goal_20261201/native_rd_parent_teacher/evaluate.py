"""Freeze parent-out-of-fold operating points and score paired development windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
FIT = {
    "20200407", "20200421", "20200511", "20200514", "20200630",
}
HELD = {"20200719", "20200724", "20200824", "20200910"}
SEEDS = (11, 29, 47)
ARMS = (
    "rc_cnn", "focused_cnn", "rd_cnn", "rd_sar_teacher",
    "rd_group_shuffled_teacher", "rd_group_class_shuffled_teacher",
    "rd_peak_guard_q75", "rd_pool3_guard_q75",
)
PRIMARY = "rd_sar_teacher"
CONTROL = ("rd_cnn", "rd_group_class_shuffled_teacher", "rd_group_shuffled_teacher")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def ratio(num, den):
    return num / den if den else None


def bin_bound(x, n, lower):
    if n == 0:
        return None
    if lower:
        return float(beta.ppf(.05, x, n - x + 1)) if x else 0.0
    return float(beta.ppf(.95, x + 1, n - x)) if x < n else 1.0


def point(label, score, cut):
    declared = score >= cut
    ship = label == 1
    tp = int((declared & ship).sum())
    fp = int((declared & ~ship).sum())
    n_ship = int(ship.sum())
    n_nonship = int((~ship).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": n_ship - tp,
        "tn": n_nonship - fp,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, n_ship),
        "nonship_fpr": ratio(fp, n_nonship),
        "precision_one_sided_lower": bin_bound(tp, tp + fp, lower=True),
        "recall_one_sided_lower": bin_bound(tp, n_ship, lower=True),
        "fpr_one_sided_upper": bin_bound(fp, n_nonship, lower=False),
        "nominal_targets_both": bool(10 * tp >= 9 * (tp + fp) and 5 * tp >= 4 * n_ship
                                     and tp > 0),
    }


def best_at_recall(label, score, required, objective="precision"):
    ranked = np.argsort(-score, kind="stable")
    labels = label[ranked]
    ordered = score[ranked]
    ends = np.flatnonzero(np.r_[np.diff(ordered) != 0, True])
    tp = np.cumsum(labels == 1)[ends]
    fp = ends + 1 - tp
    keep = np.flatnonzero(tp >= required)
    if not len(keep):
        raise ValueError("Recall target is unattainable")
    if objective == "precision":
        key = lambda j: (int(tp[j]) / int(tp[j] + fp[j]), int(tp[j]))
    elif objective == "fewest_nonships":
        key = lambda j: (-int(fp[j]), int(tp[j]))
    elif objective == "first_attaining":
        key = lambda j: -int(j)
    else:
        raise ValueError(objective)
    best = max(keep, key=key)
    cutoff = float(ordered[ends[best]])
    return cutoff, point(label, score, cutoff)


def minimum_ship_hits(n_ship):
    return (4 * n_ship + 4) // 5


def rank_pair(label, score):
    ship = score[label == 1]
    nonship = score[label == 0]
    delta = ship[:, None] - nonship[None, :]
    favorable = float((delta > 0).sum()) + .5 * int((delta == 0).sum())
    return favorable, int(delta.size)


def within_acquisition_wave(label, score, day, wave):
    rows = {}
    win_total = pair_total = 0
    for d in sorted(set(day)):
        won, num = 0, 0
        for beam in sorted(set(wave[day == d])):
            use = (day == d) & (wave == beam)
            win, total = rank_pair(label[use], score[use])
            won += win
            num += total
        rows[d] = {"pairs": num, "auc": ratio(won, num)}
        win_total += won
        pair_total += num
    valid = [x["auc"] for x in rows.values() if x["pairs"]]
    return {"pairs": pair_total, "pair_auc": ratio(win_total, pair_total),
            "equal_acquisition_auc": float(np.mean(valid)) if valid else None,
            "by_acquisition": rows}


def ranking(y, score):
    if int(y.min()) == int(y.max()):
        return {"auc": None, "ap": None}
    return {"auc": float(roc_auc_score(y, score)), "ap": float(average_precision_score(y, score))}


def validate_score_archive(archive, samples):
    assert tuple(archive["method_names"]) == ARMS
    assert tuple(archive["seeds"]) == SEEDS
    scores = archive["logits"]
    assert scores.shape == (len(ARMS), len(SEEDS), samples)
    assert np.isfinite(scores).all()
    return scores.astype(np.float64)


def require_parent_counts(y, days, expected, total):
    assert set(days) == expected
    assert len(days) == total[0] + total[1]
    assert set(np.unique(y)).issubset({0, 1})
    assert (int((y == 1).sum()), int((y == 0).sum())) == total


def freeze(oof_file, out):
    assert not out.exists(), out
    with np.load(oof_file, allow_pickle=False) as archive:
        assert set(archive.files).issubset({"method_names", "seeds", "logits", "y", "day", "iw"})
        score = validate_score_archive(archive, 137)
        y, day = archive["y"], archive["day"]
        require_parent_counts(y, day, FIT, (93, 44))
        assert y.shape == archive["iw"].shape == (137,)
    choices = {}
    for name, seeds in zip(ARMS, score, strict=True):
        cut, observed = best_at_recall(y, seeds.mean(axis=0), minimum_ship_hits(int(y.sum())))
        choices[name] = {"threshold": cut, "fit_fold_out_point": observed}
    save(out, {"protocol_sha256": sha(HERE / "PROTOCOL_ZH.md"), "oof_scores_sha256": sha(oof_file),
               "fit_parent_days": sorted(FIT), "fit_ship_nonship": [93, 44], "fit_target_hits": 75,
               "holdout_used_for_choice": False, "seeds": list(SEEDS), "arms": choices})
    print("Fixed eight operating points using five fit-only parent folds.")


def checkpoint(y, seeds, d, iw, cut):
    score = seeds.mean(axis=0)
    need = minimum_ship_hits(int(y.sum()))
    diagnostic = best_at_recall(y, score, need, "fewest_nonships")[1]
    first = best_at_recall(y, score, need, "first_attaining")[1]
    metrics = ranking(y, score)
    metrics["cross_seed"] = [ranking(y, row) for row in seeds]
    return {
        "size": int(len(y)), "ship": int(y.sum()), "explicit_nonship": int(len(y) - y.sum()),
        "ranking": metrics,
        "within_day_iw": within_acquisition_wave(y, score, d, iw),
        "locked": point(y, score, cut),
        "retrospective_matched_80": {
            "required_hits": need, "tp": diagnostic["tp"], "fp": diagnostic["fp"],
        },
        "first_attaining_80": {
            "required_hits": need, "tp": first["tp"], "fp": first["fp"],
        },
        "by_acquisition": {
            day: {
                "ranking": ranking(y[d == day], score[d == day]),
                "locked": point(y[d == day], score[d == day], cut),
            }
            for day in sorted(set(d))
        },
    }


def primary_contrasts(arms):
    real = arms[PRIMARY]
    out = {}
    for arm in CONTROL:
        control = arms[arm]
        out[arm] = {
            "ap": real["ranking"]["ap"] - control["ranking"]["ap"],
            "within_day_iw_auc": real["within_day_iw"]["pair_auc"] - control["within_day_iw"]["pair_auc"],
            "locked_tp": real["locked"]["tp"] - control["locked"]["tp"],
            "locked_fp": real["locked"]["fp"] - control["locked"]["fp"],
            "matched_80_fp": (real["retrospective_matched_80"]["fp"]
                              - control["retrospective_matched_80"]["fp"]),
        }
    return out


def assess(lock_file, oof_file, cohort_file, score_file, out):
    assert not out.exists(), out
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    assert lock["protocol_sha256"] == sha(HERE / "PROTOCOL_ZH.md")
    assert lock["oof_scores_sha256"] == sha(oof_file)
    assert lock["holdout_used_for_choice"] is False
    with np.load(oof_file, allow_pickle=False) as fold, np.load(score_file, allow_pickle=False) as final:
        scores = validate_score_archive(final, 306)
        assert np.array_equal(fold["logits"], final["fit_oof_logits"])
        split, day, iw, outside = (final[k] for k in ("split", "day", "iw", "outside_fit"))
        with np.load(cohort_file, allow_pickle=False) as cohort:
            assert all(np.array_equal(final[k], cohort[k]) for k in ("split", "day", "iw", "outside_fit"))
            y = cohort["y"]
        assert np.array_equal(fold["y"], y[split == "fit"])
        assert np.array_equal(fold["day"], day[split == "fit"])
        assert np.array_equal(fold["iw"], iw[split == "fit"])
    assert set(split) == {"fit", "cal", "held"}
    held, cal = split == "held", split == "cal"
    require_parent_counts(y[held], day[held], HELD, (119, 37))
    require_parent_counts(y[cal], day[cal], {"20200706"}, (12, 1))
    assert (int(y[held & outside].sum()), int((y[held & outside] == 0).sum())) == (114, 13)
    pools = {"parent_held": held, "outside_fit_chips": held & outside, "sealed_cal_check": cal}
    result = {}
    for scope, use in pools.items():
        result[scope] = {
            name: checkpoint(y[use], seeds[:, use], day[use], iw[use], lock["arms"][name]["threshold"])
            for name, seeds in zip(ARMS, scores, strict=True)
        }
    save(out, {"threshold_lock_sha256": sha(lock_file), "results": result,
               "primary_held_contrasts": primary_contrasts(result["parent_held"]),
               "nominated_primary": PRIMARY, "historical_development_window_only": True,
               "engineering_area_assessed": False, "formal_confirmation_scored": False})
    print("Scored frozen operating points: 119 ship / 37 known nonship, four parent acquisitions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("oof", type=Path)
    f.add_argument("output", type=Path)
    a = sub.add_parser("assess")
    for name in ("lock", "oof", "cohort", "scores", "output"):
        a.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.oof, args.output)
    else:
        assess(args.lock, args.oof, args.cohort, args.scores, args.output)


if __name__ == "__main__":
    main()

