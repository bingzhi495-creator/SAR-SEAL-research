"""Measure the effect of reading frozen identity features at a labeled center or its matched peak."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity_exposure_audit"))
from audit import geometry, common, scan

MODELS = ("all", "seen_only", "shuffled", "power")
DAYS = ("20200824", "20200910")


def read(path):
    return json.loads(path.read_bytes())


def score_features(x, weights):
    x = (x.astype(np.float64) - weights["mean"]) / weights["sd"]
    return np.stack([(x[:,24:] if key == "power" else x[:,:24]) @ weights[key + "_coef"]
                     + weights[key + "_b"][0] for key in MODELS], axis=1)


def performance(labels, scores):
    y = np.asarray(labels, dtype=bool)
    values = {}
    for i, key in enumerate(MODELS):
        x = scores[:, i]
        a, b = x[y], x[~y]
        auc = ap = None
        if len(a) and len(b):
            pairs = a[:, None] - b
            auc = float(((pairs > 0).sum() + .5 * (pairs == 0).sum()) / pairs.size)
            assert abs(auc - roc_auc_score(y, x)) < 1e-12
            ap = float(average_precision_score(y, x))
        values[key] = dict(auc=auc, ap=ap)
    return dict(ships=int(y.sum()), nonships=int((~y).sum()), models=values)


def link(calls, refs, day):
    aff, *_ = scan.geolibs()
    _, _, _, _, grid, _, _, inverse = common(day)
    full = grid * aff.scale(2)
    lon, lat = np.deg2rad(inverse.transform(*(full * (calls[:, 2] + .5, calls[:, 1] + .5))))
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]) * 6371008.8
    distances = cdist(xyz, np.stack([r["xyz"] for r in refs]))
    used, selected = set(), {}
    counts, excluded = Counter(), Counter()
    for i, d in enumerate(distances):
        neighborhood = np.flatnonzero(d <= 200)
        ordered = neighborhood[np.argsort(d[neighborhood], kind="stable")]
        ships = [j for j in ordered if refs[j]["role"] == "ship"]
        j = next((j for j in ships if j not in used), None)
        if j is not None:
            used.add(j)
            role = "tp"
        elif ships:
            role = "duplicate"
        elif any(refs[j]["role"] == "uncertain" for j in ordered):
            role = "ignored"
        else:
            role = "explicit_nonship" if len(ordered) else "unmatched"
        counts[role] += 1
        if role not in ("tp", "explicit_nonship"):
            continue
        if len(ordered) != 1:
            excluded["multiple_nearby_references"] += 1
        elif ordered[0] in selected:
            excluded["additional_peak_at_same_event"] += 1
        else:
            selected[ordered[0]] = (i, d[ordered[0]])
    return counts, excluded, selected


def describe(population, paired):
    y, centers = population
    t, at_ref, at_peak, distance = paired
    out = dict(all_author_centers=performance(y, centers), paired={})
    for name, keep in (("all", np.ones(len(t), bool)), ("within_40m", distance <= 40), ("over_40m", distance > 40)):
        out["paired"][name] = dict(at_author_center=performance(t[keep], at_ref[keep]), at_detector_peak=performance(t[keep], at_peak[keep]))
    out["match_distance_m"] = {}
    for tag, select in (("ship", t), ("nonship", ~t)):
        d = distance[select]
        out["match_distance_m"][tag] = dict(n=len(d), median=float(np.median(d)) if len(d) else None,
                                             p90=float(np.percentile(d, 90)) if len(d) else None)
    return out


def run(data):
    old = read(HERE.parent / "fixed_candidates_identity/results.json")["pooled"]
    prior = read(HERE.parent / "all_reference_identity/conditional.json")
    feature_dir = data / "all_reference_identity"
    result, collected = {}, defaultdict(list)
    with np.load(feature_dir / "linear.npz") as weights:
        for day in DAYS:
            known = [p for p in geometry(day, data) if p["region"] != "outside_support"]
            refs = [p for p in known if p["role"] in ("ship", "nonship")]
            with np.load(feature_dir / f"{day}_features.npz") as fields:
                labels = np.array([p["role"] == "ship" for p in refs])
                isolated = np.array([p["region"] == "isolated" for p in refs])
                assert np.array_equal(fields["role"], labels) and np.array_equal(fields["isolated"], isolated)
                center_values = score_features(fields["refs"], weights)
                row_for_ref = {id(p): i for i, p in enumerate(refs)}
                for scope, feature, suffix in (("full_supported", "full", ""), ("external_supported", "sub", "_sub")):
                    domain = [p for p in known if not suffix or p["region"] == "isolated"]
                    keep = isolated if suffix else np.ones(len(refs), bool)
                    population = labels[keep], center_values[keep]
                    cutoff = old[scope]["models"]["baseline"]["ranking"]["first_group_at_recall80"]["threshold"]
                    with np.load(data / "dense_identity_heads" / f"{day}{suffix}_calls.npz") as z:
                        bank = z["ordinary"]
                    assert len(fields[feature + "_features"]) == len(bank)
                    idx = np.flatnonzero(bank[:, 0] >= cutoff)
                    assert len(idx) and np.array_equal(idx, np.arange(len(idx)))
                    counts, excluded, chosen = link(bank[idx], domain, day)
                    expected = old[scope]["known_classes_in_original_80pct_bank"]["per_day"][day]["original_roles"]
                    assert counts == Counter(expected)
                    original_idx = [row_for_ref[id(domain[j])] for j in chosen]
                    cand_idx = [i for i, _ in chosen.values()]
                    peaks = score_features(fields[feature + "_features"][idx[cand_idx]], weights)
                    distance = np.asarray([d for _, d in chosen.values()])
                    paired = labels[original_idx], center_values[original_idx], peaks, distance
                    assert len(chosen) + sum(excluded.values()) == counts["tp"] + counts["explicit_nonship"]
                    summary = describe(population, paired)
                    for k, v in prior[day][scope].items():
                        assert abs(v["auroc"] - summary["all_author_centers"]["models"][k]["auc"]) < 1e-12
                    result.setdefault(day, {})[scope] = dict(original_peak_counts=counts, excluded=excluded, **summary)
                    collected[scope].append((population, paired))
    result["pooled"] = {}
    for scope, entries in collected.items():
        populations, matches = zip(*entries)
        pop = tuple(np.concatenate(v) for v in zip(*populations))
        joined = tuple(np.concatenate(v) for v in zip(*matches))
        summary = describe(pop, joined)
        for k in MODELS:
            assert np.isclose(summary["all_author_centers"]["models"][k]["auc"], prior["pooled"][scope][k]["auroc"])
        result["pooled"][scope] = summary
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    run(p.parse_args().data)
