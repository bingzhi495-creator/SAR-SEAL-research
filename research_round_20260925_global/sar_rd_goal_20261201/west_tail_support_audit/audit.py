"""Audit score-tail coverage of the previously fitted weak background samples."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "rd_false_collision_audit"))
from collision import EARLY, LATER, associate, load, core, grid, xyz
from fit_and_score import prior as identity_prior, samples, source_points
from replay import calls

WIDTH = 24
GAP = .15
FAR = 600.
IMPACT = .50


def read(path):
    return json.loads(path.read_bytes())


def product_references(day):
    if day in EARLY:
        return source_points(day)
    from assess import common
    folder, feature, *_ = common(day)
    product = feature["properties"]["product"]
    unique = set()
    with (folder / "source.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["SLC_product_identifier"] == product:
                unique.add((float(row["detect_lon"]), float(row["detect_lat"])))
    lon, lat = np.deg2rad(sorted(unique)).T
    return 6371008.8 * np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=1)


def quantiles(vector):
    return np.quantile(vector, [0.1, 0.5, 0.9]).tolist() if len(vector) else None


def at_threshold(scores, mask, threshold, area):
    scores = scores[mask]
    active = np.count_nonzero(scores >= threshold)
    eligible_higher = int(np.count_nonzero(scores >= threshold + IMPACT))
    return dict(candidate_count=len(scores), at_original_lock=int(active),
        at_lock_minus_point5=int(np.count_nonzero(scores >= threshold - IMPACT)),
        at_lock_plus_point5=eligible_higher,
        among_population_at_lock=active / len(scores) if len(scores) else None,
        at_original_lock_per_1000_km2=(1000 * active / area) if area is not None else None)


def calibration(data, day):
    _, entries, aff, inv = core.adapt.read_truth(day, data)
    admitted = core.retained(entries, data/"dense_polar_channels"/day)
    refs = [(kind, pos) for kind, pos, r, c in admitted
            if core.split(day, r, c) == "cal" and core.adapt.inside(r, c)]
    rows = calls(data, day, "full")
    return rows, xyz(rows, inv, aff), refs


def late_features(data, day, raw):
    with np.load(data / identity_prior.HERE.name / f"{day}_features.npz", allow_pickle=False) as z:
        features = z["full_features"][:, :WIDTH].astype("f8")
    assert len(features) == len(raw)
    return features


def measure(data, day, scope, cutoff, include_far_rows=False):
    if scope == "train":
        dims = read(PUBLIC/"peak_aligned_identity"/"blind.json")[day]
        area = dims["training_cells"] * 0.0004
        original, alarms, refs, _, _ = load(data, day)
        with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz", allow_pickle=False) as z:
            rows, features = z["calls"], z["features"][:, :WIDTH].astype("f8")
        np.testing.assert_array_equal(rows[:, 0], original)
    elif scope == "calibration":
        rows, alarms, refs = calibration(data, day)
        original = rows[:, 0]
        area = read(PUBLIC/"dense_polar_channels"/"thresholds.json")["calibration_dates"][day]["area_km2"]
        features = late_features(data, day, rows)
    else:
        original, alarms, refs, _, area = load(data, day)
        rows = calls(data, day, "full")
        np.testing.assert_array_equal(rows[:, 0], original)
        features = late_features(data, day, rows)
    marks, ids, _, _ = associate(original, alarms, refs)
    coords = np.stack([point for _, point, _ in alarms])
    parents = product_references(day)
    nearest = cKDTree(parents).query(coords)[0]
    check = np.unique(np.linspace(0, len(coords)-1, 30, dtype=int))
    np.testing.assert_allclose(nearest[check], cdist(coords[check], parents).min(axis=1), atol=1e-8, rtol=0)
    far = (nearest > FAR) & (marks == "unmatched")
    selected = original >= cutoff
    tiles = rows[:, 1:].astype(int) // 512
    top_order = {str(k): dict(Counter(marks[:k])) for k in (20, 100, 300)}
    report = dict(area_km2=area, original_at_locked_threshold=dict(Counter(marks[selected])),
        candidate_count=len(rows), reference_count=len(parents), top_order_roles=top_order,
        original_threshold_far_weak_sites=int(np.unique(tiles[far & selected], axis=0).shape[0]),
        original_threshold_far_weak_fraction_of_unmatched=(float(np.count_nonzero(far & selected)) /
            max(1, np.count_nonzero(selected & (marks == "unmatched")))),
        far_unassociated=at_threshold(original, far, cutoff, area))
    if scope != "train":
        return original, features, marks, far, report
    confirmed, _, old, baseline = samples(day, data)
    lookup = {z.tobytes(): i for i, z in enumerate(features)}
    assert len(lookup) == len(features)
    ix = np.array([lookup[x.tobytes()] for x in confirmed])
    trained_tiles = {tuple(v) for v in tiles[ix]}
    covered = np.array([tuple(v) in trained_tiles for v in tiles])
    assert np.count_nonzero(covered & far) == baseline["eligible_weak_in_anchor_blocks"]
    report["far_unassociated_in_original_anchor_tiles"] = at_threshold(original, far & covered, cutoff, None)
    report["far_unassociated_outside_original_anchor_tiles"] = at_threshold(original, far & ~covered, cutoff, None)
    choices = {}
    for arm, f in old.items():
        chosen = np.array([lookup[x.tobytes()] for x in f])
        assert far[chosen].all() and covered[chosen].all()
        mask = np.zeros(len(rows), dtype=bool)
        mask[chosen] = True
        report["previous_"+arm+"_selection"] = at_threshold(original, mask, cutoff, None)
        choices[arm] = (original[chosen], f)
    if include_far_rows:
        choices["all_far"] = (original[far], features[far])
    return features, report, choices


def training_weak_rows(data, above_lock_only=True):
    """Return per-July-date ordinary 25-column [original logit, 24 RD] matrices.

    Three galleries retain the verified whole-product >600 m and unmatched
    screening. By default only ``all_far`` is then restricted to the original
    inclusive lock. The two original 190-row totals keep all their rows.
    No candidate-level files are created.
    """
    data = Path(data)
    cut = read(PUBLIC/"dense_polar_channels"/"thresholds.json")["locks"]["aligned"]["cal_recall80"]
    results = {}
    for day in EARLY:
        _, _, picks = measure(data, day, "train", cut, include_far_rows=True)
        out = {}
        for name, (score, rd) in picks.items():
            use = score >= cut if above_lock_only and name == "all_far" else slice(None)
            out[name] = np.column_stack((score[use], rd[use])).astype("f4")
        results[day] = out
    return results


def distances(query, query_logits, gallery, gallery_logits):
    if not len(query):
        return np.empty(0, dtype="f8")
    gap = abs(query_logits[:, None] - gallery_logits[None, :]) <= GAP
    measure = cdist(query, gallery) / np.sqrt(WIDTH)
    eligible = np.where(gap, measure, np.inf)
    nearest = eligible.min(axis=1)
    for i in np.unique(np.linspace(0, len(query)-1, 25, dtype=int)):
        alt = [np.linalg.norm(a-query[i])/np.sqrt(WIDTH) for a,t in zip(gallery,gallery_logits)
               if abs(t-query_logits[i]) <= GAP]
        expected = min(alt, default=np.inf)
        if np.isfinite(expected):
            assert abs(nearest[i]-expected) < 1e-12
        else:
            assert np.isinf(nearest[i])
    return nearest


def diagnostics(logit, x, tags, far, cutoff, libraries):
    outcome = {}
    for kind, choose in (("ship", tags == "tp"),
                         ("explicit_nonship", tags == "explicit_nonship"),
                         ("far_unassociated", far)):
        use = choose & (logit >= cutoff)
        d = {k:distances(x[use], logit[use], gx, gs) for k,(gs,gx) in libraries.items()}
        good = np.isfinite(d["high"]) & np.isfinite(d["random"])
        high, random = d["high"][good], d["random"][good]
        outcome[kind] = dict(probable_count=int(use.sum()), either_supported_by_caliper={
            k:int(np.isfinite(v).sum()) for k,v in d.items()}, both_supported=int(good.sum()),
            nearer_high=int(np.count_nonzero(high<random-1e-12)),
            nearer_random=int(np.count_nonzero(random<high-1e-12)),
            high_distance_in_both=quantiles(high), random_distance_in_both=quantiles(random))
    return outcome


def run(data):
    threshold = read(PUBLIC/"dense_polar_channels"/"thresholds.json")["locks"]["aligned"]["cal_recall80"]
    records, late, samples = {}, {}, {}
    train = []
    for day in EARLY:
        f, counts, selections = measure(data, day, "train", threshold)
        records[day] = dict(training=counts)
        samples[day] = selections
        train.append(f)
    train = np.vstack(train)
    center, scale = train.mean(axis=0), np.maximum(train.std(axis=0), .1)
    galleries = {}
    for arm in ("high", "random"):
        scores = np.concatenate([samples[d][arm][0] for d in EARLY])
        feats = np.vstack([samples[d][arm][1] for d in EARLY])
        assert len(scores) == 190
        galleries[arm] = (scores, (feats-center)/scale)
    for day in EARLY + LATER:
        scope = "calibration" if day in EARLY else "late"
        score, feats, tags, far, summary = measure(data, day, scope, threshold)
        comparison = diagnostics(score, (feats-center)/scale, tags, far, threshold,galleries)
        if scope=="calibration":
            records[day][scope] = summary
            records[day]["calibration_transfer"] = comparison
        else:
            late[day] = dict(full_site=summary, early_gallery_proximity=comparison)
    output = dict(ordinary_historical_only=True, formal_confirmation_scored=False,
        locked_operating_logit=threshold, weak_distance_m=FAR, score_margin_for_neighbors=GAP,
        independently_recomputed_spatial_and_feature_distances=True,
        July=records, later=late)
    (HERE/"results.json").write_text(json.dumps(output, indent=2,allow_nan=False)+"\n",encoding="utf8")
    for day,r in records.items():
        print(day, {s:r["training"][s]["at_original_lock"] for s in ("far_unassociated","far_unassociated_in_original_anchor_tiles","previous_high_selection","previous_random_selection")})
    for day,r in late.items():
        print(day, r["full_site"]["far_unassociated"], r["early_gallery_proximity"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    run(cli.parse_args().data)

