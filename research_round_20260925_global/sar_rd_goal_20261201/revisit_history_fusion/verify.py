"""Independently verify support, scores and matched counts from the sealed replay."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "older_rd_candidate_replay"))
from replay import core, grid

JULY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
SCOPES = {"full": "full_supported", "sub": "external_supported"}
SHIFTS = {"historical": 0, "east": 600, "west": -600}
RADIUS = 6371008.8
FALSE = ("unmatched", "explicit_nonship", "duplicate")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(data, day, scope="full"):
    suffix = "_sub" if scope == "sub" else ""
    with np.load(data / "dense_identity_heads" / f"{day}{suffix}_calls.npz", allow_pickle=False) as archive:
        return archive["ordinary"]


def measured_footprint(data, day):
    source = data / "dense_polar_channels" / day
    tiles = []
    for name in read(source / "grid.json")["files"]:
        with np.load(source / name, allow_pickle=False) as tile:
            y, x = tile["offset"]
            dy, dx, h, w = tile["core"]
            domain = tile["domain"][dy:dy+h, dx:dx+w]
        if day in JULY:
            # Independently construct the union of the two guarded partitions.
            guarded = np.zeros_like(domain)
            guarded[32:480, 32:480] = domain[32:480, 32:480]
            domain = guarded
        tiles.append((int(y + dy), int(x + dx), domain))
    h = max(r + mask.shape[0] for r, _, mask in tiles)
    w = max(c + mask.shape[1] for _, c, mask in tiles)
    answer = np.zeros((h, w), bool)
    for r, c, mask in tiles:
        answer[r:r+mask.shape[0], c:c+mask.shape[1]] = mask
    return answer


def pixels(plane, row, col):
    inside = (row >= 0) & (row < plane.shape[0]) & (col >= 0) & (col < plane.shape[1])
    out = np.zeros(len(row), bool)
    out[inside] = plane[row[inside], col[inside]]
    return out


def xy(rows, geo):
    a, _ = geo
    assert (a.a, a.e, a.b, a.d) == (20., -20., 0., 0.)
    return a.c + 20. * (rows[:, 2] + .5), a.f - 20. * (rows[:, 1] + .5)


def history(data, day, threshold, claim):
    rows = candidates(data, day)
    if day in JULY:
        with np.load(data / "peak_aligned_identity" / f"{day}_blind.npz", allow_pickle=False) as z:
            train = z["calls"]
        assert len(train) == claim["candidates_train"] and len(rows) == claim["candidates_calibration"]
        rows = np.vstack((train, rows))
    assert len(rows) == len(np.unique(rows[:, 1:], axis=0)) == claim["candidates_unique"]
    assert not claim["labels_loaded"]
    geo = grid(day)
    mask = measured_footprint(data, day)
    rr, cc = rows[:, 1:].astype(int).T
    assert pixels(mask, rr, cc).all()
    assert np.isclose(mask.sum() * .0004, claim["measured_sea_km2"], atol=1e-8, rtol=0.)
    bright = rows[rows[:, 0] > threshold]
    lon, lat = np.deg2rad(geo[1].transform(*xy(bright, geo)))
    return geo, mask, (lon, lat, bright[:, 0])


def direct_penalties(base, geo, past, threshold):
    (historical_affine, historical_inverse), mask, (old_lon, old_lat, logit) = past
    transform = Transformer.from_crs(geo[1].source_crs, historical_inverse.source_crs,
                                     always_xy=True)
    historical_x, historical_y = transform.transform(*xy(base, geo))
    row = np.floor((historical_affine.f - historical_y) / 20.).astype(int)
    answer = {}
    common = np.ones(len(base), bool)
    for shift in SHIFTS.values():
        col = np.floor((historical_x + shift - historical_affine.c) / 20.).astype(int)
        common &= pixels(mask, row, col)
    selected = np.flatnonzero(common)
    for arm, shift in SHIFTS.items():
        answer[arm] = np.zeros(len(base))
        lon, lat = np.deg2rad(historical_inverse.transform(historical_x[selected] + shift,
                                                           historical_y[selected]))
        for i, a, b in zip(selected, lon, lat, strict=True):
            half = np.sin((b - old_lat) / 2) ** 2
            half += np.cos(b) * np.cos(old_lat) * np.sin((a - old_lon) / 2) ** 2
            eligible = logit[half <= (200 / (2 * RADIUS)) ** 2]
            if len(eligible):
                answer[arm][i] = min(1., (float(eligible.max()) - threshold) / 1.25)
        # Reconstruct the amount available after the original score's subtraction.
        original = base[:, 0]
        answer[arm] = np.clip(original - (original - answer[arm]), 0., 1.)
    return common, answer


def independent_policies(days, support, adjustments, arm):
    by_date = np.stack([adjustments[day][arm] for day in days])
    seen = np.stack([support[day] for day in days])
    count = seen.sum(axis=0)
    recent_index = len(days) - 1 - np.argmax(seen[::-1], axis=0)
    rows = np.arange(len(count))
    recent = np.where(count > 0, by_date[recent_index, rows], 0.)
    july_count = sum(day in JULY for day in days)
    july_index = july_count - 1 - np.argmax(seen[:july_count][::-1], axis=0)
    july = np.where(seen[:july_count].any(axis=0), by_date[july_index, rows], 0.)
    strongest = by_date.max(axis=0)
    # The largest pairwise minimum is the second-largest amount.
    repeated = np.zeros_like(recent)
    for i in range(len(days)):
        for j in range(i):
            repeated = np.maximum(repeated, np.minimum(by_date[i], by_date[j]))
    august = by_date[-1] if days[-1] == LATE[0] else np.zeros_like(recent)
    return {"july": july, "august": august, "recent": recent, "strongest": strongest,
            "repeated": repeated, "guarded": np.where(count >= 2, repeated, recent)}


def indices(order, bank):
    by_position = {(int(r), int(c)): i for i, (_, r, c) in enumerate(bank)}
    assert len(by_position) == len(bank) == len(order)
    idx = np.array([by_position[(int(r), int(c))] for _, r, c in order])
    assert len(np.unique(idx)) == len(bank)
    np.testing.assert_array_equal(order[:, 1:], bank[idx, 1:])
    return idx


def score_replay(data, day, scope, packed, histories, claim, threshold):
    base = candidates(data, day, scope)
    suffix = "_sub" if scope == "sub" else ""
    with np.load(data / "blend" / f"{day}{suffix}_calls.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ordinary"], base)
        learned = z["three_quarters"]
    np.testing.assert_array_equal(packed["ordinary"], base)
    np.testing.assert_array_equal(packed["learned"], learned)
    learned_values = learned[np.argsort(indices(learned, base)), 0]
    days = sorted(x for x in histories if x < day)
    geo = grid(day)
    support, amounts = {}, {}
    for date in days:
        support[date], amounts[date] = direct_penalties(base, geo, histories[date], threshold)
        assert support[date].sum() == claim["by_source"][date]
    count = np.stack(list(support.values())).sum(axis=0)
    assert (len(base), (count > 0).sum(), (count == 1).sum(), (count >= 2).sum()) == (
        claim["candidates"], claim["any_history"], claim["single_date_only"], claim["two_dates"])
    maximum = 0.
    boundaries = set()
    for arm in SHIFTS:
        for model, penalty in independent_policies(days, support, amounts, arm).items():
            assert (penalty > 0).sum() == claim["by_panel"][model][arm]
            expected = {f"{model}_{arm}": base[:, 0] - penalty}
            if model in ("recent", "guarded"):
                expected[f"learned_{model}_{arm}"] = learned_values - penalty
            for name, value in expected.items():
                checked = packed[name]
                ids = indices(checked, base)
                local_max = float(np.max(np.abs(value[ids] - checked[:, 0])))
                maximum = max(maximum, local_max)
                np.testing.assert_allclose(value[ids], checked[:, 0], atol=1e-7, rtol=0.)
                stable = np.argsort(-value, kind="stable")
                if not np.array_equal(ids, stable):
                    # Non-bitwise reconstructions can reorder numerical ties only.
                    np.testing.assert_allclose(value[ids], value[stable], atol=1e-7, rtol=0.)
                    boundaries.add(name)
    return base, dict(recomputed_candidate_rows=len(base) * len(packed), score_methods=len(packed),
                      maximum_absolute_score_error=maximum, ordering_tie_sensitivity=sorted(boundaries))


def reference_links(rows, geometry, refs):
    lon, lat = np.deg2rad(geometry[1].transform(*xy(rows, geometry)))
    xyz = RADIUS * np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                            np.sin(lat)), axis=1)
    # No post-sort cross-patch pruning applies if all proposed positions are separated.
    assert not cKDTree(xyz).query_pairs(75.)
    positions = np.stack([p for _, p in refs])
    roles = np.asarray([kind for kind, _ in refs])
    links = []
    for p, near in zip(xyz, cKDTree(positions).query_ball_point(xyz, 200.), strict=True):
        ships = [i for i in near if roles[i] == "ship"]
        ordered = sorted(ships, key=lambda i: np.dot(p - positions[i], p - positions[i]))
        fallback = "ignored" if "uncertain" in roles[near] else (
            "explicit_nonship" if "nonship" in roles[near] else "unmatched")
        links.append((ordered, fallback))
    return links


def link_roles(order, links):
    used = set()
    outcome = []
    for i in order:
        ships, fallback = links[i]
        available = next((j for j in ships if j not in used), None)
        if available is not None:
            used.add(available)
            outcome.append("tp")
        else:
            outcome.append("duplicate" if ships else fallback)
    return np.asarray(outcome)


def counts_match(row, roles, n, area):
    cc = Counter(roles)
    tp, fp = cc["tp"], sum(cc[k] for k in FALSE)
    assert cc == Counter(row["breakdown"])
    assert (tp, fp, n - tp) == (row["tp"], row["fp"], row["fn"])
    assert row["recall"] == tp / n and np.isclose(row["fp_per_1000_km2"], 1000 * fp / area)
    assert row["precision"] == (tp / (tp + fp) if tp + fp else None)


def verify_counts(scores, roles, actual, n, area, locks):
    for lock, cut in locks.items():
        row = actual["locked"][lock]
        assert row["threshold"] == cut
        counts_match(row, roles[scores >= cut], n, area)
    split = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    tps = np.cumsum(roles == "tp")[split]
    fps = np.cumsum(np.isin(roles, FALSE))[split]
    precision = tps / np.maximum(tps + fps, 1)
    budget = fps <= (area // 1000)
    allowed = budget & (precision >= .90)
    claims = actual["ranking"]
    assert claims["candidates"] == len(scores)
    assert claims["maximum_possible_hits_at_all_emitted_calls"] == tps[-1]
    assert claims["max_tp_at_area_budget"] == np.max(tps[budget], initial=0)
    assert claims["largest_recall_at_precision90_density1"] == np.max(tps[allowed], initial=0) / n
    assert claims["any_joint_p90_r80_d1"] == bool(np.any(allowed & (tps / n >= .80)))
    ap = np.dot(np.diff(np.r_[0, tps]) / n, precision)
    assert np.isclose(ap, claims["ap_step_noninterpolated"], atol=1e-12, rtol=0.)
    eligible = np.flatnonzero(tps / n >= .80)
    if len(eligible):
        index = split[eligible[0]]
        row = claims["first_group_at_recall80"]
        assert row["threshold"] == scores[index]
        counts_match(row, roles[:index + 1], n, area)
    else:
        assert claims["first_group_at_recall80"] is None
    return len(locks)


def verify(data):
    blind_file = HERE / "blind.json"
    lock = read(blind_file)
    results = read(HERE / "results.json")
    assert digest(blind_file) == results["sealed_blind_sha256"]
    paths = {"ordinary": PUBLIC / "dense_polar_channels" / "thresholds.json",
             "learned": PUBLIC / "rd_low_false_rank" / "blend" / "thresholds.json"}
    assert {k: digest(p) for k, p in paths.items()} == lock["frozen_thresholds_sha256"]
    thresholds = {k: read(p)["locks"][v] for k, p, v in (
        ("ordinary", paths["ordinary"], "aligned"),
        ("learned", paths["learned"], "three_quarters"),
    )}
    cutoff = thresholds["ordinary"]["cal_recall80"]
    banks = {d: history(data, d, cutoff, lock["sources"][d]) for d in JULY + LATE[:1]}
    pool = defaultdict(list)
    check = {}
    valid_locks = 0
    for day in LATE:
        references, affine, inverse = core.reference_sets(day, data)
        check[day] = {}
        for scope, k in SCOPES.items():
            entry = lock["dates"][day][scope]
            refs, area = references[k]
            claim = results["dates"][day][scope]
            assert claim["roles"] == Counter(kind for kind, _ in refs)
            assert abs(area - claim["area_km2"]) < 1e-8
            assert abs(area - entry["area"]["area_km2"]["total"]) < 1e-8
            path = data / HERE.name / f"{day}_{scope}.npz"
            assert digest(path) == entry["alarm_sha256"]
            with np.load(path, allow_pickle=False) as packed:
                base, record = score_replay(data, day, scope, packed, banks,
                                            entry["candidates"], cutoff)
                links = reference_links(base, (affine, inverse), refs)
                for name in packed.files:
                    rows = packed[name]
                    roles = link_roles(indices(rows, base), links)
                    n = claim["roles"]["ship"]
                    policy = "learned" if name.startswith("learned") else "ordinary"
                    valid_locks += verify_counts(rows[:, 0], roles, claim["methods"][name],
                                                 n, area, thresholds[policy])
                    pool[scope, name].append((rows[:, 0], roles, n, area))
            check[day][scope] = record
    for (scope, name), parts in pool.items():
        values = np.concatenate([a for a, _, _, _ in parts])
        roles = np.concatenate([a for _, a, _, _ in parts])
        n, area = sum(a for _, _, a, _ in parts), sum(a for _, _, _, a in parts)
        claim = results["pooled"][scope]
        assert claim["ships"] == n and abs(claim["area_km2"] - area) < 1e-8
        i = np.argsort(-values, kind="stable")
        policy = "learned" if name.startswith("learned") else "ordinary"
        valid_locks += verify_counts(values[i], roles[i], claim["methods"][name], n, area, thresholds[policy])
    assert results["formal_confirmation"] == "unscored"
    return {"blind_sha256_matches": True, "independent_shifted_distance": "spherical chord via Haversine",
            "independent_role_assignment": True, "target_dates_and_scopes": check,
            "verification_of_locked_points": valid_locks, "pooled_curves_verified": len(pool),
            "formal_confirmation": "unscored"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    verified = verify(parser.parse_args().data)
    (HERE / "verification.json").write_text(json.dumps(verified, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
