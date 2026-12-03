"""Measure out-of-half local complex prediction on fixed native spectral proposals."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "west_native_spectral_proposals"
sys.path.insert(0, str(PUBLIC / "west_short_cnn_scene"))
from vh_reader import BASE, ground_positions, utm, window_parts

native = SimpleNamespace(**runpy.run_path(str(PRIOR / "search.py")))

ARMS = ("native_concentration", "direct_coherent", "guard_predict", "shifted_guard_predict")
GUARDS = np.array([-6, -5, -4, 4, 5, 6])
CENTERS = np.array([-1, 0, 1])
RANGE_OFFSETS = np.r_[CENTERS, GUARDS]
TAPER = np.hanning(32)
TAPER /= TAPER.sum()
RIDGE_FRACTION = .25
TIME_SHIFT = 9


def coefficients(guard, center):
    g = guard - guard.mean(0)
    c = center - center.mean(0)
    cross = g.conj().T
    gram = cross @ g
    ridge = RIDGE_FRACTION * float(gram.trace().real) / gram.shape[0]
    return np.linalg.solve(gram + max(ridge, 1e-30) * np.eye(gram.shape[0]), cross @ c)


def physical_scores(sample):
    center = sample[:, :3].reshape(2, 32, 3)
    guards = sample[:, 3:].reshape(2, 32, 6)
    wrong = np.roll(guards, TIME_SHIFT, axis=1)
    scale = np.median(np.square(np.abs(guards)).mean(1), axis=1)
    if not (np.isfinite(scale).all() and (scale > 1e-30).all()):
        return np.full(3, np.nan)

    def coherent_ratio(block):
        integrated = np.einsum("t,htr->hr", TAPER, block)
        power = np.square(np.abs(integrated)).mean(1)
        return float(np.min(10. * np.log10(np.maximum(power / scale, 1e-30))))

    def cross_predict(local):
        return np.array([center[h] - local[h] @ coefficients(local[1 - h], center[1 - h])
                         for h in (0, 1)])

    return np.array([coherent_ratio(center), coherent_ratio(cross_predict(guards)),
                     coherent_ratio(cross_predict(wrong))])


def predicted_tracks(radar, raw, params, row, col, rows, columns):
    targets = col + RANGE_OFFSETS
    bins, _, _ = radar.phase_coordinates(params, rows[:, None], row, targets[None, :])
    left = np.floor(bins).astype(int)
    if left.min() < columns[0] or left.max() + 1 > columns[-1]:
        return None
    alpha = bins - left
    values = raw[rows[:, None], left] * (1 - alpha) + raw[rows[:, None], left + 1] * alpha
    midpoint = rows.mean()
    _, freq, chirp = radar.phase_coordinates(params, midpoint, row, targets)
    lag = rows[:, None] - midpoint
    return values * np.exp(-2j * np.pi * lag * (freq + .5 * chirp * lag))


def observe(r, project, data, day, cells):
    xy, lon, lat, zone = ground_positions(r, project, data, day, cells)
    tree = cKDTree(xy)
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    quality = np.full(len(cells), -np.inf)
    scores = np.full((len(cells), 3), np.nan)
    for p in sorted(BASE.source_dir(project, day).glob("*-vh-*-VD_*_rescaled.npy")):
        name = pattern.fullmatch(p.name)
        annotation = ElementTree.parse(p.with_name(f"DB_OPENSAR_VD_{name[7]}.xml")).getroot()
        if annotation.findtext("SARData/SARProduct").split("_")[5][:8] != day:
            raise ValueError("Input crop is outside the allowed acquisition")
        raw = np.load(p, mmap_mode="r", allow_pickle=False)
        params = radar.sensor_parameters(annotation, radar.SAFE[1], len(raw))
        geo = params[0]
        outline = utm(geo.longitudes, geo.latitudes, zone)
        midpoint = outline.mean(0)
        nearby = np.asarray(tree.query_ball_point(midpoint, np.linalg.norm(outline - midpoint, axis=1).max() + 100.),
                            dtype=int)
        if not len(nearby):
            continue
        rr, cc = radar.inverse_bilinear(geo, lat[nearby], lon[nearby])
        keep = (rr >= 0) & (rr <= 511) & (cc >= 0) & (cc <= 511)
        ids, rr, cc = nearby[keep], rr[keep], cc[keep]
        if not len(ids):
            continue
        center = np.rint(geo.pulse(rr) + .5).astype(int)
        slant = np.rint(radar.phase_coordinates(params, center - .5, rr, cc)[0]).astype(int)
        good = geo.valid(center, slant)
        ids, rr, cc, center, slant = (v[good] for v in (ids, rr, cc, center, slant))
        tt, xx, _, _, has_window = window_parts(geo, center, slant, 64, 17)
        margin = np.minimum.reduce((rr, 511 - rr, center - 32, len(raw) - center - 32,
                                    slant - 8, 511 - slant - 8))
        for i in np.flatnonzero(has_window & (margin > quality[ids])):
            measured = raw[tt[i, :, None], xx[i, None, :]]
            if not (np.isfinite(measured).all() and np.any(measured[1:-1] != 0.)):
                continue
            j = ids[i]
            quality[j] = margin[i]
            # Mirror the original reader's crop choice, even if a different crop could supply a moved track.
            adjusted = predicted_tracks(radar, raw, params, rr[i], cc[i], tt[i], xx[i])
            scores[j] = physical_scores(adjusted) if adjusted is not None else np.nan
    return scores, np.isfinite(quality)


def partition(frame, r, project, data, day):
    original, _, measured, origin, diagnostics = frame
    published_rows = [measured["real_concentration", band] for band in native.BANDS]
    mask_results = {}
    for band, rows in zip(native.BANDS, published_rows, strict=True):
        q, admitted = observe(r, project, data, day, rows[:, 1:].astype(int))
        if not admitted.all():
            raise ValueError("Same ordinary 64×17 window support differed from the source proposal run")
        common = np.isfinite(q).all(1)
        mask_results[band] = (rows, q, common)
    return original, origin, mask_results, diagnostics


def role_frame(r, data, project, day, bundle):
    old, origin, layers, _ = bundle
    n = np.vstack([rows for rows, _, _ in layers.values()])
    combined = np.vstack((old, n))
    _, ids = np.unique(combined[:, 1:], axis=0, return_index=True)
    if day == native.DAYS[0]:
        truth, grid = r.engine.references(project, data, day)
        graph, _ = r.engine.scene(combined[ids], r.engine.sphere(combined[ids], grid), truth)
    else:
        truth = r.engine.audit.references(project, data, day, origin)["full"]
        graph = r.engine.scene_for(combined[ids], truth, origin)
    high = old[old[:, 0] >= r.CUT]
    base = graph.mark(high)
    nonguarded = graph.ship_ids - graph.potential(graph.order[tuple(row[1:])] for row in old)
    return graph, high, base, nonguarded


def results(rows, role_state):
    graph, high, base, outside = role_state
    calls = rows.copy()
    calls[:, 0] = high[:, 0].min() - 1. - np.arange(len(calls)) / max(1, len(calls))
    matched = graph.mark(np.vstack((high, calls)))
    if matched[:len(base)] != base:
        raise ValueError("An auxiliary candidate changed the fixed old matching prefix")
    after = matched[len(base):]
    roles = Counter(r[1] for r in after)
    newly_hit = {r[2] for r in after if r[1] == "tp"}
    report = dict(queries=len(rows), roles=dict(roles), ships=len(newly_hit),
                  extras=sum(roles[k] for k in ("explicit_nonship", "unmatched", "duplicate")),
                  unreachable_old_ships=int(len(newly_hit & outside)))
    return report, newly_hit


def ranked_choices(rows, scores, common, k, arm):
    size = len(rows)
    indices = np.arange(size)[common]
    values = rows[:, 0] if arm == ARMS[0] else scores[:, ARMS.index(arm) - 1]
    order = np.argsort(-values[indices], kind="stable")
    return rows[indices[order[:k]]]


def support_summary(layers):
    output = {}
    for band, (rows, q, common) in layers.items():
        output[band] = dict(supported_original_windows=len(rows), common_after_migration=int(common.sum()),
                            median_change_from_direct=float(np.median(q[common, 1] - q[common, 0])) if common.any() else None,
                            median_wrong_change_from_direct=float(np.median(q[common, 2] - q[common, 0])) if common.any() else None)
    return output


def evaluate(layers, roles):
    layers_summary = support_summary(layers)
    equal = {}
    all_controls = []
    for band, (rows, q, common) in layers.items():
        keep = rows[common]
        all_controls.append(keep)
        k = min(native.CAP, len(keep))
        equal[band] = {arm: results(ranked_choices(rows, q, common, k, arm), roles)[0] for arm in ARMS}
    # Geometry layers have disjoint locations but can reach the same underlying reference.
    total = results(np.vstack(all_controls), roles)[0]
    return dict(support=layers_summary, all_common_identity=total, equal_budget_by_layer=equal)


def lock_plan(layers, roles, early):
    total = early["all_common_identity"]
    enough = total["ships"] >= 3 and total["roles"].get("explicit_nonship", 0) >= 3
    result = dict(active=False, early_role_support_passed=enough, early=early)
    if not enough:
        return result

    cuts = {}
    picked = []
    for band, (rows, q, common) in layers.items():
        scores = np.sort(q[common, 1])[::-1]
        if len(scores) > native.CAP:
            cuts[band] = float(scores[native.CAP])
            picked.append(rows[common & (q[:, 1] > cuts[band])])
        else:
            cuts[band] = None
            picked.append(rows[common])
    stable = results(native.joined(picked), roles)[0]
    active = stable["ships"] >= 3 and stable["ships"] >= 9 * stable["extras"]
    result.update(active=active, candidate_cutoffs=cuts if active else None, early_candidate_result=stable)
    return result


def deployment(layers, roles, lock):
    if not lock["active"]:
        return None
    picked = []
    for band, (rows, q, common) in layers.items():
        cut = lock["candidate_cutoffs"][band]
        mask = common if cut is None else common & (q[:, 1] > cut)
        picked.append(ranked_choices(rows, q, mask, native.CAP, "guard_predict"))
    return results(native.joined(picked), roles)[0]


def emit(path, value, verify):
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if verify:
        if payload != path.read_bytes():
            raise ValueError(f"Independent replay differs for {path.name}")
    else:
        path.write_bytes(payload)
    return sha256(payload).hexdigest()


def run(project, data, verify):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    prior_lock = json.loads((PRIOR / "lock.json").read_bytes())
    early_day = native.DAYS[0]
    frame = native.prepare(r, project, data, early_day)
    cuts = {f"{key[0]}_{key[1]}": v for key, v in native.cutoffs(frame[2]).items()}
    if cuts != prior_lock["candidate_admission"]:
        raise ValueError("Rebuilt July measurements changed original proposal banks")
    early = partition(frame, r, project, data, early_day)
    roles = role_frame(r, data, project, early_day, early)
    plan = lock_plan(early[2], roles, evaluate(early[2], roles))
    plan.update(july_date=early_day, late_roles_read_before_lock=False,
                protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                prior_lock_sha256=sha256((PRIOR / "lock.json").read_bytes()).hexdigest(),
                formal_confirmation_scored=False)
    lock_id = emit(HERE / "lock.json", plan, verify)
    print("July support", plan["early"], "gate active", plan["active"], flush=True)
    prior = json.loads((PRIOR / "results.json").read_bytes())
    late = {}
    for day in native.DAYS[1:]:
        measured = native.prepare(r, project, data, day)
        if measured[-1] != prior["by_day"][day]["scope"]:
            raise ValueError("A late coordinate pool changed its original archived scope")
        bundle = partition(measured, r, project, data, day)
        status = role_frame(r, data, project, day, bundle)
        for band in native.BANDS:
            rows, _, _ = bundle[2][band]
            baseline = results(rows[:native.CAP], status)[0]
            expected = prior["by_day"][day]["equal_measured_query_count"][band]["real_concentration"]
            if baseline["roles"] != expected["roles"] or baseline["queries"] != expected["total"]:
                raise ValueError("The original supported position/role receipt did not reproduce")
        late[day] = evaluate(bundle[2], status)
        late[day]["at_july_gate"] = deployment(bundle[2], status, plan)
    result_id = emit(HERE / "results.json", dict(by_day=late, lock_sha256=lock_id,
                       original_position_rank_and_role_receipts_reproduced=True,
                       formal_confirmation_scored=False), verify)
    if verify:
        emit(HERE / "verification.json", dict(byte_exact={"lock.json": lock_id, "results.json": result_id},
                                             formal_confirmation_scored=False), False)
    print(lock_id, result_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.project, args.data, args.verify)
