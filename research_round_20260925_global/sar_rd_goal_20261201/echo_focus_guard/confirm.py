"""Evaluate a local confirmation gate with measured SAR echoes and fixed RD proposals."""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATES = ("20200724", "20200824", "20200910")
ARMS = ("phase64", "phase256", "reverse256", "incoherent256")
CORE = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
RING = ((-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3), (-3, 3), (3, -3), (3, 3))
KNOWN = ("tp", "explicit_nonship")


def read(path):
    return json.loads(path.read_bytes())


def save(name, record):
    (HERE / name).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")


def numerical_contrasts(values):
    center = values[:, :len(CORE)].max(axis=1)
    surround = np.median(values[:, len(CORE):], axis=1)
    assert (center > 0).all() and (surround > 0).all()
    return 10 * np.log10(center / surround)


def strength(raw, coordinates, prm, radar, established, observe=None):
    t, left, fraction, cycles = established.traces(radar.phase_coordinates, prm, coordinates)
    assert (t >= 0).all() and (t < len(raw)).all()
    assert (left >= 0).all() and (left + 1 < raw.shape[1]).all()
    samples = raw[t, left] * (1 - fraction) + raw[t, left + 1] * fraction
    if observe is not None:
        observe(samples, cycles)
    weights = np.hanning(samples.shape[-1]) ** 2
    incoherent = np.abs(samples) ** 2 @ (weights / weights.sum())
    result = np.column_stack((established.energy(samples, cycles), incoherent))
    proof = established.scalar_energy(samples[0], cycles[0])
    error = abs(result[0, 1] - proof) / max(proof, 1e-30)
    return result, float(error)


def probes(data, day, original_cut):
    # Only the frozen ordinary branch is loaded from the prior call archive.
    with np.load(data / "paired_dense_teacher" / f"{day}_calls.npz", allow_pickle=False) as archive:
        ordinary = archive["ordinary"]
    return probe_calls(day, ordinary[ordinary[:, 0] >= original_cut])


def probe_calls(day, calls, observe=None, *, sources=None, locate=None):
    sys.path.insert(0, str(PUBLIC / "west_complete_rd_fallback"))
    from extract_native import choose_native_crops, physical_locations, radar

    sys.path.insert(0, str(PUBLIC / "local_focus_kernel_feasibility"))
    import footprint as established

    points = calls[:, 1:].astype(int)
    assert np.all(np.diff(calls[:, 0]) <= 0)
    source, inventory = radar.raw_paths(day) if sources is None else sources
    location = physical_locations if locate is None else locate
    chosen, prms = choose_native_crops(day, points, source, locate=location)
    _, lon, lat, _ = location(day, (points[:, None, :] + np.asarray(CORE + RING)).reshape(-1, 2))
    pieces = defaultdict(list)
    complete = np.zeros(len(calls), bool)
    nominal = np.zeros(len(calls), bool)
    beams = np.full(len(calls), -1, dtype=int)
    feature = np.full((len(calls), len(ARMS)), np.nan)
    for i, (key, coord, width, _, _) in chosen.items():
        beams[i] = source[key][0]
        if width != 256:
            continue
        segment = slice(i * (len(CORE) + len(RING)), (i + 1) * (len(CORE) + len(RING)))
        geo = prms[key][1][0]
        row, col = radar.inverse_bilinear(geo, lat[segment], lon[segment])
        if np.any(np.minimum.reduce((row, col, 511 - row, 511 - col)) < 0):
            continue
        center = np.rint(geo.pulse(row) + .5).astype(int)
        full, inside = radar.window_support(prms[key], center, row, col, source[key][1])
        np.testing.assert_allclose([center[0], row[0], col[0]], coord, atol=1e-9, rtol=0)
        if full[:, -1].all():
            complete[i], nominal[i] = True, inside[:, -1].all()
            pieces[key].append((i, np.column_stack((center, row, col))))

    errors = []
    for key, objects in pieces.items():
        _, _, vv, vh, _ = source[key]
        index = np.array([item[0] for item in objects])
        observations = []
        responses = [] if observe is not None else None
        traces = np.concatenate([item[1] for item in objects])
        for path, prm in zip((vv, vh), prms[key]):
            raw = np.load(path, mmap_mode="r", allow_pickle=False)
            values, error = strength(raw, traces, prm, radar, established)
            assert error < 1e-8
            errors.append(error)
            values = values.reshape(len(objects), len(CORE) + len(RING), len(ARMS))
            observations.append(numerical_contrasts(values))
            if responses is not None:
                responses.append(values)
        feature[index] = np.mean(observations, axis=0)
        if responses is not None:
            observe(index, np.stack(responses, axis=1))
    assert np.isfinite(feature[complete]).all()
    assert np.isnan(feature[~complete]).all()
    info = dict(available_raw=inventory, original_routed=len(calls),
                assigned_center_256=int(sum(v[2] == 256 for v in chosen.values())),
                common_single_chip_256=int(complete.sum()),
                all_points_also_nominal_256=int(nominal.sum()),
                scalar_arithmetic_checks=len(errors), maximum_relative_scalar_error=max(errors,default=None))
    return calls, feature, complete, nominal, beams, info


def late_score(data, day):
    from assess import mark, reference_sets
    from train_scan import adapt, retained, scan, split

    scan.geolibs()
    if day == DATES[0]:
        _, entries, affine, inverse = adapt.read_truth(day, data)
        selected = retained(entries, data / "dense_polar_channels" / day)
        refs = [(k, p) for k, p, r, c in selected if split(day, r, c) == "cal" and adapt.inside(r, c)]
        area = read(PUBLIC / "paired_dense_teacher" / "scan_20200724.json")["area_km2"]
    else:
        sets, affine, inverse = reference_sets(day, data)
        refs, area = sets["full_supported"]
    return mark, refs, area, affine, inverse


def lock_cut(scores, fraction=.95):
    count = math.ceil(len(scores) * fraction)
    assert 1 <= count <= len(scores)
    return float(np.sort(scores)[-count])


def pairs(roles, use, beams, scores):
    result = []
    for beam in sorted(set(beams[use])):
        ship = np.flatnonzero(use & (roles == "tp") & (beams == beam))
        other = np.flatnonzero(use & (roles == "explicit_nonship") & (beams == beam))
        if not (len(ship) and len(other)):
            continue
        gap = np.abs(scores[ship, None] - scores[other][None, :])
        augmented = np.column_stack((np.where(gap <= .15, gap, 1e6),
                                     np.full((len(ship), len(ship)), 1e3)))
        rows, cols = linear_sum_assignment(augmented)
        good = cols < len(other)
        assert (gap[rows[good], cols[good]] <= .15).all()
        result.extend(zip(ship[rows[good]], other[cols[good]]))
    return np.array(result, dtype=int).reshape(-1, 2)


def auc(y, values):
    pos = int(y.sum())
    neg = len(y) - pos
    return float((rankdata(values)[y].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else None


def diagnostics(calls, x, roles, beams, use):
    ids = use & np.isin(roles, KNOWN)
    paired = pairs(roles, ids, beams, calls[:, 0])
    y = roles[ids] == "tp"
    results = {}
    for col, arm in enumerate(ARMS):
        delta = x[paired[:, 0], col] - x[paired[:, 1], col]
        results[arm] = dict(auc_known=auc(y, x[ids, col]), wins=int((delta > 0).sum()),
                            ties=int((delta == 0).sum()),
                            median_paired_contrast_difference_db=float(np.median(delta)) if len(delta) else None)
    return dict(known_roles=dict(sorted(Counter(roles[ids]).items())),
        pairs=len(paired), baseline_auc=auc(y, calls[ids, 0]), arms=results)


def analysis(day, data, threshold, cuts=None):
    calls, x, support, nominal, beams, info = probes(data, day, threshold)
    mark, refs, area, aff, inv = late_score(data, day)
    seen = mark(calls, refs, aff, inv)
    roles = np.array([kind for _, kind in seen])
    assert np.array_equal([score for score, _ in seen], calls[:, 0])
    n = sum(k == "ship" for k, _ in refs)
    info.update(ref_ships=n, area_km2=area, original_roles=dict(sorted(Counter(roles).items())),
        common_supported_roles=dict(sorted(Counter(roles[support]).items())))
    if cuts is None:
        keep_ships = support & (roles == "tp")
        cuts = {arm:lock_cut(x[keep_ships, i]) for i, arm in enumerate(ARMS)}

    reports = dict(base=dict(sorted(Counter(roles).items())))
    for i, arm in enumerate(ARMS):
        use = (~support) | (x[:, i] >= cuts[arm])
        if day == DATES[0]:
            assert int((support & (roles == "tp") & use).sum()) >= math.ceil(.95 * (support & (roles == "tp")).sum())
        check = mark(calls[use], refs, aff, inv)
        reports[arm] = dict(sorted(Counter(kind for _, kind in check).items()))
    info.update(confirmation_roles=reports,
        diagnosed={"all_complete":diagnostics(calls, x, roles, beams, support),
                   "nominal":diagnostics(calls, x, roles, beams, nominal)})
    return info, cuts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(args.project)
    for p in ("within_scene_context", "dense_polar_channels", "focused_identity_full_sea"):
        sys.path.insert(0, str(PUBLIC / p))
    # Reuse scored benchmark reference sets, 200 m mark and an independent check of assignments.
    import assessment  # noqa: F401

    th = read(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["ordinary"]["cal_recall80"]
    if args.stage == "calibrate":
        info, cuts = analysis(DATES[0], args.data, th)
        save("calibration.json", dict(date=DATES[0], original_threshold=th, cuts=cuts, calibration=info))
        print(DATES[0], info["common_single_chip_256"], info["confirmation_roles"], flush=True)
        return
    saved = read(HERE / "calibration.json")
    assert saved["date"] == DATES[0] and saved["original_threshold"] == th
    daily = {}
    for d in DATES[1:]:
        daily[d], _ = analysis(d, args.data, th, saved["cuts"])
        print(d, daily[d]["common_single_chip_256"], daily[d]["confirmation_roles"], flush=True)
    ships = sum(x["ref_ships"] for x in daily.values())
    area = sum(x["area_km2"] for x in daily.values())
    candidates = sum(v["original_routed"] for v in daily.values())
    assert ships == 165 and candidates == 788
    pooled = {}
    for arm in ("base", *ARMS):
        counts = sum((Counter(item["confirmation_roles"][arm]) for item in daily.values()), Counter())
        hits = counts["tp"]
        extras = sum(counts[k] for k in ("explicit_nonship", "unmatched", "duplicate"))
        pooled[arm] = dict(roles=dict(counts), hits=hits, benchmark_extra=extras,
                           precision=hits / (hits + extras), recall=hits / ships,
                           extra_per_1000_km2=extras / area * 1000)
    assert pooled["base"]["hits"] == 136 and pooled["base"]["benchmark_extra"] == 631
    save("results.json", dict(locked=saved["cuts"], originally_routed=candidates,
        search_area_km2=area, reference_ships=ships, daily=daily, pooled=pooled,
        no_current_focused_input_to_confirmation=True, legacy_first_stage_joint_mask=True,
        confirmation_dates_scored=False))


if __name__ == "__main__":
    main()
