"""Controlled native-VH Doppler sideband replay at a frozen historical work point."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = "west_existing_gate_stack"
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("same_sign", "mirror_second", "unsigned", "wideband")
EARLY_POINT = (71, 252)
LATE_POINT = (136, 447)
GUARD = np.r_[0:5, 12:17]
BANDS = (slice(8, 16), slice(113, 121))
FILES = ("lock.json", "results.json")


def module(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / path)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(crops):
    windows = crops.reshape(-1, 2, 32, 17) * np.hanning(32)[None, None, :, None]
    power = np.square(np.abs(np.fft.fft(windows, 128, axis=2)))
    floor = power.mean(axis=(2, 3)) * 1e-12
    contrasts = []
    for band in (*BANDS, slice(None)):
        profile = power[:, :, band, :].mean(axis=2)
        c = profile[:, :, 7:10].mean(axis=2)
        g = np.median(profile[:, :, GUARD], axis=2)
        contrasts.append(10 * np.log10(np.maximum(c, floor) / np.maximum(g, floor)))
    positive, negative, wide = contrasts
    a, b = (positive - negative).T
    magnitude = np.minimum(np.abs(a), np.abs(b))
    geometric = np.sign(a) * np.sign(b)
    return np.column_stack((np.where(geometric > 0, magnitude, 0.),
                            np.where(geometric < 0, magnitude, 0.),
                            (np.abs(a) + np.abs(b)) * 0.5, wide.mean(axis=1)))


def retain(reader, ext, project, view, chart, swath, raw, api):
    header = ext.source_header(project, chart, view.product, swath)
    safes = project / "engineering_local" / "safe_annotations"
    ext.ordinary(safes / view.product / f"IW{swath}.xml")
    parameters = api[8](header, safes, len(raw))
    geo = parameters[0]
    corners = np.column_stack(view.mapper(geo.longitudes, geo.latitudes))
    middle = corners.mean(axis=0)
    radius = np.linalg.norm(corners - middle, axis=1).max() + 100
    ids = np.asarray(view.tree.query_ball_point(middle, radius), dtype=int)
    row, col = api[6](geo, view.lat[ids], view.lon[ids])
    inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
    ids, row, col = ids[inside], row[inside], col[inside]
    if not len(ids):
        return
    center = np.rint(geo.pulse(row) + .5).astype(int)
    x = np.rint(api[7](parameters, center - .5, row, col)[0]).astype(int)
    _, _, _, _, fixed_support = reader.window_parts(geo, center, x, 64, 17)
    margin = np.minimum.reduce((row, 511 - row, center - 32, len(raw) - center - 32,
                                x - 8, 511 - 8 - x))
    better = (margin > view.room[ids]) | ((margin == view.room[ids]) & (chart < view.owner[ids]))
    choose = np.flatnonzero(fixed_support & better)
    for start in range(0, len(choose), 32):
        k = choose[start:start+32]
        t = center[k, None] + np.arange(-32, 32)
        target_range = col[k, None] + np.arange(-8, 9)
        loc = api[7](parameters, t[:, :, None], row[k, None, None], target_range[:, None, :])[0]
        safe = np.all(np.isfinite(loc) & (loc >= 0.) & (loc < 511.), axis=(1, 2))
        k, t, target_range, loc = k[safe], t[safe], target_range[safe], loc[safe]
        left = loc.astype(int)
        use = (geo.valid(t[:, :, None], left) & geo.valid(t[:, :, None], left + 1)).all(axis=(1, 2))
        k, t, target_range, loc, left = k[use], t[use], target_range[use], loc[use], left[use]
        lo, hi = raw[t[:, :, None], left], raw[t[:, :, None], left + 1]
        fraction = loc - left
        sample = (1 - fraction) * lo + fraction * hi
        valid = np.isfinite(sample).all(axis=(1, 2)) & np.any(sample != 0, axis=(1, 2))
        k, sample = k[valid], sample[valid]
        if not len(k):
            continue
        mid = center[k] - .5
        _, freq, chirp = api[7](parameters, mid[:, None], row[k, None], target_range[valid])
        lag = t[valid, :, None] - mid[:, None, None]
        corrected = sample * np.exp(-2j * np.pi * lag * (freq[:, None, :] + .5 * chirp[:, None, :] * lag))
        both_nonzero = (np.square(np.abs(corrected)).reshape(-1, 2, 32, 17)
                        .sum(axis=(2, 3)) > 0).all(axis=1)
        candidate = k[both_nonzero]
        valid_ids = ids[candidate]
        value = measure(corrected[both_nonzero])
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite calibrated spectra")
        view.values[valid_ids] = value
        view.room[valid_ids] = margin[candidate]
        view.owner[valid_ids] = chart
        view.swath[valid_ids] = int(swath)
        view.observed[valid_ids] = True


def fit_early(archive, frames, baseline):
    identities = {day: archive.seen(rows) for day, rows in baseline.items()}
    options = {}
    for i, arm in enumerate(ARMS):
        values = frames[EARLY[1]][2][:, i]
        finite = np.unique(values[np.isfinite(values)])
        thresholds = [None, *finite.tolist()]
        if len(finite):
            thresholds.append(float(np.nextafter(finite[-1], np.inf)))
        eligible = []
        for threshold in thresholds:
            selection = archive.markings(frames, i, threshold)
            if any(not identities[d] <= archive.seen(rows) for d, rows in selection.items()):
                continue
            remaining = sum(row[1] == "explicit_nonship" for rows in selection.values() for row in rows)
            removed = sum(len(baseline[d]) - len(rows) for d, rows in selection.items())
            eligible.append((remaining, removed, threshold is not None, threshold))
        _, removed, _, cut = min(eligible)
        options[arm] = {"threshold": cut, "rows_removed": removed, "threshold_options": len(thresholds),
                        "ship_safe_options": len(eligible),
                        "by_day": {d: archive.counts(rows) for d, rows in archive.markings(frames, i, cut).items()}}
    return options


def paired_diagnostic(roles, scores, values, swath, available):
    a, b = (np.flatnonzero(available & (roles == role)) for role in ("tp", "explicit_nonship"))
    score_gap = abs(scores[a, None] - scores[b])
    band_gap = abs(values[a, None, 3] - values[b, 3])
    possible = (score_gap <= .15) & (band_gap <= 2.) & (swath[a, None] == swath[b])
    # Larger than the total admissible cost over all pairs, so minimize unpaired rows first.
    i, j = linear_sum_assignment(np.where(possible, score_gap / .15 + band_gap / 2,
                                           2 * min(len(a), len(b)) + 1.))
    i, j = a[i[possible[i, j]]], b[j[possible[i, j]]]
    gap = values[i] - values[j]
    return {"pairs": len(i), "by_IW": dict(Counter(str(v) for v in swath[i])),
            "median_ship_minus_nonship": dict(zip(ARMS, np.median(gap, axis=0).tolist(), strict=True)) if len(i) else None,
            "ship_greater": dict(zip(ARMS, (gap > 0).sum(axis=0).tolist(), strict=True)),
            "nonship_greater": dict(zip(ARMS, (gap < 0).sum(axis=0).tolist(), strict=True))}


def diagnostics(graph, high, values, swath):
    rows = {row[3]: row for row in graph.mark(high)}
    aligned = [rows[graph.order[tuple(position)]] for position in high[:, 1:]]
    if not np.array_equal([row[0] for row in aligned], high[:, 0]):
        raise ValueError("Role alignment changed original coordinates or scores")
    roles = np.asarray([row[1] for row in aligned])
    available = np.isfinite(values).all(axis=1)
    known = available & np.isin(roles, ("tp", "explicit_nonship"))
    truth = roles[known] == "tp"
    filled = {}
    for name, i in zip(ARMS, range(len(ARMS)), strict=True):
        x = values[known, i]
        filled[name] = {"auc_ship": float(roc_auc_score(truth, x)) if truth.any() and not truth.all() else None,
                        "zero": int((values[available, i] == 0).sum())}
    return {"native_support_by_incoming_role": dict(Counter(roles[available])),
            "fallback_by_incoming_role": dict(Counter(roles[~available])),
            "same_support": filled,
            "matched_pairs": paired_diagnostic(roles, high[:, 0], values, swath, available)}


def points(archive, rows):
    all_rows = [row for daily in rows.values() for row in daily]
    tp_scores = sorted((float(row[0]) for row in all_rows if row[1] == "tp"), reverse=True)
    at = tp_scores[131] if len(tp_scores) >= 132 else None
    return {"fixed": archive.counts(all_rows), "by_day": {d: archive.counts(v) for d, v in rows.items()},
            "first_reaching_132": None if at is None else archive.counts([row for row in all_rows if row[0] >= at])}


def bind_reader(ext, project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(PUBLIC / "west_short_cnn_scene"), *(str(project / part) for part in
                  ("tools_local", "power_rd_projection", "local_rd_input", ""))]
    old_paths = sys.path[:]
    prior = set(sys.modules)
    api = ext.bind(project)
    for name in set(sys.modules) - prior:
        source = getattr(sys.modules[name], "__file__", None)
        if source and any(Path(source).is_relative_to(root) for root in (PUBLIC, project)):
            del sys.modules[name]
    sys.path[:] = old_paths
    import vh_reader
    return api, vh_reader


def run(project, data, output):
    archive = module("west_native_slant_crosslook_gate/study.py")
    ext = module("west_native_window_transfer/extract.py")
    api, reader = bind_reader(ext, project)
    archive.stream.__globals__["retain"] = retain
    stack = module(f"{STACK}/study.py")
    current = {}
    sources = {"protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
               "inherited_lock_sha256": digest(PUBLIC / STACK / "lock.json"),
               "inherited_results_sha256": digest(PUBLIC / STACK / "results.json")}

    def observe(phase, r, cfar, frames, cuts, n, area):
        print(f"{phase}: inherited ranking ready, constructing physical subset", flush=True)
        prefix, views = {}, {}
        for day, (graph, scores, masks) in frames.items():
            source = scores["stacked"]
            high = source[(~masks["either"]) & (source[:, 0] >= cuts["stacked"])]
            prefix[day] = (graph, high)
            if day != EARLY[0]:
                view = archive.clusters(ext, reader, r, project, data, day, high, api)
                view.swath = np.zeros(len(high), dtype=int)
                views[day] = view
        receipt = archive.stream(reader, ext, project, views, api, tuple(views))
        physical = {d: (*item, views[d].values if d in views else np.full((len(item[1]), len(ARMS)), np.nan))
                    for d, item in prefix.items()}
        baseline = archive.markings(physical)
        status = points(archive, baseline)
        fixed = tuple(status["fixed"][v] for v in ("ships", "extras"))
        if fixed != (EARLY_POINT if phase == "calibration" else LATE_POINT):
            raise ValueError(f"Inherited baseline did not reproduce: {phase}/{fixed}")
        method_diag = {d: diagnostics(*physical[d], v.swath) for d, v in views.items()}
        for d, view in views.items():
            if not np.array_equal(view.observed, np.isfinite(view.values).all(axis=1)):
                raise ValueError(f"Unequal control support: {d}")
        if phase == "calibration":
            current.update(fit_early(archive, physical, baseline))
            archive.write(output / "lock.json", {**sources, "inherited_cut": cuts["stacked"],
                "strong_july": status, "readout": current, "native_archive": receipt, "support": method_diag,
                "late_opened_before_lock": False})
            print("Frozen on July:", {name: x["threshold"] for name, x in current.items()}, flush=True)
            return
        if not current or not (output / "lock.json").is_file():
            raise ValueError("Historical callback ran before the calibration lock")
        outcomes = {}
        for i, arm in enumerate(ARMS):
            rows = archive.markings(physical, i, current[arm]["threshold"])
            deltas = {}
            for d in rows:
                new = archive.seen(rows[d])
                old = archive.seen(baseline[d])
                deltas[d] = {"lost": len(old - new), "gained": len(new - old)}
            outcomes[arm] = {**points(archive, rows), "identity_changes": deltas}
        print("Historical support:", {d: int(v.observed.sum()) for d, v in views.items()}, flush=True)
        archive.write(output / "results.json", {"strong_late": status, "frozen_outcomes": outcomes,
            "native_archive": receipt, "support": method_diag, "lock_sha256": digest(output / "lock.json"),
            "official_confirmation_scored": False})

    with TemporaryDirectory(prefix="strong_stack_", dir=output) as tmp:
        scratch = Path(tmp)
        stack.run(project, data, scratch, observer=observe)
        for name in FILES:
            primary = PUBLIC / STACK / name
            if primary.read_bytes() != (scratch / name).read_bytes():
                raise ValueError(f"Inherited strong-stack receipt changed: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.project, args.data, HERE)
        return
    with TemporaryDirectory(prefix="verify_static_sideband_", dir=HERE) as tmp:
        path = Path(tmp)
        run(args.project, args.data, path)
        if any((path / name).read_bytes() != (HERE / name).read_bytes() for name in FILES):
            raise ValueError("Independent replay differs")
    module("west_native_slant_crosslook_gate/study.py").write(HERE / "verification.json", {
        "independent_byte_identical": True,
        "sha256": {n: digest(HERE / n) for n in (*FILES, "PROTOCOL_ZH.md", "study.py")}})


if __name__ == "__main__":
    main()
