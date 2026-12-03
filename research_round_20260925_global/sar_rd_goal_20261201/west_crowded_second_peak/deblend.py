"""Revisit secondary maxima around already-issued ordinary RD proposals."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_short_cnn_scene"))
from vh_reader import BASE, DATES, ground_positions, utm


CAP, PROBES = 8, 64
PATCH = 25
RADII = (6, 12)
STENCIL = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
PULSES = 64
RANGE = np.arange(-1, 2)
HANN = np.hanning(PULSES // 2)
BAND = np.arange(-3, 4) % len(HANN)
MODES = ("raw", "first_half", "both_halves", "wrong_band")
MIN_PEAK_GAP = 4.


@dataclass
class Pair:
    anchor: np.ndarray
    secondary: np.ndarray
    score: float

    def stencil(self):
        mid = np.rint((self.anchor + self.secondary) / 2.).astype(int)
        return np.vstack((self.anchor + STENCIL, self.secondary + STENCIL, mid))


@dataclass
class DateData:
    original: np.ndarray
    pairs: list
    scores: np.ndarray
    measurable: np.ndarray
    diagnostics: dict


def models(r, project, data):
    sys.path.insert(0, str(project / "ossdd_dense_detector"))
    from dense import CenterModel

    output = []
    for seed in (271, 619):
        net = CenterModel()
        net.net[0] = torch.nn.Conv2d(2, 12, 3, padding=1)
        path = r.engine.audit.ordinary(data / "dense_polar_channels" / f"aligned_{seed}.pt")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        output.append(net.eval())
    return output


def patch(field, center):
    start = center - PATCH
    end = center + PATCH + 1
    height, width = field.shape[1:]
    cropped = field[:, max(0, start[0]):min(height, end[0]), max(0, start[1]):min(width, end[1])]
    padding = tuple(zip(np.maximum(-start, 0), np.maximum(end - (height, width), 0)))
    return np.pad(cropped, ((0, 0), *padding))


def marks_from_patch(field, domain, core, anchor, offset, index, original, original_tree, day):
    mask = np.where(domain, field, -np.inf)
    peaked = domain & (mask == maximum_filter(mask, size=9, mode="constant", cval=-np.inf))
    local = np.column_stack(np.where(peaked))
    candidates = local + anchor - PATCH
    spacing = np.linalg.norm(candidates - anchor, axis=1)
    d, nearest = original_tree.query(candidates)
    take = (spacing > RADII[0]) & (spacing <= RADII[1]) & (d > RADII[0]) & (nearest == index)
    for p in np.flatnonzero(take):
        second = candidates[p]
        lrow, lcol = second - offset
        i, j, h, w = core
        subset = (i <= lrow < i + h) and (j <= lcol < j + w)
        if not subset:
            continue
        # Early calibration in original 512-cell block has a 32-cell protection strip.
        if day in DATES[:2] and not np.all((second % 512 >= 32) & (second % 512 < 480)):
            continue
        pair = Pair(anchor, second, float(field[tuple(local[p])]))
        points = pair.stencil() - anchor + PATCH
        if not domain[points[:, 0], points[:, 1]].all():
            continue
        if pair.score >= original[index, 0] + 1e-5:
            continue
        yield pair


@torch.inference_mode()
def nominate(r, data, day, nets):
    original = r.engine.original(data, day, "full")
    high = original[original[:, 0] >= r.CUT]
    lookup = {tuple(row[1:].astype(int)): i for i, row in enumerate(original)}
    spatial = cKDTree(original[:, 1:])
    tiles = defaultdict(list)
    for i, (_, row, col) in enumerate(high):
        tiles[(int(row) // 512 * 512, int(col) // 512 * 512)].append(i)

    possible, max_error = [], 0.
    root = data / "dense_polar_channels" / day
    for (row, col), ids in tiles.items():
        name = f"{row}_{col}.npz"
        with np.load(r.engine.audit.ordinary(root / name), allow_pickle=False) as f:
            fields = np.stack((f["vh"], f["vv"]))
            domain = f["domain"]
            offset, core = f["offset"], f["core"]
        positions = high[ids, 1:].astype(int)
        centers = positions - offset
        if not domain[tuple(centers.T)].all():
            raise ValueError("Original high anchors are not covered by their ordinary input tiles")
        for j in range(0, len(ids), 24):
            rows = slice(j, j + 24)
            inputs = torch.from_numpy(np.stack([patch(fields, p) for p in centers[rows]]))
            values = torch.stack([net(inputs) for net in nets]).mean(0)[:, 0].numpy()
            observed = values[:, PATCH, PATCH]
            max_error = max(max_error, float(np.max(abs(observed - high[ids[rows], 0]))))
            for anchor, center, field in zip(positions[rows], centers[rows], values, strict=True):
                mask = patch(domain[None], center)[0]
                choices = marks_from_patch(field, mask, core, anchor, offset,
                                           lookup[tuple(anchor)], original, spatial, day)
                best = max(choices, key=lambda x: (x.score, *-x.secondary), default=None)
                if best:
                    possible.append(best)
    if max_error > 2e-5:
        raise ValueError(f"Local CNN did not reproduce frozen anchors, max logit error {max_error:.3g}")
    queue = sorted(possible, key=lambda p: (-p.score, *p.secondary))
    kept = []
    if queue:
        sites = np.array([p.secondary for p in queue])
        tree = cKDTree(sites)
        active = np.ones(len(queue), dtype=bool)
        for i, pair in enumerate(queue):
            if active[i]:
                kept.append(pair)
                active[tree.query_ball_point(pair.secondary, RADII[0])] = False
    return original, kept, len(high), max_error


def half_spectra(radar, raw, params, row, col, center):
    times = np.arange(center - PULSES // 2, center + PULSES // 2)
    ranges = col[:, None] + RANGE
    if times[0] < 0 or times[-1] >= len(raw):
        return None
    grid, _, _ = radar.phase_coordinates(params, times[:, None, None], row[None, :, None], ranges[None, :, :])
    lower = np.floor(grid).astype(int)
    if lower.min() < 0 or lower.max() >= 511:
        return None
    geom = params[0]
    if not (geom.valid(times[:, None, None], lower).all() and geom.valid(times[:, None, None], lower + 1).all()):
        return None
    alpha = grid - lower
    samples = raw[times[:, None, None], lower] * (1 - alpha) + raw[times[:, None, None], lower + 1] * alpha
    if not np.isfinite(samples).all() or not np.any(samples.reshape(2, -1, *samples.shape[1:]), axis=1).all():
        return None
    mid = center - .5
    _, freq, rate = radar.phase_coordinates(params, mid, row[:, None], ranges)
    time = times[:, None, None] - mid
    tracks = samples * np.exp(-2j * np.pi * time * (freq + .5 * rate * time))
    blocks = tracks.reshape(2, len(HANN), len(row), len(RANGE)) * HANN[None, :, None, None]
    return np.square(np.abs(np.fft.fft(blocks, axis=1))).mean(axis=-1)


def score_pair(spectrum, sites):
    def reading(band):
        power = 10 * np.log10(np.maximum(spectrum[:, band, :].mean(axis=1), 1e-30))
        maxima = np.column_stack((power[:, :9].argmax(1), power[:, 9:18].argmax(1) + 9))
        index = np.arange(2)[:, None]
        contrast = power[index, maxima] - power[:, -1, None]
        peaks = sites[maxima]
        centered = (np.linalg.norm(peaks - sites[[4, 13]], axis=-1) <= 1.).all()
        repeat = (np.linalg.norm(peaks[0] - peaks[1], axis=-1) <= 1.).all()
        split = (np.linalg.norm(peaks[:, 0] - peaks[:, 1], axis=-1) >= MIN_PEAK_GAP).all()
        weakest = float(contrast.min())
        positive = weakest > 0
        return weakest, bool(centered and repeat and split and positive), float(contrast[0].min()), (
            centered, repeat, split, positive)

    actual, stable, first, stages = reading(BAND)
    displaced, stable_wrong, _, wrong_stages = reading((BAND + len(HANN) // 4) % len(HANN))
    return actual, stable, first, displaced, stable_wrong, *stages, *wrong_stages


def observe(r, project, data, day, pairs):
    if not pairs:
        return np.empty((0, 13))
    sites = np.array([p.stencil() for p in pairs])
    n, w = sites.shape[:2]
    xy, lon, lat, zone = ground_positions(r, project, data, day, sites.reshape(-1, 2))
    latitude, longitude = lat.reshape(n, w), lon.reshape(n, w)
    tree = cKDTree(xy.reshape(n, w, 2)[:, -1])
    result = np.full((n, 13), np.nan)
    margin = np.full(n, -np.inf)
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    for path in sorted(BASE.source_dir(project, day).glob("*-vh-*-VD_*_rescaled.npy")):
        match = pattern.fullmatch(path.name)
        meta = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{match[7]}.xml")).getroot()
        if meta.findtext("SARData/SARProduct").split("_")[5][:8] != day:
            raise ValueError("Ordinary source does not match its acquisition date")
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        params = radar.sensor_parameters(meta, radar.SAFE[1], len(raw))
        geom = params[0]
        corners = utm(geom.longitudes, geom.latitudes, zone)
        loc = corners.mean(axis=0)
        ids = tree.query_ball_point(loc, np.linalg.norm(corners - loc, axis=1).max() + 100.)
        if not ids:
            continue
        rows, cols = radar.inverse_bilinear(geom, latitude[ids], longitude[ids])
        for idx, row, col in zip(ids, rows, cols, strict=True):
            room = float(min(np.min(row), 511 - np.max(row), np.min(col), 511 - np.max(col)))
            if room < 0 or room <= margin[idx]:
                continue
            center = int(np.rint(geom.pulse(row[-1]) + .5))
            spectrum = half_spectra(radar, raw, params, row, col, center)
            if spectrum is not None:
                result[idx] = score_pair(spectrum, sites[idx])
                margin[idx] = room
    return result


def prepare(r, project, data, day, nets):
    original, pairs, high, error = nominate(r, data, day, nets)
    values = observe(r, project, data, day, pairs[:PROBES])
    available = np.isfinite(values).all(1)
    contrasts = np.full((len(values), len(MODES)), -np.inf)
    contrasts[available, 0] = np.array([p.score for p in pairs[:len(values)]])[available]
    contrasts[available, 1] = values[available, 2]
    true = available & (values[:, 1] == 1)
    wrong = available & (values[:, 4] == 1)
    contrasts[true, 2] = values[true, 0]
    contrasts[wrong, 3] = values[wrong, 3]
    stages = ("centered_four_peaks", "both_peak_positions_repeat", "peaks_separated_each_half", "both_over_saddle")
    details = dict(original_high=high, nominate_secondary=len(pairs), probed=len(values),
                   whole_pair_physical_support=int(available.sum()), both_halves_stable=int(true.sum()),
                   shifted_band_stable=int(wrong.sum()), max_anchor_logit_error=error,
                   true_band_marginal_stages=dict(zip(stages, (values[available, 5:9] == 1).sum(0).tolist(), strict=True)),
                   shifted_band_marginal_stages=dict(zip(stages, (values[available, 9:13] == 1).sum(0).tolist(), strict=True)))
    print(day, details, flush=True)
    return DateData(original, pairs, contrasts, values, details)


def order(x):
    eligible = np.flatnonzero(np.isfinite(x))
    return eligible[np.argsort(-x[eligible], kind="stable")]


def threshold(early, column):
    cutoffs = []
    total = 0
    for frame in early.values():
        scores = frame.scores[:, column]
        eligible = order(scores)
        total += len(eligible)
        if len(eligible) > CAP:
            cutoffs.append(float(scores[eligible[CAP]]))
    return dict(active=total > 0, strictly_above=max(cutoffs) if cutoffs else None,
                eligible_july=total)


def above(scores, cut, count):
    eligible = order(scores)
    if cut is not None:
        eligible = eligible[scores[eligible] > cut]
    if len(eligible) > count:
        eligible = eligible[scores[eligible] > scores[eligible[count]]]
    return eligible


def frozen_selection(scores, lock):
    return above(scores, lock["strictly_above"], CAP) if lock["active"] else np.empty(0, dtype=int)


def add(graph, high, frame, chosen, old_hits, outside_pool):
    shifted = np.array([[high[:, 0].min() - 1. - j / max(1, len(chosen)), *frame.pairs[i].secondary]
                        for j, i in enumerate(chosen)]).reshape(-1, 3)
    reference = graph.mark(high)
    result = graph.mark(np.vstack((high, shifted)))
    assert result[:len(reference)] == reference
    additions = result[len(reference):]
    found = Counter(x[1] for x in additions)
    new_hits = {x[2] for x in additions if x[1] == "tp"}
    return dict(queries=len(chosen), added=dict(found), matches=found["tp"],
                extra=sum(found[k] for k in ("explicit_nonship", "unmatched", "duplicate")),
                matched_already_reachable_in_all_old_ranked=int(len(new_hits & old_hits)),
                matched_outside_any_old_neighborhood=int(len(new_hits & outside_pool)))


def assess(r, data, project, day, frame, locked):
    original = frame.original
    high = original[original[:, 0] >= r.CUT]
    extra = np.array([[p.score, *p.secondary] for p in frame.pairs]).reshape(-1, 3)
    combined = np.vstack((original, extra))
    if day in DATES[:2]:
        truth, grid = r.engine.references(project, data, day)
        graph, _ = r.engine.scene(combined, r.engine.sphere(combined, grid), truth)
    else:
        origin = r.engine.audit.origin(data, day, original)
        truth = r.engine.audit.references(project, data, day, origin)["full"]
        graph = r.engine.scene_for(combined, truth, origin)
    matching = lambda rows: BASE.capacity(graph, rows, np.ones(len(rows), dtype=bool))
    valid = np.flatnonzero(np.isfinite(frame.measurable).all(1))
    linked = {x[2] for x in graph.mark(original) if x[1] == "tp"}
    outside_pool = graph.ship_ids - graph.potential(graph.order[tuple(k)] for k in original[:, 1:])
    def tally(rows):
        return add(graph, high, frame, rows, linked, outside_pool)

    same = above(frame.scores[:, 2], None, CAP)
    matched = {}
    for j, mode in enumerate(MODES):
        scores = frame.scores[:, j]
        ranked = order(scores)
        if mode == "wrong_band":
            remainder = valid[~np.isin(valid, ranked)]
            wrong_values = frame.measurable[remainder, 3]
            ranked = np.r_[ranked, remainder[np.argsort(-wrong_values, kind="stable")]]
        picked = ranked[:len(same)]
        matched[mode] = tally(picked)
        if mode == "wrong_band":
            matched[mode]["filled_without_stable_shifted_peak"] = int(np.sum(~np.isfinite(scores[picked])))

    ranks = {mode: tally(frozen_selection(frame.scores[:, j], locked[mode]))
             for j, mode in enumerate(MODES)}
    original_roles = Counter(row[1] for row in graph.mark(high))
    return dict(
        frozen=ranks, equal_window_count=matched, original_roles=dict(original_roles),
        all_supported_query_diagnostic=tally(valid),
        preset_physical_rule_diagnostic={mode: tally(above(frame.scores[:, j], None, CAP))
                                        for j, mode in ((2, "both_halves"), (3, "wrong_band"))},
        geometry=dict(original=matching(original), all_second_peaks=matching(np.vstack((original, extra))),
                      measured_second_peaks=matching(np.vstack((original, extra[valid]))),
                      true_stable_second_peaks=matching(np.vstack((original, extra[order(frame.scores[:, 2])]))),
                      ship_references_outside_old_graph=int(len(outside_pool)),
                      outside_old_graph_touched_by_any_secondary=int(len(outside_pool & graph.potential(
                          graph.order[tuple(k)] for k in extra[:, 1:]))),
                      unmatched_after_whole_old_rank=int(len(graph.ship_ids - linked))),
        **frame.diagnostics,
    )


def emit(path, content, verify):
    payload = (json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if verify:
        if payload != path.read_bytes():
            raise ValueError(f"Rebuilt aggregate differs from {path.name}")
    else:
        path.write_bytes(payload)
    return sha256(payload).hexdigest()


def run(project, data, verify):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    nets = models(r, project, data)
    early = {d: prepare(r, project, data, d, nets) for d in DATES[:2]}
    cut = {mode: threshold(early, j) for j, mode in enumerate(MODES)}
    lock = dict(admission=cut, early={d: f.diagnostics for d, f in early.items()},
                accepted_early={d: {key: len(frozen_selection(frame.scores[:, j], cut[key]))
                                    for j, key in enumerate(MODES)} for d, frame in early.items()},
                protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                late_reference_before_lock=False, formal_confirmation_scored=False)
    lock_id = emit(HERE / "lock.json", lock, verify)
    early_roles = {d: assess(r, data, project, d, early[d], cut) for d in DATES[:2]}
    result = {d: assess(r, data, project, d, prepare(r, project, data, d, nets), cut) for d in DATES[2:]}
    if sum(v["original_roles"]["tp"] for v in result.values()) != 136:
        raise ValueError("Known original recapture did not reproduce")
    result_id = emit(HERE / "results.json", dict(by_day=result, july_roles_after_freeze=early_roles,
                        scope_km2=3207.8956, lock_sha256=lock_id,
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
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.project, args.data, args.verify)
