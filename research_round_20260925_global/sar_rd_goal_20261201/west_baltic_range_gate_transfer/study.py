"""Replay the fixed Baltic local slant-range peak test on ordinary West RD."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PULSES = 64
RANGE = np.arange(-117, 118)
SEARCH = len(RANGE)//2 + np.arange(-8, 9)
CONTEXT = np.r_[np.arange(-59, -11), np.arange(12, 60)]
NEIGHBOR = np.arange(-1, 2)
GUARDS = np.array([0, -48, -24, 24, 48])
FLOOR = 10**.8
BANDS = ("VV", "VH")
ARMS = ("fixed", "level", "shift_minus", "shift_plus")
OUTPUTS = ("lock.json", "results.json")


def ratios(power, i, f, g):
    den = np.partition(power[i[..., None], f[..., None], g[..., None]+CONTEXT],
                       71, axis=-1)[..., 71]
    return np.divide(power[i, f, g], den, out=np.full(den.shape, np.nan), where=den>0)


def gate_readout(power):
    batch = len(power)
    assert power.shape == (batch, PULSES, len(RANGE))
    i = np.arange(batch)
    f = np.arange(PULSES)
    base = ratios(power, i[:, None, None], f[None, :, None], SEARCH[None, None, :])
    base_good = np.isfinite(base).all((1, 2))
    peak = np.argmax(np.where(np.isfinite(base), base, -np.inf).reshape(batch, -1), axis=1)
    anchor_f, anchor_g = np.divmod(peak, len(SEARCH))
    offsets = np.array([0, -16, 16])
    neighborhood_f = (anchor_f[:, None, None, None, None]
                      + offsets[None, :, None, None, None]
                      + NEIGHBOR[None, None, :, None, None]) % PULSES
    neighborhood_g = (SEARCH[anchor_g, None, None, None, None]
                      + GUARDS[None, None, None, :, None]
                      + NEIGHBOR[None, None, None, None, :])
    marks = ratios(power, i[:, None, None, None, None], neighborhood_f, neighborhood_g)
    good = base_good & np.isfinite(marks).all((1, 2, 3, 4))
    maxima = marks.max((2, 4))
    level = maxima[:, :, 0] >= FLOOR
    fixed = level & (maxima[:, :, 0] > maxima[:, :, 1:].max(2))
    out = np.zeros((batch, 4), dtype=bool)
    out[good] = np.column_stack((fixed[:, 0], level[:, 0], fixed[:, 1:]))[good]
    if not good.all():
        out = out.astype(float)
        out[~good] = np.nan
    return out


def take(raw, parameters, coordinates, radar):
    center, row, col = coordinates.T
    ranges = col[:, None]+RANGE
    pulse = center.astype(int)[:, None]+np.arange(-PULSES//2, PULSES//2)
    actual, _, _ = radar.phase_coordinates(
        parameters, pulse[:, :, None], row[:, None, None], ranges[:, None, :])
    good = ((pulse[:, 0] >= 0) & (pulse[:, -1] < len(raw))
            & np.all(np.isfinite(actual) & (actual>=0) & (actual<raw.shape[1]-1), axis=(1, 2)))
    out = np.full((len(center), len(ARMS)), np.nan)
    if not good.any():
        return out
    t, loc = pulse[good, :, None], actual[good]
    left = loc.astype(int)
    geometry = parameters[0]
    valid = np.all(geometry.valid(t, left) & geometry.valid(t, left+1), axis=(1, 2))
    idx = np.flatnonzero(good)[valid]
    if not len(idx):
        return out
    t, loc, left = t[valid], loc[valid], left[valid]
    mix = loc-left
    samples = (1.-mix)*raw[t, left]+mix*raw[t, left+1]
    midpoint = center[idx]-.5
    _, f, k = radar.phase_coordinates(parameters, midpoint[:, None], row[idx, None], ranges[idx])
    lag = t-midpoint[:, None, None]
    phase = lag*(f[:, None, :]+.5*k[:, None, :]*lag)
    aligned = samples*np.exp(-2j*np.pi*phase)
    power = np.abs(np.fft.fft(aligned*np.hanning(PULSES)[None, :, None], axis=1))**2
    out[idx] = gate_readout(power)
    return out


def measure(r, day, candidates):
    values = np.full((len(candidates), len(BANDS), len(ARMS)), np.nan)
    if not len(candidates) or day == r.wind["EARLY"][0]:
        return values
    n = r.native
    files, _ = n.radar.raw_paths(day)
    locations, parameters = n.choose_crops(day, candidates[:, 1:].astype(int), files)
    groups = defaultdict(list)
    for i, (key, pos, _) in locations.items():
        groups[key].append((i, pos))
    for key, rows in groups.items():
        _, _, vv, vh, _ = files[key]
        raw = [np.load(path, mmap_mode="r", allow_pickle=False) for path in (vv, vh)]
        for start in range(0, len(rows), 8):
            indices, coords = map(np.asarray, zip(*rows[start:start+8]))
            for j, (matrix, model) in enumerate(zip(raw, parameters[key], strict=True)):
                values[indices, j] = take(matrix, model, coords, n.radar)
    values[~np.isfinite(values).all((1, 2))] = np.nan
    return values


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mark(view, j=None, k=None):
    return {day: graph.mark(high if j is None else high[
        (~np.isfinite(values[:, j, k])) | (values[:, j, k] >= .5)])
        for day, (graph, high, values) in view.items()}


def score(r, cfar, markings, initial, cut, n, area):
    rows = r.engine.rank_inputs(markings)
    scorer = r.engine.earlier_score
    result = {"point": scorer.snapshot(rows, cut, n, area)}
    result["by_day"] = {}
    for day, current in markings.items():
        before = {m[2] for m in initial[day] if m[1] == "tp"}
        after = {m[2] for m in current if m[1] == "tp"}
        result["by_day"][day] = {"lost": len(before-after), "gained": len(after-before)}
    if n == 165:
        _, at = cfar.prefix_metrics(rows, (4*n+4)//5)
        result["same132_within_high"] = scorer.snapshot(rows, at, n, area)
        limit = scorer.summarize(rows, n, area)
        result["strict_budget_within_high"] = scorer.snapshot(rows, limit["area_precision90"], n, area)
    return result


def observe(folder, phase, r, cfar, frames, cuts, n, area):
    cut = cuts["stacked"]
    view, support = {}, {}
    for day, (graph, scores, masks) in frames.items():
        values = scores["stacked"]
        high = values[(~masks["either"]) & (values[:, 0] >= cut)]
        observed = measure(r, day, high)
        view[day] = graph, high, observed
        has = np.isfinite(observed).all((1, 2))
        ids = [graph.order[tuple(row[1:])] for row in high[has]]
        by_id = {m[3]: m[1] for m in graph.mark(high)}
        support[day] = {"high": len(high), "common": int(has.sum()),
                        "common_roles": dict(Counter(by_id[i] for i in ids))}
        print(phase, day, support[day], flush=True)
    initial = mark(view)
    before = score(r, cfar, initial, initial, cut, n, area)
    arms = {band: {arm: score(r, cfar, mark(view, j, k), initial, cut, n, area)
                   for k, arm in enumerate(ARMS)} for j, band in enumerate(BANDS)}
    payload = dict(baseline=before, variants=arms, support=support,
                   registered_references=n, area_km2=area,
                   protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                   official_confirmation_scored=False)
    if phase == "calibration":
        old = read(PUBLIC/"west_existing_gate_stack"/"lock.json")["bases"]["stacked"]
        assert before["point"] == old["variants"]["either"]["point"]
        activate = {}
        for band in BANDS:
            amended = arms[band]["fixed"]
            activate[band] = (amended["point"]["fp"] < before["point"]["fp"]
                              and not any(x["lost"] for x in amended["by_day"].values()))
        payload.update(activate=activate, late_opened_before_lock=False)
        r.engine.save(folder/"lock.json", payload)
    else:
        old = read(PUBLIC/"west_existing_gate_stack"/"results.json")["views"]["stacked"]
        assert before["point"] == old["variants"]["either"]["point"]
        lock = folder/"lock.json"
        payload.update(lock_sha256=digest(lock), protected={
            band: arms[band]["fixed"] if armed else before
            for band, armed in read(lock)["activate"].items()})
        r.engine.save(folder/"results.json", payload)
    print(phase, {band: {arm: (v["point"]["tp"], v["point"]["fp"]) for arm, v in arms[band].items()}
                  for band in BANDS}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any((HERE/n).exists() != args.verify for n in OUTPUTS):
        raise FileExistsError("Check ordinary evidence files")
    base = PUBLIC/"west_existing_gate_stack"
    runner = runpy.run_path(str(base/"study.py"))["run"]
    with TemporaryDirectory(prefix="range_gate_transfer_", dir=args.data) as temp:
        scratch = Path(temp)
        runner(args.project, args.data, scratch,
               observer=lambda *v: observe(scratch, *v))
        for name in OUTPUTS:
            path = scratch/name
            if args.verify:
                assert path.read_bytes() == (HERE/name).read_bytes(), name
            else:
                path.replace(HERE/name)
        if args.verify:
            checked = dict(byte_exact={n: digest(scratch/n) for n in OUTPUTS},
                           official_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(checked, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
