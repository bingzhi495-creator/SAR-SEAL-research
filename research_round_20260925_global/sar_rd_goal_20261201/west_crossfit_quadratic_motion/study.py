"""Two-fold pulse-held-out comparison of residual phase models on West RD."""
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
PULSES = 256
BLOCK = 64
FFT = 512
RANGE = np.arange(-6, 7)
BANDS = ("VV", "VH")
FAMILY = ("stationary_only", "quadratic_protected", "cubic_protected")
THRESHOLD = ((.25, 1/256), (.25, 2/256), (.50, 1/256), (.50, 2/256))
NAMES = ("lock.json", "results.json")
TIME = np.arange(PULSES)
FOLD = np.arange(PULSES)//BLOCK % 2
WEIGHT = np.tile(np.hanning(BLOCK), PULSES//BLOCK)


def canonical_phases():
    t = (TIME-(PULSES-1)/2)/((PULSES-1)/2)
    grid = np.r_[[-2., -1., -.5, -.25], [.25, .5, 1., 2.]]
    return tuple(np.exp(-2j*np.pi*v[:, None]*t[None, :]**degree)
                 for v, degree in ((np.zeros(1), 1), (grid, 2), (grid, 3)))


def train_and_predict(x, phase, used):
    """Select one model/range/frequency from the fitting pulses; predict only that point."""
    size = len(x)
    weight = np.where(FOLD == used, WEIGHT, 0.)
    unused = np.where(FOLD != used, WEIGHT, 0.)
    wave = x[:, None, :, :]*phase[None, :, :, None]
    train = np.fft.fft(wave*weight[None, None, :, None], n=FFT, axis=2)
    norm = weight.sum()*np.einsum("t,btr->br", weight, abs(x)**2).max(1)
    power = np.divide(abs(train)**2, norm[:, None, None, None],
                      out=np.zeros(train.shape), where=(norm[:, None, None, None] > 0))
    fit = power.reshape(size, -1).argmax(1)
    model, freq, slant = np.unravel_index(fit, power.shape[1:])
    idx = np.arange(size)
    wave = wave[idx, model, :, slant]
    carrier = np.exp(-2j*np.pi*freq[:, None]*TIME[None, :]/FFT)
    held_norm = unused.sum()*np.einsum("t,bt->b", unused, abs(x[idx, :, slant])**2)
    held = np.divide(abs(np.sum(wave*carrier*unused, axis=1))**2, held_norm,
                     out=np.zeros(size), where=held_norm > 0)
    return np.column_stack((held, np.minimum(freq, FFT-freq)/FFT, slant))


def readout(x, phases):
    assert x.shape[1:] == (PULSES, len(RANGE))
    values = np.stack([np.stack([train_and_predict(x, phase, side)
                                for side in range(2)], axis=2)
                       for phase in phases], axis=1)
    return np.column_stack((values[:, :, 0, :].mean(2),
                           values[:, 0, 1, :].max(1),
                           abs(values[:, 0, 2, 0]-values[:, 0, 2, 1])))


def take(raw, parameters, coords, radar, phases):
    center, row, col = coords.T
    pulse = center.astype(int)[:, None] + (TIME-PULSES//2)
    rg = col[:, None]+RANGE
    obs, _, _ = radar.phase_coordinates(parameters, pulse[:, :, None],
                                         row[:, None, None], rg[:, None, :])
    good = ((pulse[:, 0] >= 0) & (pulse[:, -1] < len(raw))
            & np.all(np.isfinite(obs) & (obs >= 0) & (obs < raw.shape[1]-1), axis=(1, 2)))
    out = np.full((len(coords), 5), np.nan)
    if not good.any():
        return out
    t, native = pulse[good, :, None], obs[good]
    left = native.astype(int)
    geom = parameters[0]
    observed = geom.valid(t, left) & geom.valid(t, left+1)
    valid = observed.all((1, 2))
    use = np.flatnonzero(good)[valid]
    if len(use) == 0:
        return out
    t, native, left = t[valid], native[valid], left[valid]
    x = raw[t, left]*(1+left-native)+raw[t, left+1]*(native-left)
    mid = center[use]-.5
    lag = t-mid[:, None, None]
    _, f, k = radar.phase_coordinates(parameters, mid[:, None], row[use, None], rg[use])
    corrected = x*np.exp(-2j*np.pi*lag*(f[:, None, :]+.5*k[:, None, :]*lag))
    finite = np.isfinite(corrected).all((1, 2))
    if finite.any():
        out[use[finite]] = readout(corrected[finite], phases)
    return out


def measure(r, day, proposals, phases):
    arr = np.full((len(proposals), len(BANDS), 5), np.nan)
    if day == r.wind["EARLY"][0] or not len(proposals):
        return arr
    n = r.native
    files, _ = n.radar.raw_paths(day)
    locations, parameters = n.choose_crops(day, proposals[:, 1:].astype(int), files)
    groups = defaultdict(list)
    for index, (key, loc, _) in locations.items():
        groups[key].append((index, loc))
    for key, rows in groups.items():
        _, _, vv, vh, _ = files[key]
        raw = [np.load(path, mmap_mode="r", allow_pickle=False) for path in (vv, vh)]
        for start in range(0, len(rows), 12):
            ids, coords = map(np.asarray, zip(*rows[start:start+12]))
            for j, (matrix, model) in enumerate(zip(raw, parameters[key], strict=True)):
                arr[ids, j] = take(matrix, model, coords, n.radar, phases)
    arr[~np.isfinite(arr).all((1, 2))] = np.nan
    return arr


def reject(x, method, option):
    if option is None:
        return np.zeros(len(x), dtype=bool)
    coherent, max_freq = THRESHOLD[option]
    stat, true, wrong, freq, slant = x.T
    gate = (stat >= coherent) & (freq <= max_freq) & (slant <= 1)
    if method != 0:
        moved = (true if method == 1 else wrong) > stat+.10
        gate &= ~moved
    return gate


def marks(views, j=0, method=0, k=None):
    return {day: graph.mark(high[~reject(x[:, j], method, k)])
            for day, (graph, high, x) in views.items()}


def score(r, cfar, marked, before, cut, n, area):
    rows = r.engine.rank_inputs(marked)
    engine = r.engine.earlier_score
    output = {"point": engine.snapshot(rows, cut, n, area)}
    output["lost"] = {}
    for day, previous in before.items():
        ids = {m[2] for m in previous if m[1] == "tp"}
        after = {m[2] for m in marked[day] if m[1] == "tp"}
        output["lost"][day] = len(ids-after)
    if n == 165:
        _, at = cfar.prefix_metrics(rows, (4*n+4)//5)
        output["same132"] = engine.snapshot(rows, at, n, area)
        last = engine.summarize(rows, n, area)["area_precision90"]
        output["area_precision90"] = engine.snapshot(rows, last, n, area)
    return output


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def roles(graph, high, x):
    marks = {m[3]: m[1] for m in graph.mark(high)}
    observed = np.isfinite(x).all((1, 2))
    ids = [graph.order[tuple(t[1:])] for t in high[observed]]
    role = np.array([marks[i] for i in ids])
    readouts = {}
    for j, band in enumerate(BANDS):
        arms = {}
        for value in ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored"):
            v = x[observed, j][role == value]
            if len(v):
                arms[value] = {
                    "n": len(v),
                    "static_held_q25_q50_q75": np.quantile(v[:, 0], [.25, .5, .75]).tolist(),
                    "quadratic_protects": int(np.sum(v[:, 1] > v[:, 0]+.10)),
                    "cubic_protects": int(np.sum(v[:, 2] > v[:, 0]+.10)),
                    "static_nearzero_two_folds": int(np.sum((v[:, 3] <= 2/256) & (v[:, 4] <= 1))),
                }
        readouts[band] = arms
    return dict(high=len(high), common=int(observed.sum()),
                common_roles=dict(Counter(role.tolist())), bands=readouts)


def observe(folder, phases, period, r, cfar, frames, cuts, n, area):
    views, support = {}, {}
    cut = cuts["stacked"]
    for day, (graph, scores, masks) in frames.items():
        stacked = scores["stacked"]
        high = stacked[(stacked[:, 0] >= cut) & ~masks["either"]]
        x = measure(r, day, high, phases)
        views[day] = (graph, high, x)
        support[day] = roles(graph, high, x)
        print(period, day, support[day]["common"], "/", len(high), flush=True)
    baseline = marks(views)
    original = score(r, cfar, baseline, baseline, cut, n, area)
    diagnostics = {band: {
        name: [score(r, cfar, marks(views, j, m, k), baseline, cut, n, area)
               for k in range(len(THRESHOLD))]
        for m, name in enumerate(FAMILY)} for j, band in enumerate(BANDS)}
    pre = period == "calibration"
    old = read(PUBLIC/"west_existing_gate_stack"/NAMES[not pre])
    stage = "bases" if pre else "views"
    assert original["point"] == old[stage]["stacked"]["variants"]["either"]["point"]
    payload = dict(baseline=original, support=support, thresholds=THRESHOLD,
                   verified_references=n, area_km2=area, diagnostics=diagnostics,
                   protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                   official_confirmation_scored=False)
    lock = folder/NAMES[0]
    if pre:
        def choose(matches):
            candidates = [(o["point"]["fp"], o["point"]["breakdown"].get("unmatched", 0), k)
                          for k, o in enumerate(matches)
                          if not any(o["lost"].values()) and o["point"]["fp"] < original["point"]["fp"]]
            return min(candidates)[-1] if candidates else None
        selected = {b: {method: choose(o) for method, o in band.items()}
                    for b, band in diagnostics.items()}
        payload.update(selected=selected, late_opened_before_lock=False)
        r.engine.save(lock, payload)
        print("Locked", selected, flush=True)
    else:
        selected = read(lock)["selected"]
        frozen = {b: {method: original if k is None else diagnostics[b][method][k]
                      for method, k in band.items()} for b, band in selected.items()}
        payload.update(frozen=frozen, lock_sha256=digest(lock))
        r.engine.save(folder/NAMES[1], payload)
        print("Frozen", {b: {m: (o["point"]["tp"], o["point"]["fp"]) for m, o in v.items()}
                         for b, v in frozen.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE/n).exists() != args.verify for n in NAMES):
        raise FileExistsError("Check ordinary aggregate outputs")
    phases = canonical_phases()
    runner = runpy.run_path(str(PUBLIC/"west_existing_gate_stack"/"study.py"))["run"]
    with TemporaryDirectory(prefix="west_crossfit_quadratic_", dir=args.data) as tmp:
        scratch = Path(tmp)
        runner(args.project, args.data, scratch, observer=lambda *a: observe(scratch, phases, *a))
        for n in NAMES:
            path = scratch/n
            if args.verify:
                assert path.read_bytes() == (HERE/n).read_bytes(), n
            else:
                path.replace(HERE/n)
        if args.verify:
            obj = dict(byte_exact={n: digest(scratch/n) for n in NAMES},
                       official_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(obj, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

