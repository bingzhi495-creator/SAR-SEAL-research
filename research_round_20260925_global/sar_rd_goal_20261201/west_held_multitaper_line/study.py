"""Evaluate held-out multitaper lines on true five-column Sentinel-1 VH windows."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.signal.windows import dpss

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COMPACT = PUBLIC / "west_parent_range_compactness"
UPSTREAM = PUBLIC / "west_existing_gate_stack"
PARENT = PUBLIC / "west_short_vh_parent_support"
COMMON = PUBLIC / "west_native_pulse_influence"
ARMS = ("line", "orthogonal", "power")
WIDTHS = (64, 32)
LIMITS = (-6, -3, 0, 3, 6)
FILES = ("lock.json", "results.json")
FFT = 128


@lru_cache
def templates(half):
    windows = dpss(half, 2.0, Kmax=3, sym=True, norm=2)
    u = windows.sum(axis=1)
    u = u / np.linalg.norm(u)
    shifted = np.roll(u, 1)
    v = shifted - (shifted @ u) * u
    v = v / np.linalg.norm(v)
    return windows, np.stack((u, v))


def line_views(raw):
    observed = np.asarray(raw, dtype=np.complex128)
    size, width, columns = observed.shape
    if width not in WIDTHS or columns != 5 or not np.isfinite(observed).all():
        raise ValueError("Expected a true 5-column window of 32 or 64 pulses")
    half = width // 2
    blocks = observed.reshape(size, 2, half, 5)
    power = abs(np.fft.fft(blocks[:, :, :, 1:4] * np.hanning(half)[None, None, :, None],
                          n=FFT, axis=2)) ** 2
    freq = np.argmax(power.sum(axis=3), axis=2)
    shifts = np.exp(-2j * np.pi * freq[:, ::-1, None] * np.arange(half)[None, None, :] / FFT)
    windows, directions = templates(half)
    signal = blocks[:, :, :, [0, 2, 4]]
    projected = np.einsum("nhtp,nht,kt->nhkp", signal, shifts, windows, optimize=False)
    energy = (abs(projected) ** 2).sum(axis=2)
    good = (energy > 0).all(axis=(1, 2))
    shares = abs(np.einsum("qk,nhkp->nhqp", directions, projected[good], optimize=False)) ** 2
    shares /= energy[good, :, None, :]
    shares = np.maximum(shares, 1e-6)
    selected = energy[good]
    floor = selected.mean(axis=2) * 1e-12

    def ratio(x, scale):
        center = np.maximum(x[..., 1], scale)
        outer = np.maximum((x[..., 0] + x[..., 2]) / 2, scale)
        return 10 * np.log10(center / outer)

    output = np.full((size, len(ARMS)), np.nan)
    output[good] = np.column_stack((ratio(shares, 1e-6).min(axis=1),
                                    ratio(selected, floor).min(axis=1)))
    return output


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(parent, compact, reader, radar, project, data, day, calls):
    def compute(x):
        value = line_views(x)
        # Preserve existing input support before deciding whether a score is usable.
        return np.where(np.isfinite(value), value, np.finfo(np.float64).max)

    impl = compact["measure"]
    with patch.dict(impl.__globals__, {"contrast": compute, "N": WIDTHS, "ARMS": ARMS}):
        values = impl(reader, parent["parent_sample"], radar, project, data, day, calls)
    real = np.isfinite(values).all(axis=2)
    values[values == np.finfo(np.float64).max] = np.nan
    valid = np.isfinite(values).all(axis=2)
    best = values[np.arange(len(values)), valid.argmax(axis=1)]
    return best, real, valid


def snapshot(api, marks, cut, n, area, base_identity):
    point = api.earlier_score.snapshot(api.rank_inputs(marks), cut, n, area)
    ids = {d: {m[2] for m in rows if m[1] == "tp"} for d, rows in marks.items()}
    identity = {d: dict(lost=len(base_identity[d] - ids[d]), gained=len(ids[d] - base_identity[d])) for d in ids}
    return dict(point=point, identity=identity)


def run(project, data, output):
    upstream = runpy.run_path(str(UPSTREAM / "study.py"))
    shared = runpy.run_path(str(COMMON / "study.py"))
    parent = runpy.run_path(str(PARENT / "study.py"))
    compact = runpy.run_path(str(COMPACT / "study.py"))

    def observer(phase, r, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        previous = read(COMPACT / FILES[not early])
        cut = cuts["stacked"]
        measured, initial, details = {}, {}, {}
        for day, (graph, scores, masks) in frames.items():
            all_calls = scores["stacked"]
            high = all_calls[(all_calls[:, 0] >= cut) & ~masks["either"]]
            values, true_support, finite_score = measure(parent, compact, shared["reader"](),
                                                         r, project, data, day, high)
            initial[day] = graph.mark(high)
            by_id = {m[3]: m[1] for m in initial[day]}
            roles = np.asarray([by_id[graph.order[tuple(row[1:])]] for row in high])
            known = np.isin(roles, ["tp", "explicit_nonship"])
            report = {}
            for j, width in enumerate(WIDTHS):
                support = true_support[:, j] & ~true_support[:, :j].any(axis=1)
                expect = previous["support"][day][str(width)]["by_role"]
                actual = dict(Counter(roles[support].tolist()))
                if actual != expect:
                    raise ValueError("Inherited physical five-column support changed")
                chosen = finite_score[:, j] & ~finite_score[:, :j].any(axis=1)
                compare = chosen & known
                report[str(width)] = dict(physical=actual, valid=dict(Counter(roles[chosen].tolist())),
                                          auroc={arm: shared["auc"](values[compare, i],
                                                                     roles[compare] == "tp")
                                                 for i, arm in enumerate(ARMS)})
            details[day] = dict(total=len(high), windows=report, valid_total=int(finite_score.any(axis=1).sum()))
            measured[day] = graph, high, values
            print(phase, day, len(high), details[day]["valid_total"], flush=True)

        api = r.engine
        base_ids = {d: {m[2] for m in rows if m[1] == "tp"} for d, rows in initial.items()}
        base = snapshot(api, initial, cut, n, area, base_ids)
        assembled = previous["baseline"]
        if base["point"] != assembled["point"]:
            raise ValueError("Inherited pure RD operating point differs")
        options = {}
        for i, arm in enumerate(ARMS):
            options[arm] = {}
            for limit in LIMITS:
                keep = {day: g.mark(rows[~(values[:, i] < limit)])
                        for day, (g, rows, values) in measured.items()}
                options[arm][str(limit)] = snapshot(api, keep, cut, n, area, base_ids)

        if early:
            selection = {}
            for arm in ARMS:
                eligible = [val for val in LIMITS
                            if options[arm][str(val)]["point"]["fp"] < base["point"]["fp"]
                            and not any(x["lost"] for x in options[arm][str(val)]["identity"].values())]
                selection[arm] = min(eligible, key=lambda p: (options[arm][str(p)]["point"]["fp"], p),
                                     default=None)
            link = {}
        else:
            lock = output / FILES[0]
            selection = read(lock)["selection"]
            link = dict(lock_sha256=digest(lock))
        effective = {arm: options[arm][str(val)] if val is not None else base for arm, val in selection.items()}
        api.save(output / FILES[not early], dict(base=base, options=options, selection=selection,
                 effective=effective, by_day=details, protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                 upstream_sha256=digest(COMPACT / FILES[not early]), formal_confirmation_scored=False, **link))
        print(phase, selection, {a: (b["point"]["tp"], b["point"]["fp"]) for a, b in effective.items()}, flush=True)

    with TemporaryDirectory(prefix="west_held_line_source_", dir=data) as tmp:
        upstream["run"](project, data, Path(tmp), observer=observer)
        for name in FILES:
            if (Path(tmp) / name).read_bytes() != (UPSTREAM / name).read_bytes():
                raise ValueError("Original pure RD upstream digest changed: " + name)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("project", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise ValueError("Check original multifilter receipts")
    with TemporaryDirectory(prefix="west_held_line_", dir=args.data) as tmp:
        output = Path(tmp)
        run(args.project, args.data, output)
        for name in FILES:
            if args.verify:
                if (output / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError("Independent spectral-line score replay changed: " + name)
            else:
                (output / name).replace(HERE / name)
        if args.verify:
            receipt = dict(byte_exact={f: digest(HERE / f) for f in FILES}, formal_confirmation_scored=False)
            (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
