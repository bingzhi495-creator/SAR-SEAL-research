"""Matched robust complex-center estimates on measured adaptive native RD windows."""

import argparse
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "west_retained_alarm_audit"
ARMS = ("mean", "magnitude_clip", "complex_huber")
LIMITS = (-12., -9., -6., -3., 0., 3., 6., 9.)
MATCHED = (-6., -3., 0.)
ACTIVE_ARMS = None
EXTRA_REPORT = None
COLUMNS = np.r_[15:18, 0:5, 28:33]
STEPS = 6


def locations(x):
    mean = x.mean(axis=1)
    amplitude = np.abs(x)
    tiny = np.finfo(float).tiny
    clip_level = 2 * np.median(amplitude, axis=1, keepdims=True)
    clipped = (x * np.minimum(1, clip_level / np.maximum(amplitude, tiny))).mean(axis=1)
    threshold = 1.5 * np.median(np.abs(x - mean[:, None]), axis=1)
    solution = mean.copy()
    for _ in range(STEPS):
        residual = np.abs(x - solution[:, None])
        weight = np.minimum(1, threshold[:, None] / np.maximum(residual, tiny))
        weight[residual == 0] = 1
        total = weight.sum(axis=1)
        solution = np.divide((weight * x).sum(axis=1), total, out=solution.copy(), where=total > 0)
    return np.stack((mean, clipped, solution), axis=1)


def measure(wave, *unused):
    if not len(wave):
        return np.empty((0, len(ARMS)), dtype=float)
    wave = np.asarray(wave, dtype=np.complex128)
    count = wave.shape[1]
    taper = np.hanning(count)[None, :, None]
    anchor = np.fft.fft(wave[..., (13, 19)] * taper, n=128, axis=1)
    frequency = (abs(anchor) ** 2).sum(axis=2).argmax(axis=1)
    phase = np.exp(-2j * np.pi * frequency[:, None] * np.arange(count) / 128)
    demod = wave[..., COLUMNS] * phase[..., None]
    power = abs(locations(demod)) ** 2
    floor = np.maximum((abs(wave) ** 2).mean(axis=(1, 2)) * 1e-12, np.finfo(float).tiny)
    target = np.maximum(power[..., :3].mean(axis=2), floor[:, None])
    guard = np.maximum(np.median(power[..., 3:], axis=2), floor[:, None])
    return 10 * (np.log10(guard) - np.log10(target))


def run(project, data, output):
    audit = SimpleNamespace(**runpy.run_path(str(AUDIT / "study.py")))
    root = audit.ROOT
    quarter = audit.load(audit.QUARTER / "study.py")
    parent = audit.load(audit.PARENT / "study.py")
    base = audit.load(quarter.BASE / "study.py")
    long = audit.load(root / "west_long_aperture_physical_guard" / "study.py")
    reader = base.load("west_native_pulse_influence/study.py").reader()
    support = base.load("west_short_vh_parent_support/study.py")
    old_width = len(quarter.ARMS)
    extra = parent.EXTRA_WIDTH

    def expanded_load(relative):
        module = base.load(relative)
        if relative == "west_native_slant_crosslook_gate/study.py":
            original = module.clusters

            def clusters(*args, **kwargs):
                value = original(*args, **kwargs)
                value.values = np.pad(value.values, ((0, 0), (0, extra)), constant_values=np.nan)
                return value

            module.clusters = clusters
        return module

    def expanded_measure(samples):
        original = quarter.measure(samples)
        energy = (abs(np.asarray(samples, dtype=np.complex128)) ** 2).reshape(-1, 4, 16, 17).sum(axis=2)
        flanks = parent.flank_support(energy)
        flanks[~np.isfinite(original[:, 0])] = np.nan
        return np.column_stack((original, flanks))

    def run_path(path, *args, **kwargs):
        namespace = runpy.run_path(path, *args, **kwargs)
        if Path(path) == quarter.BASE / "study.py":
            namespace["load"] = expanded_load
        return namespace

    def intercept(core, rank, state, reference, cut, count, area, arm=None, threshold=None, equal=False):
        ancestor = quarter.score(core, rank, state, reference, cut, count, area, arm, threshold, equal)
        if arm is not None:
            return ancestor
        development = count != 165
        filename = audit.FILES[not development]
        original = audit.read(audit.PARENT / filename)
        if original["selected"]["right_earlier"] != "1.0" or original["original"] != ancestor:
            raise ValueError("Original lag-gate receipt changed")
        retained, marks, read_support = {}, {}, {}
        for day, (graph, calls, values) in state.items():
            if values.shape[1] == old_width:
                values = np.pad(values, ((0, 0), (0, extra)), constant_values=np.nan)
            kept = ~parent.rejection(values, "right_earlier", 1.)
            calls = calls[kept]
            marks[day] = graph.mark(calls)
            with patch.dict(long.measured.__globals__, {"features": measure, "ARMS": ARMS}):
                levels, _ = long.measured(reader, support.parent_sample, rank, project, data, day, calls)
            available = np.isfinite(levels).all(axis=2)
            selected = levels[np.arange(len(levels)), available.argmax(axis=1)]
            best_length = np.where(available.any(axis=1), np.asarray(long.LENGTHS)[available.argmax(axis=1)], 0)
            categories = core.role_array(graph, calls)
            read_support[day] = {n: audit.count(categories[best_length == n]) for n in (*long.LENGTHS, 0)}
            retained[day] = (graph, calls, selected)

        known_support = audit.read(AUDIT / filename)["waveform_support"]
        if any({str(n): detail for n, detail in counts.items()} != known_support[day]["longest33"]
               for day, counts in read_support.items()):
            raise ValueError("Actual aperture support no longer matches the audit")

        def point(method=None, gate=None, same_count=False):
            # The original judge uses the first column as the matched deletion quota.
            if same_count:
                order = (2, 0, 1, *range(3, len(ARMS)))
                reordered = {d: (g, rows, score[:, order]) for d, (g, rows, score) in retained.items()}
                with patch.dict(quarter.score.__globals__, {"ARMS": tuple(ARMS[index] for index in order)}):
                    return quarter.score(core, rank, reordered, marks, cut, count, area, method, gate, True)
            with patch.dict(quarter.score.__globals__, {"ARMS": ARMS}):
                return quarter.score(core, rank, retained, marks, cut, count, area, method, gate)

        baseline = point()
        if baseline["point"] != original["final"]["right_earlier"]["point"]:
            raise ValueError("Original retained point differs")
        active_arms = ARMS if ACTIVE_ARMS is None else ACTIVE_ARMS
        trials = {a: {str(-t): point(a, -t) for t in LIMITS} for a in active_arms}
        lock = output / audit.FILES[0]
        if development:
            chosen = parent.calibrate(trials, baseline)
            report = {"late_read_before_lock": False}
        else:
            chosen = audit.read(lock)["selected"]
            report = {"lock_sha256": audit.digest(lock), "matched_deletion": {
                str(t): {a: point(a, -t, True) for a in active_arms} for t in MATCHED
            }}
        final = {a: baseline if k is None else trials[a][k] for a, k in chosen.items()}
        report.update(baseline=baseline, selected=chosen, final=final, trials=trials,
                      aperture_support=read_support, formal_confirmation_scored=False,
                      optimization_updates=0, protocol_sha256=audit.digest(HERE / "PROTOCOL_ZH.md"))
        if EXTRA_REPORT is not None:
            report["additional"] = EXTRA_REPORT(dict(core=core, rank=rank, retained=retained,
                                                      marks=marks, cut=cut, count=count, area=area,
                                                      selected=chosen, filename=filename, read=audit.read))
        rank.engine.save(output / filename, report)
        print(filename, chosen, {a: (x["point"]["tp"], x["point"]["fp"]) for a, x in final.items()}, flush=True)
        return ancestor

    with TemporaryDirectory(prefix="west_adaptive_complex_parent_", dir=output) as folder:
        stage = Path(folder)
        with patch.dict(quarter.run.__globals__, dict(runpy=SimpleNamespace(run_path=run_path),
                                                       measure=expanded_measure, score=intercept)):
            quarter.run(project, data, stage)
        for filename in audit.FILES:
            if (stage / filename).read_bytes() != (audit.QUARTER / filename).read_bytes():
                raise ValueError(f"Ancestor replay differs in {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in files):
        parser.error("Check whether the output receipts already exist")
    with TemporaryDirectory(prefix="west_adaptive_complex_", dir=args.data) as folder:
        dest = Path(folder)
        run(args.project, args.data, dest)
        for name in files:
            candidate = dest / name
            if args.verify:
                if candidate.read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
            else:
                candidate.replace(HERE / name)
    if args.verify:
        from hashlib import sha256

        def digest(name):
            return sha256((HERE / name).read_bytes()).hexdigest()

        receipt = {"byte_exact": {name: digest(name) for name in files}, "formal_confirmation_scored": False}
        (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
