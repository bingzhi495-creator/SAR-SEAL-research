"""Compare equal-sample native RD time apertures on the frozen retained list."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "west_quarter_splitguard_consensus"
QUARTER = HERE.parent / "west_quarter_guard_exchange"
FILES = ("lock.json", "results.json")
ARMS = ("alternating", "paired_alternating", "contiguous", "full")
LIMITS = (-9., -6., -3., 0., 1.5, 3., 4.5, 6., 9., 12.)
MATCHED = (-3., 0., 3.)
GUARD = np.r_[0:5, 12:17]
TIMES = np.arange(64)
FOLDS = tuple(tuple(np.flatnonzero((TIMES // width) % 2 == side) for side in range(2))
              for width in (1, 2, 32))
PHASE = np.exp(-2j * np.pi * np.arange(128)[:, None] * TIMES / 128.)


def measure(samples):
    wave = np.asarray(samples, dtype=np.complex128).reshape(-1, 64, 17)
    energy = (abs(wave.reshape(-1, 2, 32, 17)) ** 2).sum(axis=2)
    valid = (np.isfinite(wave).all(axis=(1, 2)) & (energy[..., 8] > 0).all(axis=1) &
             (energy[..., (7, 9)].sum(axis=2) > 0).all(axis=1) &
             (energy[..., GUARD].sum(axis=2) > 0).all(axis=1))
    result = np.full((len(wave), len(ARMS)), np.nan)
    if not valid.any():
        return result
    wave = wave[valid]
    adjacent = np.fft.fft(wave[..., (7, 9)] * np.hanning(64)[None, :, None], n=128, axis=1)
    frequency = (abs(adjacent) ** 2).sum(axis=2).argmax(axis=1)
    frozen = wave * PHASE[frequency, :, None]
    floor = (abs(wave) ** 2).mean(axis=(1, 2)) * 1e-12

    def negative_contrast(selected_times):
        power = abs(frozen[:, selected_times].mean(axis=1)) ** 2
        outer = np.median(power[:, GUARD], axis=1)
        return 10 * (np.log10(np.maximum(outer, floor)) - np.log10(np.maximum(power[:, 8], floor)))

    contrasts = [np.maximum(negative_contrast(left), negative_contrast(right)) for left, right in FOLDS]
    result[valid] = np.column_stack((*contrasts, negative_contrast(TIMES)))
    return result


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(project, data, output):
    quarter = SimpleNamespace(**runpy.run_path(str(QUARTER / "study.py")))
    parent = SimpleNamespace(**runpy.run_path(str(PARENT / "study.py")))
    base = SimpleNamespace(**runpy.run_path(str(quarter.BASE / "study.py")))
    old_width = len(quarter.ARMS) + parent.EXTRA_WIDTH
    extra_width = parent.EXTRA_WIDTH + len(ARMS)

    def expanded_load(relative):
        module = base.load(relative)
        if relative != "west_native_slant_crosslook_gate/study.py":
            return module
        old_clusters = module.clusters

        def clusters(*args, **kwargs):
            cluster = old_clusters(*args, **kwargs)
            cluster.values = np.pad(cluster.values, ((0, 0), (0, extra_width)), constant_values=np.nan)
            return cluster

        module.clusters = clusters
        return module

    def expanded_measure(samples):
        standard = quarter.measure(samples)
        energy = np.square(np.abs(np.asarray(samples, dtype=np.complex128))).reshape(-1, 4, 16, 17).sum(axis=2)
        flanks = parent.flank_support(energy)
        flanks[~np.isfinite(standard[:, 0])] = np.nan
        aperture = measure(samples)
        aperture[~np.isfinite(standard[:, 0])] = np.nan
        return np.column_stack((standard, flanks, aperture))

    def run_path(path, *args, **kwargs):
        module = runpy.run_path(path, *args, **kwargs)
        if Path(path) == quarter.BASE / "study.py":
            module["load"] = expanded_load
        return module

    def intercept(core, rank, state, original, cut, n, area, arm=None, threshold=None, equal=False):
        inherited = quarter.score(core, rank, state, original, cut, n, area, arm, threshold, equal)
        if arm is not None:
            return inherited

        early = n != 165
        filename = FILES[not early]
        parent_file = PARENT / filename
        parent_data = read(parent_file)
        mode = "right_earlier"
        parent_cut = parent_data["selected"][mode]
        if parent_cut != "1.0" or inherited != parent_data["original"]:
            raise ValueError("Inherited candidate point or prior gate changed")
        available = {day: (g, calls, np.pad(values, ((0, 0), (0, extra_width)), constant_values=np.nan)
                           if values.shape[1] == len(quarter.ARMS) else values)
                     for day, (g, calls, values) in state.items()}
        checked = parent.evaluate(core, rank, available, original, cut, n, area, mode, float(parent_cut))
        if checked != parent_data["final"][mode]:
            raise ValueError("Parent time-shift alarm point did not reproduce")

        retained = {}
        reference = {}
        support = {}
        for day, (graph, calls, values) in available.items():
            keep = ~parent.rejection(values, mode, float(parent_cut))
            calls, score = calls[keep], values[keep, old_width:]
            retained[day] = (graph, calls, score)
            reference[day] = graph.mark(calls)
            roles = core.role_array(graph, calls)
            common = np.isfinite(score).all(axis=1)
            known = common & np.isin(roles, ("tp", "explicit_nonship"))
            truth = roles[known] == "explicit_nonship"
            support[day] = dict(total=len(calls), available=dict(Counter(roles[common])),
                                fallback=dict(Counter(roles[~common])), auc_nonship={
                                    a: float(roc_auc_score(truth, score[known, i]))
                                    if truth.any() and not truth.all() else None for i, a in enumerate(ARMS)})

        # Use the verified candidate judge and equal-quantity evaluator unchanged.
        def point(method=None, limit=None, same_count=False):
            with patch.dict(quarter.score.__globals__, {"ARMS": ARMS}):
                return quarter.score(core, rank, retained, reference, cut, n, area, method, limit, same_count)

        baseline = point()
        if baseline["point"] != checked["point"]:
            raise ValueError("Retained candidates do not match the parent aggregate")
        trials = {a: {str(gate): point(a, -gate) for gate in LIMITS} for a in ARMS}
        lock = output / FILES[0]
        if early:
            # calibrate breaks equal evidence using the greatest numeric rejection threshold.
            selected = parent.calibrate({a: {str(-float(k)): v for k, v in rows.items()}
                                         for a, rows in trials.items()}, baseline)
            selected = {a: str(-float(k)) if k is not None else None for a, k in selected.items()}
            order = dict(late_read_before_lock=False)
        else:
            selected = read(lock)["selected"]
            order = dict(lock_sha256=digest(lock), equal_removal={str(gate): {
                a: point(a, -gate, True) for a in ARMS} for gate in MATCHED})
        final = {a: baseline if key is None else trials[a][key] for a, key in selected.items()}
        rank.engine.save(output / filename, dict(baseline=baseline, support=support, trials=trials,
                         protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"), parent_sha256=digest(parent_file),
                         selected=selected, final=final, optimization_updates=0,
                         formal_confirmation_scored=False, **order))
        print(filename, selected, {a: (v["point"]["tp"], v["point"]["fp"]) for a, v in final.items()}, flush=True)
        return inherited

    with TemporaryDirectory(prefix="interleaved_parent_", dir=output) as scratch:
        stage = Path(scratch)
        with patch.dict(quarter.run.__globals__, dict(measure=expanded_measure, score=intercept,
                        runpy=SimpleNamespace(run_path=run_path))):
            quarter.run(project, data, stage)
        for name in FILES:
            if (stage / name).read_bytes() != (QUARTER / name).read_bytes():
                raise ValueError(f"Quarter source replay differs: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()
    if any((HERE / f).exists() != arguments.verify for f in FILES):
        parser.error("Check existing experiment receipts for this mode")
    with TemporaryDirectory(prefix="interleaved_native_look_", dir=arguments.data) as scratch:
        output = Path(scratch)
        run(arguments.project, arguments.data, output)
        for name in FILES:
            if arguments.verify:
                if (output / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs: {name}")
            else:
                (output / name).replace(HERE / name)
    if arguments.verify:
        confirmation = dict(byte_exact={f: digest(HERE / f) for f in FILES}, formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(confirmation, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
