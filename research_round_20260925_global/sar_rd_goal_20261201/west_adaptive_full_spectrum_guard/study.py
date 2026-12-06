"""Cross-fit full Doppler shape from the outer range tracks."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "west_adaptive_complex_robust_location" / "study.py"
RIDGE = ROOT / "west_adaptive_guard_ridge_prediction"
ARMS = ("shifted_template", "peak_distance", "full_spectrum", "same_half", "inherited_ridge")
FIT = 16 + np.r_[np.arange(-14, -5, 2), np.arange(6, 15, 2)]
NEAR = 16 + np.asarray((-5, -3, 3, 5))
CENTER = np.arange(15, 18)
GRID = 128
LIMITS = (.80, .85, .90, .94, .97, .99)
MATCHED = (.85, .90, .97)


def l1(x, axis):
    totals = x.sum(axis=axis, keepdims=True)
    return np.divide(x, totals, out=np.zeros_like(x), where=totals > 0)


def fidelity(a, b):
    return np.sqrt(a * b).sum(axis=-1)


def held(template_half, test_half):
    template = l1(np.median(template_half[:, :, FIT], axis=2), axis=1)
    shifted = np.roll(template, GRID // 4, axis=1)
    center = l1(test_half[:, :, CENTER].sum(axis=2), axis=1)
    neighbor = l1(test_half[:, :, NEAR].sum(axis=2), axis=1)
    common = (template.sum(axis=1) > 0) & (center.sum(axis=1) > 0) & (neighbor.sum(axis=1) > 0)
    positions = np.arange(len(template))
    peak = template.argmax(axis=1)
    readout = np.stack((
        np.minimum(fidelity(shifted, center), fidelity(shifted, neighbor)),
        np.minimum(center[positions, peak] / np.maximum(center.max(axis=1), 1e-300),
                   neighbor[positions, peak] / np.maximum(neighbor.max(axis=1), 1e-300)),
        np.minimum(fidelity(template, center), fidelity(template, neighbor)),
        fidelity(center, neighbor),
    ), axis=1)
    return np.where(common[:, None], np.clip(readout, 0, 1), 0.)


def shape_scores(wave):
    half = wave.shape[1] // 2
    waveform = np.asarray(wave, dtype=np.complex128).reshape(len(wave), 2, half, 33)
    power = abs(np.fft.fft(waveform * np.hanning(half)[None, None, :, None], n=GRID, axis=2)) ** 2
    leading, trailing = l1(power, axis=2).transpose(1, 0, 2, 3)
    return np.minimum(held(leading, trailing), held(trailing, leading))


def additional(context):
    core, rank = context["core"], context["rank"]
    selected = context["selected"]["full_spectrum"]
    existing_cut = float(context["ridge_selected"])
    cuts = {"old_only": (True, False), "new_only": (False, True),
            "either": (True, True), "both": (True, True)}
    points = {}
    for branch, (old_active, new_active) in cuts.items():
        masks, stats = {}, {}
        for day, (graph, calls, score) in context["retained"].items():
            old = (score[:, 4] > existing_cut) if old_active else np.zeros(len(calls), bool)
            new = (score[:, 2] > float(selected)) if new_active and selected is not None else np.zeros(len(calls), bool)
            chosen = (old & new) if branch == "both" else (old | new)
            marks = graph.mark(calls[~chosen])
            before = core.identities(context["marks"][day])
            after = core.identities(marks)
            roles = core.role_array(graph, calls)
            stats[day] = dict(old_and_new=int((old & new).sum()), deleted=int(chosen.sum()),
                              explicit_nonships_deleted=int((chosen & (roles == "explicit_nonship")).sum()),
                              lost=len(before - after), gained=len(after - before))
            masks[day] = marks
        photo = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(masks), context["cut"],
                                                  context["count"], context["area"])
        points[branch] = dict(point=photo, days=stats)
    prior_result = ROOT / "west_adaptive_guard_ridge_prediction" / context["filename"]
    published = context["read"](prior_result)["final"]["sloped"]["point"]
    if points["old_only"]["point"] != published:
        raise ValueError("Inherited ridge point changed")
    return points


def main():
    use = SimpleNamespace(**runpy.run_path(str(PARENT)))
    ridge = SimpleNamespace(**runpy.run_path(str(RIDGE / "study.py")))
    read = use.run.__globals__["json"].loads
    ridge_selected = read((RIDGE / "lock.json").read_bytes())["selected"]["sloped"]

    def measure(wave, *unused):
        if not len(wave):
            return np.empty((0, len(ARMS)))
        return np.column_stack((shape_scores(wave), ridge.measure(wave)[:, 0]))

    def post(context):
        return additional(dict(context, ridge_selected=ridge_selected))

    with patch.dict(use.run.__globals__, dict(
        HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=ARMS[:-1], EXTRA_REPORT=post, measure=measure,
        LIMITS=tuple(-x for x in LIMITS), MATCHED=tuple(-x for x in MATCHED),
    )):
        use.main()


if __name__ == "__main__":
    main()
