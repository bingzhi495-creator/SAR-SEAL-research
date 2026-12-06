"""Cross-fit two independent range flank power templates on native RD windows."""
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
FULL = PUBLIC / "west_adaptive_full_spectrum_guard"
RIDGE = PUBLIC / "west_adaptive_guard_ridge_prediction"
PARENT = PUBLIC / "west_adaptive_complex_robust_location"
GRID = 128
FIT = np.array((16 - np.arange(6, 15, 2), 16 + np.arange(6, 15, 2)))
NEAR = 16 + np.array((-5, -3, 3, 5))
CENTER = np.arange(15, 18)
ARMS = ("shift_left", "either_flank", "both_flanks", "full_spectrum", "shift_right", "inherited_ridge")
LIMITS = (.80, .85, .90, .94, .97, .99)
MATCHED = (.85, .90, .97)


def normalized(values, axis):
    total = values.sum(axis=axis, keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def half_scores(training, testing):
    templates = normalized(np.median(training[..., FIT], axis=3), axis=1)
    merged = normalized(np.median(training[..., FIT.ravel()], axis=2), axis=1)
    center = normalized(testing[..., CENTER].sum(axis=2), axis=1)
    near = normalized(testing[..., NEAR].sum(axis=2), axis=1)

    def agreement(template):
        with_center = np.sqrt(template * center).sum(axis=1)
        with_near = np.sqrt(template * near).sum(axis=1)
        return np.minimum(with_center, with_near)

    left, right = templates.transpose(2, 0, 1)
    a, b = agreement(left), agreement(right)
    lower, upper = np.minimum(a, b), np.maximum(a, b)
    shifted_left = np.minimum(agreement(np.roll(left, -32, axis=1)), agreement(np.roll(right, 32, axis=1)))
    shifted_right = np.minimum(agreement(np.roll(left, 32, axis=1)), agreement(np.roll(right, -32, axis=1)))
    return np.clip(np.column_stack((shifted_left, upper, lower, agreement(merged), shifted_right)), 0, 1)


def spectrum_scores(waves):
    half = waves.shape[1] // 2
    halves = np.asarray(waves, dtype=np.complex128).reshape(len(waves), 2, half, 33)
    x = halves * np.hanning(half)[None, None, :, None]
    spectra = normalized(abs(np.fft.fft(x, n=GRID, axis=2)) ** 2, axis=2)
    a, b = spectra.transpose(1, 0, 2, 3)
    return np.minimum(half_scores(a, b), half_scores(b, a))


def load(path):
    return SimpleNamespace(**runpy.run_path(str(path / "study.py")))


def main():
    ancestor, pooled, ridge = (load(path) for path in (PARENT, FULL, RIDGE))
    original_lock = json.loads((RIDGE / "lock.json").read_bytes())["selected"]["sloped"]

    def measure(wave, *unused):
        if len(wave) == 0:
            return np.empty((0, len(ARMS)))
        new = spectrum_scores(wave)
        original = pooled.shape_scores(wave)[:, 2]
        np.testing.assert_allclose(new[:, 3], original, atol=1e-14, rtol=0)
        new[:, 3] = original
        return np.column_stack((new, ridge.measure(wave)[:, 0]))

    def post(context):
        core, rank = context["core"], context["rank"]
        cutoff = context["selected"]["both_flanks"]
        cut = context["cut"]
        reports = {}
        for name in ("ridge", "both_flanks", "either_gate", "both_gates"):
            marks, day_counts = {}, {}
            for day, (graph, calls, scores) in context["retained"].items():
                old = scores[:, -1] > float(original_lock)
                new = scores[:, 2] > float(cutoff) if cutoff is not None else np.zeros(len(calls), bool)
                rejected = {"ridge": old, "both_flanks": new, "either_gate": old | new,
                            "both_gates": old & new}[name]
                marks[day] = graph.mark(calls[~rejected])
                original = core.identities(context["marks"][day])
                revised = core.identities(marks[day])
                roles = core.role_array(graph, calls)
                day_counts[day] = dict(lost=len(original - revised), gained=len(revised - original),
                    overlap=int((old & new).sum()), removed=int(rejected.sum()),
                    removed_explicit_nonship=int((rejected & (roles == "explicit_nonship")).sum()))
            point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut,
                                                        context["count"], context["area"])
            reports[name] = {"point": point, "by_day": day_counts}
        reference = context["read"](RIDGE / context["filename"])["final"]["sloped"]["point"]
        assert reports["ridge"]["point"] == reference
        return reports

    with patch.dict(ancestor.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=ARMS[:-1],
            EXTRA_REPORT=post, measure=measure,
            LIMITS=tuple(-x for x in LIMITS), MATCHED=tuple(-x for x in MATCHED))):
        ancestor.main()


if __name__ == "__main__":
    main()
