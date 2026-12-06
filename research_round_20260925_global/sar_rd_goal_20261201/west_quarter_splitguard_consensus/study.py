"""Test whether both exterior range flanks corroborate the excised time block."""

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


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUARTER = ROOT / "west_quarter_guard_exchange"
FILES = ("lock.json", "results.json")
ARMS = ("both_flanks", "either_flank", "right_earlier", "right_later")
LIMITS = (1., 1.10, 1.25, 1.5, 2.)
MATCHED = (1.10, 1.25)
GATE_DB = 6.
EXTRA_WIDTH = len(ARMS) + 2


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def flank_support(mass):
    guard = np.concatenate((mass[..., :5], mass[..., 12:]), axis=-1)
    relative = guard / np.maximum(np.median(guard, axis=1, keepdims=True), 1e-300)
    block = np.median(relative, axis=2).argmax(axis=1)
    left, right = (np.median(s, axis=2) for s in np.split(relative, 2, axis=2))
    rows = np.arange(len(block))
    a, b = left[rows, block], right[rows, block]
    one_before = right[rows, (block - 1) % 4]
    one_after = right[rows, (block + 1) % 4]
    return np.column_stack((np.minimum(a, b), np.maximum(a, b),
                            np.minimum(a, one_before), np.minimum(a, one_after), a, b))


def rejection(values, arm, key, quantity=None):
    risk = values[:, 0] > GATE_DB
    if key is None:
        return np.zeros(len(values), bool)
    evidence = values[:, 4 + ARMS.index(arm)]
    if quantity is None:
        return risk & (evidence > key)
    ordered = np.flatnonzero(risk)
    if quantity > len(ordered):
        raise ValueError("Matched deletion quota exceeds the original six-dB gate")
    remove = np.zeros(len(values), bool)
    remove[ordered[np.argsort(-evidence[ordered], kind="stable")[:quantity]]] = True
    return remove


def evaluate(core, rank, state, original, cut, n, area, arm, key, quotas=None):
    all_rows, identity = {}, {}
    for day, (graph, calls, values) in state.items():
        quota = None if quotas is None else quotas[day]
        remove = rejection(values, arm, key, quota)
        marked = graph.mark(calls[~remove])
        before, after = core.identities(original[day]), core.identities(marked)
        keys = {graph.order[tuple(row[1:])] for row in calls[remove]}
        counts = Counter(role for _, role, _, i in original[day] if i in keys)
        all_rows[day] = marked
        identity[day] = dict(lost=len(before - after), gained=len(after - before),
                             rejected=len(keys), rejected_roles=dict(counts))
    snapshot = rank.engine.earlier_score.snapshot
    return dict(point=snapshot(rank.engine.rank_inputs(all_rows), cut, n, area), identity=identity)


def calibrate(options, original):
    selected = {}
    count = lambda record: record["point"]["breakdown"].get("explicit_nonship", 0)
    for arm, choices in options.items():
        accepted = []
        for threshold, trial in choices.items():
            if (count(trial) < count(original) and trial["point"]["fp"] < original["point"]["fp"]
                    and all(not (item["lost"] or item["gained"]) for item in trial["identity"].values())):
                accepted.append((count(trial), trial["point"]["fp"], -float(threshold), threshold))
        selected[arm] = min(accepted)[-1] if accepted else None
    return selected


def cohort_counts(core, state):
    answer = {}
    for day, (g, calls, v) in state.items():
        roles = core.role_array(g, calls)
        at_risk = v[:, 0] > GATE_DB
        left, right = v[:, -2:].T
        masks = {"original_gate": at_risk,
                 "both_flanks_above_one": at_risk & (left > 1.) & (right > 1.),
                 "exactly_one_flank_above_one": at_risk & ((left > 1.) ^ (right > 1.)),
                 "neither_above_one": at_risk & (left <= 1.) & (right <= 1.)}
        answer[day] = {name: dict(Counter(roles[mask])) for name, mask in masks.items()}
    return answer


def run(project, data, output):
    q = SimpleNamespace(**runpy.run_path(str(QUARTER / "study.py")))
    base_namespace = SimpleNamespace(**runpy.run_path(str(q.BASE / "study.py")))
    def load_with_extra_width(relative):
        module = base_namespace.load(relative)
        if relative == "west_native_slant_crosslook_gate/study.py":
            clusters = module.clusters
            def expand(*args, **kwargs):
                view = clusters(*args, **kwargs)
                view.values = np.pad(view.values, ((0, 0), (0, EXTRA_WIDTH)), constant_values=np.nan)
                return view
            module.clusters = expand
        return module

    def measure(samples):
        prior = q.measure(samples)
        mass = np.square(np.abs(np.asarray(samples, dtype=np.complex128))).reshape(-1, 4, 16, 17).sum(axis=2)
        extra = flank_support(mass)
        extra[~np.isfinite(prior[:, 0])] = np.nan
        return np.column_stack((prior, extra))

    def intercept(core, rank, state, original, cut, n, area, arm=None, threshold=None, equal=False):
        legacy = q.score(core, rank, state, original, cut, n, area, arm, threshold, equal)
        if arm is not None:
            return legacy
        early = n != 165
        fname = FILES[not early]
        before = read(QUARTER / fname)
        legacy_gate = q.score(core, rank, state, original, cut, n, area, "guard_block", GATE_DB)
        if legacy != before["frozen"] or legacy_gate != before["frozen_outcomes"]["guard_block"]:
            raise ValueError("Original quarter-block receipts changed")
        extended = {}
        for day, (graph, calls, values) in state.items():
            if values.shape[1] == 4:
                values = np.pad(values, ((0, 0), (0, EXTRA_WIDTH)), constant_values=np.nan)
            extended[day] = (graph, calls, values)

        def point(a, key, quotas=None):
            return evaluate(core, rank, extended, original, cut, n, area, a, key, quotas)
        options = {a: {str(k): point(a, k) for k in LIMITS} for a in ARMS}
        own_lock = output / FILES[0]
        if early:
            selection = calibrate(options, legacy)
            order = dict(late_read_before_lock=False)
        else:
            selection = read(own_lock)["selected"]
            matched = {}
            for k in MATCHED:
                selected = options[ARMS[0]][str(k)]["identity"]
                quotas = {day: info["rejected"] for day, info in selected.items()}
                matched[str(k)] = {a: point(a, k, quotas) for a in ARMS}
            order = dict(lock_sha256=digest(own_lock), retrospective_equal_removal=matched)
        frozen = {a: point(a, None) if key is None else options[a][key] for a, key in selection.items()}
        rank.engine.save(output / fname, dict(
            original=legacy, quarter_reference=legacy_gate, selected=selection, final=frozen,
            trials=options, exterior_counts=cohort_counts(core, extended), optimization_updates=0,
            upstream_sha256=digest(QUARTER / fname), protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
            formal_confirmation_scored=False, **order))
        print(fname, selection, {a: (v["point"]["tp"], v["point"]["fp"]) for a, v in frozen.items()}, flush=True)
        return legacy

    base_module = q.run.__globals__["runpy"]
    old_run_path = base_module.run_path
    def inject(path, *args, **kwargs):
        values = old_run_path(path, *args, **kwargs)
        if Path(path) == q.BASE / "study.py":
            values["load"] = load_with_extra_width
        return values
    with TemporaryDirectory(prefix="rd_quarter_flanks_parent_", dir=output) as temp:
        stage = Path(temp)
        runpy_proxy = SimpleNamespace(run_path=inject)
        with patch.dict(q.run.__globals__, {"measure": measure, "score": intercept, "runpy": runpy_proxy}):
            q.run(project, data, stage)
        for fn in FILES:
            if (stage / fn).read_bytes() != (QUARTER / fn).read_bytes():
                raise ValueError(f"Whole parent replay differs in {fn}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / f).exists() != args.verify for f in FILES):
        parser.error("Check whether original receipts already exist")
    with TemporaryDirectory(prefix="rd_quarter_flanks_", dir=args.data) as temp:
        work = Path(temp)
        run(args.project, args.data, work)
        for name in FILES:
            if args.verify:
                if (work / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
            else:
                (work / name).replace(HERE / name)
    if args.verify:
        record = dict(byte_exact={name: digest(HERE / name) for name in FILES}, formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
