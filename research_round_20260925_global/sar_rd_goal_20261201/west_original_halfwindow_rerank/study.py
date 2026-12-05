"""Evaluate a bounded aligned-half residual on the whole original West RD candidate pool."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WIDTHS = (0., .25, .5, 1.)
ARMS = ("whole", "wrong", "aligned")
EXTRAS = ("explicit_nonship", "unmatched", "duplicate")
NAMES = ("lock.json", "results.json")


def load_script(relative, name):
    spec = spec_from_file_location(name, PUBLIC / relative)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def designs(calls, records, cutoff, center, spread):
    margin = np.tanh((calls[:, 0] - cutoff) / 2.)
    whole, aligned, wrong = np.tanh((records[:, (1, 6, 7)] - center) / spread).T
    return {
        name: np.column_stack((margin, whole, extra)).astype(np.float32)
        for name, extra in zip(ARMS, (np.zeros_like(whole), wrong, aligned), strict=True)
    }


def updated(calls, delta, width):
    changed = calls.copy()
    changed[:, 0] += width * delta
    return changed


def calibration_cuts(rows, floor, n, area):
    ordered = sorted((p[0], p[1], day) for day, values in rows.items() for p in values)
    cutoff, role, date = map(np.asarray, zip(*reversed(ordered), strict=True))
    cutoff = cutoff.astype(float)
    ends = np.flatnonzero(np.r_[cutoff[:-1] != cutoff[1:], True])
    tp = (role == "tp").cumsum()[ends]
    fp = np.isin(role, EXTRAS).cumsum()[ends]
    retained = np.logical_and.reduce([((role == "tp") & (date == day)).cumsum()[ends] >= count
                                      for day, count in floor.items()])
    high = np.flatnonzero((5 * tp >= 4 * n) & retained)
    strict = np.flatnonzero((tp > 0) & (tp >= 9 * fp) & (1000 * fp <= area))
    high_order = np.lexsort((-cutoff[ends[high]], -tp[high], fp[high]))
    strict_order = np.lexsort((-cutoff[ends[strict]], fp[strict], -tp[strict]))
    return {key: float(cutoff[ends[use[order[0]]]]) if len(use) else None
            for key, use, order in (("high", high, high_order), ("strict", strict, strict_order))}


def prepare_training(r, half, learner, project, data, days, cutoff):
    inputs, records, labels, coverage = [], [], [], {}
    for day in days:
        bank = r.engine.open_bank(data, project, day, "train")
        held = r.engine.original(data, day, "full")
        if set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, held[:, 1:])):
            raise ValueError(f"Spatial training and calibration intersect on {day}")
        fitted, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        known = roles > 0
        calls = bank.calls[fitted[known]]
        target = roles[known] == 2
        rec = half.scope_readout(r, project, data, day, calls[:, 1:].astype(int))
        available = np.isfinite(rec).all(axis=1)
        inputs.append(calls[available])
        records.append(rec[available])
        labels.append(target[available])
        coverage[day] = dict(known=len(calls), known_ships=int(target.sum()),
                             measured=int(available.sum()), measured_ships=int(target[available].sum()))
    matrix = np.vstack(records)
    calls, y = np.vstack(inputs), np.concatenate(labels)
    q1, center, q3 = np.quantile(matrix[:, (1, 6, 7)], [.25, .5, .75], axis=0)
    spread = (q3 - q1).clip(min=.125)
    model, fit = learner.fit(designs(calls, matrix, cutoff, center, spread), calls[:, 0] - cutoff, y)
    fit.update(coverage=coverage, center=center.tolist(), spread=spread.tolist(),
               train_calibration_coordinate_overlap=0, checkpoint="final_update", device="CPU")
    return model, center, spread, fit


def frames(r, cfar, half, learner, model, center, spread, project, data, days, cutoff):
    results, coverage = {}, {}
    for day in days:
        calls = r.engine.original(data, day, "full")
        unique, index = np.unique(calls[:, 1:].astype(int), axis=0, return_inverse=True)
        np.testing.assert_array_equal(calls[:, 1:], unique[index])
        raw = half.scope_readout(r, project, data, day, unique)[index]
        available = np.isfinite(raw).all(axis=1)
        x = designs(calls[available], raw[available], cutoff, center, spread)
        changes = {}
        for name, values in x.items():
            delta = np.zeros(len(calls))
            delta[available] = learner.predicted(model[name], values, np.ones(len(values), dtype=bool))[0]
            changes[name] = delta
        graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in r.wind["EARLY"])
        results[day] = (graph, calls, changes)
        coverage[day] = dict(candidates=len(calls), measured=int(available.sum()),
                             above_old_high=int((calls[:, 0] >= cutoff).sum()),
                             measured_above_old_high=int((available & (calls[:, 0] >= cutoff)).sum()))
        print(day, coverage[day], flush=True)
    return results, coverage


def ranked(r, records, arm, width):
    return r.engine.rank_inputs({
        day: graph.mark(calls if width == 0 else updated(calls, corrections[arm], width))
        for day, (graph, calls, corrections) in records.items()
    })


def report_point(api, rows, cutoff, n, area):
    return None if cutoff is None else api.snapshot(rows, cutoff, n, area)


def identity_changes(records, arm, width, cutoff):
    changes = {}
    for day, (graph, calls, delta) in records.items():
        changed = updated(calls, delta[arm], width)
        before = {row[2] for row in graph.mark(calls[calls[:, 0] >= cutoff]) if row[1] == "tp"}
        after = {row[2] for row in graph.mark(changed[changed[:, 0] >= cutoff]) if row[1] == "tp"}
        changes[day] = dict(gained=len(after-before), lost=len(before-after), retained=len(before & after))
    return changes


def select(api, r, records, n, area, anchors):
    original = ranked(r, records, "original", 0.)
    fixed = {key: report_point(api, original, value, n, area) for key, value in anchors.items()}
    targets = {day: point["tp"] for day, point in fixed["high"]["days"].items()}
    if [(p["tp"], p["fp"]) for p in fixed.values()] != [(71, 316), (2, 0)]:
        raise ValueError("July anchor counts changed")
    options = {}
    for arm in ARMS:
        trials = []
        for width in WIDTHS:
            rows = ranked(r, records, arm, width)
            cuts = calibration_cuts(rows, targets, n, area)
            trials.append(dict(width=width, selected={mode: report_point(api, rows, cut, n, area)
                                                      for mode, cut in cuts.items()}))
        picked = {}
        for mode in ("high", "strict"):
            def key(choice):
                point = choice["selected"][mode]
                first = (point["fp"], -point["tp"]) if mode == "high" else (-point["tp"], point["fp"])
                return (*first, choice["width"], -point["threshold"])
            best = min((item for item in trials if item["selected"][mode] is not None), key=key)
            picked[mode] = dict(width=best["width"], point=best["selected"][mode])
        options[arm] = dict(picked=picked, trials=trials)
        print("July", arm, {k: (v["width"], v["point"]["tp"], v["point"]["fp"])
                           for k, v in picked.items()}, flush=True)
    return fixed, options


def late_report(r, api, cfar, records, n, area, anchors, options):
    def evaluate(rows, cutoff):
        _, target = cfar.prefix_metrics(rows, (4*n+4)//5)
        bounds = api.summarize(rows, n, area)
        return dict(frozen=report_point(api, rows, cutoff, n, area),
                    diagnostic_same_recall=report_point(api, rows, target, n, area),
                    diagnostic_area_precision=report_point(api, rows, bounds["area_precision90"], n, area))

    old = ranked(r, records, "original", 0.)
    output = {"original": {m: evaluate(old, t) for m, t in anchors.items()}}
    if [(p["frozen"]["tp"], p["frozen"]["fp"]) for p in output["original"].values()] != [(136,631), (5,4)]:
        raise ValueError("Late anchor counts changed")
    for arm, spec in options.items():
        common = ranked(r, records, arm, 1.)
        fixed = {m: evaluate(common, t) | {"ship_identity_changes": identity_changes(records, arm, 1., t)}
                 for m, t in anchors.items()}
        locked = {}
        for mode, rule in spec["picked"].items():
            rows = ranked(r, records, arm, rule["width"])
            locked[mode] = {"width": rule["width"], **evaluate(rows, rule["point"]["threshold"])}
        output[arm] = dict(locked=locked, common_width_one=fixed)
        print("Late", arm, {key: (v["frozen"]["tp"], v["frozen"]["fp"],
                                  v["diagnostic_same_recall"]["fp"]) for key, v in locked.items()}, flush=True)
    return output


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(project, data, path):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    half = load_script("west_july_half_window_confirmation/study.py", "rerank_half")
    learner = load_script("west_rd_signed_union/study.py", "rerank_head")
    learner.configure_cpu()
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    source = PUBLIC / "west_july_polar_proposal_complement" / "lock.json"
    anchors = {key: json.loads(source.read_text(encoding="utf8"))["original_cutoffs"]["raw_"+key]
               for key in ("high", "strict")}
    early, late = r.wind["EARLY"], r.wind["LATE"]
    model, center, spread, fit = prepare_training(r, half, learner, project, data, early, anchors["high"])
    api = r.engine.earlier_score
    held, support = frames(r, cfar, half, learner, model, center, spread, project, data, early, anchors["high"])
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    if sum(d["candidates"] for d in support.values()) != 11012:
        raise ValueError("July original pool size changed")
    fixed, options = select(api, r, held, n, area, anchors)
    lock = path / "lock.json"
    r.engine.save(lock, dict(
        training=fit, early_support=support, early_area_km2=area, early_reference_ships=n,
        anchors=anchors, early_fixed=fixed, arms=options, protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
        original_lock_sha256=digest(source), late_read_before_lock=False, formal_confirmation_scored=False))
    print("July thresholds locked", digest(lock), flush=True)
    replay, support = frames(r, cfar, half, learner, model, center, spread, project, data, late, anchors["high"])
    if sum(d["candidates"] for d in support.values()) != 30606:
        raise ValueError("Late original pool size changed")
    area, n = r.engine.SCOPES["full"]
    results = late_report(r, api, cfar, replay, n, area, anchors, options)
    r.engine.save(path / "results.json", dict(arms=results, lock_sha256=digest(lock), late_support=support,
                  late_area_km2=area, late_reference_ships=n, formal_confirmation_scored=False,
                  weights_written=False, raw_windows_written=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not all((HERE / name).exists() == args.verify for name in NAMES):
        raise FileExistsError("Use --verify only for an intact existing run")
    with TemporaryDirectory(prefix="west_half_rerank_", dir=args.data) as folder:
        out = Path(folder)
        run(args.project, args.data, out)
        if args.verify:
            for name in NAMES:
                if (out / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs: {name}")
            receipt = dict(byte_exact_sha256={name: digest(HERE / name) for name in NAMES},
                           formal_confirmation_scored=False)
            (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
        else:
            for name in NAMES:
                (out / name).replace(HERE / name)


if __name__ == "__main__":
    main()
