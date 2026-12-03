"""Test a conditional RD veto without moving either baseline acceptance threshold."""
import argparse
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ALIGNMENT = PUBLIC / "west_guard_learned_alignment"
LOCAL = PUBLIC / "west_rd_aperture_scale_coupling/local_support"
sys.path[:0] = [str(ALIGNMENT), str(LOCAL)]

import alignment

WIDTHS = (0., .0625, .125, .25, .5, 1.)
METHODS = ("aligned_global", "aligned_conditional", "basis_conditional", "shifted_conditional")
BASES = ("original", "local")


def midrank_fraction(scores):
    positions = (rankdata(scores, method="average") - .5) / len(scores)
    return positions


def veto(scores, original, cut, conditional):
    ready = np.isfinite(scores)
    evidence = np.zeros(len(scores))
    if not ready.any():
        return evidence
    staged = np.flatnonzero(ready)
    percentiles = np.zeros(len(scores))
    percentiles[staged] = midrank_fraction(scores[staged])
    if conditional:
        for upper in (False, True):
            indices = np.flatnonzero(ready & ((original >= cut) == upper))
            if len(indices) < 32:
                continue
            percentiles[indices] = midrank_fraction(scores[indices])
            quartiles = np.quantile(original[indices], [.25, .5, .75])
            bands = np.searchsorted(quartiles, original[indices], side="right")
            for band in np.unique(bands):
                group = indices[bands == band]
                if len(group) >= 32:
                    percentiles[group] = midrank_fraction(scores[group])
    evidence[staged] = np.maximum(0., 1. - 4. * percentiles[staged])
    return evidence


def assemble(r, cfar, local, project, data, day, aligned, models, local_width, receipts):
    graph, original, evidence = alignment.frame(r, cfar, project, data, day, aligned, receipts)
    calls, valid, design = local.signals(data, project, day, ("full",))["full"]
    np.testing.assert_array_equal(calls, original)
    corrected = local.correction(original, valid["all"], design["local"], models["local"], local_width)
    score = original[:, 0]
    choices = dict(
        aligned_global=veto(evidence[:, 0], score, r.CUT, False),
        aligned_conditional=veto(evidence[:, 0], score, r.CUT, True),
        basis_conditional=veto(evidence[:, 1], score, r.CUT, True),
        shifted_conditional=veto(evidence[:, -1], score, r.CUT, True),
    )
    return graph, {"original": original, "local": corrected}, choices


def demote(calls, penalty, width):
    changed = calls.copy()
    changed[:, 0] -= width * penalty
    if np.any(changed[:, 0] > calls[:, 0]):
        raise ValueError("Confirmation created an upward score change")
    return changed


def ranked(r, frames, base, method, width, cut):
    votes = {}
    coverage = {}
    for day, (graph, sources, penalties) in frames.items():
        calls = sources[base]
        corrected = calls if method == "baseline" else demote(calls, penalties[method], width)
        coverage[day] = dict(abovecut=int((corrected[:, 0] >= cut).sum()),
                             demoted=int((corrected[:, 0] < calls[:, 0]).sum()))
        votes[day] = graph.mark(corrected)
    return r.engine.rank_inputs(votes), coverage


def preserves_daily_hits(point, basis):
    return all(point["days"].get(day, {}).get("tp", 0) >= old.get("tp", 0) for day, old in basis["days"].items())


def run(project, data, destination):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    aligned, fit = alignment.fit_heads(r, project, data)
    # The upstream scripts import different modules named features.
    import study_local as local

    if r.CUT != local.RD_CUT:
        raise ValueError("Original RD workpoint differs across evaluation modules")
    local_lock = local.audit.read(LOCAL / "lock.json")
    local_settings = local_lock["selected"]["all_local"]["cal_recall80"]
    parent_report = local.audit.read(LOCAL / "results.json")["scopes"]["full"]["arms"]["all_local"]
    models, local_fit = local.train(data, project)
    if local_fit != local_lock["fit"]:
        raise ValueError("Historical local-head fitting differs")
    cuts = {"original": r.CUT, "local": local_settings["point"]["threshold"]}
    receipts = {}
    def build(day):
        return assemble(r, cfar, local, project, data, day, aligned, models, local_settings["strength"], receipts)
    early = {day: build(day) for day in local.EARLY}
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    api = r.engine.earlier_score
    lock = {}
    for base, cut in cuts.items():
        rows, _ = ranked(r, early, base, "baseline", 0., cut)
        baseline = api.snapshot(rows, cut, n, area)
        if base == "local":
            alignment.baseline_difference(local_settings["point"], baseline)
        elif [baseline["days"][day]["tp"] for day in local.EARLY] != [22, 49]:
            raise ValueError("Original calibration reference changed")
        methods = {}
        for method in METHODS:
            trials = []
            for width in WIDTHS:
                rows, emitted = ranked(r, early, base, method, width, cut)
                point = api.snapshot(rows, cut, n, area)
                trials.append(dict(width=width, point=point, emitted=emitted,
                                   preserves_each_date=preserves_daily_hits(point, baseline)))
            chosen = min((t for t in trials if t["preserves_each_date"]), key=lambda x: (x["point"]["fp"], x["width"]))
            methods[method] = dict(chosen=chosen, trials=trials)
        lock[base] = dict(baseline=baseline, methods=methods, frozen_threshold=cut)
    lock_path = destination / "lock.json"
    r.engine.save(lock_path, dict(bases=lock, training=fit, local_fit=local_fit, superset_support_early=receipts.copy(),
                                 protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                                 formal_confirmation_scored=False, late_used_to_lock=False))
    print("July confirmation rules locked.", flush=True)

    late = {day: build(day) for day in local.LATE}
    area, n = r.engine.SCOPES["full"]
    report = {}
    for base, cut in cuts.items():
        selection = {"baseline": 0., **{name: val["chosen"]["width"] for name, val in lock[base]["methods"].items()}}
        variants = {}
        for method, width in selection.items():
            def summarize(strength):
                rows, scope = ranked(r, late, base, method, strength, cut)
                _, same = cfar.prefix_metrics(rows, ceil(.8 * n))
                limits = api.summarize(rows, n, area)
                return dict(width=strength, frozen=api.snapshot(rows, cut, n, area), emitted=scope,
                            same132=api.snapshot(rows, same, n, area),
                            area_budget=api.snapshot(rows, limits["area"], n, area),
                            area_budget_precision90=api.snapshot(rows, limits["area_precision90"], n, area))
            variants[method] = dict(locked=summarize(width), fixed_half=summarize(.5) if method != "baseline" else None)
        report[base] = variants
    alignment.baseline_difference(parent_report["locked"]["cal_recall80"], report["local"]["baseline"]["locked"]["frozen"])
    assert report["original"]["baseline"]["locked"]["same132"]["fp"] == 370
    assert report["original"]["baseline"]["locked"]["frozen"]["fp"] == 631
    r.engine.save(destination / "results.json", dict(
        arms=report, width_grid=list(WIDTHS), area_km2=area, references=n, support=receipts,
        lock_sha256=sha256(lock_path.read_bytes()).hexdigest(), both_prior_workpoints_reproduced=True,
        formal_confirmation_scored=False,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in names):
        raise FileExistsError("Confirmation receipt already exists")
    with TemporaryDirectory(prefix="west_confirm_only_", dir=args.data) as directory:
        temp = Path(directory)
        run(args.project, args.data, temp)
        if args.verify:
            checks = {}
            for name in names:
                payload = (temp / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs for {name}")
                checks[name] = sha256(payload).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=checks, formal_confirmation_scored=False),
                                                               indent=2) + "\n", encoding="utf8")
        else:
            for name in names:
                (temp / name).replace(HERE / name)


if __name__ == "__main__":
    main()
