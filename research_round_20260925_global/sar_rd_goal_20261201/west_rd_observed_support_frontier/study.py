"""Compare exact late West affordable-recall envelopes of observed RD supports."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NAMES = ("lock.json", "results.json")
AMPLITUDES = (.5, .75, 1., 1.5)
EXPECTED = {"20200719": (2452, 2990), "20200724": (6663, 8000),
            "20200824": (6264, 7521), "20200910": (19173, 22894)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def partition(short, ground):
    return {"short": short, "ground": ground, "common": short & ground,
            "union": short | ground, "full_counterfactual": np.ones(len(short), dtype=bool)}


def summary(edit, score, links, roles, masks, target, cap, cut):
    old = score >= cut
    records = {}
    for name, mask in masks.items():
        model = edit.Chamber(score, links, roles, mask, cut)
        details = {}
        for amplitude in AMPLITUDES:
            fixed = model.at(cut, amplitude, amplitude, target, cap)
            free = model.free_threshold(amplitude, amplitude, target, cap)
            details[str(amplitude)] = dict(fixed=fixed, chosen_threshold=free)
        limit = edit.minimum_amplitude(
            lambda a, b: model.free_threshold(a, b, target, cap), 1., 1.)
        no_limit = model.at(cut, 32., 32., target, cap)
        high = {r: int((old & ~mask & (roles == r)).sum())
                for r in ("explicit_nonship", "unmatched", "ship", "ignored")}
        high_cost = old & ~mask & np.isin(roles, ("explicit_nonship", "unmatched"))
        rescue = edit.Chamber(score, links, roles, mask | high_cost, cut)
        old_rank = model.rank(old[model.ship_idx])
        at_one = model.masks(cut, 1., 1.)[1]
        retained = model.rank((old & at_one)[model.ship_idx])
        records[name] = dict(old_high_capacity=old_rank, old_high_capacity_still_possible=retained,
                             fixed_high_at_one_with_all_high_missing_extras_repaired=rescue.at(
                                 cut, 1., 1., target, cap), support=int(mask.sum()), high_support=int((old & mask).sum()),
                             unsupported_high_roles=high, at_amplitudes=details,
                             shared_threshold_boundary=limit, fixed_high_amplitude_32=no_limit)
    for width in map(str, AMPLITUDES):
        v = {name: s["at_amplitudes"][width]["chosen_threshold"]["maximum_matches"]
             for name, s in records.items()}
        assert v["common"] <= min(v["short"], v["ground"])
        assert max(v["short"], v["ground"]) <= v["union"] <= v["full_counterfactual"]
    return records


def real_run(project, data, destination):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    edit = load("west_residual_edit_budget/study.py")
    core = load("west_original_halfwindow_rerank/study.py")
    half = core.load_script("west_july_half_window_confirmation/study.py", "observed_frontier_short")
    surface = load("west_ground_background_surface/study.py")
    r = load("rd_native_spectral_filter/rd_filter.py")
    cfar = load("west_joshi_rd_cfar_baseline/cfar.py")
    anchor = PUBLIC / "west_annotation_priority/lock.json"
    ref = json.loads(anchor.read_bytes())
    cut = ref["high_score_threshold"]
    scopes = {"july": (r.wind["EARLY"], "full", 71, 1), "late": (r.wind["LATE"], "full", 132, 3),
              "late_geographic_holdout": (r.wind["LATE"], "sub", 26, 0)}
    calls_by_date = {(day, key): r.engine.original(data, day, key)
                    for days, key, _, _ in scopes.values() for day in days}
    for (day, key), calls in calls_by_date.items():
        actual = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
        if actual != ref["candidate_sha256"][f"{day}/{key}"]:
            raise ValueError(f"Ordinary candidate list changed for {day}/{key}")
    lock = destination / "lock.json"
    r.engine.save(lock, dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                           anchor_sha256=digest(anchor), scopes=scopes,
                           width=AMPLITUDES, same_reference_graph=True, high_cut=cut,
                           source_sha256={name: digest(PUBLIC / name / "study.py") for name in (
                               "west_ground_background_surface", "west_residual_edit_budget")},
                           historical_reference_read_before_lock=False, formal_confirmation_scored=False))
    reports = {}
    for title, (days, key, target, cap) in scopes.items():
        all_rows = []
        for day in days:
            calls = calls_by_date[day, key]
            _, links, role = edit.scene_data(cfar, r, data, project, day, key, calls)
            short = half.reader.support_only(r, project, data, day, calls[:, 1:], pulses=64, columns=17)
            view = "cal" if day in r.wind["EARLY"] else "full"
            matrix, _ = surface.extract(r, data, day, calls, view)
            ground = np.isfinite(matrix).all(axis=1)
            if key == "full":
                assert (int(short.sum()), int(ground.sum())) == EXPECTED[day]
            all_rows.append((calls, links, role, short, ground))
            print(title, day, {n: int(v.sum()) for n, v in partition(short, ground).items()}, flush=True)
        score, links, role, service = edit.merge(all_rows)
        masks = partition(service["short_vh"], service["classic_high"])
        budgets = summary(edit, score, links, role, masks, target, cap, cut)
        reports[title] = dict(reference_ships=links.shape[1], covered_candidates=len(score),
                              target=target, area_cap=cap, scope_rules=budgets)
        print(title, {n:v["at_amplitudes"]["1.0"]["chosen_threshold"]["maximum_matches"]
                      for n,v in budgets.items()}, flush=True)
    r.engine.save(destination / "results.json", dict(scopes=reports, lock_sha256=digest(lock),
                                                     formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    p = parser.parse_args()
    if not all((HERE / name).exists() == p.verify for name in NAMES):
        raise FileExistsError("Use --verify only with prior intact receipts")
    with TemporaryDirectory(prefix="west_rd_support_", dir=p.data) as temp:
        f = Path(temp)
        real_run(p.project, p.data, f)
        if p.verify:
            for name in NAMES:
                assert (HERE / name).read_bytes() == (f / name).read_bytes(), name
            v = dict(byte_exact_sha256={name:digest(HERE/name) for name in NAMES}, formal_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(v, indent=2)+"\n", encoding="utf8")
        else:
            for name in NAMES:
                (f/name).replace(HERE/name)


if __name__ == "__main__":
    main()
