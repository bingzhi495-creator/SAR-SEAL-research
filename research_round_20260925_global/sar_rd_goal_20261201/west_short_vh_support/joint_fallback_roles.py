"""Union the old paired-polarization CFAR and genuinely measured short VH support."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

from fallback_roles import counted, EXPECTED, EXTRA_BUDGET, ROLES
from short_support import BASE, DATES, HERE, PUBLIC, WINDOWS, measure_support


def day_values(r, cfar, project, data, day):
    originals = {scope: r.engine.original(data, day, scope) for scope in r.engine.SCOPES}
    high = {scope: calls[calls[:, 0] >= r.CUT] for scope, calls in originals.items()}
    old_values, _ = cfar.measure(r, data, day, high)
    positions, inverse = np.unique(np.vstack([calls[:, 1:] for calls in high.values()]).astype(int),
                                   axis=0, return_inverse=True)
    _, short, n_chips = measure_support(r, project, data, day, positions)
    result = {}
    cursor = 0
    for scope, calls in high.items():
        idx = inverse[cursor:cursor + len(calls)]
        cursor += len(calls)
        np.testing.assert_array_equal(calls[:, 1:], positions[idx])
        graph, _, _ = cfar.attach(r, data, project, day, scope, (originals[scope], calls, None), False)
        observations = graph.mark(calls)
        rank = np.argsort(-calls[:, 0], kind="stable")
        exact_rows = np.flatnonzero(originals[scope][:, 0] >= r.CUT)[rank]
        np.testing.assert_array_equal(exact_rows, [record[3] for record in observations])
        roles = np.asarray([row[1] for row in observations])
        if any(graph.neighbors[row[3]][0] for row in observations if row[1] == "explicit_nonship"):
            raise ValueError("explicit nonship has an eligible ship reference")
        cfar_valid = np.isfinite(old_values[scope]).all(axis=1)
        if len(cfar_valid) != len(calls):
            raise ValueError("old CFAR support does not match high-candidate order")
        entries = {"old_97_cfar": cfar_valid}
        for p, b in WINDOWS:
            entries[f"old_or_{p}x{b}"] = cfar_valid | short[p, b]["finite_nonzero"][idx]
        by_window = {}
        for name, ready in entries.items():
            measured, fallback = counted(roles, ready[rank]), counted(roles, ~ready[rank])
            upper = BASE.capacity(graph, calls, ready)
            by_window[name] = dict(measured=measured, fallback=fallback, optimal_measured_ship_upper=upper,
                                   original_high_measured=int(ready.sum()))
        result[scope] = {"original_roles": counted(roles, np.ones(len(calls), bool)), "native_vh_chips": n_chips,
                         "all_original_high_ship_upper": BASE.capacity(graph, calls, np.ones(len(calls), bool)),
                         "measurement_modes": by_window}
    print(day, {mode: block["fallback"]["explicit_nonship"] for mode, block in result["full"]["measurement_modes"].items()},
          flush=True)
    return result


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "dense_later_replay", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    if tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) != DATES:
        raise ValueError("ordinary West dates changed")
    days = {day: day_values(r, cfar, project, data, day) for day in DATES[2:]}
    totals = {}
    for scope in r.engine.SCOPES:
        A, B = [days[day][scope] for day in DATES[2:]]
        original = {k: A["original_roles"][k] + B["original_roles"][k] for k in ROLES}
        if scope == "full" and Counter(original) != EXPECTED:
            raise ValueError("original role counts changed")
        measurements = {}
        for name, a in A["measurement_modes"].items():
            b = B["measurement_modes"][name]
            combine = {stage: {role: a[stage][role] + b[stage][role] for role in ROLES}
                       for stage in ("measured", "fallback")}
            combine["optimal_measured_ship_upper"] = a["optimal_measured_ship_upper"] + b["optimal_measured_ship_upper"]
            combine["original_high_measured"] = a["original_high_measured"] + b["original_high_measured"]
            combine["known_nonship_fallback_exceeds_budget"] = combine["fallback"]["explicit_nonship"] > EXTRA_BUDGET
            measurements[name] = combine
        totals[scope] = dict(original_roles=original, measurement_modes=measurements,
                             all_original_high_ship_upper=A["all_original_high_ship_upper"]+B["all_original_high_ship_upper"])
    if totals["full"]["measurement_modes"]["old_97_cfar"]["fallback"]["explicit_nonship"] != 36:
        raise ValueError("old 97-wide fallback does not reproduce the reported explicit nonship total")
    return dict(late_original_high_only=True, original_cut=r.CUT, original_roles_frozen=True,
                cfars_require_old_pair_support=True, keep_unmeasured_at_original_cut=True,
                nominal_full_area_extra_budget=EXTRA_BUDGET, by_day=days, by_scope=totals,
                formal_confirmation_scored=False, measurement_cached=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    options = parser.parse_args()
    result = run(options.project, options.data)
    (HERE / "joint_fallback_roles.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
