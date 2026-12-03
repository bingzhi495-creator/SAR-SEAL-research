"""Count immutable old-cut fallback roles using shorter real VH support."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

from short_support import DATES, HERE, PUBLIC, WINDOWS, measure_support


ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXPECTED = Counter(tp=136, explicit_nonship=210, unmatched=420, duplicate=1, ignored=21)
EXTRA_BUDGET = 3


def counted(roles, where):
    counts = Counter(roles[where])
    if set(counts) - set(ROLES):
        raise ValueError("unexpected original matcher role")
    return {k: int(counts[k]) for k in ROLES}


def read_day(r, cfar, project, data, day):
    calls = r.engine.original(data, day, "full")
    positions, inverse = np.unique(calls[:, 1:].astype(int), axis=0, return_inverse=True)
    np.testing.assert_array_equal(positions[inverse], calls[:, 1:])
    _, geometry, n_chips = measure_support(r, project, data, day, positions)
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), False)
    assignments = [row for row in graph.mark(calls) if row[0] >= r.CUT]
    high = calls[:, 0] >= r.CUT
    ranked_indexes = np.asarray([row[3] for row in assignments], dtype=np.intp)
    order = np.argsort(-calls[:, 0], kind="stable")
    np.testing.assert_array_equal(ranked_indexes, order[high[order]])
    roles = np.asarray([row[1] for row in assignments])
    totals = counted(roles, np.ones(len(roles), bool))
    result = {"source_chips": n_chips, "original_high": int(high.sum()), "roles": totals, "windows": {}}
    for p, b in WINDOWS:
        ready = geometry[p, b]["finite_nonzero"][inverse[ranked_indexes]]
        have, missing = counted(roles, ready), counted(roles, ~ready)
        if Counter(have) + Counter(missing) != Counter(totals):
            raise ValueError("conditional role counts do not sum to original roles")
        result["windows"][f"{p}x{b}"] = {"measured": have, "fallback": missing}
    return result


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "dense_later_replay", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    if tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) != DATES:
        raise ValueError("ordinary West dates changed")
    days = {day: read_day(r, cfar, project, data, day) for day in DATES[2:]}
    pooled = {k: sum(d["roles"][k] for d in days.values()) for k in ROLES}
    if Counter(pooled) != EXPECTED or sum(pooled.values()) != 788:
        raise ValueError("did not reproduce the original high-recall roles")
    windows = {}
    for key in next(iter(days.values()))["windows"]:
        aggregate = {stage: {role: sum(d["windows"][key][stage][role] for d in days.values()) for role in ROLES}
                     for stage in ("measured", "fallback")}
        fixed = aggregate["fallback"]["explicit_nonship"]
        aggregate["fallback_known_nonship_exceeds_budget"] = fixed > EXTRA_BUDGET
        aggregate["extra_if_every_original_fallback_retained"] = sum(
            aggregate["fallback"][x] for x in ("explicit_nonship", "duplicate", "unmatched"))
        windows[key] = aggregate
    return dict(nominal_extra_budget=EXTRA_BUDGET, original_roles=pooled, by_day=days, windows=windows,
                scope="late ordinary full scope, original high score retained for every uncovered candidate",
                original_cut=r.CUT, fixed_original_matcher_roles=True,
                formal_confirmation_scored=False, wrote_signal_or_positions=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    report = run(args.project, args.data)
    (HERE / "fallback_roles.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["original_roles"], {name: value["fallback"] for name, value in report["windows"].items()})


if __name__ == "__main__":
    main()
