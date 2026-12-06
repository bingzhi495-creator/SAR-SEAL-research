"""Test recurring historical nonship references at the fixed strong RD work point."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
STACK = HERE.parent / "west_existing_gate_stack"
CATALOGUE = HERE.parent / "west_facility_conditional" / "history.py"
RANK = ("baseline", "real3", "real2", "real1")
CONTROL = ("perm1729", "perm2026")
ALL = (*RANK, *CONTROL)
FILES = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def history_masks(tree, days, variants, positions):
    raw = {key: np.zeros(len(positions), dtype=int) for key in variants}
    covered = np.zeros(len(positions), dtype=bool)
    for i, neighbors in enumerate(tree.query_ball_point(positions, 200.)):
        if not neighbors:
            continue
        covered[i] = True
        date_count = len(np.unique(days[neighbors]))
        for key, roles in variants.items():
            if np.all(roles[neighbors] == "nonship"):
                raw[key][i] = date_count
    return {key: {depth: number >= depth for depth in (1, 2, 3)} for key, number in raw.items()}, covered


def permute(tree, roles, days, seed):
    x, y, z = tree.data.T
    longitude = np.rad2deg(np.arctan2(y, x))
    latitude = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    groups = defaultdict(list)
    for i, (day, a, b) in enumerate(zip(days, latitude, longitude, strict=True)):
        if roles[i] != "unknown":
            groups[day, int(np.floor(a * 10)), int(np.floor(b * 10))].append(i)
    rng = np.random.default_rng(seed)
    alternative = roles.copy()
    for k in sorted(groups):
        i = groups[k]
        alternative[i] = rng.permutation(roles[i])
        assert Counter(roles[i]) == Counter(alternative[i])
    assert np.array_equal(roles == "unknown", alternative == "unknown")
    return alternative


def candidates(frame, near, variants, inherited_history):
    graph, scores, masks = frame
    kept = ~masks["either"]
    calls = scores["stacked"]
    if any(graph.order[tuple(row[1:])] != i for i, row in enumerate(calls)):
        raise ValueError("The score base and reference lookup index differ.")
    tree, roles, days = near
    conditions, seen = history_masks(tree, days, variants, graph.positions)
    assert np.array_equal(conditions["real"][2], inherited_history(near, graph.positions))
    flags = {"baseline": np.zeros(len(calls), bool),
             **{f"real{k}": conditions["real"][k] for k in (1, 2, 3)},
             **{key: conditions[key][2] for key in CONTROL}}
    return graph, calls, kept, flags, seen


def choices(r, cfar, frames, cut, n, area, history, variants, inherited_history, diagnostics):
    available = {d: candidates(frame, history, variants, inherited_history) for d, frame in frames.items()}
    api = r.engine.earlier_score
    initial = {d: g.mark(a[keep]) for d, (g, a, keep, _, _) in available.items()}
    before = {d: {x[2] for x in mark if x[0] >= cut and x[1] == "tp"} for d, mark in initial.items()}
    out, coverage = {}, {}
    for method in ALL:
        rows = {d: g.mark(a[keep & ~reject[method]]) for d, (g, a, keep, reject, _) in available.items()}
        ranking = r.engine.rank_inputs(rows)
        ids = {d: {x[2] for x in m if x[0] >= cut and x[1] == "tp"} for d, m in rows.items()}
        deleted = {d: dict(Counter(x[1] for x in initial[d] if x[0] >= cut and reject[method][x[3]]))
                   for d, (_, _, _, reject, _) in available.items()}
        entry = dict(frozen=api.snapshot(ranking, cut, n, area), deleted_before_rematching=deleted,
                     identity_change={d: dict(lost=len(before[d]-got), gained=len(got-before[d])) for d, got in ids.items()})
        if diagnostics:
            goal = (4*n+4)//5
            bounds = api.summarize(ranking, n, area)
            entry.update(
                same132=api.snapshot(ranking, cfar.prefix_metrics(ranking, goal)[1], n, area),
                budget_and_precision90=api.snapshot(ranking, bounds["area_precision90"], n, area))
        out[method] = entry

    oracle = {}
    for d, (g, a, keep, _, seen) in available.items():
        base = [x for x in initial[d] if x[0] >= cut]
        coverage[d] = dict(on_history=dict(Counter(x[1] for x in base if seen[x[3]])),
                           off_history=dict(Counter(x[1] for x in base if not seen[x[3]])))
        removable = seen & np.asarray([not refs and role in ("explicit_nonship", "unmatched")
                                       for refs, role in g.neighbors])
        oracle[d] = g.mark(a[keep & ~removable])
    oracle_rank = r.engine.rank_inputs(oracle)
    optimum = dict(frozen=api.snapshot(oracle_rank, cut, n, area))
    if diagnostics:
        bounds = api.summarize(oracle_rank, n, area)
        optimum["budget_and_precision90"] = api.snapshot(oracle_rank, bounds["area_precision90"], n, area)
    return out, coverage, optimum


def run(project, data, output):
    stack = runpy.run_path(str(STACK / "study.py"))
    old_hist = runpy.run_path(str(CATALOGUE))
    ref = old_hist["catalogue"](project.resolve())
    tree, roles, days = ref
    variants = dict(real=roles, **{key: permute(tree, roles, days, int(key[4:])) for key in CONTROL})
    expected = read(HERE.parent / "historical_site_replay/calibration.json")["inventory"]["by_day"]
    inventory = {d: dict(Counter(roles[days == d])) for d in sorted(set(days))}
    assert inventory == expected
    checks = dict(protocol=digest(HERE / "PROTOCOL_ZH.md"), inherited_stack_lock=digest(STACK / "lock.json"),
                  inherited_history=digest(CATALOGUE))
    direct = {}
    lock, result = output / "lock.json", output / "results.json"

    def observer(phase, r, cfar, frames, cuts, n, area):
        late = phase == "historical"
        options, cover, oracle = choices(r, cfar, frames, cuts["stacked"], n, area, ref, variants, old_hist["veto"], late)
        baseline = options["baseline"]["frozen"]
        if not late:
            expected = read(STACK / "lock.json")["bases"]["stacked"]["variants"]["either"]["point"]
            assert baseline == expected
            eligible = [key for key in RANK if all(entry["lost"] == 0 for entry in options[key]["identity_change"].values())]
            direct["selected"] = min(eligible, key=lambda k: (
                options[k]["frozen"]["fp"],
                options[k]["frozen"]["breakdown"].get("explicit_nonship", 0), RANK.index(k)))
            r.engine.save(lock, dict(source_digests=checks, inventory=inventory,
                 permuted_source_rows={k: int((variants[k] != roles).sum()) for k in CONTROL},
                 options=options, coverage=cover, selected=direct["selected"],
                 late_read_before_lock=False, official_confirmation_scored=False))
            print("July historical-catalogue selection", direct["selected"], flush=True)
        else:
            expected = read(STACK / "results.json")["views"]["stacked"]["variants"]["either"]["point"]
            assert baseline == expected and lock.is_file()
            r.engine.save(result, dict(options=options, coverage=cover, oracle=oracle,
                 selected=direct["selected"], lock_sha256=digest(lock), official_confirmation_scored=False))

    with TemporaryDirectory(prefix="west_reference_stack_upstream_", dir=data) as tmp:
        stack["run"](project, data, Path(tmp), observer=observer)
        for name in FILES:
            assert (Path(tmp) / name).read_bytes() == (STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise FileExistsError("Check existing result files")
    with TemporaryDirectory(prefix="west_reference_stack_", dir=args.data) as directory:
        stage = Path(directory)
        run(args.project, args.data, stage)
        if args.verify:
            for name in FILES:
                assert (stage / name).read_bytes() == (HERE / name).read_bytes()
            report = dict(byte_exact={name: digest(stage / name) for name in FILES},
                          inherited_lock_and_replay_exact=True, official_confirmation_scored=False)
            (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        else:
            for name in FILES:
                (stage / name).replace(HERE / name)


if __name__ == "__main__":
    main()
