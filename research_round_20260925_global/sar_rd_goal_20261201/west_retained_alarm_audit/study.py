"""Audit geometry and waveform limits on the retained historical native RD alert list."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "west_quarter_splitguard_consensus"
QUARTER = ROOT / "west_quarter_guard_exchange"
FILES = ("lock.json", "results.json")
LABELS = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
CHARGED = ("explicit_nonship", "unmatched", "duplicate")
RADII = (120, 160, 200, 240, 280)


def load(path):
    return SimpleNamespace(**runpy.run_path(str(path)))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def count(roles):
    found = Counter(roles)
    return {role: int(found[role]) for role in LABELS}


def supported_removal(roles, support, vessel_edge):
    return support & ~vessel_edge & np.isin(roles, CHARGED[:2])


def geometry(core, assoc, graph, calls):
    original = graph.mark(calls)
    ids = np.asarray([x[3] for x in original], dtype=int)
    positions = graph.positions[ids]
    reference = np.asarray([point for _, point in graph.events])
    is_ship = np.asarray([role == "ship" for role, _ in graph.events])
    is_nonship = np.asarray([role == "nonship" for role, _ in graph.events])
    known_refs = reference[is_ship | is_nonship]
    by_radius, states, ship_states = {}, [], []
    tree = cKDTree(reference)
    distance = cdist(positions, reference[is_ship])
    for radius in RADII:
        current = assoc.modified_scene(graph, graph.positions, reference, tree, radius)
        marked = current.mark(calls)
        if [x[3] for x in marked] != ids.tolist() or (radius == 200 and marked != original):
            raise ValueError("Candidate identity or the fixed 200 m judge changed")
        roles = np.asarray([x[1] for x in marked])
        maximum = len(assoc.best_distance(distance, radius)[0])
        incoming_ship_edges = int(np.any(distance <= radius, axis=1).sum())
        counts = count(roles)
        floor = incoming_ship_edges - maximum + counts["explicit_nonship"] + counts["unmatched"]
        if floor != sum(counts[a] for a in CHARGED) - (maximum - counts["tp"]):
            raise ValueError("Association capacity or minimum charged count mismatched")
        baseline, reached = core.identities(original), core.identities(marked)
        by_radius[radius] = dict(roles=counts, maximum_one_to_one=maximum,
                                 minimum_charged_at_maximum=floor,
                                 retained_original_ships=len(baseline & reached),
                                 original_ships_lost=len(baseline - reached),
                                 different_ships_gained=len(reached - baseline))
        states.append(roles)
        ship_states.append(reached)
    matrix = np.stack(states)
    persistent = count(matrix[2, np.all(matrix == matrix[2], axis=0)])
    bands = np.searchsorted((280., 800.), cKDTree(known_refs).query(positions)[0], side="left")
    distribution = {name: count(matrix[2, bands == j]) for j, name in
                    enumerate(("up_to_280_m", "280_to_800_m", "over_800_m"))}
    nonship = positions[matrix[2] == "explicit_nonship"]
    nearest, indexes = cKDTree(reference[is_nonship]).query(nonship)
    if np.any(nearest > 200.):
        raise ValueError("A declared nonship does not support the original radius")
    frequency = Counter(indexes)
    exact_reference = dict(alarm_rows=len(nearest), unique_nearest_references=len(frequency),
                           references_with_multiple_alerts=sum(v > 1 for v in frequency.values()),
                           alerts_by_rows_per_reference=dict(sorted(Counter(frequency.values()).items())),
                           distance_m_median=float(np.median(nearest)) if len(nearest) else None)
    return dict(radii=by_radius, invariant_roles_all_radii=persistent, nearest_known_event=distribution,
                known_nonship_linkage=exact_reference,
                ship_identities_common_all_radii=len(set.intersection(*ship_states)))


def run(project, data, output):
    q = load(QUARTER / "study.py")
    parent = load(PARENT / "study.py")
    core = load(q.BASE / "study.py")
    long = load(ROOT / "west_long_aperture_physical_guard" / "study.py")
    assoc = load(ROOT / "west_july_association_radius" / "study.py")
    short = core.load("west_native_pulse_influence/study.py")
    parent_support = core.load("west_short_vh_parent_support/study.py")
    reader = short.reader()
    bare_width = len(q.ARMS)
    width = parent.EXTRA_WIDTH

    def get(relative):
        module = core.load(relative)
        if relative == "west_native_slant_crosslook_gate/study.py":
            clusters = module.clusters

            def expand(*args, **kwargs):
                view = clusters(*args, **kwargs)
                view.values = np.pad(view.values, ((0, 0), (0, width)), constant_values=np.nan)
                return view

            module.clusters = expand
        return module

    def measure(samples):
        original = q.measure(samples)
        mass = (abs(np.asarray(samples, dtype=np.complex128)) ** 2).reshape(-1, 4, 16, 17).sum(axis=2)
        flanks = parent.flank_support(mass)
        flanks[~np.isfinite(original[:, 0])] = np.nan
        return np.column_stack((original, flanks))

    def load_run(path, *args, **kwargs):
        values = runpy.run_path(path, *args, **kwargs)
        if Path(path) == q.BASE / "study.py":
            values["load"] = get
        return values

    def score(shared, rank, state, original, cut, n, area, arm=None, threshold=None, equal=False):
        inherited = q.score(shared, rank, state, original, cut, n, area, arm, threshold, equal)
        if arm is not None:
            return inherited
        early = n != 165
        name = FILES[not early]
        receipt = read(PARENT / name)
        if receipt["selected"]["right_earlier"] != "1.0" or inherited != receipt["original"]:
            raise ValueError("Original candidate list or published lag rule changed")
        kept, reference, audits, orientations = {}, {}, {}, {}
        for day, (graph, calls, values) in state.items():
            if values.shape[1] == bare_width:
                values = np.pad(values, ((0, 0), (0, width)), constant_values=np.nan)
            accepted = ~parent.rejection(values, "right_earlier", 1.)
            calls, values = calls[accepted], values[accepted]
            reference[day] = graph.mark(calls)
            geo = geometry(core, assoc, graph, calls)
            grades, _ = long.measured(reader, parent_support.parent_sample, rank, project, data, day, calls)
            good = np.isfinite(grades).all(axis=2)
            roles = core.role_array(graph, calls)
            masks = {"width128_33": good[:, 0], "steered64_17": np.isfinite(values[:, 0]),
                     "adaptive33": good.any(axis=1), "all_alerts": np.ones(len(calls), bool)}
            masks["either128_33_or_steered64_17"] = masks["width128_33"] | masks["steered64_17"]
            mask_for_overlap = masks["width128_33"] & masks["steered64_17"]
            ship_edge = np.asarray([bool(graph.neighbors[graph.order[tuple(row[1:])]][0]) for row in calls])
            kept[day] = (graph, calls, roles, masks, ship_edge)
            orientations[day] = dict(overlap128_33_with_steered64_17=count(roles[mask_for_overlap]),
                                     total=count(roles), observed={a: count(roles[v]) for a, v in masks.items()})
            available = good.any(axis=1)
            longest = np.where(available, np.asarray(long.LENGTHS)[good.argmax(axis=1)], 0)
            orientations[day]["longest33"] = {str(p): count(roles[longest == p]) for p in (*long.LENGTHS, 0)}
            audits[day] = geo
        snapshot = rank.engine.earlier_score.snapshot
        def point(marks):
            return snapshot(rank.engine.rank_inputs(marks), cut, n, area)
        base = point(reference)
        if base != receipt["final"]["right_earlier"]["point"]:
            raise ValueError("Wrong lag-filtered parent point")
        ideal = {}
        for mode in orientations[next(iter(orientations))]["observed"]:
            markers, losses, reductions = {}, {}, {}
            for day, (graph, calls, roles, masks, ship_edge) in kept.items():
                selected = supported_removal(roles, masks[mode], ship_edge)
                marks = graph.mark(calls[~selected])
                before, after = core.identities(reference[day]), core.identities(marks)
                losses[day] = (len(before - after), len(after - before))
                reductions[day] = count(roles[selected])
                markers[day] = marks
            if any(before or after for before, after in losses.values()):
                raise ValueError("An oracle operation deleted or added a ship identity")
            bound = point(markers)
            residual = bound["fp"]
            low = bound["breakdown"].get("explicit_nonship", 0) + bound["breakdown"].get("duplicate", 0)
            ideal[mode] = dict(point=bound, removed=reductions, extra_after_all_unknown_exempt=low,
                               still_over_budget=max(0, residual - int(area // 1000)))
        sha = digest(output / FILES[0]) if not early else None
        data_out = dict(parent_sha256=digest(PARENT / name), protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                        association=audits, waveform_support=orientations, inherited=base, ideal_removal=ideal,
                        lock_sha256=sha, formal_confirmation_scored=False, optimization_updates=0)
        rank.engine.save(output / name, data_out)
        print(name, {a: row["point"]["fp"] for a, row in ideal.items()}, flush=True)
        return inherited

    with TemporaryDirectory(prefix="rd_alarm_audit_source_", dir=output) as temp:
        stage = Path(temp)
        with patch.dict(q.run.__globals__, dict(runpy=SimpleNamespace(run_path=load_run),
                                               measure=measure, score=score)):
            q.run(project, data, stage)
        for name in FILES:
            if (stage / name).read_bytes() != (QUARTER / name).read_bytes():
                raise ValueError(f"Ordinary ancestor replay differs in {name}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / f).exists() != args.verify for f in FILES):
        parser.error("Check whether audit receipts already exist")
    with TemporaryDirectory(prefix="rd_retained_alarm_audit_", dir=args.data) as temp:
        dest = Path(temp)
        run(args.project, args.data, dest)
        for f in FILES:
            if args.verify:
                if (HERE / f).read_bytes() != (dest / f).read_bytes():
                    raise ValueError(f"Independent replay differs in {f}")
            else:
                (dest / f).replace(HERE / f)
    if args.verify:
        record = dict(byte_exact={f: digest(HERE / f) for f in FILES}, formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
