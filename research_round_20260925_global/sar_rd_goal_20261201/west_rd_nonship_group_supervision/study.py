"""Audit independent nonship-only reference groups on the ordinary West train grid."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
MARGIN_RADII = (50., 100., 200.)
MIN_GROUPS = 6
ARMS = ("union_physical", "group_frequency", "group_real")
FILES = ("intake.json", "lock.json", "results.json")
spec = spec_from_file_location("rescue_training", PUBLIC/"west_rd_missed_nonship_training/study.py")
rescue = module_from_spec(spec)
spec.loader.exec_module(rescue)
parent, base, io = rescue.parent, rescue.base, rescue.io


def components(links, size):
    owner = list(range(size))
    def root(ref):
        while ref != owner[ref]:
            owner[ref] = owner[owner[ref]]
            ref = owner[ref]
        return ref

    for group in links.values():
        first = group[0]
        for ref in group[1:]:
            left, right = root(first), root(ref)
            owner[max(left, right)] = min(left, right)
    groups = {}
    for row, refs in links.items():
        key = root(refs[0])
        record = groups.setdefault(key, (set(), []))
        record[0].update(refs)
        record[1].append(row)
    return list(groups.values())


def check():
    linked = {0: [1, 2], 1: [2, 3], 3: [7, 8], 4: [8], 5: [9]}
    out = components(linked, 10)
    assert out == [({1, 2, 3}, [0, 1]), ({7, 8}, [3, 4]), ({9}, [5])]
    records = [refs for refs, rows in out if 3 not in refs and any(len(linked[row]) > 1 for row in rows)]
    assert records == [{7, 8}]


def training_groups(points, events, roles, admitted, prior_rows, old_margin, flag, coordinates):
    support = flag > 0
    tree = cKDTree(events)
    known_distance, known_idx = tree.query(points[prior_rows], k=2)
    assert ((known_distance[:, 0] <= 200.) & (known_distance[:, 1] > 200.)).all()
    known = set(known_idx[:, 0])
    assert len(known) == len(prior_rows) and all(admitted[list(known)]) and all(roles[list(known)] == 1)
    all_pairs = tree.query_ball_point(points, 200., return_sorted=True)
    clean = {row: refs for row, refs in enumerate(all_pairs)
             if refs and all(admitted[refs]) and all(roles[refs] == 1)}
    ambiguous = {row for row, refs in clean.items() if len(refs) > 1}
    distances_all, closest = tree.query(points)
    groups = [part for part in components(clean, len(events)) if ambiguous.intersection(part[1])]
    blocked = [part for part in groups if known.intersection(part[0])]
    eligible = [part for part in groups if not known.intersection(part[0])]
    admitted_reps, any_references, sets = {}, {}, {}
    for radius in MARGIN_RADII:
        candidate_sets = [sorted(ambiguous.intersection(rows)) for _, rows in eligible]
        viable = [c for c in candidate_sets if np.any(distances_all[c] <= radius)]
        support_cases = []
        covered_refs = set()
        for rows in viable:
            rows = np.asarray(rows, dtype=int)
            present = rows[support[rows] & (distances_all[rows] <= radius)]
            if len(present):
                order = np.lexsort((coordinates[present, 1], coordinates[present, 0], distances_all[present]))
                best = int(present[order[0]])
                support_cases.append(best)
                covered_refs.update(clean[best])
        chosen = np.asarray(support_cases, dtype=int)
        assert len(np.unique(coordinates[chosen], axis=0)) == len(chosen)
        assert all(closest[row] in clean[row] for row in chosen)
        assert not any(known.intersection(clean[row]) for row in chosen)
        key = str(int(radius))
        admitted_reps[radius] = chosen
        any_references[key] = int(len(covered_refs))
        below = old_margin[chosen] < 0
        sets[key] = dict(
            independent_geometry_groups=len(viable), independent_physically_supported_groups=len(chosen),
            representatives_with_both_inputs=int((flag[chosen] == 3).sum()),
            representative_below_inherited_high=int(below.sum()),
            representative_within_one_logit_below=int((below & (old_margin[chosen] >= -1.)).sum()),
            nearest_distance_range_m=([float(distances_all[chosen].min()), float(distances_all[chosen].max())]
                                      if len(chosen) else None),
            representative_margin_range=([float(old_margin[chosen].min()), float(old_margin[chosen].max())]
                                         if len(chosen) else None))
    summary = dict(
        ordinary_train_candidates=len(points), prior_confirmed_nonship_identities=len(known),
        all_clean_nonship_candidate_rows=len(clean), clean_ambiguous_candidate_rows=len(ambiguous),
        official_references_touching_any_clean_ambiguous_row=len({ref for row in ambiguous for ref in clean[row]}),
        clean_ambiguous_components=len(groups), clean_components_touching_previous_supervision=len(blocked),
        largest_eligible_component_ref_count=max((len(refs) for refs, _ in eligible), default=0),
        confirmed_neighbors_of_used_representatives_by_m=any_references, radius_definitions=sets)
    return admitted_reps, summary


class NoAdmissibleTrial(Exception):
    pass


def run(project, data, output):
    check()
    original_input, original_features = base.detector_inputs, parent.features
    original_arms = parent.FIT_ARMS
    foundations, designs = {}, {}
    high = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]["frozen_threshold"]

    def capture(r, local, data, project, day, scope, *args):
        records = original_input(r, local, data, project, day, scope, *args)
        if scope == "train":
            foundations[day] = (r, *records[1:3])
        return records

    def entered(margin, old, short, old_ok, short_ok, arm):
        feature_arm = arm if arm in original_arms else "union_physical"
        matrix = original_features(margin, old, short, old_ok, short_ok, feature_arm)
        if arm == "union_physical" and len(designs) < len(foundations):
            next_day = tuple(foundations)[len(designs)]
            designs[next_day] = matrix, margin, 2*old_ok.astype(int) + short_ok
        return matrix

    def consider(matrices, margin, labels, *, loss_fn=None):
        import student

        intake, selected, old_dates = {}, {}, []
        for day, (r, bank, score) in foundations.items():
            x, inherited, support_flags = designs[day]
            np.testing.assert_array_equal(score[:, 0]-high, inherited)
            rc = bank.calls[:, 1:].astype(int)
            assert len(np.unique(rc, axis=0)) == len(rc)
            label_ids, role, _ = r.engine.labelled(data, project, day, bank.calls)
            old_has_features = support_flags[label_ids] > 0
            prior_no_ship = label_ids[(role == 1) & old_has_features]
            old_dates.append(np.repeat(day, ((role > 0) & old_has_features).sum()))
            grid, events, roles, is_train = student.product_truth(data, project, day)
            picked, intake[day] = training_groups(student.sphere(bank.calls, grid), events, roles, is_train,
                                                  prior_no_ship, inherited, support_flags, rc)
            selected[day] = x[picked[50.]], inherited[picked[50.]]
            print(day, intake[day], flush=True)
        assert sum(q["prior_confirmed_nonship_identities"] for q in intake.values()) == 68
        assert sum(q["ordinary_train_candidates"] for q in intake.values()) == 21346
        x_new = np.vstack([row[0] for row in selected.values()])
        margin_new = np.concatenate([row[1] for row in selected.values()])
        take_training = len(x_new) >= MIN_GROUPS and np.any(margin_new < 0)
        io.write(output/"intake.json", dict(
            early=intake, sample_selection_200m_class_only=True, fit_if_at_least=MIN_GROUPS,
            primary_radius_m=50, training_started=bool(take_training),
            primary_independent_groups=len(x_new), primary_below_inherited_high=int((margin_new < 0).sum()),
            primary_within_one_logit_below=int(((margin_new < 0) & (margin_new >= -1)).sum()),
            late_reference_read_for_intake=False, formal_confirmation_scored=False,
            protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()))
        if not take_training:
            raise NoAdmissibleTrial
        origin = matrices["union_physical"]
        for arm in ARMS:
            np.testing.assert_array_equal(origin, matrices[arm])
        new_dates = np.concatenate([np.repeat(day, len(z[0])) for day, z in selected.items()])
        with patch.object(rescue, "ARMS", ARMS):
            fitted, budget = rescue.fit(origin, margin, labels, np.concatenate(old_dates),
                                        x_new, margin_new, new_dates)
        budget["intake_sha256"] = sha256((output/"intake.json").read_bytes()).hexdigest()
        return fitted, budget

    gates = dict(parent.GATES)
    gates.update({arm: (arm, "union") for arm in ARMS[1:]})
    try:
        with patch.object(base, "detector_inputs", capture):
            with patch.multiple(parent, FIT_ARMS=(*original_arms, *ARMS[1:]), GATES=gates,
                                features=entered, fit=consider):
                parent.run(project, data, output, objective="class_only_nonship_group_addition",
                           protocol=HERE/"PROTOCOL_ZH.md", fit_arms=ARMS)
    except NoAdmissibleTrial:
        print("Group admission cutoff was not reached; no head was trained and no late reference read.", flush=True)
        return ("intake.json",)
    return FILES


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE / filename).exists() for filename in FILES):
        raise FileExistsError("Preserve the original class-only group evidence.")
    parent.configure_cpu()
    with TemporaryDirectory(prefix="nonship_groups_", dir=HERE) as temp:
        stage = Path(temp)
        names = run(args.project, args.data, stage)
        if args.verify:
            hashes = {}
            for name in names:
                payload = (stage/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent replay disagrees in {name}")
                hashes[name] = sha256(payload).hexdigest()
            io.write(HERE/"verification.json", dict(
                byte_exact=hashes, formal_confirmation_scored=False, fitted="results.json" in hashes))
        else:
            for name in names:
                (stage/name).replace(HERE/name)
