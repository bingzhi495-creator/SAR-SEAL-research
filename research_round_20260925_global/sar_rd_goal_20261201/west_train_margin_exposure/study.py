"""Link measured operating margins to the exact published fit sample exposure."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GROUND = PUBLIC / "west_ground_background_surface"
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
WIDTHS = (.25, .50, 1.)
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def histogram(roles, select, weights):
    return {r: {"objects": int(np.count_nonzero(select & (roles == r))),
                "slots": None if weights is None else int(weights[select & (roles == r)].sum())} for r in ROLES}


def pairs_for_frame(calls, roles, dates, eligible):
    positive, negative = (np.flatnonzero(eligible & (roles == r)) for r in ROLES[:2])
    within_date = dates[positive, None] == dates[None, negative]
    comparable = abs(calls[positive, None, 0] - calls[None, negative, 0]) <= .25
    map_place = calls[:, 1:].astype(int) // 512
    same_block = (map_place[positive, None] == map_place[None, negative]).all(axis=2)
    return positive, negative, {
        "same_date": within_date & comparable,
        "same_date_same_block": within_date & comparable & same_block,
    }


def pair_summary(calls, roles, dates, eligible, batches):
    good, bad, matrices = pairs_for_frame(calls, roles, dates, eligible)
    report = {}
    for name, valid in matrices.items():
        result = {
            "pair_edges": int(valid.sum()),
            "ships_touching_a_pair": int(valid.any(axis=1).sum()),
            "explicit_nonship_touching_a_pair": int(valid.any(axis=0).sum()),
            "maximum_disjoint_pairs": int(np.count_nonzero(
                maximum_bipartite_matching(csr_matrix(valid), perm_type="column") >= 0)),
        }
        if batches is not None:
            fit_edges = np.zeros((len(calls), len(calls)), dtype=bool)
            fit_edges[np.ix_(good, bad)] = valid
            result["updates_containing_any_pair_by_seed"] = {
                seed: int(fit_edges[rows[:, :, None], rows[:, None, :]].any(axis=(1, 2)).sum())
                for seed, rows in batches.items()
            }
        report[name] = result
    return report


def describe(calls, roles, dates, observed, cuts, batches=None):
    slot = None if batches is None else np.sum([
        np.bincount(rows.ravel(), minlength=len(calls)) for rows in batches.values()
    ], axis=0)
    result = {}
    for date in ("pooled", *np.unique(dates)):
        use = np.ones(len(roles), dtype=bool) if date == "pooled" else dates == date
        record = {
            "all_roles": histogram(roles, use, slot),
            "all_readable_roles": (histogram(roles, use & observed, slot) if batches is not None else None),
            "by_threshold": {},
        }
        for cut_name, cut in cuts.items():
            margin = calls[:, 0] - cut
            bands = {}
            for width in WIDTHS:
                sides = {"below_cut": (margin >= -width) & (margin < 0),
                         "at_or_above_cut": (margin >= 0) & (margin <= width)}
                eligible = observed & use & (sides["below_cut"] | sides["at_or_above_cut"])
                bands[str(width)] = {
                    side: {
                        "all": histogram(roles, use & within, slot),
                        "readable": histogram(roles, use & within & observed, slot),
                    }
                    for side, within in sides.items()
                }
                bands[str(width)]["physical_support_pairs_within_quarter_logit"] = pair_summary(
                    calls, roles, dates, eligible, batches if date == "pooled" else None)
            record["by_threshold"][cut_name] = bands
        result[date] = record
    return result


def training_frames(r, surface, project, data, ground_lock):
    parts = []
    for day in EARLY:
        bank = r.engine.open_bank(data, project, day, "train")
        held = r.engine.original(data, day, "full")
        if set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, held[:, 1:])):
            raise ValueError("Training and held center roles overlap")
        picks, classes, _ = r.engine.labelled(data, project, day, bank.calls)
        known = classes > 0
        calls = bank.calls[picks[known]]
        role = np.where(classes[known] == 2, "tp", "explicit_nonship")
        fields, _ = surface.extract(r, data, day, calls, "train")
        kept = np.isfinite(fields).all(axis=1)
        expected = ground_lock["training"]["train_by_date"][day]
        if dict(ships=int((role[kept] == "tp").sum()),
                explicit_nonship=int((role[kept] == "explicit_nonship").sum())) != expected:
            raise ValueError("Exact archived training admission did not reproduce")
        parts.append((calls[kept], role[kept], np.repeat(day, int(kept.sum())), kept[kept]))
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))


def fold_archive(r, surface, project, data, days, cuts, original):
    parts = []
    for day in days:
        calls = r.engine.original(data, day, "full")
        checksum = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
        if checksum != original[f"{day}/full"]:
            raise ValueError("Original historical candidate bank changed")
        if day in EARLY:
            truth, grid = r.engine.references(project, data, day)
            scene, _ = r.engine.scene(calls, r.engine.sphere(calls, grid), truth)
        else:
            origin = r.engine.audit.origin(data, day, calls)
            truth = r.engine.audit.references(project, data, day, origin)["full"]
            scene = r.engine.scene_for(calls, truth, origin)
        observed = np.zeros(len(calls), dtype=bool)
        use = np.logical_or.reduce([np.abs(calls[:, 0] - cut) <= 1. for cut in cuts.values()])
        fields, _ = surface.extract(r, data, day, calls[use], "cal" if day in EARLY else "full")
        observed[use] = np.isfinite(fields).all(axis=1)
        roles = np.empty(len(calls), dtype="U17")
        for _, role, _, index in scene.mark(calls):
            roles[index] = role
        parts.append((calls, roles, np.repeat(day, len(calls)), observed))
        counts = Counter(roles[use])
        print(day, len(calls), int(use.sum()), int(observed.sum()), dict(counts), flush=True)
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))


def self_check():
    calls = np.array([[-1., 10, 10], [-.9, 12, 11], [-1.1, 515, 12], [-.9, 18, 18]])
    roles = np.array(["tp", "explicit_nonship", "tp", "unmatched"])
    summary = pair_summary(calls, roles, np.repeat("d", 4), np.ones(4, dtype=bool), None)
    assert summary["same_date"]["pair_edges"] == 2
    assert summary["same_date"]["maximum_disjoint_pairs"] == 1
    assert summary["same_date_same_block"]["pair_edges"] == 1


def run(project, data, output):
    self_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / d) for d in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    surface = SimpleNamespace(**runpy.run_path(str(GROUND / "study.py")))
    sampler = SimpleNamespace(**runpy.run_path(str(PUBLIC / "native_rd_parent_teacher/models.py")))
    original = load(PUBLIC / "west_annotation_priority/lock.json")["candidate_sha256"]
    cuts = load(PUBLIC / "west_july_association_radius/lock.json")["fixed_cuts"]
    prior = load(GROUND / "lock.json")
    accepted = training_frames(r, surface, project, data, prior)
    y = accepted[1] == "tp"
    batches = {seed: sampler.balanced_batches(y, int(seed), prior["training"]["updates"],
                                               prior["training"]["batch_size"])
               for seed in prior["training"]["exposure"]}
    hashes = {seed: sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest() for seed, rows in batches.items()}
    if hashes != {seed: v["batch_indices_sha256"] for seed, v in prior["training"]["exposure"].items()}:
        raise ValueError("Fit selection, row order or training exposure changed")
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "exact_prior_fit_lock_sha256": digest(GROUND / "lock.json"),
        "confirmed_training_counts": prior["training"]["train_by_date"],
        "verified_original_batch_sha256": hashes,
        "margin_widths": WIDTHS, "score_cuts": cuts, "late_reference_read_before_lock": False,
        "formal_confirmation_scored": False,
    })
    archive = {
        "training": describe(*accepted, cuts, batches),
        "july_holdout": describe(*fold_archive(r, surface, project, data, EARLY, cuts, original), cuts),
        "late_full": describe(*fold_archive(r, surface, project, data, LATE, cuts, original), cuts),
        "actual_updates_per_seed": prior["training"]["updates"],
        "sample_slots_per_seed": prior["training"]["sample_slots"],
        "formal_confirmation_scored": False,
    }
    write(output / "results.json", archive)
    print("Completed exact margin and batch replay", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="prior_fit_verify_", dir=HERE) as tmp:
            work = Path(tmp)
            run(a.project, a.data, work)
            names = ("lock.json", "results.json")
            if any((work / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent replay differs")
        write(HERE / "verification.json", {"byte_identical_independent_replay": True, "synthetic_controls_passed": True,
                                           "file_sha256": {name: digest(HERE / name) for name in (*names, "study.py")}})
    else:
        run(a.project, a.data, HERE)


if __name__ == "__main__":
    main()
