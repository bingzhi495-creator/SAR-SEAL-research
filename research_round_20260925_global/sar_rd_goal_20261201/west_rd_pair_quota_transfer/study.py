"""Replay an operational report quota derived only from the July calibration scenes."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from selection import select


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "west_rd_reversible_pair_ranking"
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
PERCENTAGES = (50, 60, 70, 80, 85, 90, 95, 100)
DIRECTION = {"inherited": 0, "pair_refined": 1, "sign_reversed": -1}
FILES = ("lock.json", "quota_results.json")


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_previous(name):
    return json.loads((PREVIOUS / f"reversible_pairs_{name}.json").read_bytes())


def quarter_readout(values, _margin, _supports):
    return 0.25 * values, {"scale": 0.25}


def quota_snapshot(r, frames, cutoff, percent, direction):
    marked, counts = {}, {}
    for day, (graph, inherited, deltas, supports) in frames.items():
        reranked = inherited[:, 0] + direction * deltas["physical_quarter"][0]
        rows, counts[day] = select(inherited[:, 0], reranked, supports["union"],
                                   cutoff=cutoff, percent=percent)
        chosen = inherited[rows].copy()
        chosen[:, 0] = reranked[rows]
        marked[day] = graph.mark(chosen)
    ranked = r.engine.rank_inputs(marked)
    if tuple(frames) == EARLY:
        ships, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    else:
        area, ships = r.engine.SCOPES["full"]
    observed = r.engine.earlier_score.snapshot(ranked, -np.finfo(np.float64).max, ships, area)
    del observed["threshold"]
    return dict(percent=percent, quota=counts, metrics=observed)


def pick_early(records, targets):
    viable = [value for value in records if all(
        value["metrics"]["days"][day].get("tp", 0) >= count for day, count in targets.items()
    )]
    if not viable:
        return None
    return min(viable, key=lambda x: (x["metrics"]["fp"],
                                      x["metrics"]["breakdown"].get("explicit_nonship", 0),
                                      -x["percent"]))


def run(project, data, output):
    prior_lock, prior_results = read_previous("lock"), read_previous("results")
    cutoff = prior_lock["baseline_high"]
    signed = load("west_signed_union_source", HERE.parent / "west_rd_signed_union" / "study.py")
    pair = load("west_reversible_pair_source", PREVIOUS / "objective.py")
    objective = pair.PairObjective(reversible=True)
    signed.configure_cpu()
    early_table, selected, late_table = {}, {}, {}
    original_ranked, original_fit = signed.ranked, signed.fit

    def fit_with_original_check(*args, **kwargs):
        models, facts = original_fit(*args, **kwargs)
        facts["pair_accounting"] = objective.receipt()
        reference = prior_lock["training"]
        for key in ("updates", "sample_slots", "initial_parameters_sha256", "exposure",
                    "last_batch_losses", "pair_accounting"):
            if facts[key] != reference[key]:
                raise ValueError(f"Previous objective reproduction changed: {key}")
        return models, facts

    def before_late(calibrated):
        inherited_full = early_table["inherited"][-1]["metrics"]
        reference = calibrated["baseline"]["ensemble"]["high"]
        if (inherited_full["days"] != reference["days"] or inherited_full["fp"] != reference["fp"]):
            raise ValueError("100% baseline quota must recreate the July frozen point")
        inherited_targets = {day: inherited_full["days"][day]["tp"] for day in EARLY}
        if tuple(inherited_targets.values()) != (21, 50):
            raise ValueError("Verified inheritance counts have changed")
        targets = {"prespecified": dict(zip(EARLY, (22, 49), strict=True)),
                   "preserve_inherited": inherited_targets}
        selected.update({criterion: {arm: pick_early(records, target) for arm, records in early_table.items()}
                         for criterion, target in targets.items()})
        return {"per_day_targets": targets, "same_trial_early_quotas": early_table,
                "selected_quota": selected, "selection_uses_only_july": True,
                "calibration_amendment_sha256": sha256((HERE / "CALIBRATION_AMENDMENT_ZH.md").read_bytes()).hexdigest()}

    def ranked_with_quota(r, frames, arm, replica, gates):
        ranking = original_ranked(r, frames, arm, replica, gates)
        if arm != "baseline" or replica != 0:
            return ranking
        if tuple(frames) == EARLY and not early_table:
            for policy, direction in DIRECTION.items():
                early_table[policy] = [quota_snapshot(r, frames, cutoff, p, direction) for p in PERCENTAGES]
        if tuple(frames) == LATE and not late_table:
            if not selected or not (output / "lock.json").is_file():
                raise ValueError("July operating quotas must be written before late evaluation")
            for policy, direction in DIRECTION.items():
                chosen = {criterion: policies[policy] for criterion, policies in selected.items()}
                late_table[policy] = {
                    "fixed_full_quota": quota_snapshot(r, frames, cutoff, 100, direction),
                    "july_frozen_quota": {
                        criterion: None if point is None else
                        quota_snapshot(r, frames, cutoff, point["percent"], direction)
                        for criterion, point in chosen.items()
                    },
                }
        return ranking

    with patch.multiple(signed, fit=fit_with_original_check, ranked=ranked_with_quota):
        signed.run(project, data, output, loss_fn=objective, objective="reversible_pair_quota",
                   protocol=HERE / "PROTOCOL_ZH.md", fit_arms=("union_physical",),
                   union_readouts={"physical_quarter": quarter_readout}, select_early=before_late)

    full = json.loads((output / "results.json").read_bytes())
    frozen = {arm: full["report"][arm]["ensemble"]["july_high"] for arm in ("baseline", "physical_quarter")}
    for arm in frozen:
        if frozen[arm] != prior_results["report"][arm]["ensemble"]["july_high"]:
            raise ValueError("Original fixed-cutoff result has changed")
    inherited_full = late_table["inherited"]["fixed_full_quota"]["metrics"]
    if (inherited_full["days"] != frozen["baseline"]["days"] or inherited_full["fp"] != frozen["baseline"]["fp"]):
        raise ValueError("100% baseline quota must recreate the late frozen point")
    signed.shared.write(output / "quota_results.json", dict(
        actual_area_km2=full["actual_area_km2"], reference_ships=full["reference_ships"],
        original_frozen_threshold=prior_lock["baseline_high"], selected_reference_cutoffs=frozen,
        full_candidate_count=full["whole_candidate_count"],
        all_rankings_quota_targets_learned_from_unmodified_july_only=True, late_quota_outcomes=late_table,
        current_lock_sha256=sha256((output / "lock.json").read_bytes()).hexdigest(),
        prior_result_sha256=sha256((PREVIOUS / "reversible_pairs_results.json").read_bytes()).hexdigest(),
        formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Use --verify to preserve the existing experiment.")
    with TemporaryDirectory(prefix="quota_replay_", dir=HERE) as work:
        output = Path(work)
        run(args.project, args.data, output)
        if args.verify:
            proofs = {}
            for name in FILES:
                payload = (output / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Deterministic replay differs in {name}")
                proofs[name] = sha256(payload).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(
                {"byte_exact": proofs, "formal_confirmation_scored": False}, sort_keys=True, indent=2
            ) + "\n", encoding="utf8")
        else:
            for name in FILES:
                (output / name).replace(HERE / name)
