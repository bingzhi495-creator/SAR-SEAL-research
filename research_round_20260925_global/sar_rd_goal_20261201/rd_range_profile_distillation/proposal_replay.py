"""Post-lock slant-only check at rounded shifts observed in true proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from profile_distill import HERE, NAMES, WIDTH, configure_torch, digest, fit_all, logit_views
from profile_distill import metric, model_digest, range_inputs, write_json


SELECTORS = ("nearest", "largest_original_score")


def load_joined(cohort_path, proposal_path):
    with np.load(cohort_path, allow_pickle=False) as cohort, np.load(proposal_path, allow_pickle=False) as proposal:
        use = (cohort["split"] == "held") & (cohort["y"] == 1)
        if use.shape != (306,) or int(use.sum()) != 119:
            raise ValueError("registered held ship count changed")
        expected = {key for method in SELECTORS for key in (method, method + "_supported")}
        if not expected.issubset(proposal.files):
            raise ValueError("proposal sidecar schema changed")
        views = cohort["rd"][use]
        obs = {}
        for method in SELECTORS:
            data = proposal[method]
            support = proposal[method + "_supported"]
            if data.shape != (len(use), 2) or support.shape != use.shape or support.dtype != bool:
                raise ValueError("proposal sidecar does not follow the registered cohort row alignment")
            if np.any(support & ~np.isfinite(data).all(axis=1)) or np.any(support & (cohort["split"] != "held")):
                raise ValueError("proposal support payload is not finite, held-only measurements")
            obs[method] = data[use], support[use]
    return views, obs


def run(cohort, sidecar, output):
    lock_path = HERE / "lock.json"
    lock_hash = digest(lock_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["calibration_or_held_inputs_materialized_before_lock"] or digest(HERE / "profile_distill.py") != lock["sha256"]["runner"]:
        raise ValueError("unexpected primary fit lock or source")
    nets, _ = fit_all(cohort)
    for name, fits in nets.items():
        if [model_digest(head) for head in fits] != lock["model_parameter_sha256"][name]:
            raise ValueError("proposal replay was not derived from the primary fitted model")
    views, observations = load_joined(cohort, sidecar)
    f, pooled = range_inputs(views)
    x = torch.from_numpy(f)
    predicted = {name: np.stack([logit_views(head, x) for head in nets[name]]).mean(0).argmax(-1)
                 for name in NAMES[:3]}
    predicted.update(rd_pool3_peak=pooled, center=np.full_like(pooled, WIDTH // 2))
    aggregate = {}
    for selector, (data, support) in observations.items():
        b = np.zeros(len(data), dtype=int)
        b[support] = np.rint(data[support, 0]).astype(int)
        ix = np.flatnonzero(support & (abs(b) <= WIDTH // 2))
        if not len(ix):
            raise ValueError("no held proposals within the registered 17-column range")
        starts = WIDTH // 2 + b[ix]
        measures = {}
        for arm, pred in predicted.items():
            correction = pred[ix, starts] - WIDTH // 2
            measures[arm] = {"relative_to_integer_applied_shift": metric(correction + b[ix]),
                             "relative_to_measured_continuous_shift": metric(correction + data[ix, 0])}
        aggregate[selector] = {
            "held_ships_with_reference": len(data), "with_matched_proposal": int(support.sum()),
            "rounded_shift_within8": len(ix), "matched_outside_registered_shifts": int(support.sum()) - len(ix),
            "admitted_median_abs_measured_range_cols": float(np.median(abs(data[ix, 0]))),
            "admitted_median_abs_unreplayed_slow_time_pulses": float(np.median(abs(data[ix, 1]))),
            "admitted_by_rounded_abs_shift": {str(i): int(sum(abs(b[ix]) == i)) for i in range(9)},
            "results": measures}
        print(selector, len(ix), "of", int(support.sum()), "matches", flush=True)
    if digest(lock_path) != lock_hash:
        raise ValueError("primary fit lock changed")
    write_json(output, {"primary_fit_lock_sha256": lock_hash, "locked_models_reproduced_by_parameter_digest": True,
                        "sidecar_alignment": "same row order as original admitted ordinary cohort",
                        "source": "real scene proposal range offsets, replayed at nearest integer",
                        "slow_time_shift_applied": False, "models_retrained_on_matched_proposals": False,
                        "results": aggregate, "formal_data_read": False, "row_outputs_written": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("proposal_offsets", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "proposal_replay.json")
    args = p.parse_args()
    configure_torch()
    run(args.cohort, args.proposal_offsets, args.output)


if __name__ == "__main__":
    main()
