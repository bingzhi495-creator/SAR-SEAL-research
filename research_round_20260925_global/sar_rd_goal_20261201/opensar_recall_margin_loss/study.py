"""Train fixed-exposure alternatives around the weak-ship recall margin."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from loss import positive_indices, ranking_loss

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = runpy.run_path(str(PUBLIC / "opensar_iw3_exposure_weighting/study.py"))
FRONTIER = runpy.run_path(str(PUBLIC / "opensar_swath_false_budget/study.py"))
ARMS = ("original", "all", "lowest", "boundary", "random")
PROTOCOL = "edc1dee0fa4ab2ce617e4de5bd1f0123decb34d036329249a2c018d86f0211e4"
OLD_LOCK = PUBLIC / "opensar_iw3_exposure_weighting/calibration.json"


def fit(old, added, mean, deviation):
    x, hand = BASE["tensors"](old + added, mean, deviation)
    labels = torch.tensor([1.] * 16 + [0.] * 16)
    earlier = json.loads(OLD_LOCK.read_bytes())["training"]["equal_object"]
    training = {name: [] for name in ARMS}
    family = {name: [] for name in ARMS}
    for j, seed in enumerate(BASE["SEEDS"]):
        ids = BASE["exposure_plans"](old, added, seed)["equal_object"]
        batch_hash = sha256(ids.astype("<i4").tobytes()).hexdigest()
        if batch_hash != earlier[j]["batch_index_sha256"]:
            raise ValueError("Earlier equal-object batch sequence did not reproduce")
        rng = np.random.default_rng(seed + 6317)
        controls = torch.tensor(np.stack([rng.choice(16, 4, replace=False) for _ in ids]))
        for arm in ARMS:
            torch.manual_seed(seed)
            model = BASE["MODEL"]["SpectrumHead"](True)
            start = BASE["digest"](model)
            if start != earlier[j]["start_sha256"]:
                raise ValueError("Earlier equal-object initialization did not reproduce")
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(ids) - 1, eta_min=.0001)
            positive_selected = np.zeros(16, dtype=int)
            for step, batch in enumerate(ids):
                opt.zero_grad(set_to_none=True)
                logits = model(x[batch], hand[batch])
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                if arm != "original":
                    loss = .5 * (loss + ranking_loss(logits, arm, controls[step]))
                    detached = logits.detach()[:16]
                    chosen = positive_indices(detached, arm, controls[step])
                    sorted_order = torch.argsort(detached, stable=True)
                    rank_at_slot = torch.argsort(sorted_order)
                    positive_selected[rank_at_slot[chosen].numpy()] += 1
                loss.backward()
                opt.step()
                if step + 1 < len(ids):
                    schedule.step()
            result = BASE["digest"](model)
            if arm == "original" and result != earlier[j]["fit_sha256"]:
                raise ValueError("Original fitted model parameters differ")
            family[arm].append(model.eval())
            training[arm].append({"seed": seed, "updates": len(ids), "training_slots": int(ids.size),
                                  "parameters": sum(t.numel() for t in model.parameters()),
                                  "start_sha256": start, "fit_sha256": result,
                                  "batch_index_sha256": batch_hash,
                                  "last_loss": float(loss.detach()),
                                  "ascending_positive_rank_exposures": positive_selected.tolist(),
                                  "negative_max_ranked_slots": 2 * len(ids) if arm != "original" else 0})
            print(f"Trained {arm} seed {seed}", flush=True)
    return family, training


def outcome(values, y, cuts):
    shared = BASE["outcome"](values, y, cuts)
    curve = FRONTIER["staircase"](values, y.astype(int))
    counts = [max(tp for fp,tp in curve.items() if fp <= cap) for cap in (0,1,3)]
    return shared | {"posthoc_best_ships_at_0_1_3_known_nonships": counts,
                     "posthoc_joint_90_80_possible": any(
                         tp >= 9 * fp and 5 * tp >= 4 * int(y.sum()) for fp, tp in curve.items())}


def main():
    parser = ArgumentParser(description=__doc__)
    for role in ("project", "data", "output"):
        parser.add_argument(role, type=Path)
    args = parser.parse_args()
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Registered comparison protocol changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = BASE["calibration"]
    calibration.__globals__["fit"] = fit
    calibration.__globals__["PROTOCOL"] = PROTOCOL
    state, levels, signature, manifest = calibration(args.project, args.data, args.output / "calibration.json")
    replay = BASE["evaluate"]
    replay.__globals__["outcome"] = outcome
    replay.__globals__["ARMS"] = ARMS
    observed = replay(state, levels, signature, manifest)
    earlier = json.loads((OLD_LOCK.parent / "receipt.json").read_bytes())
    def restored(loaded):
        return {key: value for key,value in loaded.items() if not key.startswith("posthoc_best_")
                and key != "posthoc_joint_90_80_possible" and key != "paired_change_vs_original_fpr5"}
    for m, scopes in observed["results"].items():
        for sw, centers in scopes.items():
            for shift, modes in centers.items():
                if restored(modes["original"]) != restored(earlier["results"][m][sw][shift]["equal_object"]):
                    raise ValueError("Earlier model evaluation differs under the recovered same samples")
    observed["earlier_equal_object_evaluation_matches"] = True
    BASE["dump"](args.output / "receipt.json", observed)


if __name__ == "__main__":
    main()
