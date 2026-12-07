"""Run the fixed same-Doppler flank ablation on geographically isolated OpenSAR windows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from flank import ARMS, FlankModel, features

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = runpy.run_path(str(PUBLIC / "opensar_iw3_exposure_weighting/study.py"))
FRONTIER = runpy.run_path(str(PUBLIC / "opensar_swath_false_budget/study.py"))
EARLIER = PUBLIC / "opensar_iw3_exposure_weighting"
PROTOCOL = "3ceded9c50636173987bb06858f0ebd1b114a8732f758a99862d3996d67751ff"


def batch_inputs(rows, mean, deviation):
    maps, manual = BASE["tensors"](rows, mean, deviation)
    images = {name: torch.from_numpy(np.stack([r[3][name] for r in rows]))
              for name in ARMS if name != "original"}
    return maps, manual, images


def fit(old, added, mean, deviation):
    source = old + added
    maps, hand, images = batch_inputs(source, mean, deviation)
    target = torch.tensor([1.] * 16 + [0.] * 16)
    seed_ref = json.loads((EARLIER / "calibration.json").read_bytes())["training"]["equal_object"]
    record = {name: [] for name in ARMS}
    family = {name: [] for name in ARMS}
    for seed, reference in zip(BASE["SEEDS"], seed_ref, strict=True):
        ids = BASE["exposure_plans"](old, added, seed)["equal_object"]
        digest = sha256(ids.astype("<i4").tobytes()).hexdigest()
        if digest != reference["batch_index_sha256"]:
            raise ValueError("Previous object-balanced batch sequence differs")
        augmented_starts = set()
        for name in ARMS:
            torch.manual_seed(seed)
            model = (BASE["MODEL"]["SpectrumHead"](True) if name == "original" else FlankModel())
            old_branch = model if name == "original" else model.old
            if BASE["digest"](old_branch) != reference["start_sha256"]:
                raise ValueError("Most recent baseline initialization differs")
            initial = BASE["digest"](model)
            if name != "original":
                augmented_starts.add(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(ids) - 1, eta_min=.0001)
            for step, batch in enumerate(ids):
                optimizer.zero_grad(set_to_none=True)
                inputs = (maps[batch], hand[batch])
                if name != "original":
                    inputs = (*inputs, images[name][batch])
                loss = F.binary_cross_entropy_with_logits(model(*inputs), target)
                loss.backward()
                optimizer.step()
                if step + 1 < len(ids):
                    scheduler.step()
            finished = BASE["digest"](model)
            if name == "original" and finished != reference["fit_sha256"]:
                raise ValueError("Most recent baseline fit differs")
            record[name].append({"seed": seed, "initial_sha256": initial,
                                 "updated_sha256": finished, "batch_index_sha256": digest,
                                 "updates": len(ids), "training_slots": int(ids.size),
                                 "last_loss": float(loss.detach()),
                                 "parameters": sum(t.numel() for t in model.parameters())})
            family[name].append(model.eval())
            print(f"Trained {name}, seed {seed}", flush=True)
        if len(augmented_starts) != 1:
            raise ValueError("Augmented arms did not share a single initial model")
    return family, record


def score(rows, family, classic, mean, deviation):
    maps, hand, images = batch_inputs(rows, mean, deviation)
    values = {}
    with torch.inference_mode():
        for name, models in family.items():
            inputs = (maps, hand) if name == "original" else (maps, hand, images[name])
            values[name] = np.stack([model(*inputs).numpy().astype(np.float64) for model in models])
    for name, pred in classic.items():
        values[name] = BASE["REFERENCE"]["score"](rows, name, pred)[None, :]
    return values


def outcome(values, y, cuts):
    metrics = BASE["outcome"](values, y, cuts)
    curve = FRONTIER["staircase"](values, y.astype(int))
    return metrics | {"posthoc_best_ships_at_0_1_3_known_nonships": [
        max(tp for f,tp in curve.items() if f <= n) for n in (0,1,3)]}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Frozen comparison scope changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = BASE["calibration"]
    calibration.__globals__.update(callback=features, fit=fit, score=score, PROTOCOL=PROTOCOL)
    state, cutoffs, signature, manifest = calibration(args.project, args.data, args.output/"calibration.json")
    replay = BASE["evaluate"]
    replay.__globals__.update(outcome=outcome, ARMS=ARMS)
    results = replay(state, cutoffs, signature, manifest)
    prior = json.loads((EARLIER/"receipt.json").read_bytes())["results"]
    for m, scopes in results["results"].items():
        for sw, centers in scopes.items():
            for center, arms in centers.items():
                for key in ("locked", "partial_auc_fpr5", "posthoc_recall80"):
                    if arms["original"][key] != prior[m][sw][center]["equal_object"][key]:
                        raise ValueError("Earlier baseline results changed")
    results["original_equal_object_receipt_reproduced"] = True
    BASE["dump"](args.output/"receipt.json", results)


if __name__ == "__main__":
    main()
