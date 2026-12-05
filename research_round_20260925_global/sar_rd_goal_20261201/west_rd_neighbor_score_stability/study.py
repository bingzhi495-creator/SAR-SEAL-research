"""Evaluate local neighbor competition at a fixed candidate geometry and training budget."""
import argparse
from functools import cache
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
for folder in ("west_rd_cutoff_training_300", "west_rd_nonship_recalibration"):
    sys.path.insert(0, str(HERE.parent / folder))
import recalibrate
import train_cutoff as base

ARMS = ("global", "geometry", "shuffled", "measured")
FILES = ("lock.json", "results.json")
RADIUS = 200
SCORE_SCALE = .25
GROUP_SIZE = 64
PERMUTATION_SEED = 11029
CONTEXT_COLUMNS = 8
original_input = base.input_matrix


def overlap(distance):
    ratio = np.clip(distance / (2 * RADIUS), 0., 1.)
    return 2 / np.pi * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))


def shuffle_scores(scores):
    rng = np.random.default_rng(PERMUTATION_SEED)
    ordered = np.argsort(scores, kind="stable")
    shifted = scores.copy()
    for block in range(0, len(scores), GROUP_SIZE):
        ids = ordered[block:block + GROUP_SIZE]
        shifted[ids] = rng.permutation(scores[ids])
    return shifted


def context(calls):
    coords = calls[:, 1:] * 20
    scores = calls[:, 0]
    assert np.isfinite(calls).all()
    peers = cKDTree(coords).query_pairs(2 * RADIUS, output_type="ndarray")
    center, neighbor = np.vstack((peers, peers[:, ::-1])).T
    distance = np.linalg.norm(coords[center] - coords[neighbor], axis=1)
    weight = overlap(distance)
    permuted = shuffle_scores(scores)
    variants = (weight,
                weight * expit((permuted[neighbor] - scores[center]) / SCORE_SCALE),
                weight * expit((scores[neighbor] - scores[center]) / SCORE_SCALE))
    total = np.zeros((len(calls), CONTEXT_COLUMNS))
    for k, v in enumerate(variants):
        np.add.at(total[:, k * 2], center, v)
        np.maximum.at(total[:, k * 2 + 1], center, v)
    total[:, 6:] = .5 * total[:, :2]
    return total


def design(matrix, arm):
    context_values = matrix[:, -CONTEXT_COLUMNS:]
    weighted = {
        "global": np.zeros_like(context_values[:, :4]),
        "geometry": context_values[:, [0, 1, 6, 7]],
        "shuffled": context_values[:, :4],
        "measured": context_values[:, [0, 1, 4, 5]],
    }[arm]
    return np.column_stack((matrix[:, :-CONTEXT_COLUMNS], np.tanh(weighted))).astype(np.float32)


def synthetic_checks():
    empty = np.array([[0., 0., 0.], [2., 30., 0.]])
    assert not context(empty).any()
    simulated = np.array([[0., 0., 0.], [1., 15., 0.], [4., 65., 0.]])
    x = context(simulated)
    area = overlap(np.array([300.]))[0]
    np.testing.assert_allclose(x[:2, :2], area, atol=1e-15)
    np.testing.assert_allclose(x[:2, 4:6], area * expit(np.array([[4.], [-4.]])) + np.zeros((2, 2)))
    np.testing.assert_allclose(x[:2, 6:8], .5 * area)
    assert not x[2].any()
    np.testing.assert_array_equal(context(simulated + [7, 8, 9]), x)
    varied = np.arange(137, dtype=float)
    for start in range(0, len(varied), GROUP_SIZE):
        block = slice(start, start + GROUP_SIZE)
        np.testing.assert_array_equal(np.sort(shuffle_scores(varied)[block]), varied[block])
    assert np.count_nonzero(shuffle_scores(varied) != varied) > 120


def fit_students(matrix, _margin, y, *, exposure_rounds):
    steps = ceil(exposure_rounds * len(y) / base.BATCH)
    assert (exposure_rounds, len(y), steps) == (300, 167, 2088)
    labels = torch.from_numpy(y.astype(np.float32))
    fitted = {arm: [] for arm in ARMS}
    losses = {arm: [] for arm in ARMS}
    designs = {arm: torch.from_numpy(design(matrix, arm)) for arm in ARMS}
    for seed in base.SEEDS:
        batches = base.balanced_batches(y, seed, steps, base.BATCH)
        for arm, predictors in designs.items():
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(predictors.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(head.parameters(), lr=base.LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=base.LR * .01)
            for step, rows in enumerate(batches, start=1):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(head(predictors[rows]).squeeze(1), labels[rows])
                loss.backward()
                opt.step()
                if step < steps:
                    schedule.step()
            fitted[arm].append(head.eval())
            losses[arm].append(float(loss.detach()))
    parameters = sum(p.numel() for p in fitted[ARMS[0]][0].parameters())
    receipt = dict(updates=steps, sample_slots=steps * base.BATCH,
                   equivalent_exposures=steps * base.BATCH / len(y), parameters=parameters,
                   last_batch_losses=losses, final_lr=opt.param_groups[0]["lr"],
                   fit_candidates_with_neighbors=int(np.count_nonzero(matrix[:, -CONTEXT_COLUMNS])),
                   fit_candidates_changed_under_shuffle=int(np.count_nonzero(
                       np.any(matrix[:, -6:-4] != matrix[:, -4:-2], axis=1))))
    print("All four 300-equivalent-round heads trained.", flush=True)
    return {arm: (arm, heads) for arm, heads in fitted.items()}, receipt


@torch.inference_mode()
def score(matrix, model, _control):
    arm, heads = model
    return base_score(design(matrix, arm), heads)


def base_score(matrix, heads):
    rows = torch.from_numpy(matrix)
    return torch.mean(torch.cat([torch.sigmoid(-head(rows)) for head in heads], dim=1), dim=1).numpy()


def write(path, result):
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def run(project, data, output):
    coverage = []

    def input_matrix(raw, bank, demoted, cut, core, local_center, local_spread):
        values = context(bank.calls)
        high = demoted[:, 0] >= cut
        has_peer = values[:, 0] > 0
        coverage.append(dict(candidates=len(high), with_peer=int(has_peer.sum()),
                             inherited_high=int(high.sum()), high_with_peer=int((high & has_peer).sum()),
                             changed_peer_input=int(np.count_nonzero(
                                 np.any(values[:, 2:4] != values[:, 4:6], axis=1)))))
        common = original_input(raw, bank, demoted, cut, core, local_center, local_spread)
        return np.column_stack((common, values)).astype(np.float32)

    def followup(r, cfar, early, late_frames, cut, support, training, destination):
        assert len(coverage) == 4
        training["neighbor_coverage_train_then_calibration"] = coverage.copy()
        late_frames = cache(late_frames)
        recalibrate.study(r, cfar, early, late_frames, cut, support, training, destination,
                          methods=ARMS, widths=base.WIDTHS, protocol=HERE / "PROTOCOL_ZH.md")
        report_file = destination / "results.json"
        report = json.loads(report_file.read_text(encoding="utf8"))
        area, n = r.engine.SCOPES["full"]
        s = r.engine.earlier_score
        report["neighbor_coverage_late_development"] = coverage[4:]
        report["fixed_half_deduction"] = {}
        for arm in ARMS:
            ranked, _ = recalibrate.confirm.ranked(r, late_frames(), "stacked", arm, .5, cut)
            recall_cut = cfar.prefix_metrics(ranked, ceil(.8 * n))[1]
            report["fixed_half_deduction"][arm] = {
                "inherited": s.snapshot(ranked, cut, n, area),
                "retrospective_same132": s.snapshot(ranked, recall_cut, n, area),
            }
        write(report_file, report)

    synthetic_checks()
    with patch.multiple(base, ARMS=ARMS, input_matrix=input_matrix, fit_students=fit_students, score=score):
        base.run(project, data, output, followup=followup, exposure_rounds=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Aggregate study output already exists.")

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_neighbor_score_", dir=args.data) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        if args.verify:
            hashes = {}
            for name in FILES:
                result = (output / name).read_bytes()
                if result != (HERE / name).read_bytes():
                    raise ValueError(f"Independent reproduction differs in {name}.")
                hashes[name] = sha256(result).hexdigest()
            write(HERE / "verification.json", dict(byte_exact=hashes, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)


if __name__ == "__main__":
    main()
