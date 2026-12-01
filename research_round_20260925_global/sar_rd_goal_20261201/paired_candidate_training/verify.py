"""Verify the pooled ordering from saved networks by counting positive-negative pairs."""
import json

import numpy as np
import torch

from fit import DATES, HERE, MODES, SEEDS, Net, load_data, scores


def run():
    torch.set_num_threads(2)
    _, _, rows = load_data()
    published = json.loads((HERE / "results.json").read_text())
    groups = [*DATES, "later_three"]
    verified = 0
    for mode in MODES:
        outputs = []
        for seed in SEEDS:
            net = Net()
            net.load_state_dict(torch.load(HERE / "private" / f"{mode}_{seed}.pt", weights_only=True,
                                           map_location="cpu"))
            outputs.append(scores(net, rows))
        for domain in ("focused", "rd"):
            for name in groups:
                days = DATES[1:] if name == "later_three" else [name]
                y = np.concatenate([rows[d]["y"] for d in days])
                pred = np.concatenate([np.mean([p[domain][d] for p in outputs], axis=0) for d in days])
                a, b = pred[y == 1, None], pred[y == 0][None, :]
                auc = ((a > b).sum() + .5 * (a == b).sum()) / (a.size * b.size)
                expected = published["mean_scores"][mode][domain][name]
                threshold = expected["threshold"]
                assert abs(auc - expected["auroc"]) < 1e-12
                for key, thr in (("fixed_half", .5), ("calibrated", threshold)):
                    assert np.count_nonzero(a >= thr) == expected[key]["tp"]
                    assert np.count_nonzero(b >= thr) == expected[key]["fp"]
                verified += 1
    print(f"{verified} matched domain/date comparisons, both decision thresholds verified")


if __name__ == "__main__":
    run()
