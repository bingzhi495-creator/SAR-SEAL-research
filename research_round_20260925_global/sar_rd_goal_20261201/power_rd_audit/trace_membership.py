"""Replay the original seeded two-pool sampler without model training or pixel access."""

import argparse
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "focused_adapt"))
from train_focused import read_training, shuffled


def run(study, dest):
    args = SimpleNamespace(events=study / "engineering_local/train_val_event_map.json",
                           training_images=study / "slc_local/train",
                           training_xml=study / "focused_adapt/private/train_labels.tar")
    pos, neg, _ = read_training(args)
    rng = random.Random(43)
    p, n = shuffled(pos, rng), shuffled(neg, rng)
    counts = {}
    for _ in range(384):
        charts = next(p), next(n)
        for path, _, _ in charts:
            key = path.stem.split("_")[3]
            counts[key] = counts.get(key, 0) + 1
            rng.random()  # Exactly one horizontal-flip draw, made after selecting the batch.
    if len(counts) != 608 or sum(counts.values()) != 768:
        raise ValueError("Base-training schedule failed to reproduce")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(counts), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.study, a.out)
