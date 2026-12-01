"""Apply the exact earlier-fixed historical candidate subset to the unchanged mixed/control boxes."""

import argparse
import json
from pathlib import Path


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def run(args):
    base = load(args.predictions / "power.json")
    retained = load(args.history_reference)
    if len(base) != 311 or set(base) != set(retained):
        raise ValueError("Mismatched chart set")
    masks = {}
    for k, row in base.items():
        ids = [(tuple(b), v) for b, v in zip(row["boxes"], row["scores"])]
        index = {token: i for i, token in enumerate(ids)}
        if len(index) != len(ids):
            raise ValueError("Reference proposals lack unique identities")
        masks[k] = [index[tuple(b), v] for b, v in zip(retained[k]["boxes"], retained[k]["scores"])]
    for name in ("power", "paired", "shuffled"):
        rows = load(args.predictions / (name + ".json"))
        if set(rows) != set(base) or any(rows[k]["boxes"] != base[k]["boxes"] for k in base):
            raise ValueError("Changed underlying proposals")
        keep = {k:{field:[rows[k][field][i] for i in masks[k]] for field in ("boxes","scores")} for k in base}
        if name == "power" and keep != retained:
            raise ValueError("Historical power reference changed")
        (args.predictions / (name + "_history.json")).write_text(json.dumps(keep, separators=(",", ":")), encoding="utf8")
    print("retained", sum(len(ids) for ids in masks.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--history-reference", type=Path, required=True)
    run(p.parse_args())
