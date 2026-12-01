"""Measure a fixed native RD window at each preselected source event."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from evaluate import chart, js, normalize


def spectral_reader(cells):

    def summarize(power, geometry, centers):
        bands = []
        for frame, left in cells:
            time = centers[frame]
            assert time - 32 >= 0 and time + 31 < geometry.rc_height
            assert geometry.valid(time, [left, left + 15]).all()
            neighborhood = power[frame, :, left:left + 16].astype(np.float64)
            bands.append(neighborhood.reshape(8, 8, 16).mean(axis=(1, 2)))
        aggregate = np.stack(bands)
        assert np.isfinite(aggregate).all() and (aggregate.sum(-1) > 0).all()
        return aggregate, np.ones(len(cells), dtype=bool)

    return summarize


def evaluate_event(event):
    positions = [event["cell"], *event["background"]]
    samples, valid, checks = chart(event["chip"], event["scene"],
                                   event["height"], spectral_reader(positions))
    assert valid.all()
    observed = samples["measured"][0]
    triplet = {
        "paired": samples["paired"][0],
        "random_phase": samples["random_phase"][0],
        "uniform": np.ones(8),
        "same_chip_measured_background":
        normalize(samples["measured"][1:]).mean(0)
    }
    return {name: js(pred, observed) for name, pred in triplet.items()}, checks


def summarize(rows):
    methods = rows[0].keys()
    means = {
        name: float(np.mean([item[name] for item in rows]))
        for name in methods
    }
    wins = {
        name: sum(item["paired"] < item[name] for item in rows)
        for name in methods if name != "paired"
    }
    ties = {
        name: sum(item["paired"] == item[name] for item in rows)
        for name in wins
    }
    return dict(means=means, wins=wins, ties=ties)


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            yield from compare(a[key], b[key])
    elif isinstance(a, float):
        yield abs(a - b)
    else:
        assert a == b


def main(replay):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    selection = json.loads(
        (OUT / "private/selection.json").read_text(encoding="utf8"))
    raw, checks = {}, []
    groups = defaultdict(list)
    events_by_role = defaultdict(list)
    for event in selection:
        scores, check = evaluate_event(event)
        raw[event["event"]] = scores
        checks.append(check)
        groups[event["scene"], event["role"]].append(scores)
        events_by_role[event["role"]].append(scores)
    products = sorted({e["scene"]
                       for e in selection},
                      key=lambda s: s.split("_")[5])
    per_scene = {}
    per_role = {}
    for role in ("ship", "nonship"):
        scene_means = []
        for scene in products:
            rows = groups[scene, role]
            if not rows:
                per_scene.setdefault(scene, {})[role] = {"n": 0}
                continue
            summary = summarize(rows)
            scene_means.append(summary["means"])
            per_scene.setdefault(scene, {})[role] = dict(n=len(rows),
                                                         **summary)
        by_acquisition = summarize(scene_means)
        by_event = summarize(events_by_role[role])
        per_role[role] = dict(
            n_events=len(events_by_role[role]),
            n_acquisitions=len(scene_means),
            js_equal_acquisition_weight=by_acquisition["means"],
            paired_wins_per_acquisition=by_acquisition["wins"],
            ties_per_acquisition=by_acquisition["ties"],
            paired_wins_per_event=by_event["wins"],
            ties_per_event=by_event["ties"])
    outcome = dict(acquisitions=len(products),
                   unique_events=len(selection),
                   distinct_charts=len({e["chip"]
                                        for e in selection}),
                   per_role=per_role,
                   per_acquisition=per_scene,
                   operator_checks_max={
                       key: max(check[key] for check in checks)
                       for key in checks[0]
                   })
    public_path = OUT / "measurements.json"
    detail_path = OUT / "private/event_scores.json"
    if replay:
        original = json.loads(public_path.read_text(encoding="utf8"))
        detail = json.loads(detail_path.read_text(encoding="utf8"))
        difference = max(max(compare(original, outcome)),
                         max(compare(detail, raw)))
        assert difference < 1e-5
        write(
            OUT / "repeatability.json",
            dict(checked_events=len(selection),
                 max_absolute_difference=difference,
                 identical_membership_counts_and_wins=True))
    else:
        write(public_path, outcome)
        write(detail_path, raw)
    print(json.dumps(per_role), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-repeat", action="store_true")
    main(parser.parse_args().check_repeat)
