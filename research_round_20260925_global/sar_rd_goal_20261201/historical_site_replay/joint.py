"""Compare past label and image evidence on the same already-frozen public alerts."""
import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from study import HERE, LATER, calls, catalogue, get, put, reference_sets, scan, veto
spec = importlib.util.spec_from_file_location("history_distance_verify", HERE / "verify.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)
identities = verification.identities


def run(data):
    scan.geolibs()
    hist, _ = catalogue()
    base = get(HERE / "replay.json")
    cut = get(HERE / "calibration.json")["locks"]["original"]["cal_recall80"]
    totals = defaultdict(Counter)
    daily = {}
    for day in LATER:
        scopes, aff, inv = reference_sets(day, data)
        refs, area = scopes["full_supported"]
        roles = np.array([r for r, _ in refs])
        xy = np.array([p for _, p in refs])
        raw, coords = calls(data, day, "full", aff, inv)
        passing = raw[:, 0] >= cut
        raw, coords = raw[passing], coords[passing]
        with np.load(data / "historical_image_repeat" / (day + ".npz")) as im:
            start, count, _ = im["counts"]
            pos = im["xy"][start:start + count]
            assert len(pos) == len(raw) and np.array_equal(pos, np.column_stack(aff*(raw[:, 2]+.5, raw[:, 1]+.5)))
            values = im["values"][start:start + count]
        covered = np.isfinite(values).all(axis=1)
        repeat = covered & (values[:, 0] >= 8) & (values[:, 1] >= 8) & (values[:, 2] <= 60)
        flags = veto(hist, coords)
        one, two = flags["one_date"], flags["two_dates"]
        masks = {"original": np.zeros(len(raw), dtype=bool), "two_label_dates": two, "repeat_in_images": repeat,
                 "both_required": two & repeat, "either_suffices": two | repeat,
                 "two_labels_or_one_supported_by_images": two | (one & repeat)}
        distances = cdist(coords, xy)
        results = {arm: identities(distances[~mask], roles) for arm, mask in masks.items()}
        original_ids = results["original"][0]
        daily[day] = {}
        for name, (hits, roles_count) in results.items():
            counts = Counter(roles_count)
            counts["lost"] = len(original_ids - hits)
            counts["gained"] = len(hits - original_ids)
            counts["excluded_calls"] = int(masks[name].sum())
            daily[day][name] = dict(counts)
            totals[name].update(counts)
        for name, old in (("original", "original"), ("two_label_dates", "two_dates")):
            assert dict(results[name][1]) == base["by_date"][day]["full_supported"]["models"][old]["locked"]["original_recall80"]["breakdown"]
        daily[day]["agreement"] = dict(shared_calls=int((repeat & two).sum()), label_only=int((two & ~repeat).sum()),
            image_only=int((repeat & ~two).sum()), neither=int((~two & ~repeat).sum()), image_coverage=int(covered.sum()),
            shared_lost_ship_ids=len((original_ids-results["two_label_dates"][0]) & (original_ids-results["repeat_in_images"][0])))
    put(HERE / "joint.json", dict(fixed_threshold=cut, later_development_only=True, retrospective_after_marginals=True,
        no_scores_below_cut_inspected_in_image_comparison=True, daily=daily, pooled={k: dict(v) for k,v in totals.items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    run(p.parse_args().data)
