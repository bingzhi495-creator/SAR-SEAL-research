"""Recompute the blind masks and hold reference locations fixed across the three windows."""
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Point

from measure import COUNTIES, DATA, EPSG, HERE, LABELS, SECOND, save, water
from score import association, compare, locked, prepare, scan_for_score


def verify_blind():
    before = json.loads((HERE / "clock_preflight.json").read_bytes())["windows"]
    measured = json.loads((HERE / "timing.json").read_bytes())["windows"]
    assert set(before) == set(measured) == set(LABELS)
    gec = json.loads((HERE / "gec_probe.json").read_bytes())["field_sha256"]
    certificates = {}
    with TemporaryDirectory(prefix="replay_", dir=DATA) as folder:
        for name in LABELS:
            timing = measured[name]
            assert timing["first_vector"] == before[name]["first_vector"]
            assert timing["first_mid_last_utc"] == before[name]["first_mid_last_utc"]
            assert timing["pulses"] == 64 and timing["range_direct_relative_error"] < 1.e-8
            fixed = DATA / name
            output = Path(folder) / name
            output.mkdir()
            with np.load(fixed / "plane_cache.npz", allow_pickle=False) as data:
                digest = sha256(np.asarray(data["focused"], dtype="<f8").tobytes()).hexdigest()
                assert digest == gec
            options = Namespace(plane=fixed / "plane_cache.npz", out=output / "blind.json",
                                output_dir=output, water_cache=DATA.parent / "long_beach_first_blind",
                                counties=COUNTIES, epsg=EPSG)
            with redirect_stdout(StringIO()):
                water.lock(options)
            assert (output / "blind.json").read_bytes() == (HERE / f"blind_{name}.json").read_bytes()
            for artifact in ("water_domain.npz", "water_blind.npz"):
                assert sha256((output / artifact).read_bytes()).digest() == sha256((fixed / artifact).read_bytes()).digest()
            certificates[name] = {"actual_clock_matches_preflight": True, "all_blind_outputs_replayed": True}
    return measured, dict(windows=certificates, independently_read_gec_grid_matches=gec)


def other_references(measured):
    prior = json.loads((HERE / "results.json").read_bytes())
    common, searched, wet, scenes, _ = locked()
    mid = datetime.fromisoformat(measured["provider"]["first_mid_last_utc"][1]).timestamp()
    local, archive = scan_for_score(None, common, mid, association.source.category)
    assert archive == prior["verified_official_day_replay"]
    tracks, _ = prepare(local)
    output = {}
    for label, clock in zip(LABELS[1:], SECOND, strict=True):
        selected = {"cargo": [], "all_civil": []}
        for times, points, kind in tracks:
            nearby = [p for p in points[times == clock.timestamp()] if common.covers(Point(p))]
            selected["all_civil"].extend(nearby)
            if kind == "cargo":
                selected["cargo"].extend(nearby)
        cargo = {k: compare(selected["cargo"], common, searched, wet, v) for k, v in scenes.items()}
        assert cargo == prior["fixed_cargo_reference_by_second"][label]
        full = {}
        for name, alarms in scenes.items():
            values = compare(selected["all_civil"], common, searched, wet, alarms)
            values["arms"] = {k: v for k, v in values["arms"].items() if k.endswith("__cap20")}
            full[name] = values
        xy = association.project(np.asarray(selected["cargo"]).reshape(-1, 2), 4326, EPSG)
        gap = [searched.distance(Point(point)) for point in xy]
        edge = {}
        for name, alarms in scenes.items():
            trial = compare(selected["cargo"], common, searched.buffer(1.), wet, alarms)
            trial["arms"] = {k: v for k, v in trial["arms"].items() if k.endswith("__cap20")}
            edge[name] = trial
        output[label] = dict(all_civil_hold_same_reported_positions=full,
                             one_metre_reference_only_buffer=edge,
                             fixed_cargo_min_median_max_distance_to_search_domain_m=
                             np.quantile(gap, (0., .5, 1.)).tolist() if gap else None)
    return output


def main():
    measured, receipts = verify_blind()
    extra = other_references(measured)
    save("verification.json", dict(**receipts, same_day_replay_matches_official_archive=True,
                                   fixed_cargo_results_reproduced=True, formal_confirmation_scored=False))
    save("outcome_diagnostic.json", dict(full_day_extra_reference_check_after_main_score=True,
                                        results=extra, formal_confirmation_scored=False))
    print("Three searches and fixed-reference results verified", flush=True)


if __name__ == "__main__":
    main()
