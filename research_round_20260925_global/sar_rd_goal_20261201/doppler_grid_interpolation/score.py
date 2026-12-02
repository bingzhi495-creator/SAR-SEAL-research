"""Score only the locally sealed scans, using the original time and water qualifiers."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from scan import HERE, PUBLIC, DAYS, GRIDS, read, save, digest

sys.path.insert(0, str(PUBLIC / "newark_axis_tolerance"))
from eval_sources import day_info, source_refs, association, GEOD

GATES = (20, 50, 120)


def matching(points, refs):
    alarms = association.project(points, 32618, 4326) if len(points) else points
    distance = np.empty((len(refs), len(alarms)))
    for row, (lon, lat) in enumerate(refs):
        if len(alarms):
            distance[row] = GEOD.inv(np.full(len(alarms), lon),
                                      np.full(len(alarms), lat), *alarms.T)[2]
    return {str(gate): association.counts(distance, gate)["matched"] for gate in GATES}


def measure(data, day, registry):
    context = day_info(day)
    assert registry["original_window_utc"] == context["plane"]["first_mid_last_transmit_utc"]
    slots = {str(n): data / HERE.name / day / str(n) / "water_blind.npz" for n in GRIDS}
    for name, slot in slots.items():
        assert digest(slot) == registry["grids"][name]["alarm_positions_sha256"]
    groups = source_refs(context)
    if day == "23":
        known = read(PUBLIC / "newark_january_complete" / "results.json")
        old = known["short_aperture_matches"]
        clipped = known["exposure_clipped_km2"]
    else:
        known = read(PUBLIC / DAYS[day] / "results.json")
        old = known["matched_one_to_one"]
        clipped = known["area_and_qa"]["exact_common_chart_clipped_geodesic_km2"]
    evaluation = {}
    for name, slot in slots.items():
        with np.load(slot, allow_pickle=False) as models:
            table = {rule: {k: matching(models[k][:, 1:], refs) for k in models.files}
                     for rule, refs in groups.items()}
            counts = {k: len(models[k]) for k in models.files}
        if name == "64":
            assert table == old
        evaluation[name] = dict(alarms=counts, matched=table, matching_cells=registry["grids"][name]["water_center_count"])
    return dict(exact_clipped_area_km2=clipped, same_reference_counts={k: len(r) for k, r in groups.items()},
                by_spectral_grid=evaluation, matching_rule="WGS84 geodesic, maximum one to one",
                checked_original_against_published_results=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    registry = HERE / "blind.json"
    lock = digest(registry)
    record = read(registry)
    report = {day: measure(args.data, day, record[day]) for day in DAYS}
    assert lock == sha256(registry.read_bytes()).hexdigest()
    save(HERE / "results.json", dict(days=report, blind_registry_sha256=lock,
        all_traffic_recall=None, precision=None, true_false_alarm_density=None))
