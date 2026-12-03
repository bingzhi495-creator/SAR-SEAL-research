"""Examine marked target neighborhoods and geometry-matched unlabelled controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import shapely

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "savannah_oct08_capella_pilot"
sys.path.insert(0, str(PILOT))
import pilot

RADIUS = 120.0
CONTROL_RADII = (420.0, 480.0, 540.0)
CONTROL_SECTORS = 8
AIS_DAY = (89880522, 1391295, 1739626, "14baf116")


def load(path):
    return json.loads(path.read_bytes())


def summary(values):
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return dict(n=0)
    return dict(n=len(finite), minimum=min(finite), median=float(np.median(finite)), maximum=max(finite))


def control_centers(ref, known, xy, neighbors, tree, exact_count):
    context = np.asarray(tree.query_ball_point(ref, CONTROL_RADII[-1]), dtype="i8")
    delta = xy[context] - ref
    radius = np.linalg.norm(delta, axis=1)
    no_marked_reference = cKDTree(known).query(xy[context])[0] >= 2 * RADIUS
    _, nearest = tree.query(ref)
    ring_match = np.abs(neighbors[context] - neighbors[nearest]) <= 4
    usable = (radius >= CONTROL_RADII[0]) & no_marked_reference & ring_match
    width = 2 * np.pi / CONTROL_SECTORS
    label = np.floor((np.arctan2(delta[:, 1], delta[:, 0]) + width / 2) % (2 * np.pi) / width)
    controls = []
    for sector in range(CONTROL_SECTORS):
        bearing = sector * width
        desired = ref + CONTROL_RADII[1] * np.array([np.cos(bearing), np.sin(bearing)])
        group = context[usable & (label == sector)]
        cost = np.linalg.norm(xy[group] - desired, axis=1)
        for index in group[np.lexsort((group, cost))]:
            if controls and np.any(np.linalg.norm(xy[controls] - xy[index], axis=1) < 2 * RADIUS):
                continue
            cell_count = len(tree.query_ball_point(xy[index], RADIUS))
            if abs(cell_count - exact_count) <= max(2, 0.10 * exact_count):
                controls.append(int(index))
                break
    return controls


def rerank(scratch, expected):
    trial = scratch / "rerun"
    trial.mkdir()
    (trial / "PROTOCOL_ZH.md").write_bytes((PILOT / "PROTOCOL_ZH.md").read_bytes())
    old = (pilot.HERE, pilot.score_grid, pilot.alerts, pilot.subband)
    captured = {"maps": [], "powers": []}

    def grid(values, valid, core, counts):
        result = old[1](values, valid, core, counts)
        captured["maps"].append(result)
        captured["powers"].append(values)
        captured["counts"] = counts
        return result

    def alerts(values, core, locations):
        captured["core"] = core
        captured["locations"] = locations
        return old[2](values, core, locations)

    def strict_ranges(source, offsets, total, etag):
        fingerprint = sha256(np.asarray(offsets, dtype="<i8").tobytes()).hexdigest()
        prior_meta = load(PILOT / "metadata.json")
        fixed = expected["transfer"]["phase_window_offsets_sha256"]
        if (fingerprint, total, etag, len(offsets)) != (
            fixed, prior_meta["object_bytes"], prior_meta["etag"], 64
        ):
            raise ValueError("The declared ranges differ from the previous public lock")
        return old[3](source, offsets, total, etag)

    pilot.HERE = trial
    pilot.score_grid = grid
    pilot.alerts = alerts
    pilot.subband = strict_ranges
    try:
        pilot.rank(scratch / "bank")
    finally:
        pilot.HERE, pilot.score_grid, pilot.alerts, pilot.subband = old
    if (trial / "terminal.json").exists():
        pilot.write(HERE / "terminal.json", dict(radar_stage=load(trial / "terminal.json"),
                   reference_read=False, old_result_modified=False))
        return None
    observed = load(trial / "blind_lock.json")
    prior_source = pilot.digest(PILOT / "blind_lock.json")
    reproduced = [
        "actual_short_clock", "bank_sha256", "doppler_bin_hz", "metadata_sha256", "summary",
        "program_sha256", "protocol_sha256", "relative_range_step_m", "source_receipt_sha256",
        "water_area_km2", "water_cells", "physical_mapping_crosscheck_points",
    ]
    matches = [key for key in reproduced if observed[key] == expected[key]]
    check = dict(prior_public_lock_sha256=prior_source,
                 repeated_output_from_same_public_ranker=observed,
                 exact_fields_verified=matches, exact_all_fields=(matches == reproduced),
                 reads_reference_before_check=False,
                 neighborhood_protocol_sha256=pilot.digest(HERE / "PROTOCOL_ZH.md"))
    pilot.write(HERE / "reproduction.json", check)
    if not check["exact_all_fields"]:
        raise ValueError("Radar result did not reproduce the previous blind lock; AIS withheld")
    return captured


def compare(capture, frame, receipt, expected, scratch):
    core = capture["core"]
    xy = capture["locations"][core]
    assert len(xy) == expected["water_cells"]
    tree = cKDTree(xy)
    rings = capture["counts"][core]
    project = pilot.capella.Transformer.from_crs(4326, 32617, always_xy=True)
    with np.load(scratch / "bank/rank_bank.npz", allow_pickle=False) as bank:
        footprint = shapely.from_wkb(bank["outline_wkb"].tobytes())
        domain = shapely.from_wkb(bank["domain_wkb"].tobytes())
        groups, _ = pilot.extract_reference(frame, "sog", footprint, expected["actual_short_clock"])
        prior = load(PILOT / "score.json")
        cutoffs = {arm: dict(first_score=float(bank[arm][0, 0]),
                            twentieth_score=float(bank[arm][19, 0]), total=len(bank[arm]))
                   for arm in pilot.ARMS}
        accepted = {}
        for role, rows in groups.items():
            use = shapely.covers(domain, shapely.points(pilot.point_xy(project, rows)))
            accepted[role] = [row for row, ok in zip(rows, use, strict=True) if ok]
            assert len(accepted[role]) == prior["static"][role]["water_supported"]
        near_rows = accepted["nearest_30s"]
        anchors = pilot.point_xy(project, near_rows)
        known = pilot.point_xy(project, [row for group in groups.values() for row in group])
        control_count, nearest_dist, cell_count, time_offsets, displacement = [], [], [], [], []
        all_controls = set()
        slots = {arm: {"best_z": [], "nearest_z": [], "control_z": [], "paired_z_difference": [],
                       "power_db_difference": [], "best_z_ascending_fraction": [],
                       "best_z_distance_m": [], "closest_rank": []} for arm in pilot.ARMS}
        for anchor, raw in zip(anchors, near_rows, strict=True):
            idx = np.asarray(tree.query_ball_point(anchor, RADIUS), dtype="i8")
            if len(idx)==0:
                raise ValueError("An admitted anchor has no cell in the original scoring radius")
            distance, center = tree.query(anchor)
            controls = control_centers(anchor, known, xy, rings, tree, len(idx))
            neighborhoods = [tree.query_ball_point(xy[i], RADIUS) for i in controls]
            all_controls.update(controls)
            nearest_dist.append(distance)
            cell_count.append(len(idx))
            control_count.append(len(controls))
            lag = max(raw.dt_before_s, raw.dt_after_s)
            time_offsets.append(lag)
            if raw.speed_kn is not None:
                displacement.append(lag * raw.speed_kn * 1852 / 3600)
            for arm,zmap,power in zip(pilot.ARMS,capture["maps"],capture["powers"],strict=True):
                z = zmap[core]
                p = power[core]
                record = slots[arm]
                best = idx[np.argmax(z[idx])]
                record["best_z"].append(float(z[best]))
                record["nearest_z"].append(float(z[center]))
                record["best_z_ascending_fraction"].append(float(np.mean(z <= z[best])))
                record["best_z_distance_m"].append(np.linalg.norm(xy[best] - anchor))
                hit = np.flatnonzero(np.linalg.norm(bank[arm][:,1:3] - anchor, axis=1) <= RADIUS)
                if len(hit):
                    record["closest_rank"].append(int(hit[0]) + 1)
                if neighborhoods:
                    cz = float(np.median([np.max(z[n]) for n in neighborhoods]))
                    cp = float(np.median([np.max(p[n]) for n in neighborhoods]))
                    record["control_z"].append(cz)
                    record["paired_z_difference"].append(float(z[best] - cz))
                    record["power_db_difference"].append(10*np.log10(float(np.max(p[idx]))/cp))
    report = {arm: {k:summary(v) for k,v in record.items()} for arm,record in slots.items()}
    for arm,record in slots.items():
        z = np.asarray(record["paired_z_difference"])
        power = np.asarray(record["power_db_difference"])
        report[arm].update(anchors_beating_matched_z_median=int((z>0).sum()),
                           anchors_tying_matched_z_median=int((z==0).sum()),
                           anchors_beating_matched_power_median=int((power>0).sum()))
    return dict(current_test="retrospective positive-position neighborhood analysis with unlabelled local controls",
        evidence_scope="nearest +-30 s independently reported positions, 120 m fixed primary radius, 24 m shared grid",
        original_score_sha256=pilot.digest(PILOT / "score.json"),
        original_blind_results_by_radius=prior["static"]["nearest_30s"]["arms"],
        blind_candidate_z_cutoffs=cutoffs,
        reference_archive=receipt, nearest_direct_references=len(near_rows),
        date_status_counts={role:len(rows) for role,rows in accepted.items()},
        nearest_common_cell_distance_m=summary(nearest_dist), valid_cells_per_target_disc=summary(cell_count),
        control_discs_per_target=summary(control_count), total_control_discs=sum(control_count),
        unique_control_centers=len(all_controls), abs_report_time_offset_seconds=summary(time_offsets),
        hypothetically_constant_sog_displacement_m=summary(displacement), arms=report,
        controls_have_independent_nonship_labels=False, full_scene_truth_available=False,
        formal_confirmation_scored=False)


def run(scratch):
    if scratch.parent.resolve() != HERE.parent.parent.resolve():
        raise ValueError("Choose a fresh direct child of the ordinary continuation workspace")
    expected = load(PILOT / "blind_lock.json")
    if pilot.digest(PILOT / "pilot.py") != expected["program_sha256"]:
        raise ValueError("Prior public ranker changed")
    if pilot.digest(PILOT / "PROTOCOL_ZH.md") != expected["protocol_sha256"]:
        raise ValueError("Prior public ranking protocol changed")
    scratch.mkdir(exist_ok=False)
    try:
        capture = rerank(scratch, expected)
        if capture is None:
            return
        frame, receipt = pilot.capella.read_day(pilot.DAY, AIS_DAY)
        if frame is None:
            pilot.write(HERE / "terminal.json",dict(reference_archive=receipt,old_result_modified=False))
            return
        assert receipt["ais_body_bytes"] <= 2 * 1024**2 and receipt["rows"] == 135321
        result = compare(capture, frame, receipt, expected, scratch)
        pilot.write(HERE / "audit.json", result)
        print(json.dumps({k:result[k] for k in ("nearest_direct_references","total_control_discs","arms")},allow_nan=False),flush=True)
    finally:
        for file in [scratch/"bank/rank_bank.npz"] + [scratch/"rerun"/name for name in
                     ("terminal.json","metadata.json","blind_lock.json","PROTOCOL_ZH.md")]:
            if file.is_file():
                file.unlink()
        for folder in (scratch/"bank",scratch/"rerun",scratch):
            if folder.is_dir():
                folder.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    run(parser.parse_args().scratch)
