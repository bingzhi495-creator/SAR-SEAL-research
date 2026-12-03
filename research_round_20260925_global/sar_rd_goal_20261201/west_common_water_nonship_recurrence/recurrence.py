"""Audit recurring RD alarms using only ordinary released development inputs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_dated_fixed_catalog"))
import catalog_audit as archive
from audit import utm


DATES = ("20200824", "20200910")
GRID_METRES = 20
RADII = (20, 50, 60, 120, 200)
REFERENCE_PAIR_METRES = 50
ROLE_ASSIGNMENT_METRES = 200
OFFSETS = {"east": (600, 0), "west": (-600, 0), "north": (0, 600), "south": (0, -600)}
EXPECTED_CELLS = dict(zip(DATES, (1920971, 6098768), strict=True))


def measured_keys(data, date, origin):
    """Use the shared projected grid and deduplicate overlapping tile margins."""
    folder = data / "dense_later_replay" / date
    chunks = []
    for name in archive.read(folder / "grid.json")["files"]:
        with np.load(archive.ordinary(folder / name), allow_pickle=False) as tile:
            row0, col0 = map(int, tile["offset"])
            row, col = np.nonzero(tile["domain"])
        east = col0 + col + round(origin[0] / GRID_METRES)
        north = round(origin[1] / GRID_METRES) - row0 - row - 1
        chunks.append(np.ravel_multi_index((east, north), (1_000_000, 1_000_000)))
    result = np.unique(np.concatenate(chunks))
    if len(result) != EXPECTED_CELLS[date]:
        raise ValueError("Recomputed full search area differs from the released scope")
    return result


def projected_reference(truth):
    roles = np.array([role for role, _ in truth])
    x, y, z = np.array([position for _, position in truth]).T
    longitude = np.rad2deg(np.arctan2(y, x))
    latitude = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    return np.column_stack(utm(longitude, latitude)), roles


def cross_neighbors(left, right, radius):
    edges = cKDTree(right).query_ball_point(left, radius)
    reverse_count = Counter(j for nearby in edges for j in nearby)
    all_pairs = [(i, j) for i, nearby in enumerate(edges) for j in nearby]
    unique_pairs = [(i, nearby[0]) for i, nearby in enumerate(edges)
                    if len(nearby) == 1 and reverse_count[nearby[0]] == 1]
    return all_pairs, unique_pairs


def role_counts(pairs, left, right):
    return dict(Counter(f"{left[i]}_to_{right[j]}" for i, j in pairs))


def role_adjacency(left, right):
    xy_a, roles_a = left
    xy_b, roles_b = right
    radii = {}
    for radius in RADII:
        every, unique = cross_neighbors(xy_a, xy_b, radius)
        radii[radius] = {
            "spatial_pairs": role_counts(every, roles_a, roles_b),
            "mutually_unique_pairs": role_counts(unique, roles_a, roles_b),
        }
    return dict(role_count_august=dict(Counter(roles_a)), role_count_september=dict(Counter(roles_b)),
                by_radius_m=radii)


def common(rows, opposite_mask):
    coordinates, roles = rows
    keep = opposite_mask(coordinates)
    return coordinates[keep], roles[keep]


def unique_local_reference(alert_positions, reference_positions):
    links = cKDTree(reference_positions).query_ball_point(alert_positions, ROLE_ASSIGNMENT_METRES)
    return np.array([row[0] if len(row) == 1 else -1 for row in links], dtype=int)


def nonship_reference_adjacency(alerts, references, masks):
    xy_a, xy_b = alerts
    refs_a, refs_b = references
    link_a = unique_local_reference(xy_a, refs_a)
    link_b = unique_local_reference(xy_b, refs_b)
    common_ref_a = masks[1](refs_a)
    common_ref_b = masks[0](refs_b)
    _, unique_refs = cross_neighbors(refs_a, refs_b, REFERENCE_PAIR_METRES)
    unique_refs = set(unique_refs)

    result = {}
    for radius in RADII:
        _, pairs = cross_neighbors(xy_a, xy_b, radius)
        singly_labeled = [(link_a[i], link_b[j]) for i, j in pairs if link_a[i] >= 0 and link_b[j] >= 0]
        close_references = [(i, j) for i, j in singly_labeled
                            if np.linalg.norm(refs_a[i] - refs_b[j]) <= REFERENCE_PAIR_METRES]
        on_common_support = [(i, j) for i, j in close_references if common_ref_a[i] and common_ref_b[j]]
        final = sum(edge in unique_refs for edge in on_common_support)
        result[radius] = dict(mutually_unique_alarm_pairs=len(pairs), both_unique_same_date_refs=len(singly_labeled),
                              refs_within_50m=len(close_references), both_refs_in_shared_support=len(on_common_support),
                              refs_also_mutually_unique_within_50m=final)
    return result


def supported_disk(coordinates, masks):
    grid = np.arange(-REFERENCE_PAIR_METRES, REFERENCE_PAIR_METRES + 1)
    grid = grid[grid % GRID_METRES == 0]
    offsets = np.array([(east, north) for east in grid for north in grid
                        if east**2 + north**2 <= REFERENCE_PAIR_METRES**2])
    points = (coordinates[:, None, :] + offsets).reshape(-1, 2)
    return np.logical_and(*(mask(points) for mask in masks)).reshape(len(coordinates), -1).all(axis=1)


def shifted_adjacency(xy_a, xy_b, masks):
    result = {}
    strict_admitted = {}
    true_disk = supported_disk(xy_a, masks)

    def count(coordinates):
        return len(cross_neighbors(coordinates, xy_b, REFERENCE_PAIR_METRES)[1])

    for direction, offset in OFFSETS.items():
        shifted = xy_a + offset
        has_centers = masks[0](shifted) & masks[1](shifted)
        has_disks = true_disk & supported_disk(shifted, masks)
        strict_admitted[direction] = has_disks
        rows = {}
        for support, admitted in (("centers", has_centers), ("entire_50m_disks", has_disks)):
            rows[support] = dict(admitted_august_anchors=int(admitted.sum()), fixed_september_targets=len(xy_b),
                                 original=count(xy_a[admitted]), shifted=count(shifted[admitted]))
        result[direction] = rows
    shared = np.logical_and.reduce(list(strict_admitted.values()))
    return dict(shift_distance_m=600, separately_admitted=result, all_four_disks_supported=dict(
        admitted_august_anchors=int(shared.sum()), fixed_september_targets=len(xy_b), original=count(xy_a[shared]),
        shifted={direction: count(xy_a[shared] + offset) for direction, offset in OFFSETS.items()}))


def run(data, project):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    locks = archive.read(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["ordinary"]
    masks, alerts, refs, keys = [], [], [], []
    for date in DATES:
        calls, locations, roles, _, origin = archive.current_calls(data, project, date, locks, mark_scene)
        mask = archive.mask_query(data, date, origin)
        if not mask(locations).all():
            raise ValueError("An archived alarm is outside its original search mask")
        alerts.append((locations, roles, calls[:, 0]))
        refs.append(projected_reference(archive.references(project, data, date, origin)["full"]))
        keys.append(measured_keys(data, date, origin))
        masks.append(mask)

    shared_cells = len(np.intersect1d(*keys, assume_unique=True))
    shared_refs = [common(rows, other) for rows, other in zip(refs, masks[::-1], strict=True)]
    operating_points = {}
    for point in ("cal_recall80", "cal_strict"):
        cut = locks[point]
        in_common = []
        for (positions, roles, scores), opposite in zip(alerts, masks[::-1], strict=True):
            selected = scores >= cut
            in_common.append(common((positions[selected], roles[selected]), opposite))
        operating_points[point] = dict(threshold=cut, **role_adjacency(*in_common))
        if point == "cal_recall80":
            high_nonship = [xy[roles == "explicit_nonship"] for xy, roles in in_common]

    nonship_refs = [xy[roles == "nonship"] for xy, roles in refs]
    return dict(
        dates=DATES,
        full_measured_cells=EXPECTED_CELLS,
        shared_measured_cells=shared_cells,
        shared_measured_area_km2=round(shared_cells * GRID_METRES**2 / 1_000_000, 4),
        shared_among_unique_water_area=shared_cells / (sum(EXPECTED_CELLS.values()) - shared_cells),
        original_frozen_operating_points=operating_points,
        independent_event_reference_adjacency=role_adjacency(*shared_refs),
        high_recall_nonship_reference_concordance=nonship_reference_adjacency(high_nonship, nonship_refs, masks),
        preexisting_distance_spatial_controls=shifted_adjacency(*high_nonship, masks),
        formal_confirmation_scored=False,
    )


def serialize(contents):
    return (json.dumps(contents, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Ordinary development data root")
    parser.add_argument("project", type=Path, help="Ordinary research code root")
    parser.add_argument("--verify", action="store_true", help="Independently recalculate and check saved aggregation")
    args = parser.parse_args()

    payload = serialize(run(args.data, args.project))
    output = HERE / "results.json"
    if args.verify:
        if payload != output.read_bytes():
            raise ValueError("Rebuilt aggregation differs from the saved result")
        receipt = {name: sha256((HERE / name).read_bytes()).hexdigest()
                   for name in ("PROTOCOL_ZH.md", "recurrence.py", "results.json")}
        (HERE / "verification.json").write_bytes(serialize(dict(byte_exact=True, sha256=receipt)))
    else:
        output.write_bytes(payload)
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
