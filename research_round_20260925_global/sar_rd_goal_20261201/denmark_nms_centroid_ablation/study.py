"""Compare three fixed alarm centers without changing original RD scores or suppression."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "denmark_iw2_group30_blind"))
import replay as group30
from blind_support_search import grids, rd_peak_scores, save, suppress
from official_reference import T, read_tracks
from rd_visibility import read_qualified_aperture


FOCUSED = ROOT / "denmark_april_iw2_focused_reference"
RADIUS = 240
RADII = (120, 200, 240)
FILES = ("lock.json", "results.json")
GPS = Transformer.from_crs(6933, 4326, always_xy=True)
EQUAL_AREA = Transformer.from_crs(4326, 6933, always_xy=True)
METRIC = Transformer.from_crs(4326, 32633, always_xy=True)
GROUND = Transformer.from_crs(6933, 32633, always_xy=True)


def plain(path):
    return json.loads(path.read_bytes())


def peak_power(power, frequency, distance, prf, range0, spacing):
    rows = np.rint((frequency / prf + .5) * len(power)).astype(int) % len(power)
    cols = np.rint((distance - range0) / spacing).astype(int)
    row_window = (rows[:, None] + np.arange(-2, 3)) % len(power)
    col_window = cols[:, None] + np.arange(-18, 19)
    values = power[row_window[:, :, None], col_window[:, None, :]].max(axis=(1, 2))
    assert np.isfinite(values).all() and np.all(values > 0)
    return values


def aggregate(passing, power, kept):
    relative = passing[:, None, :] - kept
    distances = np.linalg.norm(relative, axis=2)
    owner = np.argmin(distances, axis=1)
    assert np.all(distances[np.arange(len(passing)), owner] <= RADIUS)
    uniform, weighted = kept.copy(), kept.copy()
    counts = []
    for k in range(len(kept)):
        selected = owner == k
        assert np.any(distances[selected, k] == 0)
        offsets = relative[selected, k]
        uniform[k] += np.mean(offsets, axis=0)
        weighted[k] += np.average(offsets, axis=0, weights=power[selected])
        counts.append(int(selected.sum()))
    assert sum(counts) == len(passing)
    return dict(maximum=kept, uniform_centroid=uniform, power_centroid=weighted), counts


def check_geometry():
    cells = np.array([[0., 0.], [60., 0.], [195., 0.], [200., 0.], [390., 0.]])
    kept = cells[[0, 4]]
    weights = np.array([1., 3., 1., 3., 1.])
    positions, counts = aggregate(cells, weights, kept)
    assert counts == [3, 2]
    np.testing.assert_array_equal(positions["maximum"], kept)
    np.testing.assert_allclose(positions["uniform_centroid"][:, 0], [85, 295])
    np.testing.assert_allclose(positions["power_centroid"][:, 0], [75, 247.5])
    scaled, _ = aggregate(cells, 300 * weights, kept)
    np.testing.assert_array_equal(scaled["power_centroid"], positions["power_centroid"])


def observed(group):
    if group == 30:
        source, window, power, echo, _, center = group30.acquire()
        original_lock = group30.ROOT / "denmark_iw2_group30_blind" / "results_lock.json"
        old = plain(original_lock)
        assert [item["sha256"] for item in echo] == old["echo_object_sha256"]
        assert sum(item["bytes"] for item in echo) == old["waveform_bytes"]
        return group30.geo, source, window, power, group30.GRID, old, group30.src.EPOCH.timestamp() + center
    geo, source, window, power, count, wave_bytes = read_qualified_aperture(ROOT)
    old = plain(FOCUSED / "blind_support_result_lock.json")
    assert (count, wave_bytes) == (old["original_byte_hashes_verified"], old["waveform_bytes"])
    return geo, source, window, power, FOCUSED / "grid500_common_minus6.json", old, T


def lock_positions(group):
    geo, source, window, power, grid, old, epoch = observed(group)
    points, grid_hash = grids(grid, parent_count=24 if group == 30 else 18)
    assert grid_hash == old.get("grid_sha256", old.get("qualification_sha256"))
    ground = np.stack(GROUND.transform(*points.T), axis=-1)
    target = geo.xyz(*GPS.transform(*points.T))
    tx = window["tx_time"]
    centered = tx - np.mean(tx)
    path, _ = geo.two_way(source["orbit"], target, tx)
    frequency = -2 * source["carrier"] / geo.C * ((path @ centered) / np.dot(centered, centered))
    distance = np.mean(path, axis=1)
    spacing = geo.C / (2 * geo.FS)
    ids, scores, support = rd_peak_scores(power, frequency, distance, 1 / window["prf"],
                                         window["nominal_r0"], spacing)
    chosen = suppress(points, ground, ids, scores)
    commitment = sha256(np.asarray(chosen, dtype="<i4").tobytes()
                        + ids.astype("<i4").tobytes() + scores.astype("<f8").tobytes()).hexdigest()
    assert commitment == old["score_commitment_sha256"]
    assert (len(ids), len(chosen), support) == (old["above_fixed_rule"], old["distinct_alarms_240m"],
                                               old["range_supported_cells"])
    pri = 1 / window["prf"]
    powers = peak_power(power, frequency[ids], distance[ids], 1 / pri, window["nominal_r0"], spacing)
    positions, group_sizes = aggregate(ground[ids], powers, ground[chosen])
    parents = plain(grid)["centers_6933"]
    region = unary_union([box(e - 250, n - 250, e + 250, n + 250) for e, n in parents])
    lock = dict(original_score_commitment_sha256=commitment, grid_sha256=grid_hash,
                support_cells=support, above_threshold=len(ids), reports=len(chosen),
                waveform_bytes=old["waveform_bytes"], assigned_counts_in_original_rank_order=group_sizes,
                position_commitment_sha256={
                    arm: sha256(points.astype("<f8").tobytes()).hexdigest() for arm, points in positions.items()},
                position_shift_m={arm: np.linalg.norm(centers - positions["maximum"], axis=1).tolist()
                                  for arm, centers in positions.items()})
    return lock, positions, region, epoch


def assess(group, positions, region, epoch, archive):
    tracks, receipt, position_at = read_tracks(ROOT, transform(GPS.transform, region), None,
                                               archive, burst=group, center=epoch)
    in_region = []
    for track in tracks.values():
        pos, _ = position_at(track, epoch, 30)
        if pos and region.covers(Point(EQUAL_AREA.transform(*pos))):
            in_region.append(pos)
    if len(in_region) != 1:
        raise ValueError("The original one-vessel reference count did not reproduce.")
    xy = METRIC.transform(*in_region[0])
    arms = {}
    for arm, centers in positions.items():
        nearest = float(np.linalg.norm(centers - xy, axis=1).min())
        arms[arm] = dict(reports=len(centers), nearest_report_m=nearest,
                         matches={r: int(nearest <= r) for r in RADII},
                         unassociated_identity_unknown={r: len(centers) - int(nearest <= r) for r in RADII})
    old_path = (group30.ROOT / "denmark_iw2_group30_blind" / "results.json" if group == 30
                else FOCUSED / "blind_support_result.json")
    original = plain(old_path)
    np.testing.assert_allclose(arms["maximum"]["nearest_report_m"], original["nearest_report_m"], rtol=0, atol=1e-9)
    return dict(reference_ships=len(in_region), official_csv_crc32=receipt["crc32_of_public_csv"], arms=arms)


def run(archive, output):
    check_geometry()
    prelock = {g: lock_positions(g) for g in (30, 33)}
    lock_path = output / "lock.json"
    save(lock_path, dict(groups={g: values[0] for g, values in prelock.items()},
                         radii_m=RADII, primary_radius_m=200, locator_reference_unread_at_lock=True,
                         protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                         raw_signals_location_and_power_saved=False,
                         acquisition_date="2024-04-03", independent_acquisitions=1))
    lock_hash = sha256(lock_path.read_bytes()).hexdigest()
    print("Original scores reproduced and all three position arms locked.", flush=True)
    groups = {g: assess(g, positions, region, epoch, archive)
              for g, (_, positions, region, epoch) in prelock.items()}
    save(output / "results.json", dict(groups=groups, lock_sha256=lock_hash,
                                       complete_ship_truth=False, formal_engineering_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_ais_archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Anonymous centroid study output already exists.")
    with TemporaryDirectory(prefix="denmark_center_", dir=HERE) as scratch:
        work = Path(scratch)
        run(args.official_ais_archive, work)
        if args.verify:
            fingerprints = {}
            for name in FILES:
                fresh = (work / name).read_bytes()
                if fresh != (HERE / name).read_bytes():
                    raise ValueError(f"Independent rerun differs in {name}.")
                fingerprints[name] = sha256(fresh).hexdigest()
            save(HERE / "verification.json", dict(byte_exact=fingerprints, formal_engineering_scored=False))
        else:
            for name in FILES:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
