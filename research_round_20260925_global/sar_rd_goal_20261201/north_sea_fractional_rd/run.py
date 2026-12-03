"""Lock the nine common-footprint rankings before checking the public notice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union

from fractional import dense_profiles, sample_points

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
sys.path.insert(0, str(PUB / "north_sea_anchored_case"))
from blind import CAT, CONTROL_BINS, KEY, LIMIT, PHASE, PULSES

ARMS = tuple(f"{method}_{query}" for method in ("baseline", "continuous", "trajectory")
             for query in ("true", "opposite", "shift16"))
PROTOCOL = HERE / "PROTOCOL_ZH.md"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, dict_):
    with path.open("x", encoding="utf8") as stream:
        json.dump(dict_, stream, indent=2, allow_nan=False)
        stream.write("\n")


def audit_dense(dense, spectrum, sign, c):
    profile, delay, center = dense
    coarse = 2 * spectrum["relative_range_m"] / c
    index = np.rint((coarse - delay[0]) / (delay[1] - delay[0])).astype(int)
    np.testing.assert_allclose(delay[index], coarse, atol=1e-18, rtol=0.)
    derived = profile[:, index] * np.exp(-sign * 2j * np.pi * (
        center - spectrum["centered_carrier_hz"]) * coarse)
    expected = spectrum["range_compressed"]
    err = float(np.max(abs(derived - expected)) / np.max(abs(expected)))
    assert err < 1e-7
    return err


def lock_search(research, scratch, ocean_path):
    sys.path[:0] = [str(research / "tools_local"), str(research / "denmark_rd_blind_search"),
                    str(PUB / "public_motion_rd_transfer")]
    from pyproj import Transformer
    from measure import MemoryPhaseFile, alerts, companion_footprint, geometry, spectrum_at
    from sample import C, calculate, metadata, pvp_array, read_window
    from search import ring_sum, score_grid

    scratch.mkdir(exist_ok=False)
    cat = CAT + KEY + "/" + KEY + ".json"
    focused = KEY.replace("_CPHD_", "_GEO_")
    geo = CAT + focused + "/" + focused + ".json"
    footprint = companion_footprint({"catalogue_item": cat, "gec_catalogue_item": geo})
    boundary = box(*footprint.bounds)
    ocean = json.loads(ocean_path.read_bytes())["features"]
    water = unary_union([shapely.make_valid(f).intersection(boundary)
                         for row in ocean if (f := shape(row["geometry"])).intersects(boundary)])
    supported = footprint.intersection(water)
    assert supported.is_valid and not supported.is_empty

    class Capped(MemoryPhaseFile):
        def part(self, start, amount):
            if self.total_read + amount > LIMIT:
                raise ValueError("CPHD capped at four MiB")
            return super().part(start, amount)

    payload = Capped(PHASE)
    try:
        info = metadata(payload)
        _, xml, _, sign, data_format = info
        chan, head = pvp_array(payload, info, 0, 1)
        vectors = int(chan.findtext("NumVectors"))
        _, tail = pvp_array(payload, info, vectors - 1, 1)
        raw, central, first = read_window(payload, info, rank_fraction=.5, pulse_count=PULSES)
        spectrum = calculate(sign, raw, central)
        dense = dense_profiles(sign, raw, central, spectrum["aq"])
        dense_error = audit_dense(dense, spectrum, sign, C)
        del raw
        grid, basis, plane = geometry(xml)
        wgs = Transformer.from_crs(4978, 4326, always_xy=True)
        meters = Transformer.from_crs(4978, 32631, always_xy=True)
        lon, lat, _ = wgs.transform(*np.moveaxis(grid, -1, 0))
        active = plane & shapely.intersects_xy(supported, lon, lat)
        points = grid[active]
        values = sample_points(points, central, spectrum, dense, sign, C, spectrum_at, CONTROL_BINS)
        del dense, grid, lon, lat
        rows, columns = np.nonzero(active)
        row0, row1 = max(0, rows.min() - 7), min(active.shape[0], rows.max() + 8)
        col0, col1 = max(0, columns.min() - 7), min(active.shape[1], columns.max() + 8)
        row, col = rows - row0, columns - col0
        size = (row1 - row0, col1 - col0)
        valid = np.zeros(size, bool)
        original = np.all(np.isfinite(values[:3]) & (values[:3] > 0), axis=0)
        valid[row, col] = np.all(np.isfinite(values) & (values > 0), axis=0)
        count = ring_sum(valid.astype("i4"))
        interior = binary_erosion(valid) & (count >= 36)
        scores = []
        for arm in values:
            image = np.full(size, np.nan, np.float32)
            image[row, col] = arm
            scores.append(score_grid(image, valid, interior, count))
        core = interior & np.logical_and.reduce([np.isfinite(a) for a in scores])
        xy = np.full((*size, 2), np.nan)
        x, y, _ = meters.transform(*points.T)
        xy[row, col] = np.column_stack((x, y))
        per_arm = {name: alerts(np.where(core, v, -np.inf), core, xy)
                   for name, v in zip(ARMS, scores, strict=True)}
        lock = scratch / "bank.npz"
        with lock.open("xb") as f:
            np.savez_compressed(f, joint_xy=xy[core], **per_arm)
        old = json.loads((PUB / "north_sea_anchored_case/blind.json").read_bytes())
        comparisons = {arm: len(per_arm[arm]) for arm in ARMS}
        receipt = dict(phase=PHASE, source_etag=payload.etag, received_bytes=payload.total_read,
                       byte_cap=LIMIT, data_format=data_format, first_vector=first, vectors=PULSES,
                       nominal_grid_cells=int(active.sum()), baseline_physically_valid=int(original.sum()),
                       all_physically_valid=int(valid.sum()), all_scoreable=int(core.sum()),
                       sampled_area_km2=float(core.sum() * 24 ** 2 / 1e6),
                       original_scoreable=old["joint_scoring_cells"],
                       legacy_count_same=[comparisons[a] for a in ARMS[:3]] == list(old["candidate_count"].values()),
                       candidate_count=comparisons,
                       z4_count={a: int((per_arm[a][:, 0] >= 4.).sum()) for a in ARMS},
                       dense_vs_original_max_normalized_error=dense_error, transform=spectrum["aq"],
                       tx_elapsed_support_s=[float(head["TxTime"][0]), float(tail["TxTime"][0])],
                       protocol_sha256=file_hash(PROTOCOL),
                       filter_sha256=file_hash(HERE / "fractional.py"),
                       bank_sha256=file_hash(lock))
        write_json(scratch / "lock.json", receipt)
        print(json.dumps(receipt), flush=True)
    finally:
        payload.close()


def score_locked(research, scratch):
    sys.path.insert(0, str(research / "tools_local"))
    from pyproj import Transformer
    from score import NOTICE, notice

    receipt = scratch / "lock.json"
    path = scratch / "bank.npz"
    locked = json.loads(receipt.read_bytes())
    assert locked["bank_sha256"] == file_hash(path)
    assert locked["protocol_sha256"] == file_hash(PROTOCOL)
    assert receipt.stat().st_mtime_ns >= path.stat().st_mtime_ns >= PROTOCOL.stat().st_mtime_ns
    lon, lat, notice_hash = notice()
    projected = Transformer.from_crs(4326, 32631, always_xy=True)
    xy = np.array(projected.transform(lon, lat))
    arms = {}
    with np.load(path, allow_pickle=False) as z:
        nearest_grid = float(np.min(np.linalg.norm(z["joint_xy"] - xy, axis=1)))
        for arm in ARMS:
            peaks = z[arm]
            distance = np.linalg.norm(peaks[:, 1:] - xy, axis=1)
            radii = {}
            for radius in (50, 120, 200):
                hits = np.flatnonzero(distance <= radius)
                radii[str(radius)] = dict(rank=int(hits[0] + 1) if len(hits) else None,
                                          z=float(peaks[hits[0], 0]) if len(hits) else None,
                                          top20=int((hits < 20).sum()),
                                          z4=int((peaks[hits, 0] >= 4).sum()))
            arms[arm] = dict(nearest_candidate_m=float(min(distance)), by_radius_m=radii)
    report = dict(reference_count=1, reference=NOTICE, notice_sha256=notice_hash,
                  nearest_joint_grid_m=nearest_grid, bank_sha256=locked["bank_sha256"], arms=arms)
    write_json(scratch / "score.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--ocean", type=Path)
    options = parser.parse_args()
    if options.ocean:
        lock_search(options.research, options.scratch, options.ocean)
    else:
        score_locked(options.research, options.scratch)

