"""Read bounded public GRD measurements for fixed RD candidates, without reference labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from features import FIELD_NAMES, evidence
from manifest import HERE, LATE, read
from raster import BYTE_LIMIT, GRD
from source_candidates import candidates

READ_FLOOR = -3.2
ORIGINAL_HIGH = -2.3752784729003906
FEATURES = (*FIELD_NAMES, "disk_fraction", "ring_fraction", "local_fraction")


def sampling_offsets():
    a = np.arange(-160, 161, 20)
    x, y = np.meshgrid(a, a)
    disk = np.column_stack([x.ravel(), y.ravel()])
    disk = disk[(disk ** 2).sum(1) <= 160 ** 2]
    theta = np.arange(24) * (2 * np.pi / 24)
    rings = np.concatenate([x * np.column_stack((np.cos(theta), np.sin(theta))) for x in (240., 300., 360.)])
    return np.vstack((disk, rings))


def image(asset, local_root, zone, points, fetch, cap):
    reader = GRD(asset["product"], asset["measurement"], asset["annotation"], zone, local_root,
                 fetch=fetch, max_network_bytes=cap)
    power = reader.points(points)
    counts = dict(local_tiles=reader.local_tiles, network_tiles=reader.network_tiles,
                  network_bytes=reader.network_bytes, network_failures=reader.network_failures,
                  finite_points=int(np.isfinite(power).sum()))
    print(asset["product"], counts, flush=True)
    return power, counts


def run(data, project, local_root, day, fetch, cap):
    assets = read(HERE / "sources.json")[day]
    sets = {}
    for scope in ("full", "sub") if day in LATE else ("full",):
        calls, zone, origin = candidates(data, project, day, scope)
        assert zone == assets["zone"]
        sets[scope] = calls, origin
    locations = np.unique(np.concatenate([calls[calls[:, 0] >= READ_FLOOR, 1:] for calls, _ in sets.values()]), axis=0)
    assert len(locations)
    origin = sets["full"][1]
    for calls, other in sets.values():
        np.testing.assert_array_equal(origin, other)
    coords = origin + 20 * np.column_stack((locations[:, 1] + .5, -locations[:, 0] - .5))
    offsets = sampling_offsets()
    points = coords[:, None, :] + offsets
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [[(a, pool.submit(image, a, local_root, zone, points, fetch, cap)) for a in group]
                for group in assets["groups"]]
        collected, counts = [], []
        for group in jobs:
            view = np.full(points.shape[:-1], np.nan, dtype=np.float32)
            for asset, job in group:
                img, spot = job.result()
                np.copyto(view, img, where=~np.isfinite(view))
                counts.append(dict(product=asset["product"], **spot))
            collected.append(view)
    rows = {key: [] for key in ("ready", *FEATURES)}
    for i in range(0, len(coords), 128):
        part = evidence(np.asarray([x[i:i + 128] for x in collected]), offsets)
        for k in rows:
            rows[k].append(part[k])
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    assert all(len(v) == len(locations) for v in rows.values())
    location_index = {tuple(loc): idx for idx, loc in enumerate(locations)}
    arrays, status = {}, {}
    for scope, (calls, _) in sets.items():
        chosen = calls[:, 0] >= READ_FLOOR
        ids = np.array([location_index[tuple(x)] for x in calls[chosen, 1:]])
        arrays[scope + "_calls"] = calls
        ready = np.zeros(len(calls), bool)
        ready[chosen] = rows["ready"][ids]
        arrays[scope + "_ready"] = ready
        for key in FEATURES:
            values = np.full(len(calls), np.nan, dtype=np.float32)
            values[chosen] = rows[key][ids]
            arrays[scope + "_" + key] = values
        high = calls[:, 0] >= ORIGINAL_HIGH
        coverage = dict(candidates=len(calls), read_floor_covered=int(chosen.sum()), three_date_ready=int(ready.sum()),
                        original_high=int(high.sum()), original_high_ready=int((high & ready).sum()))
        status[scope] = coverage
    print(day, status, flush=True)
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    target = folder / f"{day}_change.npz"
    pending = target.with_suffix(".npz.part")
    with pending.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(pending, allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(value, saved[key])
    pending.replace(target)
    result = dict(anonymous_byte_ranges_enabled=fetch, each_product_byte_limit=cap,
                  network_bytes=sum(x["network_bytes"] for x in counts),
                  candidate_score_read_floor=READ_FLOOR, image_footprint_finite_by_asset=counts,
                  coverage=status, reference_labels_used=False, images_persisted=False)
    (HERE / f"measurement_{day}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("local_root", type=Path)
    parser.add_argument("dates", nargs="+", choices=("20200719", "20200724", *LATE))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--max-product-mib", type=int, default=BYTE_LIMIT >> 20)
    args = parser.parse_args()
    for date in args.dates:
        run(args.data, args.project, args.local_root, date, args.fetch, args.max_product_mib << 20)

