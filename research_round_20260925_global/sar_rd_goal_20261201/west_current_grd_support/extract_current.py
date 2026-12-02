"""Harvest public current-GRD candidate measurements before reference scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
FORMER = PUBLIC / "west_grd_novelty"
sys.path.insert(0, str(FORMER))
from features import evidence as three_date
from manifest import LATE, read
from measure import ORIGINAL_HIGH, READ_FLOOR, sampling_offsets
from source_candidates import audit, candidates

DAYS = ("20200719", "20200724", *LATE)
BASE_CAP = 112 << 20
TRAIN_CAP = 256 << 20


def read_calls(data, project, day, scope):
    if scope == "train":
        if day != "20200724":
            raise ValueError("Only registered July 24 spatial training block is permitted")
        f = audit.ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz")
        with np.load(f, allow_pickle=False) as p:
            calls = p["train_calls"]
        _, zone, origin = candidates(data, project, day, "full")
        return calls, zone, origin
    return candidates(data, project, day, scope)


def selected_locations(sets):
    return np.unique(np.concatenate([calls[calls[:, 0] >= READ_FLOOR, 1:] for calls, _, _ in sets]), axis=0)


def sample_image(asset, archive, zone, points, cap):
    from raster_fast import FastGRD

    reader = FastGRD(asset["product"], asset["measurement"], asset["annotation"], zone, archive,
                     fetch=True, max_network_bytes=cap)
    values = reader.points(points)
    receipt = dict(product=asset["product"], **reader.receipt)
    assert receipt["finite_points"] == int(np.isfinite(values).sum())
    print(receipt, flush=True)
    return values, receipt


def batched_features(function, power, offsets):
    results = {}
    for start in range(0, power.shape[-2], 128):
        for key, x in function(power[..., start:start + 128, :], offsets).items():
            results.setdefault(key, []).append(x)
    return {key: np.concatenate(x) for key, x in results.items()}


def run(data, project, archive, day):
    info = read(FORMER / "sources.json")[day]
    scopes = ("full", "sub") if day in LATE else ("full", "train") if day == "20200724" else ("full",)
    sets = {scope: read_calls(data, project, day, scope) for scope in scopes}
    _, zone, origin = sets["full"]
    assert zone == info["zone"]
    for _, z, o in sets.values():
        assert z == zone
        np.testing.assert_array_equal(o, origin)
    current_xy = selected_locations(sets.values())
    old_xy = selected_locations(sets[s] for s in scopes if s != "train")
    row_by_xy = {tuple(x): i for i, x in enumerate(current_xy)}
    current_old_rows = np.array([row_by_xy[tuple(x)] for x in old_xy])
    offset = sampling_offsets()

    def ground(xy):
        coords = origin + 20 * np.column_stack((xy[:, 1] + .5, -xy[:, 0] - .5))
        return coords[:, None, :] + offset

    points_old, source_receipts = ground(old_xy), []
    [current_asset] = info["groups"][2]
    with ThreadPoolExecutor(max_workers=3) as pool:
        current_job = pool.submit(sample_image, current_asset, archive, zone, ground(current_xy),
                                  TRAIN_CAP if "train" in scopes else BASE_CAP)
        past_jobs = [[pool.submit(sample_image, a, archive, zone, points_old, BASE_CAP) for a in group]
                     for group in info["groups"][:2]]
        historical = []
        for group in past_jobs:
            combined = np.full(points_old.shape[:-1], np.nan, np.float32)
            for job in group:
                power, receipt = job.result()
                np.copyto(combined, power, where=~np.isfinite(combined))
                source_receipts.append(receipt)
            historical.append(combined)
        current, receipt = current_job.result()
        source_receipts.append(receipt)

    from current_features import measure_current
    fields = batched_features(measure_current, current, offset)
    del current_xy
    old_views = np.stack([*historical, current[current_old_rows]])
    old_fields = batched_features(three_date, old_views, offset)
    old_rows = {tuple(x): i for i, x in enumerate(old_xy)}
    arrays, snapshot = {}, {}
    previous = read(FORMER / f"measurement_{day}.json")["coverage"]
    for scope, (calls, _, _) in sets.items():
        retrieval = calls[:, 0] >= READ_FLOOR
        top = calls[:, 0] >= ORIGINAL_HIGH
        indices = np.array([row_by_xy[tuple(p)] for p in calls[retrieval, 1:]])
        n = len(calls)
        arrays[f"{scope}_calls"] = calls
        for key, v in fields.items():
            r = np.zeros((n, *v.shape[1:]), dtype=bool) if v.dtype == bool else np.full((n, *v.shape[1:]), np.nan, dtype="f4")
            r[retrieval] = v[indices]
            arrays[f"{scope}_{key}"] = r
        old_ready, old_peak = np.zeros(n, bool), np.full(n, np.nan, dtype="f4")
        if scope in previous:
            old_ids = np.array([old_rows[tuple(p)] for p in calls[retrieval, 1:]])
            old_ready[retrieval] = old_fields["ready"][old_ids]
            old_peak[retrieval] = old_fields["current_strength"][old_ids]
            assert int(old_ready.sum()) == previous[scope]["three_date_ready"]
            assert int((old_ready & top).sum()) == previous[scope]["original_high_ready"]
        arrays[f"{scope}_old_ready"] = old_ready
        arrays[f"{scope}_old_peak"] = old_peak
        row = dict(candidates=n, checked=int(retrieval.sum()), prior_three_date=int(old_ready.sum()),
                   original_high=int(top.sum()), prior_three_date_high=int((old_ready & top).sum()))
        for name in [k for k, value in fields.items() if value.dtype == bool and value.ndim == 1]:
            z = arrays[f"{scope}_{name}"]
            row[name] = int(z.sum())
            row[name + "_high"] = int((z & top).sum())
            row[name + "_added_vs_prior_high"] = int((z & ~old_ready & top).sum())
        snapshot[scope] = row
    print(day, snapshot, flush=True)
    dest = data / HERE.name
    dest.mkdir(exist_ok=True)
    path = dest / f"{day}_current.npz"
    pending = path.with_suffix(".npz.part")
    with pending.open("xb") as out:
        np.savez_compressed(out, **arrays)
    with np.load(pending, allow_pickle=False) as check:
        for k, v in arrays.items():
            np.testing.assert_array_equal(check[k], v)
    pending.replace(path)
    report = dict(coverage=snapshot, raster_assets=source_receipts, current_only_plus_historical_control=True,
                  reference_labels_read=False, original_pulses_or_rasters_written=False)
    (HERE / f"measurement_{day}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dates", nargs="+", choices=DAYS)
    args = parser.parse_args()
    for day in args.dates:
        run(args.data, args.project, args.archive, day)

