"""Test same-site historical bright peaks conditional on a nearby dated offshore site."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SUBTYPES = PUBLIC / "west_residual_reference_subtypes"
STACK = PUBLIC / "west_existing_gate_stack"
HISTORY = PUBLIC / "west_fixed_history_at_strong_point"
HISTORICAL_ASSETS = PUBLIC / "west_prejuly_persistent_sites/history_sources.json"
DATES = ("20200719", "20200724", "20200824", "20200910")
ARMS = ("history", "confirmed", "reflected")
OUTPUTS = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_bytes())


def observations(pair, inner):
    """Derive the two physical rejection bits at identical numerical support."""
    if not len(pair[0]):
        return np.zeros((0, 3), dtype=bool), 0
    possible = np.isfinite(pair).all(0)
    disk, ring = possible[:, :len(inner)], possible[:, len(inner):]
    near = np.linalg.norm(inner, axis=1) <= 40.
    # Preserve the available locations after the 180° control reflection.
    mirror_index = {tuple(xy): i for i, xy in enumerate(inner)}
    flip = [mirror_index[tuple(-xy)] for xy in inner]
    common = disk & disk[:, flip]
    ready = ((common.mean(1) >= .90) & (ring.mean(1) >= .90) & common[:, near].all(1))
    status = np.zeros((len(pair[0]), 3), dtype=bool)
    status[:, 0] = ready
    if not ready.any():
        return status, 0
    sampled = pair[:, ready]
    background = np.nanmedian(np.where(ring[ready][None], sampled[:, :, len(inner):], np.nan), axis=2)
    peaks = np.argmax(sampled[:, :, :len(inner)][:, :, near], axis=2)
    values = np.take_along_axis(sampled[:, :, :len(inner)][:, :, near], peaks[:, :, None], axis=2)[:, :, 0]
    strong = ((values - background) >= 8.).all(0)
    a, b = inner[near][peaks]
    status[ready, 1] = strong & (np.linalg.norm(a - b, axis=1) <= 20.)
    status[ready, 2] = strong & (np.linalg.norm(a + b, axis=1) <= 20.)
    return status, int((np.linalg.norm(2 * b, axis=1) > 40.).sum())


def measure(day, zone, points, inner, asset_api, scratch):
    historical = read(HISTORICAL_ASSETS)[day]
    history = historical["history"][-2:]
    dates = [d["date"] for d in history]
    render = lambda x: datetime.strptime(x, "%Y%m%d").date()
    if not dates[0] < dates[1] < DATES[0] or (render(dates[1]) - render(dates[0])).days != 12:
        raise ValueError("historical pass dates do not meet the frozen protocol")
    if history[1]["absolute_orbit"] - history[0]["absolute_orbit"] != 175:
        raise ValueError("historical passes are on different orbit tracks")
    if any(asset["product"].split("_")[0] != historical["platform"] for row in history for asset in row["assets"]):
        raise ValueError("historical pass platform mismatch")
    if not len(points):
        return np.zeros((0, 3), dtype=bool), dict(dates=dates, finite=0, measurements={}, separated_controls=0)

    def tile_pass(row):
        mosaicked = np.full(points.shape[:-1], np.nan, dtype=float)
        receipts = []
        for asset in row["assets"]:
            pending = ~np.isfinite(mosaicked)
            if not pending.any():
                break
            data, receipt = asset_api["read_asset"](asset, zone, points[pending], scratch)
            # Older helper returns errors for transient access; missing values remain missing.
            mosaicked[pending] = data
            summary = {k: v for k, v in receipt.items() if k != "error"}
            summary["access_error"] = "error" in receipt
            receipts.append(summary)
        return mosaicked, receipts

    with ThreadPoolExecutor(max_workers=2) as pool:
        pair = list(pool.map(tile_pass, history))
    status, separated = observations(np.asarray([p[0] for p in pair]), inner)
    receipt = {day: p[1] for day, p in zip(dates, pair, strict=True)}
    return status, dict(dates=dates, finite=int(status[:, 0].sum()), measurements=receipt,
                        separated_controls=separated)


def run(project, data, output):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(HISTORY / "study.py"))
    previous = runpy.run_path(str(history["CATALOGUE"]))
    historic = previous["catalogue"](project.resolve())
    prox = runpy.run_path(str(SUBTYPES / "facility.py"))
    asset_api = runpy.run_path(str(PUBLIC / "west_july_strict_repeat/measure_july.py"))
    inner, offsets = asset_api["repeat_offsets"]()
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    shared = dict()

    def observe(phase, r, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        if tuple(frames) != (DATES[:2] if early else DATES[2:]):
            raise ValueError("ordinary date scope changed")
        if not shared:
            sys.path[:0] = [str(PUBLIC / "west_grd_novelty")]
            shared["catalogue"] = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
            shared["catalogue"]["catalogue"].__globals__["get"] = prox["read_json"]
            shared["geometry"] = runpy.run_path(str(PUBLIC / "west_grd_novelty/source_candidates.py"))["candidates"]
        by_arm = {arm: {} for arm in ARMS}
        receipts, cut = {}, cuts["stacked"]
        stage = "lock.json" if early else "results.json"
        prior_file = "facility_lock.json" if early else "facility_results.json"
        previous_output = read(SUBTYPES / prior_file)
        for day, (graph, score, rejected) in frames.items():
            calls = score["stacked"]
            assert all(graph.order[tuple(row[1:])] == i for i, row in enumerate(calls))
            flags, _ = history["history_masks"](historic[0], historic[2], {"real": historic[1]}, graph.positions)
            kept = (calls[:, 0] >= cut) & ~rejected["either"] & ~flags["real"][1]
            held = np.flatnonzero(kept)
            site, active = prox["measure_sites"](shared["catalogue"], r, project, data, day, calls[held])
            admitted = held[site["site50"]]
            _, zone, origin = shared["geometry"](data, project, day, "full")
            xy = origin + 20 * (calls[admitted, 1:][:, ::-1] + .5) * [1., -1.]
            status, measurement = measure(day, zone, xy[:, None, :] + offsets, inner, asset_api, output / "never_written")
            masks = np.zeros((len(calls), status.shape[1]), dtype=bool)
            masks[admitted] = status
            baseline = graph.mark(calls[kept])
            coordinate = np.zeros(len(calls), dtype=bool)
            coordinate[admitted] = True
            near = prox["count"](baseline, coordinate)
            expected = previous_output["by_day"][day]["residual"]["site50"]
            if (near != expected or active != previous_output["by_day"][day]["active_margin90_facilities"]):
                raise ValueError("current site list or history baseline no longer reproduces")
            receipts[day] = dict(near=near, supported=prox["count"](baseline, masks[:, 0]),
                                 true_gate=prox["count"](baseline, masks[:, 1]),
                                 control_gate=prox["count"](baseline, masks[:, 2]), **measurement)
            by_arm["history"][day] = baseline
            for i, arm in enumerate(ARMS[1:], start=1):
                by_arm[arm][day] = graph.mark(calls[kept & ~masks[:, i]])
            print(phase, day, len(admitted), measurement["finite"], flush=True)
        ids = lambda rows: {x[2] for x in rows if x[1] == "tp"}
        points = {a: r.engine.earlier_score.snapshot(r.engine.rank_inputs(rows), cut, n, area)
                  for a, rows in by_arm.items()}
        assert points["history"] == previous_output["points"]["history"]
        lost = {a: {day: len(ids(by_arm["history"][day]) - ids(rows)) for day, rows in m.items()}
                for a, m in by_arm.items()}
        lock_fields = dict()
        if early:
            enabled = not any(lost["confirmed"].values()) and points["confirmed"]["fp"] < points["history"]["fp"]
            chosen = "confirmed" if enabled else "history"
        else:
            before = output / "lock.json"
            chosen = read(before)["chosen"]
            lock_fields["lock_sha256"] = sha256(before.read_bytes()).hexdigest()
        record = dict(chosen=chosen, points=points, lost_from_hybrid=lost, by_day=receipts, protocol=protocol,
                      before_product_bytes_per_asset=asset_api["CAP"], rows_persisted=False,
                      late_labels_before_lock=False, formal_confirmation_scored=False, **lock_fields)
        r.engine.save(output / stage, record)
        print(phase, chosen, {a: (x["tp"], x["fp"]) for a, x in points.items()}, flush=True)

    with TemporaryDirectory(prefix="west_residual_two_keys_upstream_", dir=data) as temp:
        stack["run"](project, data, Path(temp), observer=observe)
        assert all((Path(temp) / name).read_bytes() == (STACK / name).read_bytes() for name in OUTPUTS)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    if any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Previous ordinary study results already exist")
    with TemporaryDirectory(prefix="west_residual_two_keys_", dir=args.data) as scratch:
        folder = Path(scratch)
        run(args.project, args.data, folder)
        for name in OUTPUTS:
            (folder / name).replace(HERE / name)
