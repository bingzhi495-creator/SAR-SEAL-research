"""Calibrate the existing two center powers, without rereading any measurement tile."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from calibration import annotation_urls, correct_db
from extract_polar import DAYS, FORMER, HERE, LATE, ORIGINAL_HIGH, read, read_calls
from extract_current import audit
from polar_reader import PolarGRD

CENTER_FIELDS = ("center_gap_db", "weaker_center_db")


def calibrate_one(channel, asset, archive, zone, xy, power):
    urls = annotation_urls(asset, channel)
    src = asset["measurement"].replace("iw-vh.tiff", f"iw-{channel.lower()}.tiff")
    reader = PolarGRD(asset["product"], src, urls["product"], zone, archive, polarization=channel,
                      fetch=True, max_network_bytes=6 << 20)
    calibrated, mark = correct_db(power, xy, reader, asset, channel)
    assert reader.local_tiles == reader.network_tiles == 0
    mark["header_and_initial_annotation_bytes"] = reader.network_bytes
    return calibrated, mark


def run(data, project, archive, day):
    [asset] = read(FORMER / "sources.json")[day]["groups"][2]
    scopes = ("full", "sub") if day in LATE else ("full", "train") if day == "20200724" else ("full",)
    banks = {}
    root = data / HERE.name
    with np.load(audit.ordinary(root / f"{day}_polar.npz"), allow_pickle=False) as f:
        for scope in scopes:
            calls, zone, origin = read_calls(data, project, day, scope)
            np.testing.assert_array_equal(calls, f[f"{scope}_calls"])
            ready = f[f"{scope}_ready"]
            powers = np.column_stack([f[f"{scope}_{key}_center_db"].astype(float) + f[f"{scope}_{key}_background_db"]
                                      for key in ("vv", "vh")])
            assert np.isfinite(powers[ready]).all()
            banks[scope] = (calls, zone, origin, ready, powers)
    by_coordinate = {}
    zone, origin = banks["full"][1:3]
    for calls, z, o, ready, powers in banks.values():
        assert z == zone
        np.testing.assert_array_equal(o, origin)
        for x, power in zip(calls[ready, 1:], powers[ready], strict=True):
            index = tuple(x)
            first = by_coordinate.setdefault(index, power)
            np.testing.assert_array_equal(first, power)
    coords = np.asarray(list(by_coordinate))
    power = np.asarray(list(by_coordinate.values()))
    xy = origin + 20 * np.column_stack((coords[:, 1] + .5, -coords[:, 0] - .5))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(calibrate_one, channel, asset, archive, zone, xy, pwr)
                for channel, pwr in zip(("VV", "VH"), power.T, strict=True)]
        out = [j.result() for j in jobs]
    calibrated = np.column_stack([db for db, _ in out])
    usable = np.isfinite(calibrated).all(axis=1)
    locations = {x: i for i, x in enumerate(by_coordinate)}
    peak2 = lambda x: np.column_stack([x[:, 0] - x[:, 1], x.min(axis=1)])
    representations = dict(dn=peak2(power), sigma=peak2(calibrated))
    payload, notes = {}, {}
    for name, (calls, _, _, ready, _) in banks.items():
        idx = np.array([locations[tuple(x)] for x in calls[ready, 1:]])
        m = np.zeros(len(calls), dtype=bool)
        m[ready] = usable[idx]
        assert (m <= ready).all()
        for arm, x in representations.items():
            data_columns = np.full((len(calls), len(CENTER_FIELDS)), np.nan, dtype=np.float32)
            data_columns[m] = x[idx[usable[idx]]]
            payload[f"{name}_{arm}"] = data_columns
        payload[f"{name}_calls"] = calls
        payload[f"{name}_ready"] = m
        raw = calls[:, 0] >= ORIGINAL_HIGH
        notes[name] = dict(candidates=len(calls), paired=int(ready.sum()), centre_above_both_noise_floors=int(m.sum()),
                           pairs_at_original_high=int((raw & ready).sum()), calibrated_at_original_high=int((raw & m).sum()))
    name = root / f"{day}_centers.npz"
    pending = name.with_suffix(".npz.part")
    with pending.open("xb") as f:
        np.savez_compressed(f, **payload)
    with np.load(pending, allow_pickle=False) as r:
        for k, v in payload.items():
            np.testing.assert_array_equal(r[k], v)
    pending.replace(name)
    record = dict(day=day, measured_tile_downloads=0, actual_center_features=True, receipt=[v for _, v in out],
                  by_scope=notes, reference_labels_read=False)
    (HERE / f"calibrated_{day}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(day, notes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("days", nargs="+", choices=DAYS)
    a = p.parse_args()
    for day in a.days:
        run(a.data, a.project, a.archive, day)

