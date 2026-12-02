"""Stream bounded public GRD tiles for candidate-linked wake strip contrasts."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_polar_contrast"))
from extract_polar import (DAYS, EDGE, FORMER, LATE, MAX_NETWORK_BYTES, ORIGINAL_HIGH,
                           READ_FLOOR, paired, peak_fields, read, read_calls, sampler,
                           sampling_offsets, selected_locations)

from wake_features import sampling, strip


def run(data, project, archive, day):
    [asset] = read(FORMER / "sources.json")[day]["groups"][2]
    scopes = ("full", "sub") if day in LATE else ("full", "train") if day == "20200724" else ("full",)
    banks = {scope: read_calls(data, project, day, scope) for scope in scopes}
    _, zone, origin = banks["full"]
    for _, other, georef in banks.values():
        assert zone == other
        np.testing.assert_array_equal(origin, georef)
    xy = selected_locations(banks.values())
    coords = origin + 20. * np.column_stack((xy[:, 1] + .5, -xy[:, 0] - .5))
    baseline = sampling_offsets()
    offsets, line_index = sampling(baseline)
    restored = len(baseline)
    points = coords[:, None, :] + offsets
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {k: pool.submit(sampler, asset, archive, zone, points, k, MAX_NETWORK_BYTES)
                for k in ("VV", "VH")}
        loaded = {k: results.result() for k, results in jobs.items()}
    vv, vh = loaded["VV"][0], loaded["VH"][0]
    del points
    fields = {}
    for start in range(0, len(vv), 128):
        sl = slice(start, start + 128)
        signal = paired(vv[sl, :restored], vh[sl, :restored], baseline)
        peaks = peak_fields(vh[sl, :restored], baseline)
        context = strip(vv[sl], vh[sl], line_index)
        context["wake_ready"] &= signal["ready"]
        for name, values in context.items():
            if name != "wake_ready":
                values[~context["wake_ready"]] = np.nan
        signal.update(vh_solo=peaks["ready"], vh_solo_peak=peaks["peak"], **context)
        for name, values in signal.items():
            fields.setdefault(name, []).append(values)
    entries = {name: np.concatenate(values) for name, values in fields.items()}
    ids = {tuple(rc): i for i, rc in enumerate(xy)}
    prior = read(EDGE / f"measurement_{day}.json")["scope_summary"]
    arrays, receipt = {}, {}
    for scope, (calls, _, _) in banks.items():
        read_here = calls[:, 0] >= READ_FLOOR
        high = calls[:, 0] >= ORIGINAL_HIGH
        idx = np.array([ids[tuple(rc)] for rc in calls[read_here, 1:]])
        arrays[f"{scope}_calls"] = calls
        scope_record = dict(candidates=len(calls), checked=int(read_here.sum()), original_high=int(high.sum()))
        for name, values in entries.items():
            if values.dtype == bool:
                out = np.zeros(len(calls), bool)
                out[read_here] = values[idx]
                scope_record[name] = int(out.sum())
                scope_record[name + "_high"] = int((high & out).sum())
            else:
                out = np.full(len(calls), np.nan, dtype="f4")
                out[read_here] = values[idx]
            arrays[f"{scope}_{name}"] = out
        if scope in prior:
            expected = prior[scope]["layers"]["halo"]
            assert (scope_record["vh_solo"], scope_record["vh_solo_high"]) == (expected["ready"], expected["high_ready"])
        receipt[scope] = scope_record
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    path = folder / f"{day}_wake.npz"
    temporary = path.with_suffix(".npz.part")
    with temporary.open("xb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(temporary, allow_pickle=False) as saved:
        for name, values in arrays.items():
            np.testing.assert_array_equal(saved[name], values)
    temporary.replace(path)
    measurements = dict(day=day, unique_offsets=len(offsets), anchors=len(xy), coverage=receipt,
                        limit_per_asset_bytes=MAX_NETWORK_BYTES, reference_labels_read=False,
                        complete_image_written=False, sources={k: v[1] for k, v in loaded.items()})
    (HERE / f"measurement_{day}.json").write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")
    print(day, receipt, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("day", choices=DAYS)
    args = parser.parse_args()
    run(args.data, args.project, args.archive, args.day)
