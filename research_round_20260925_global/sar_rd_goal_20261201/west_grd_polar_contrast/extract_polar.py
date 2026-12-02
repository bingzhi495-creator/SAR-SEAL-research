"""Measure aligned and reflected two-polarization GRD predictors from public COG ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EDGE = PUBLIC / "west_grd_tile_recovery"
PARENT = PUBLIC / "west_current_grd_support"
sys.path.insert(0, str(EDGE))
from extract_edge import READ_FLOOR, peak_fields
from halo import HaloGRD
from extract_current import DAYS, FORMER, LATE, ORIGINAL_HIGH, read_calls, sampling_offsets, selected_locations
from manifest import read
from polar_features import paired
from polar_reader import MAX_NETWORK_BYTES, PolarGRD

NOMINAL_CAP = 192 << 20
TRAIN_CAP = 256 << 20


def sampler(asset, archive, zone, points, channel, cap):
    if channel == "VH":
        reader = HaloGRD(asset["product"], asset["measurement"], asset["annotation"], zone, archive,
                         fetch=True, max_network_bytes=cap)
    else:
        measurement = asset["measurement"].replace("iw-vh.tiff", "iw-vv.tiff")
        annotation = asset["annotation"].replace("iw-vh.xml", "iw-vv.xml")
        reader = PolarGRD(asset["product"], measurement, annotation, zone, archive,
                          polarization="VV", fetch=True, max_network_bytes=cap)
    _, _, values = reader.sample(points)
    out = {**reader.receipt, "polarization": channel, "product": asset["product"]}
    assert np.isfinite(values).sum() == out["halo_finite_points"]
    print(out, flush=True)
    return values, out


def run(data, project, archive, day):
    [asset] = read(FORMER / "sources.json")[day]["groups"][2]
    scopes = ("full", "sub") if day in LATE else ("full", "train") if day == "20200724" else ("full",)
    banks = {scope: read_calls(data, project, day, scope) for scope in scopes}
    _, zone, origin = banks["full"]
    for _, z, o in banks.values():
        assert zone == z
        np.testing.assert_array_equal(o, origin)
    xy = selected_locations(banks.values())
    coords = origin + 20 * np.column_stack((xy[:, 1] + .5, -xy[:, 0] - .5))
    offset = sampling_offsets()
    points = coords[:, None, :] + offset
    cap = TRAIN_CAP if "train" in scopes else NOMINAL_CAP
    if cap > MAX_NETWORK_BYTES:
        raise ValueError("Configured range budget exceeds the supported per-asset cap")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pol: pool.submit(sampler, asset, archive, zone, points, pol, cap) for pol in ("VV", "VH")}
        measured = {pol: f.result() for pol, f in pending.items()}
    vv, vh = measured["VV"][0], measured["VH"][0]
    entries = {}
    for i in range(0, len(vv), 128):
        window = slice(i, i + 128)
        signal = paired(vv[window], vh[window], offset, ctrl=True)
        for field, values in signal.items():
            entries.setdefault(field, []).append(values)
    entries = {k: np.concatenate(x) for k, x in entries.items()}
    v = peak_fields(vh, offset)
    entries["vh_solo"] = v["ready"]
    entries["vh_solo_peak"] = v["peak"]
    ids = {tuple(rc): i for i, rc in enumerate(xy)}
    arrays, record = {}, {}
    previous = read(EDGE / f"measurement_{day}.json")["scope_summary"]
    for scope, (calls, _, _) in banks.items():
        take = calls[:, 0] >= READ_FLOOR
        get = np.array([ids[tuple(rc)] for rc in calls[take, 1:]])
        cut = calls[:, 0] >= ORIGINAL_HIGH
        arrays[f"{scope}_calls"] = calls
        notes = dict(candidates=len(calls), checked=int(take.sum()), original_high=int(cut.sum()))
        for k, value in entries.items():
            subset = (len(calls), *value.shape[1:])
            out = np.zeros(subset, dtype=bool) if value.dtype == bool else np.full(subset, np.nan, dtype="f4")
            out[take] = value[get]
            arrays[f"{scope}_{k}"] = out
            if value.dtype == bool and value.ndim == 1:
                notes[k] = int(out.sum())
                notes[k + "_original_high"] = int((cut & out).sum())
        if scope in previous:
            old = previous[scope]["layers"]["halo"]
            assert (notes["vh_solo"], notes["vh_solo_original_high"]) == (old["ready"], old["high_ready"])
        record[scope] = notes
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    path = folder / f"{day}_polar.npz"
    scratch = path.with_suffix(".npz.part")
    with scratch.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(scratch, allow_pickle=False) as check:
        for k, v in arrays.items():
            np.testing.assert_array_equal(check[k], v)
    scratch.replace(path)
    receipt = dict(day=day, sources={k: v[1] for k, v in measured.items()}, coverage=record, raw_image_written=False,
                   reference_label_read=False, limit_per_asset_bytes=cap, proposal_read_floor=READ_FLOOR)
    (HERE / f"measurement_{day}.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(day, record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("days", nargs="+", choices=DAYS)
    a = p.parse_args()
    for day in a.days:
        run(a.data, a.project, a.archive, day)

