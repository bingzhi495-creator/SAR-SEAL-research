"""Read current and four strictly pre-July VH observations at identical candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_polar_contrast"))
from extract_polar import DAYS, EDGE, FORMER, LATE, ORIGINAL_HIGH, READ_FLOOR
from extract_polar import peak_fields, read, read_calls, sampler, sampling_offsets, selected_locations

from site_features import NAMES, measure_site

CAP = 192 << 20
CUTOFF = "20200719"


def write(path, arrays):
    staged = path.with_suffix(".npz.part")
    with staged.open("xb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(staged, allow_pickle=False) as reopened:
        for k, v in arrays.items():
            np.testing.assert_array_equal(reopened[k], v)
    staged.replace(path)


def record(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf8")


def date_mosaic(assets, archive, zone, points):
    output = np.full(points.shape[:-1], np.nan, dtype="f4")
    receipts = []
    for i, asset in enumerate(assets):
        pending = ~np.isfinite(output)
        if not pending.any():
            break
        queries = points if i == 0 else points[pending]
        values, receipt = sampler(asset, archive, zone, queries, "VH", CAP)
        if i == 0:
            output[:] = values
        else:
            output[pending] = values
        receipts.append(receipt)
    return output, receipts


def geometry(data, project, day):
    sources = read(FORMER / "sources.json")[day]
    scopes = ("full", "sub") if day in LATE else ("full",)
    banks = {scope: read_calls(data, project, day, scope) for scope in scopes}
    _, zone, origin = banks["full"]
    assert sources["zone"] == zone
    for _, other, transform in banks.values():
        assert other == zone
        np.testing.assert_array_equal(transform, origin)
    xy = selected_locations(banks.values())
    coords = origin + 20 * np.column_stack((xy[:, 1] + .5, -xy[:, 0] - .5))
    offsets = sampling_offsets()
    return sources, banks, xy, coords[:, None] + offsets, offsets, zone


def current(data, project, archive, day):
    src, _, xy, points, _, zone = geometry(data, project, day)
    [asset] = src["groups"][2]
    value, receipts = date_mosaic([asset], archive, zone, points)
    outdir = data / HERE.name
    outdir.mkdir(exist_ok=True)
    write(outdir / f"{day}_current.npz", dict(xy=xy, power=value))
    record(HERE / f"current_{day}.json", dict(day=day, queried_anchors=len(xy), sources=receipts, reference_read=False))


def process(data, project, archive, day):
    _, banks, xy, points, offset, zone = geometry(data, project, day)
    history = read(HERE / "history_sources.json")[day]["history"]
    dates = [d["date"] for d in history]
    assert len(dates) == len(set(dates)) == 4 and dates == sorted(dates) and dates[-1] < CUTOFF
    folder = data / HERE.name
    with np.load(folder / f"{day}_current.npz", allow_pickle=False) as cur:
        np.testing.assert_array_equal(xy, cur["xy"])
        measured = cur["power"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda d: date_mosaic(d["assets"], archive, zone, points), history))
    views = np.stack([*(a for a, _ in results), measured])
    pieces = {}
    for k in range(0, len(measured), 128):
        piece = measure_site(views[:, k:k + 128], offset)
        for name, values in piece.items():
            pieces.setdefault(name, []).append(values)
    found = {k: np.concatenate(v) for k, v in pieces.items()}
    strength = peak_fields(measured, offset)
    found.update(current_ready=strength["ready"], current_peak=strength["peak"])
    assert (found["ready"] <= found["current_ready"]).all()
    existing = read(EDGE / f"measurement_{day}.json")["scope_summary"]
    ids = {tuple(rc): i for i, rc in enumerate(xy)}
    arrays, report = {}, {}
    for scope, (calls, _, _) in banks.items():
        use = calls[:, 0] >= READ_FLOOR
        high = calls[:, 0] >= ORIGINAL_HIGH
        idx = np.array([ids[tuple(pair)] for pair in calls[use, 1:]])
        arrays[f"{scope}_calls"] = calls
        note = dict(total=len(calls), query=int(use.sum()), high_total=int(high.sum()))
        for k, value in found.items():
            if value.dtype == bool:
                a = np.zeros(len(calls), bool)
            else:
                a = np.full(len(calls), np.nan, dtype="f4")
            a[use] = value[idx]
            arrays[f"{scope}_{k}"] = a
            if a.dtype == bool:
                note[k] = int(a.sum())
                note[k + "_high"] = int((a & high).sum())
        independent = arrays[f"{scope}_site_separation_m"] > 80.
        note["nonoverlapping_controls"] = int(independent.sum())
        note["nonoverlapping_controls_high"] = int((independent & high).sum())
        for name in NAMES:
            strong = arrays[f"{scope}_{name}"] > 0
            note[name + "_positive"] = int(strong.sum())
            note[name + "_positive_high"] = int((strong & high).sum())
        old = existing[scope]["layers"]["halo"]
        assert (note["current_ready"], note["current_ready_high"]) == (old["ready"], old["high_ready"])
        report[scope] = note
    write(folder / f"{day}_sites.npz", arrays)
    record(HERE / f"measurement_{day}.json", dict(day=day, date_cutoff=CUTOFF,
           histories=[dict(date=d, assets=receipt) for d, (_, receipt) in zip(dates, results, strict=True)],
           scopes=report, reference_read=False, raw_image_or_entire_archive_written=False))
    print(day, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("current", "history"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("day", choices=DAYS)
    a = p.parse_args()
    (current if a.phase == "current" else process)(a.data, a.project, a.archive, a.day)
