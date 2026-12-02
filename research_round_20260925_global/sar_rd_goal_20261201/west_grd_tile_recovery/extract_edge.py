"""Measure edge-inclusive native GRD power for the four development dates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
FORMER = PUBLIC / "west_current_grd_support"
sys.path.insert(0, str(FORMER))
from extract_current import (BASE_CAP, DAYS, FORMER as GRD_SOURCE, LATE, ORIGINAL_HIGH, READ_FLOOR,
                             read_calls, sampling_offsets, selected_locations)
from manifest import read

LAYERS = ("guard3", "guard1", "halo")


def peak_fields(view, offsets):
    radial = np.linalg.norm(offsets, axis=1)
    core = radial <= 160.
    ring = (radial >= 240. - 1e-6) & (radial <= 360. + 1e-6)
    center, = np.flatnonzero(radial == 0.)
    assert core.sum() == 197 and ring.sum() == 72
    a, b = view[:, core], view[:, ring]
    disk_fraction = np.isfinite(a).mean(axis=1)
    ring_fraction = np.isfinite(b).mean(axis=1)
    ready = (disk_fraction >= .90) & (ring_fraction >= .90) & np.isfinite(view[:, center])
    peak = np.full(len(view), np.nan, np.float32)
    edge = (disk_fraction < .90) | (ring_fraction < .90)
    peak[ready] = np.nanmax(a[ready], axis=1) - np.nanpercentile(b[ready], 50, axis=1)
    return dict(ready=ready, peak=peak, disk_fraction=disk_fraction, ring_fraction=ring_fraction,
                center_available=np.isfinite(view[:, center]), insufficient_disk_or_ring=edge)


def run(data, project, archive, day):
    from halo import HaloGRD

    former_receipt = read(FORMER / f"measurement_{day}.json")
    assets = read(GRD_SOURCE / "sources.json")[day]
    [asset] = assets["groups"][2]
    scopes = ("full", "sub") if day in LATE else ("full",)
    by_scope = {scope: read_calls(data, project, day, scope) for scope in scopes}
    _, zone, origin = by_scope["full"]
    assert zone == assets["zone"]
    for _, other_zone, other_origin in by_scope.values():
        assert other_zone == zone
        np.testing.assert_array_equal(other_origin, origin)
    xy = selected_locations(by_scope.values())
    coords = origin + 20 * np.column_stack((xy[:, 1] + .5, -xy[:, 0] - .5))
    offsets = sampling_offsets()
    reader = HaloGRD(asset["product"], asset["measurement"], asset["annotation"], zone, archive,
                     fetch=True, max_network_bytes=BASE_CAP)
    values = dict(zip(LAYERS, reader.sample(coords[:, None, :] + offsets), strict=True))
    support = {k: np.isfinite(a) for k, a in values.items()}
    for baseline, expanded in zip(LAYERS[:2], LAYERS[1:], strict=True):
        valid = support[baseline]
        assert np.all(valid <= support[expanded])
        np.testing.assert_array_equal(values[baseline][valid], values[expanded][valid])
    evidence = {layer: peak_fields(values[layer], offsets) for layer in LAYERS}
    lookup = {tuple(rc): i for i, rc in enumerate(xy)}
    files = {}
    summary = {}
    for scope, (calls, _, _) in by_scope.items():
        slots = calls[:, 0] >= READ_FLOOR
        high = calls[:, 0] >= ORIGINAL_HIGH
        ids = np.array([lookup[tuple(rc)] for rc in calls[slots, 1:]])
        files[f"{scope}_calls"] = calls
        results = {}
        for mode, feats in evidence.items():
            out = {}
            for k, field in feats.items():
                v = np.zeros(len(calls), bool) if field.dtype == bool else np.full(len(calls), np.nan, np.float32)
                v[slots] = field[ids]
                out[k] = v
                files[f"{scope}_{mode}_{k}"] = v
            results[mode] = out
        fixed = results["guard3"]
        sums = {}
        for mode, out in results.items():
            actual = out["ready"]
            assert np.all(fixed["ready"] <= actual)
            alone = actual & ~fixed["ready"]
            earlier = actual & fixed["ready"]
            drift = abs(out["peak"][earlier] - fixed["peak"][earlier])
            sums[mode] = dict(ready=int(actual.sum()), high_ready=int((actual & high).sum()),
                              newly_ready=int(alone.sum()), newly_ready_high=int((alone & high).sum()),
                              peak_changed_among_legacy=int((drift > 0).sum()),
                              peak_absolute_change_max_db=float(drift.max()) if len(drift) else None,
                              peak_absolute_change_median_db=float(np.median(drift)) if len(drift) else None)
        base = sums["guard3"]
        prior = former_receipt["coverage"][scope]
        assert (base["ready"], base["high_ready"]) == (prior["ready"], prior["ready_high"]), (day, scope, base, prior)
        summary[scope] = dict(proposals=len(calls), sampled=int(slots.sum()), original_high=int(high.sum()), layers=sums)
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    target = folder / f"{day}_edge.npz"
    pending = target.with_suffix(".npz.part")
    with pending.open("xb") as stream:
        np.savez_compressed(stream, **files)
    with np.load(pending, allow_pickle=False) as r:
        for k, v in files.items():
            np.testing.assert_array_equal(r[k], v)
    pending.replace(target)
    rec = dict(day=day, product=asset["product"], cutoff=READ_FLOOR, raster=reader.receipt,
               original_guard3_values_reproduced_while_expanding=True, scope_summary=summary,
               reference_labels_used=False, original_image_or_pulse_payload_written=False)
    (HERE / f"measurement_{day}.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(day, rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("days", nargs="+", choices=DAYS)
    x = p.parse_args()
    for item in x.days:
        run(x.data, x.project, x.archive, item)

