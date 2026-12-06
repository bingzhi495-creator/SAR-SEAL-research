"""Replay one prespecified land-intersection gate outside established oil-site matches."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer

from worldcover import WorldCover

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / "west_existing_gate_stack"
HISTORY = PUBLIC / "west_fixed_history_at_strong_point"
FACILITY = PUBLIC / "west_residual_reference_subtypes"
LABELS = {10: "tree", 20: "shrub", 30: "grassland", 40: "cropland", 50: "built", 60: "bare",
          70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
HARD = (10, 20, 30, 40, 50, 60, 70, 100)
ARMS = ("hybrid", "real", "shifted_east")


def read(path):
    return json.loads(path.read_bytes())


def patch_flags(cover, xy, zone, peer_inside):
    axis = 10. * np.arange(-3, 4)
    offsets = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    offsets = offsets[(offsets**2).sum(1) <= 900.]
    assert len(offsets) == 29
    center_col = np.flatnonzero((offsets == 0.).all(1))[0]
    sample = xy[:, None, :] + offsets
    combined = np.stack((sample, sample + [100., 0.]))
    coord = Transformer.from_crs(32600+zone, 4326, always_xy=True)
    lon, lat = coord.transform(*combined.transpose(3, 0, 1, 2))
    raster = cover.points(np.asarray(lon), np.asarray(lat))
    if not np.isin(raster, (0, *LABELS)).all():
        raise ValueError("Unknown ESA year-2020 land cover class")
    valid = (raster!=0).all(2)
    cent = raster[:, :, center_col]
    hard = np.isin(raster, HARD).mean(2)
    reject = valid & (hard >= .90) & np.isin(cent, HARD)
    shared = valid.all(0) & peer_inside
    readout = dict(worldcover_complete=valid[0], joint_support=shared, stable_land=reject[0],
                   stable_land_joint=reject[0] & shared, stable_land_offset_joint=reject[1] & shared,
                   offset_center_observed=peer_inside, hard_center=np.isin(cent[0], HARD),
                   wetland_center=np.isin(cent[0], (90,95)), built_center=cent[0]==50,
                   class80_center=cent[0]==80, missing_center=cent[0]==0)
    return readout, reject[0], reject[1] & shared


def run(project, data, output):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(HISTORY / "study.py"))
    historic_src = runpy.run_path(str(history["CATALOGUE"]))
    historic = historic_src["catalogue"](project.resolve())
    prox = runpy.run_path(str(FACILITY / "facility.py"))
    cover, inherited = WorldCover(), {}
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()

    def observer(phase, r, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        previous = read(FACILITY / ("facility_lock.json" if early else "facility_results.json"))
        if not inherited:
            inherited["catalog"] = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
            inherited["catalog"]["catalogue"].__globals__["get"] = prox["read_json"]
            inherited["geometry"] = runpy.run_path(str(PUBLIC / "west_grd_novelty/source_candidates.py"))["candidates"]
        branches, scope = {m: {} for m in ARMS}, {}
        cut = cuts["stacked"]
        for day, (graph, values, rejected) in frames.items():
            calls = values["stacked"]
            assert all(graph.order[tuple(row[1:])] == i for i, row in enumerate(calls))
            gates, _ = history["history_masks"](historic[0], historic[2], {"real": historic[1]}, graph.positions)
            kept = (calls[:, 0] >= cut) & ~rejected["either"] & ~gates["real"][1]
            ids = np.flatnonzero(kept)
            facilities, count = prox["measure_sites"](inherited["catalog"], r, project, data, day, calls[ids])
            near = np.zeros(len(calls), dtype=bool)
            near[ids] = facilities["site50"]
            baseline = graph.mark(calls[kept])
            previous_roll = previous["by_day"][day]
            assert count == previous_roll["active_margin90_facilities"]
            assert prox["count"](baseline, near) == previous_roll["residual"]["site50"]
            selected = ids[~facilities["site50"]]
            _, zone, origin = inherited["geometry"](data, project, day, "full")
            xy = origin + 20 * (calls[selected, 1:][:, ::-1]+.5) * [1., -1.]
            support = inherited["catalog"]["Support"](data, day, origin)
            east = support.contains(support.cells(xy + [100., 0.]), "full")
            measures, true, control = patch_flags(cover, xy, zone, east)
            unpack = lambda selected_flags: np.isin(np.arange(len(calls)), selected[selected_flags])
            branches["hybrid"][day] = baseline
            branches["real"][day] = graph.mark(calls[kept & ~unpack(true)])
            branches["shifted_east"][day] = graph.mark(calls[kept & ~unpack(control)])
            scope[day] = {k: prox["count"](baseline, unpack(v)) for k, v in measures.items()}
            scope[day]["outside_50m"] = prox["count"](baseline, ~near)
            print(phase, day, len(selected), scope[day]["worldcover_complete"], scope[day]["stable_land"], flush=True)
        result = {m: r.engine.earlier_score.snapshot(r.engine.rank_inputs(v), cut, n, area)
                  for m, v in branches.items()}
        assert result["hybrid"] == previous["points"]["history"]
        identities = lambda rows: {x[2] for x in rows if x[1] == "tp"}
        lost = {name: {day: len(identities(branches["hybrid"][day]) - identities(rows))
                        for day, rows in by_day.items()} for name, by_day in branches.items()}
        lock = output / "lock.json"
        prior_lock = dict()
        if early:
            chosen = "real" if not any(lost["real"].values()) and result["real"]["fp"] < result["hybrid"]["fp"] else "hybrid"
        else:
            chosen = read(lock)["chosen"]
            prior_lock["prior_sha256"] = sha256(lock.read_bytes()).hexdigest()
        target = lock if early else output / "results.json"
        r.engine.save(target, dict(chosen=chosen, points=result, lost_identities=lost, by_day=scope,
                                   atlas_receipt=cover.receipt(), protocol_sha256=protocol,
                                   raw_maps_or_positions_written=False, formal_confirmation_scored=False, **prior_lock))
        print(phase, chosen, {a: (x["tp"], x["fp"]) for a, x in result.items()}, flush=True)

    with TemporaryDirectory(prefix="west_landcover_origin_", dir=data) as work:
        stack["run"](project, data, Path(work), observer=observer)
        assert all((Path(work) / name).read_bytes() == (STACK / name).read_bytes() for name in ("lock.json", "results.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="west_landcover_replay_", dir=args.data) as scratch:
        folder = Path(scratch)
        run(args.project, args.data, folder)
        for name in ("lock.json", "results.json"):
            (folder / name).replace(HERE / name)
