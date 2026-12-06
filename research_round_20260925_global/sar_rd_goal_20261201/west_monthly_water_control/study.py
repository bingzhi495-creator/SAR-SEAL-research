"""Cross-check annual WorldCover land alerts against prespecified Landsat months."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer

from monthly import Monthly


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "west_outside_oil_worldcover"
STACK = PUBLIC / "west_existing_gate_stack"
HISTORY = PUBLIC / "west_fixed_history_at_strong_point"
FACILITY = PUBLIC / "west_residual_reference_subtypes"
ARMS = ("hybrid", "annual", "annual_east", "same_month", "east_same_month", "previous_month")
MONTHS = {"20200719": ("07", "06"), "20200724": ("07", "06"),
          "20200824": ("08", "07"), "20200910": ("09", "08")}
CROSS = np.asarray([[0, 0], [30, 0], [-30, 0], [0, 30], [0, -30]])


def load(path):
    return json.loads(path.read_bytes())


def from_path(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nonwater(codes):
    full = (codes != 0).all(axis=1)
    return full, full & (codes[:, 0] == 1) & ((codes == 1).sum(axis=1) >= 4)


def measurements(monthly, annual, xy, crs, east_wet_scope, day, flags, annual_east):
    # Only locations passing an annual arm can enter a monthly gate. On shared support
    # evaluate all three monthly positions on their union, including their zeros.
    include = np.flatnonzero(annual | annual_east)
    coordinates = crs.transform(*(xy[include, None, :] + CROSS).transpose(2, 0, 1))
    moved = crs.transform(*(xy[include, None, :] + CROSS + [100., 0.]).transpose(2, 0, 1))
    same, before = MONTHS[day]
    codes = monthly.points(same, *coordinates)
    code_east = monthly.points(same, *moved)
    code_prev = monthly.points(before, *coordinates)
    complete, dry = nonwater(codes)
    east_complete, east_dry = nonwater(code_east)
    prev_complete, prev_dry = nonwater(code_prev)
    common = complete & east_complete & prev_complete & flags["joint_support"][include] & east_wet_scope[include]

    def expand(m):
        values = np.zeros(len(xy), dtype=bool)
        values[include] = m
        return values

    own = annual[include]
    shifted = annual_east[include]
    variants = dict(same_month=expand(own & dry), east_same_month=expand(shifted & east_dry),
                    previous_month=expand(own & prev_dry))
    diagnostics = {**variants,
                   "candidate_union": expand(np.ones(len(include), dtype=bool)),
                   "annual_original_full_month": expand(own & complete),
                   "annual_original_month_water_center": expand(own & (codes[:, 0] == 2)),
                   "annual_original_month_nodata_center": expand(own & (codes[:, 0] == 0)),
                   "complete_same_month": expand(complete),
                   "complete_east_month": expand(east_complete),
                   "complete_previous_month": expand(prev_complete),
                   "shared_all": expand(common),
                   "shared_annual": expand(own & common),
                   "shared_east_annual": expand(shifted & common),
                   "shared_same_month": expand(own & dry & common),
                   "shared_east_same_month": expand(shifted & east_dry & common),
                   "shared_previous_month": expand(own & prev_dry & common),
                   "current_not_prior_original": expand(own & common & dry & ~prev_dry),
                   "prior_not_current_original": expand(own & common & prev_dry & ~dry)}
    return variants, diagnostics


def run(project, data, output):
    stack = runpy.run_path(str(STACK / "study.py"))
    h = runpy.run_path(str(HISTORY / "study.py"))
    hist = runpy.run_path(str(h["CATALOGUE"]))["catalogue"](project.resolve())
    prox = runpy.run_path(str(FACILITY / "facility.py"))
    providers = {}
    annual_reader = from_path(PRIOR / "worldcover.py").WorldCover
    sys.path.insert(0, str(PRIOR))
    try:
        annual_flags = from_path(PRIOR / "study.py").patch_flags
    finally:
        sys.path.remove(str(PRIOR))
    cover = annual_reader()
    monthly = Monthly()
    lock = output / "lock.json"

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        prior = load(PRIOR / ("lock.json" if early else "results.json"))
        if not providers:
            facilities = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
            facilities["catalogue"].__globals__["get"] = prox["read_json"]
            providers["facilities"] = facilities
            providers["geometry"] = runpy.run_path(
                str(PUBLIC / "west_grd_novelty/source_candidates.py"))["candidates"]
        cut = cuts["stacked"]
        marked = {arm: {} for arm in ARMS}
        daily = {}
        for day, (graph, values, reject) in frames.items():
            calls = values["stacked"]
            masks, _ = h["history_masks"](hist[0], hist[2], {"real": hist[1]}, graph.positions)
            keep = (calls[:, 0] >= cut) & ~reject["either"] & ~masks["real"][1]
            ids = np.flatnonzero(keep)
            near, _ = prox["measure_sites"](providers["facilities"], rank, project, data, day, calls[ids])
            selected = ids[~near["site50"]]
            _, zone, origin = providers["geometry"](data, project, day, "full")
            xy = origin + 20 * (calls[selected, 1:][:, ::-1] + .5) * [1., -1.]
            support = providers["facilities"]["Support"](data, day, origin)
            east = support.contains(support.cells(xy + [100., 0.]), "full")
            flags, actual, shifted = annual_flags(cover, xy, zone, east)
            baseline = graph.mark(calls[keep])
            def all_rows(values):
                mask = np.zeros(len(calls), dtype=bool)
                mask[selected] = values
                return mask
            for name, flag in flags.items():
                if prox["count"](baseline, all_rows(flag)) != prior["by_day"][day][name]:
                    raise ValueError("Annual WorldCover source coverage changed: " + name)
            crs = Transformer.from_crs(32600 + zone, 4326, always_xy=True)
            after, diagnosis = measurements(monthly, actual, xy, crs, east, day, flags, shifted)
            marked["hybrid"][day] = baseline
            for arm, rule in dict(annual=actual, annual_east=shifted, **after).items():
                marked[arm][day] = graph.mark(calls[keep & ~all_rows(rule)])
            daily[day] = {k: prox["count"](baseline, all_rows(v)) for k, v in diagnosis.items()}
            print(phase, day, "monthly_nonwater", daily[day]["same_month"], flush=True)

        api = rank.engine.earlier_score
        points = {a: api.snapshot(rank.engine.rank_inputs(rows), cut, n, area) for a, rows in marked.items()}
        for a, b in (("hybrid", "hybrid"), ("annual", "real"), ("annual_east", "shifted_east")):
            if points[a] != prior["points"][b]:
                raise ValueError("Previous WorldCover work point differs: " + a)
        ships = lambda rows: {x[2] for x in rows if x[1] == "tp"}
        lost = {a: {d: len(ships(marked["hybrid"][d]) - ships(rows)) for d, rows in by_date.items()}
                for a, by_date in marked.items()}
        if early:
            lower = points["same_month"]["fp"] < points["hybrid"]["fp"]
            eligible = "same_month" if lower and not any(lost["same_month"].values()) else "hybrid"
            linkage = {}
        else:
            eligible = load(lock)["chosen"]
            linkage = {"lock_sha256": sha256(lock.read_bytes()).hexdigest()}
        record = dict(chosen=eligible, points=points, lost_identities=lost, contributions=daily,
                      annual_replay=True, monthly_io=monthly.receipt(), formal_confirmation_scored=False,
                      protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(), **linkage)
        rank.engine.save(lock if early else output / "results.json", record)
        print(phase, eligible, {a: (row["tp"], row["fp"]) for a, row in points.items()}, flush=True)

    with TemporaryDirectory(prefix="west_monthly_stack_", dir=data) as nested:
        stack["run"](project, data, Path(nested), observer=observer)
        for name in ("lock.json", "results.json"):
            if (Path(nested) / name).read_bytes() != (STACK / name).read_bytes():
                raise ValueError("Original strong RD aggregate changed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in files):
        raise ValueError("Check whether original monthly receipts already exist")
    with TemporaryDirectory(prefix="west_monthly_water_", dir=args.data) as scratch:
        sub = Path(scratch)
        run(args.project, args.data, sub)
        for f in files:
            if args.verify:
                before, after = load(HERE / f), load(sub / f)
                before.pop("monthly_io")
                after.pop("monthly_io")
                if f == "results.json":
                    before.pop("lock_sha256")
                    after.pop("lock_sha256")
                if before != after:
                    raise ValueError("Monthly scientific replay differed: " + f)
            else:
                (sub / f).replace(HERE / f)


if __name__ == "__main__":
    main()
