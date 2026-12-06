"""Replay dated high-confidence public oil installations on the strong RD residual."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import requests
from scipy.spatial import cKDTree

SHARED = runpy.run_path(str(Path(__file__).with_name("study.py")))
DATES, FIXED, HERE, PUBLIC, STACK, count, read = (SHARED[name] for name in (
    "DATES", "FIXED", "HERE", "PUBLIC", "STACK", "count", "read"))

CAP = 2 * 1024 * 1024
SCOPE = "full"


def read_json(url, params):
    with requests.get(url, params=params, timeout=(8, 12), stream=True) as response:
        response.raise_for_status()
        fragments, total = [], 0
        for part in response.iter_content(65536):
            total += len(part)
            if total > CAP:
                raise ValueError("anonymous public catalogue response exceeds transfer cap")
            fragments.append(part)
    result = json.loads(b"".join(fragments))
    if "error" in result:
        raise ValueError("public catalogue response contains an error")
    return result


def measure_sites(catalogue, r, project, data, day, calls):
    raw = catalogue["read"]
    if day in DATES[:2]:
        product = raw(project / catalogue["SCENE_FILES"][day])["product"]
        zone = catalogue["ZONES"][day]
        from pyproj import Transformer
        inverse = Transformer.from_crs(32600 + zone, 4326, always_xy=True).transform
        lookup = (None, None, catalogue["chart_corners"], catalogue["range_column"], None, catalogue["recover_grid"])
        grid = catalogue["july_origin"](data, project, day, product, inverse, lookup)
    else:
        product = raw(project / "later_acquisitions" / day / "reference.json")["product"]
        zone = 31
        grid = catalogue["previous_late_origin"](data, day, r.engine.original(data, day, SCOPE))
    when = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    _, inventory = catalogue["catalogue"](product, when.date())
    margin = 90 * 86400 * 1000
    epoch = when.timestamp() * 1000
    stable = [(lon, lat) for row, lon, lat in inventory if row["label"] == "oil" and row["label_confidence"] == "high"
              and row["structure_start_date"] <= epoch-margin and row["structure_end_date"] >= epoch+margin]
    positions = grid + 20 * (calls[:, 1:][:, ::-1] + .5) * [1., -1.]
    support = catalogue["Support"](data, day, grid)
    if not support.contains(support.cells(positions), SCOPE).all():
        raise ValueError("ordinary candidate cell support changed")
    names = ("site20", "site50", "east50")
    if not stable:
        return {name: np.zeros(len(calls), dtype=bool) for name in names}, 0
    from pyproj import Transformer
    forward = Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    points = np.column_stack(forward.transform(*np.asarray(stable).T))
    real = support.contains(support.cells(points))
    shift = points + (600., 0.)
    shift_supported = support.contains(support.cells(shift))
    distance = cKDTree(points[real]).query(positions)[0]
    placebo = cKDTree(shift[real & shift_supported]).query(positions)[0]
    return dict(site20=distance <= 20., site50=distance <= 50., east50=placebo <= 50.), int(real.sum())


def run(project, data, output):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(FIXED / "study.py"))
    historic_api = runpy.run_path(str(history["CATALOGUE"]))
    historic = historic_api["catalogue"](project.resolve())
    modes = ("pure", "history", "site20", "site50", "east50")
    protocol = hashlib.sha256((HERE / "FACILITY_PROTOCOL_ZH.md").read_bytes()).hexdigest()
    selected, catalogue = None, None

    def observe(phase, r, cfar, frames, cuts, n, area):
        nonlocal selected, catalogue
        early = phase == "calibration"
        if tuple(frames) != (DATES[:2] if early else DATES[2:]):
            raise ValueError("ordinary date scope changed")
        if catalogue is None:
            catalogue = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
            catalogue["catalogue"].__globals__["get"] = read_json
        branches = {name: {} for name in modes}
        measured = {}
        cut = cuts["stacked"]
        for day, (graph, scores, rejected) in frames.items():
            calls = scores["stacked"]
            assert all(graph.order[tuple(row[1:])] == i for i, row in enumerate(calls))
            base = (calls[:, 0] >= cut) & ~rejected["either"]
            flags, _ = history["history_masks"](historic[0], historic[2], {"real": historic[1]}, graph.positions)
            residual = base & ~flags["real"][1]
            checked = np.flatnonzero(base)
            meters, site_count = measure_sites(catalogue, r, project, data, day, calls[checked])
            by_rule = {}
            for rule, mask in meters.items():
                value = np.zeros(len(calls), dtype=bool)
                value[checked] = mask
                by_rule[rule] = value
            pure, current = graph.mark(calls[base]), graph.mark(calls[residual])
            branches["pure"][day], branches["history"][day] = pure, current
            for rule, mask in by_rule.items():
                branches[rule][day] = graph.mark(calls[residual & ~mask])
            measured[day] = dict(active_margin90_facilities=site_count,
                                 pure={rule: count(pure, mask) for rule, mask in by_rule.items()},
                                 residual={rule: count(current, mask) for rule, mask in by_rule.items()})
        ship_ids = lambda marks: {x[2] for x in marks if x[1] == "tp"}
        points = {rule: r.engine.earlier_score.snapshot(r.engine.rank_inputs(byday), cut, n, area)
                  for rule, byday in branches.items()}
        loss = {rule: {day: len(ship_ids(branches["history"][day]) - ship_ids(rows)) for day, rows in byday.items()}
                for rule, byday in branches.items()}
        prior = read(FIXED / ("lock.json" if early else "results.json"))["options"]
        assert (points["pure"], points["history"]) == (prior["baseline"]["frozen"], prior["real1"]["frozen"])
        if early:
            valid = [name for name in ("site20", "site50") if not any(loss[name].values())
                     and points[name]["fp"] < points["history"]["fp"]]
            selected = min(valid, key=lambda name: points[name]["fp"]) if valid else "history"
        else:
            assert (output / "facility_lock.json").is_file() and selected is not None
        file = "facility_lock.json" if early else "facility_results.json"
        r.engine.save(output / file, dict(points=points, lost_from_history=loss, by_day=measured, selected=selected,
                      protocol_sha256=protocol, external_response_max_bytes=CAP, positions_persisted=False,
                      late_read_before_lock=False, formal_confirmation_scored=False))
        print(phase, selected, {k: (x["tp"], x["fp"]) for k, x in points.items()}, flush=True)

    with TemporaryDirectory(prefix="west_residual_facility_upstream_", dir=data) as scratch:
        stack["run"](project, data, Path(scratch), observer=observe)
        assert all((Path(scratch) / name).read_bytes() == (STACK / name).read_bytes()
                   for name in ("lock.json", "results.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="west_residual_facility_", dir=args.data) as tmp:
        tmp = Path(tmp)
        run(args.project, args.data, tmp)
        for f in tmp.iterdir():
            f.replace(HERE / f.name)
