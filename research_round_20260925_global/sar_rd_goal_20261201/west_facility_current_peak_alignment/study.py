"""Compare current coregistered SAR and RD maxima on four already admitted residual alerts."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / "west_existing_gate_stack"
HISTORY = PUBLIC / "west_fixed_history_at_strong_point"
FACILITY = PUBLIC / "west_residual_reference_subtypes"
DAY = "20200910"
RIDGE = ("rd", "focused")
RADIUS = 100.
DOSE = 10.
SEP = 20.


def read(path):
    return json.loads(path.read_bytes())


def site_geometry(catalogue, r, project, data, calls):
    product = catalogue["read"](project / "later_acquisitions" / DAY / "reference.json")["product"]
    origin = catalogue["previous_late_origin"](data, DAY, r.engine.original(data, DAY, "full"))
    when = datetime.strptime(DAY, "%Y%m%d").replace(tzinfo=timezone.utc)
    _, inventory = catalogue["catalogue"](product, when.date())
    margin, epoch = 90 * 86400 * 1000, when.timestamp() * 1000
    eligible = [(lo, la) for x, lo, la in inventory if x["label"] == "oil" and x["label_confidence"] == "high"
                and x["structure_start_date"] <= epoch-margin and x["structure_end_date"] >= epoch+margin]
    trans = Transformer.from_crs(4326, 32631, always_xy=True)
    coordinates = np.column_stack(trans.transform(*np.asarray(eligible).T))
    support = catalogue["Support"](data, DAY, origin)
    coordinates = coordinates[support.contains(support.cells(coordinates))]
    if len(coordinates) != 92:
        raise ValueError("The already qualified station list changed")
    centers = origin + 20 * (calls[:, 1:][:, ::-1] + .5) * [1., -1.]
    distance, index = cKDTree(coordinates).query(centers)
    keep = distance <= 50
    return keep, centers[keep], coordinates[index[keep]], origin, support, trans


def measure_grid(mosaic, original_support, origin, center):
    anchor = np.floor((center-origin) / [10., -10.]).astype(int)
    offset = np.arange(-11, 12)
    rr, cc = np.meshgrid(anchor[1] + offset, anchor[0] + offset)
    rows = np.column_stack((rr.ravel(), cc.ravel()))
    xy = origin + 10 * (rows[:, ::-1] + .5) * [1., -1.]
    near = np.linalg.norm(xy-center, axis=1) <= RADIUS
    rows, xy = rows[near], xy[near]
    bounds = (rows >= 0).all(1) & (rows < mosaic.shape[:2]).all(1)
    domain = original_support.contains(rows // 2, "full")
    present = bool(bounds.all() and (mosaic[tuple(rows.T)][:, 0] > 0).all())
    old_domain = bool(domain.all())
    if not (present and old_domain):
        return present, old_domain, None
    values = mosaic[tuple(rows.T)][:, 1:]
    peaks = {field: xy[values[:, i] == values[:, i].max()] for i, field in enumerate(RIDGE)}
    return present, old_domain, peaks


def direction(center, facility, peaks):
    line = facility - center
    separation = np.linalg.norm(line)
    projection = ((peaks-center) @ line) / max(separation, 1.e-12)
    d2facility = np.linalg.norm(peaks-facility, axis=1)
    offsite = np.linalg.norm(peaks-center, axis=1)
    return dict(all_maxima_toward_facility_by_10m=bool((projection >= DOSE).all()),
                all_maxima_10m_closer_to_facility_than_center=bool((d2facility + DOSE <= separation).all()),
                all_maxima_within_20m_of_facility=bool((d2facility <= SEP).all()),
                all_maxima_20m_from_center=bool((offsite >= SEP).all()), unique_grid_maximum=len(peaks) == 1)


def compare_reference(peaks, facility, reference):
    d_fac = np.linalg.norm(peaks-facility, axis=1)
    d_ref = np.linalg.norm(peaks-reference, axis=1)
    return dict(all_maxima_10m_closer_to_reference=bool((d_ref + DOSE <= d_fac).all()),
                all_maxima_10m_closer_to_facility=bool((d_fac + DOSE <= d_ref).all()))


def lon_lat(xyz):
    x, y, z = xyz
    return np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y)))


def evaluate(r, frame, cut, original_history, history_api, catalogue, project, data):
    graph, scores, rejected = frame
    calls = scores["stacked"]
    assert all(graph.order[tuple(row[1:])] == i for i, row in enumerate(calls))
    history, _ = history_api["history_masks"](original_history[0], original_history[2],
                                             {"real": original_history[1]}, graph.positions)
    kept = (calls[:, 0] >= cut) & ~rejected["either"] & ~history["real"][1]
    selected = np.flatnonzero(kept)
    near, centers, facilities, origin, support, project_coords = site_geometry(catalogue, r, project, data, calls[selected])
    selected = selected[near]
    mosaic = np.load(catalogue["ordinary"](data / "dense_later_replay" / DAY / "cells10.npy"), mmap_mode="r",
                     allow_pickle=False)
    if mosaic.ndim != 3 or mosaic.shape[-1] != 3 or mosaic.dtype != np.int16:
        raise ValueError("unexpected grid type")
    observations = [measure_grid(mosaic, support, origin, center) for center in centers]
    del mosaic
    recorded = {ix: (role, event) for _, role, event, ix in graph.mark(calls[kept])}
    roles = [recorded[ix][0] for ix in selected]
    if sorted(roles) != ["explicit_nonship", "tp", "tp", "tp"]:
        raise ValueError("replay did not reproduce four exact facility-near alarms")

    def collect(indices):
        counts = dict(total=len(indices), observed10_complete=0, original20_complete=0, common_complete=0,
                      all_pairs_of_maxima_separated_by_20m=0, **{f: {} for f in RIDGE})
        for i in indices:
            visible, inside, peaks = observations[i]
            counts["observed10_complete"] += int(visible)
            counts["original20_complete"] += int(inside)
            if peaks is None:
                continue
            counts["common_complete"] += 1
            peak_distance = np.linalg.norm(peaks["rd"][:, None] - peaks["focused"][None], axis=2)
            counts["all_pairs_of_maxima_separated_by_20m"] += int((peak_distance >= SEP).all())
            for field, xy in peaks.items():
                per_field = direction(centers[i], facilities[i], xy)
                role, event = recorded[selected[i]]
                if role == "tp":
                    reference = np.asarray(project_coords.transform(*lon_lat(graph.events[event][1])))
                    per_field.update(compare_reference(xy, facilities[i], reference))
                for key, yes in per_field.items():
                    counts[field][key] = counts[field].get(key, 0) + int(yes)
        return counts

    return {"overall": collect(list(range(len(roles)))),
            **{r: collect([i for i, role in enumerate(roles) if role == r]) for r in sorted(set(roles))}}


def main(project, data):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(HISTORY / "study.py"))
    historic = runpy.run_path(str(history["CATALOGUE"]))["catalogue"](project.resolve())
    prox = runpy.run_path(str(FACILITY / "facility.py"))

    def inspect(phase, r, cfar, frames, cuts, n, area):
        if phase != "historical":
            return
        catalogue = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
        catalogue["catalogue"].__globals__["get"] = prox["read_json"]
        receipt = evaluate(r, frames[DAY], cuts["stacked"], historic, history, catalogue, project, data)
        result = dict(date=DAY, aggregates=receipt, fixed_radius_m=RADIUS, directional_margin_m=DOSE,
                      separation_margin_m=SEP, current_only=True, old_grid_m=20, amplitude_grid_m=10,
                      coordinates_persisted=False, formal_confirmation_scored=False,
                      protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest())
        (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("fixed current peak geometry", receipt, flush=True)

    with TemporaryDirectory(prefix="west_current_peak_alignment_", dir=data) as work:
        stack["run"](project, data, Path(work), observer=inspect)
        assert all((Path(work) / name).read_bytes() == (STACK / name).read_bytes() for name in ("lock.json", "results.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    main(args.project, args.data)
