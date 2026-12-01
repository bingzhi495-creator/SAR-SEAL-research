"""Summarize frozen source-teacher response at known historical reference objects."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.prepared import prep
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "teacher_cohort_overlap"))
from score import Affine, Transformer, components, identity_and_score, read
sys.path.insert(0, str(ROOT))
from score_ground import xyz
from validation_miss_audit import reference


def rank_summary(rows):
    labelled = [r for r in rows if r["role"] in {"ship", "nonship"}]
    y = np.array([r["role"] == "ship" for r in labelled])
    data = dict(ships=int(y.sum()), explicit_nonships=int(len(y) - y.sum()))
    if len(np.unique(y)) == 2:
        scores = [r["peak"] for r in labelled]
        data.update(prevalence=float(y.mean()), roc_auc=float(roc_auc_score(y, scores)),
                    average_precision=float(average_precision_score(y, scores)))
    return data


def summarize(rows):
    complete = [r for r in rows if r["full"]]
    buckets = {}
    for role in ["ship", "nonship", "uncertain"]:
        subset = [r for r in rows if r["role"] == role]
        good = [r for r in subset if r["full"]]
        buckets[role] = dict(n=len(subset), complete=len(good),
                             above={str(t): sum(r["peak"] > t for r in good) for t in [25, 50, 75, 100]},
                             median_peak=float(np.median([r["peak"] for r in good])) if good else None)
    ships = [r for r in complete if r["role"] == "ship"]
    cross = Counter((r["peak"] > 100, r["hit"]) for r in ships)
    sources = {}
    for source in sorted({r["source"] for r in ships}):
        group = [r for r in ships if r["source"] == source]
        sources[source] = dict(n=len(group), over_100=sum(r["peak"] > 100 for r in group), hit=sum(r["hit"] for r in group))
    return dict(roles=buckets, ship_complete_circle=dict(
        above_and_hit=cross[True,True], above_not_hit=cross[True,False],
        below_or_equal_and_hit=cross[False,True], below_or_equal_and_missed=cross[False,False]),
        closed_set_ranking=rank_summary(complete), ship_provenance_complete_circle=sources)


def measure(day):
    core = ROOT / "teacher_cohort_overlap"
    work = core / "private" / day / "official"
    source = (ROOT / "third_development_footprint/additional" if day == "20200719" else ROOT / "later_acquisitions") / day / "private"
    water, = read(source / "water_ne.geojson")["features"]
    region = prep(shape(water["geometry"]))
    scene = water["properties"]["product"]
    events = reference(source / "source.csv", {scene: region})[scene]
    truth = [(event["role"], event["pos"]) for event in events]
    lon, lat, scores, flags, _, grid, epsg, _, _ = components(work)
    calls = [(float(s), xyz(y, x), "whole_map") for x, y, s, flag in zip(lon, lat, scores, flags)
             if flag and region.covers(Point(x, y))]
    hits, result = identity_and_score(truth, calls, water["properties"]["area_km2"], None)
    expected = read(core / f"score_official_{day}.json")["teacher"]["classified_vessel"]
    if result["breakdown"] != expected["breakdown"] or result["fn"] != expected["fn"]:
        raise ValueError("Frozen whole-scene detections did not reproduce")
    xyzs = np.array([e["pos"] for e in events])
    neighbors = cKDTree(xyzs).query(xyzs, k=2)[0][:,1]
    lons = np.rad2deg(np.arctan2(xyzs[:,1], xyzs[:,0]))
    lats = np.rad2deg(np.arctan2(xyzs[:,2], np.hypot(xyzs[:,0], xyzs[:,1])))
    east, north = Transformer.from_crs(4326, epsg, always_xy=True).transform(lons, lats)
    px, py = (~grid) * (east, north)
    heat, vv, vh = [np.load(work / f"{m}.npy", mmap_mode="r", allow_pickle=False)
                    for m in ["center", "VV_physical", "VH_physical"]]
    if heat.shape != vv.shape or heat.shape != vh.shape or (grid.a, grid.b, grid.d, grid.e) != (10., 0., 0., -10.):
        raise ValueError("Unexpected UTM grid")
    ds_y, ds_x = np.mgrid[-21:22,-21:22]
    rows = []
    for i, (x, y) in enumerate(zip(px, py)):
        ix, iy = int(np.floor(x)) + ds_x, int(np.floor(y)) + ds_y
        circle = ((ix + .5 - x) ** 2 + (iy + .5 - y) ** 2) <= 20 ** 2
        ix, iy = ix[circle], iy[circle]
        inside = (ix >= 0) & (iy >= 0) & (ix < heat.shape[1]) & (iy < heat.shape[0])
        ix, iy = ix[inside], iy[inside]
        supported = vv[iy,ix] & vh[iy,ix]
        full = bool(inside.all() and supported.all())
        rows.append(dict(role=events[i]["role"], source=events[i]["source"], full=full, isolated=neighbors[i] > 400,
                         hit=i in hits, peak=int(heat[iy,ix][supported].max()) if supported.any() else None))
    return dict(date=day, fixed_whole_scene=result, all=summarize(rows),
                isolated_over_400m=summarize([r for r in rows if r["isolated"]]))


if __name__ == "__main__":
    for day in ("20200719", "20200724"):
        report = measure(day)
        (HERE / f"{day}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
