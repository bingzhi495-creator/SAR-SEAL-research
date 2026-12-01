"""Evaluate the category and center heads at exactly the same published reference pixels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep
from sklearn.metrics import average_precision_score, roc_auc_score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    positive = np.array([row[0] == "ship" for row in rows], dtype=bool)
    out = dict(ship=int(positive.sum()), explicit_nonship=int((~positive).sum()))
    if not len(np.unique(positive)) == 2:
        return out
    out["prevalence"] = float(positive.mean())
    for j, key in [(1, "center"), (2, "vessel")]:
        scores = np.array([row[j] for row in rows], dtype=int)
        diff = scores[positive, None] - scores[~positive][None, :]
        independent_auc = ((diff > 0).sum() + (diff == 0).sum() / 2) / diff.size
        auc = float(roc_auc_score(positive, scores))
        assert abs(auc - independent_auc) < 1e-12
        out[key] = dict(roc_auc=auc, ap=float(average_precision_score(positive, scores)),
                        distinct_values=int(len(np.unique(scores))))
    return out


def evaluate(root, day):
    sys.path.insert(0, str(root / "denmark_sar_teacher/private/geodeps"))
    from affine import Affine
    from pyproj import Transformer
    sys.path.insert(0, str(root))
    from validation_miss_audit import reference
    work = root / "teacher_cohort_overlap/private" / day / "official"
    src = (root / ("third_development_footprint/additional" if day == "20200719" else "later_acquisitions")) / day / "private"
    water, = read(src / "water_ne.geojson")["features"]
    product = water["properties"]["product"]
    refs = reference(src / "source.csv", {product: prep(shape(water["geometry"]))})[product]
    image = read(work / "image.json")
    grid = Affine(*image["affine"])
    assert (grid.a, grid.b, grid.d, grid.e) == (10, 0, 0, -10)
    center, vessel, vv, vh = [np.load(work / (key + ".npy"), mmap_mode="r", allow_pickle=False)
                               for key in ["center", "vessel", "VV_physical", "VH_physical"]]
    assert all(a.shape == tuple(image["shape"]) for a in [center, vessel, vv, vh])
    assert center.dtype == vessel.dtype == np.uint8 and vv.dtype == vh.dtype == np.bool_
    q = np.array([r["pos"] for r in refs])
    neighbors = cKDTree(q).query(q, k=2)[0][:, 1]
    longitude = np.rad2deg(np.arctan2(q[:, 1], q[:, 0]))
    latitude = np.rad2deg(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
    e, n = Transformer.from_crs(4326, image["epsg"], always_xy=True).transform(longitude, latitude)
    xs, ys = (~grid) * (e, n)
    dy, dx = np.mgrid[-21:22, -21:22]
    rows = []
    skipped = 0
    for r, nearest, x, y in zip(refs, neighbors, xs, ys):
        if r["role"] not in ["ship", "nonship"]:
            continue
        iy, ix = int(np.floor(y)) + dy, int(np.floor(x)) + dx
        sq = (iy + .5 - y) ** 2 + (ix + .5 - x) ** 2
        mask = sq <= 20 ** 2
        iy, ix, sq = iy[mask], ix[mask], sq[mask]
        if not ((ix >= 0) & (iy >= 0) & (ix < center.shape[1]) & (iy < center.shape[0])).all() or not (vv[iy, ix] & vh[iy, ix]).all():
            skipped += 1
            continue
        c = center[iy, ix]
        peak = np.flatnonzero(c == c.max())
        winner = peak[np.argmin(sq[peak])]
        rows.append((r["role"], int(c[winner]), int(vessel[iy[winner], ix[winner]]), nearest > 400))
    out = dict(incomplete=skipped, all=summarize(rows),
               center_gt100=summarize([r for r in rows if r[1] > 100]),
               isolated=summarize([r for r in rows if r[3]]),
               isolated_center_gt100=summarize([r for r in rows if r[3] and r[1] > 100]))
    published = read(root / "teacher_peak_audit" / (day + ".json"))
    for new, old in [("all", "all"), ("isolated", "isolated_over_400m")]:
        expected = published[old]["closed_set_ranking"]
        result = out[new]
        assert (result["ship"], result["explicit_nonship"]) == (expected["ships"], expected["explicit_nonships"])
        assert abs(result["center"]["roc_auc"] - expected["roc_auc"]) < 1e-12
        assert abs(result["center"]["ap"] - expected["average_precision"]) < 1e-12
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {d: evaluate(args.study, d) for d in ["20200719", "20200724"]}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
