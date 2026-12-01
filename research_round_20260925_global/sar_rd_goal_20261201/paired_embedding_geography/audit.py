"""Measure actual train/test separation on supported cells, reference events and emitted peaks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paired_semantic_space"))
from sea import MODELS, get, mark, reference_sets, report
from grid import common

EARLY = ("20200407", "20200421", "20200511", "20200514", "20200630")


def xy(forward, lonlat):
    return np.column_stack(forward.transform(*lonlat.T))


def centers(aff, r, c):
    return np.column_stack(aff * (c + .5, r + .5))


def summary(d):
    return dict(total=len(d), within_200m=int((d <= 200).sum()), within_910m=int((d <= 910).sum()),
                within_2100m=int((d <= 2100).sum()), min_m=float(np.min(d)), median_m=float(np.median(d)))


def main(data):
    crop = data / HERE.name
    locks = get(HERE.parent / "paired_semantic_space/thresholds.json")["locks"]
    baseline = get(HERE.parent / "paired_semantic_space/sea_results.json")
    locations = []
    for day in EARLY:
        with np.load(crop / (day+".npz")) as z:
            locations.append(z["lonlat"])
    assert sum(map(len,locations)) == 377
    all_data = {}
    union = defaultdict(list)
    total_ships, total_cells = 0, 0
    for day in ("20200824", "20200910"):
        forward = common(day)[-2]
        train = cKDTree(xy(forward, np.concatenate(locations)))
        dist = lambda points: train.query(points, k=1)[0]
        with np.load(crop / (day+".npz")) as z:
            d = dist(xy(forward, z["lonlat"]))
            known = {role:summary(d[z["y"]==label]) for role,label in (("ship",1),("nonship",0))}
        scopes, aff, inv = reference_sets(day, data)
        refs, original_area = scopes["external_supported"]
        # Source coordinates are the recovered window centres; reported grid area uses cell centres.
        original_count, kept = 0, 0
        masks = {}
        with np.load(data / "multidate_dense_control" / (day+"_domain.npz")) as src:
            for key in src.files:
                r0, c0 = map(int, key.split("_"))
                mask = src[key]
                r, c = np.where(mask)
                remain = dist(centers(aff, r0 + r, c0 + c)) > 2100
                sub = np.zeros_like(mask)
                sub[r[remain], c[remain]] = True
                masks[key] = sub
                original_count += len(r)
                kept += int(remain.sum())
        assert abs(original_count * .0004 - original_area) < 1e-7
        def accepted(r, c):
            r, c = int(r), int(c)
            r0, c0 = r//512*512, c//512*512
            k = f"{r0}_{c0}"
            return k in masks and bool(masks[k][r-r0, c-c0])
        retained = []
        for role, point in refs:
            a,b,c = point
            lon,lat = np.rad2deg([np.arctan2(b,a), np.arctan2(c,np.hypot(a,b))])
            col,row = np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            if accepted(row,col):
                retained.append((role,point))
        ships = sum(k=="ship" for k,_ in retained)
        total_cells += kept
        total_ships += ships
        models = {}
        with np.load(data / "paired_semantic_space" / f"{day}_external.npz") as z:
            keep = np.array([accepted(*c) for c in z["coords"]])
            qualified, complete = z["coords"][keep], z["complete"][keep]
            original_cut_peaks = len(keep)
            for arm in MODELS:
                values = z[arm][keep]
                order = np.argsort(-values,kind="stable")
                marks = mark(np.column_stack([values[order],qualified[order]]), retained, aff, inv)
                rows = [(s,k,bool(ok)) for (s,k),ok in zip(marks, complete[order])]
                models[arm] = report(rows, ships, kept*.0004, locks[arm]) if ships else None
                union[arm].extend(rows)
                if original_count==kept:
                    assert models[arm] == baseline["by_date"][day]["external_supported"]["models"][arm]
        all_data[day] = dict(known_window_nearest_training=known,previous_cells=original_count,retained_cells=kept,
            source_separated_area_km2=kept*.0004,previous_references=Counter(k for k,_ in refs),
            retained_references=Counter(k for k,_ in retained),original_peaks=original_cut_peaks,
            kept_peaks=int(keep.sum()),models=models)
    pooled = {a: report(s, total_ships, total_cells*.0004, locks[a]) for a,s in union.items()} if total_ships else {}
    out = dict(days=all_data,pooled=dict(ships=total_ships,area_km2=total_cells*.0004,models=pooled))
    (HERE / "results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)
