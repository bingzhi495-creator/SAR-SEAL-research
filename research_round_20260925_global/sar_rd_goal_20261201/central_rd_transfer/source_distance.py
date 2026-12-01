"""Re-score the historical source-separated subset with its exact pre-existing geographic exclusion."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from study import HERE, fit
from replay import MODELS, sea

spec = importlib.util.spec_from_file_location("original_distance_audit", HERE.parent/"paired_embedding_geography/audit.py")
geo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geo)


def reevaluate(data):
    sea.scan.geolibs()
    source = data / "paired_embedding_geography"
    early = []
    for d in fit.TRAIN:
        with np.load(source/f"{d}.npz") as z:
            early.append(z["lonlat"])
    old = sea.get(HERE.parent/"paired_embedding_geography/results.json")
    locks = sea.get(HERE/"thresholds.json")["locks"]
    union = {a:[] for a in MODELS}
    daily = {}
    for d in sea.LATER:
        refs_by_scope, aff, inv = sea.reference_sets(d,data)
        refs, old_area = refs_by_scope["external_supported"]
        fwd = geo.common(d)[-2]
        tree = cKDTree(geo.xy(fwd,np.concatenate(early)))
        keep_tiles = {}
        with np.load(data/"multidate_dense_control"/f"{d}_domain.npz") as z:
            for key in z.files:
                r0,c0 = map(int,key.split("_"))
                active = z[key]
                r,c = np.where(active)
                separated = tree.query(geo.centers(aff,r0+r,c0+c))[0] > 2100
                mask = np.zeros_like(active)
                mask[r[separated],c[separated]] = True
                keep_tiles[(r0,c0)] = mask
        def has(r,c):
            r,c = int(r),int(c)
            r0,c0 = r//512*512,c//512*512
            return (r0,c0) in keep_tiles and keep_tiles[(r0,c0)][r-r0,c-c0]
        retained = []
        for role,point in refs:
            a,b,c = point
            lon,lat = np.degrees([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            col,row = np.floor((~aff)*fwd.transform(lon,lat)).astype(int)
            if has(row,col):
                retained.append((role,point))
        area = sum(int(m.sum()) for m in keep_tiles.values())*.0004
        ships = sum(role=="ship" for role,_ in retained)
        assert np.isclose(area,old["days"][d]["source_separated_area_km2"]) and area<=old_area+1e-7
        assert ships==old["days"][d]["retained_references"].get("ship",0)
        with np.load(data/HERE.name/f"{d}_external.npz") as z:
            subset = np.array([has(*c) for c in z["coords"]],dtype=bool)
            a,ok = z["coords"][subset],z["complete"][subset]
            assert len(a)==old["days"][d]["kept_peaks"]
            models = {}
            for arm in MODELS:
                score = z[arm][subset]
                order = np.argsort(-score,kind="stable")
                matched = sea.mark(np.column_stack([score[order],a[order]]),retained,aff,inv)
                rows = [(s,k,bool(v)) for (s,k),v in zip(matched,ok[order])]
                union[arm].extend(rows)
                models[arm] = sea.report(rows,ships,area,locks[arm])
        daily[d] = dict(ships=ships,area_km2=area,candidates=len(a),complete=int(ok.sum()),models=models)
    area = sum(v["area_km2"] for v in daily.values())
    ships = sum(v["ships"] for v in daily.values())
    pooled = {a:sea.report(rows,ships,area,locks[a]) for a,rows in union.items()}
    for a in MODELS[:2]:
        assert pooled[a]==old["pooled"]["models"][a]
        assert all(daily[d]["models"][a]==old["days"][d]["models"][a] for d in daily)
    fit.save(HERE/"source_distance.json",dict(days=daily,pooled=dict(ships=ships,area_km2=area,models=pooled)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    reevaluate(p.parse_args().data)
