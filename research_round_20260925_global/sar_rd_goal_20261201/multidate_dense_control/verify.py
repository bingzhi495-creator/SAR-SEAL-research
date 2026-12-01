"""Verify the geographic clearance of selected raster cells and all fixed pooled counts."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import shape
from experiment import HERE,ROOT,FIRST,SECOND,LATER,get,put,folder,raw_sea,scan
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common


def main(data):
    Affine,Transformer,*_=scan.geolibs()
    from rasterio.features import shapes
    proj=Transformer.from_crs(4326,32631,always_xy=True)
    previous=raw_sea(SECOND,proj)
    clearance={}
    for day in LATER:
        base=common(day)[4]*Affine.scale(2)
        src=folder(data,day)
        n=0
        distances=[]
        with np.load(data/HERE.name/(day+"_domain.npz")) as subsets:
            for file in get(src/"grid.json")["files"]:
                with np.load(src/file) as grid:
                    r0,c0=grid["offset"];sr,sc,h,w=grid["core"]
                    valid=grid["domain"][sr:sr+h,sc:sc+w]
                    m=subsets[file[:-4]]
                    assert not (m&~valid).any()
                    aff=base*Affine.translation(c0+sc,r0+sr)
                    polys=[shapely.make_valid(shape(poly)) for poly,_ in shapes(m.astype("u1"),mask=m,transform=aff)]
                    if polys:
                        distances.append(float(np.min(shapely.distance(polys,previous))))
                        assert abs(sum(s.area for s in polys)-m.sum()*400)<1e-4
                    n+=int(m.sum())
        assert n==get(HERE/"geography.json")["later_subdomains"][day]["cells"]
        minimum=min(distances)
        assert minimum>2100-10*math.sqrt(2)-.1
        clearance[day]=dict(checked_external_cells=n,lower_bound_ground_clearance_m_to_second_july_sea_including_cell_edges=minimum,
            first_july_minimum_distance_from_latitude_bands_m=get(HERE/"geography.json")["later_subdomains"][day]["first_date_minimum_ground_distance_lower_bound_m_from_latitude"])
    checked=0
    for suffix in ("","_equal"):
        locks=get(HERE/f"thresholds{suffix}.json")
        digest=hashlib.sha256((HERE/f"thresholds{suffix}.json").read_bytes()).hexdigest()
        results=[get(HERE/f"scores{suffix}_{d}.json") for d in LATER]
        pooled=get(HERE/f"pooled{suffix}.json")
        for score in results:
            assert score["thresholds_sha256"]==digest and score["all_call_roles_independently_reproduced"]
        for scope,item in pooled.items():
            assert abs(sum(r["scopes"][scope]["area_km2"] for r in results)-item["area_km2"])<1e-9
            assert sum(r["scopes"][scope]["roles"].get("ship",0) for r in results)==item["ships"]
            for model,v in item["models"].items():
                for r in [*results,None]:
                    m=(r["models"][model][scope] if r else v)["ranking"]["first_group_at_recall80"]
                    ship_n=r["scopes"][scope]["roles"]["ship"] if r else item["ships"]
                    if m:assert m["tp"]>=math.ceil(.8*ship_n)
                for key,point in v["locked"].items():
                    days=[r["models"][model][scope]["locked"][key] for r in results]
                    if point is None:
                        assert locks["locks"][model][key] is None and all(d is None for d in days)
                        continue
                    assert point["threshold"]==locks["locks"][model][key]
                    acc=Counter()
                    for d in days:acc.update(d["breakdown"])
                    assert acc==point["breakdown"]
                    assert point["tp"]==acc["tp"] and point["fp"]==acc["explicit_nonship"]+acc["unmatched"]+acc["duplicate"]
                    checked+=1
    first=get(HERE/"training.json")["fits"];equal=get(HERE/"training_equal.json")["fits"]
    for init in ("position","random"):
        for seed in (271,619):
            a=first[f"{init}_single_{seed}"];b=equal[f"{init}_double_equal_{seed}"]
            assert a["maximum_baseline_parameter_difference"]==0 and a["center_exposures"]==b["center_exposures"]
            assert b["all_four_center_count_slots_identical_to_single_on_every_step"]
    put(HERE/"verification.json",dict(ground_clearance=clearance,nonempty_pooled_workpoints_reconciled=checked,
         four_retrained_single_date_models_identical_to_archived_parameters=True,all_slot_exposures_equal_in_matched_arm=True,
         retrospective_development_replay=True,formal_confirmatory_passes="unscored"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)
