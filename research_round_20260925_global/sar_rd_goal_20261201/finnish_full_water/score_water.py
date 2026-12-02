"""Score all geometrically eligible full and partial measured Finnish segments with unchanged models."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import sys

import numpy as np
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
from blind import frozen_models,search_group,apply_rules
from select_area import read,write


def run(project,data):
    old=HERE.parent/"finnish_independent_sea"
    roster=read(old/"selection.json")["all_resolved"]
    water={r["group"]:r for r in roster if r["finnish_water_km2"]>0}
    all_ids=sorted(water)
    full=[g for g in all_ids if water[g]["pulses"]>=1000]
    assert len(full)==13 and len(all_ids)==14 and set(all_ids)-set(full)=={0}
    root=data/HERE.name/"private"; root.mkdir(exist_ok=True,parents=True)
    previous=data/old.name/"private"
    prior,nets,thresholds=frozen_models(project,data)
    areas={};peaks={};size={}
    for g in all_ids:
        name=f"grid_{g}.json"
        module=old if g==3 else HERE
        base=previous if g==3 else root
        manifest=read(module/name)
        assert manifest["group"]==g
        areas[g],size[g],peaks[g]=search_group(g,manifest,base,prior,nets)
        (root/f"domain_{g}.wkb").write_bytes(areas[g].wkb)
        if g==3:
            initial=read(old/"blind.json")
            assert abs(areas[g].area/1e6-initial["area_km2"])<1.e-7
            counts,arr=apply_rules(areas[g].area/1e6,peaks[g],thresholds)
            assert counts==initial["reports"]
            with np.load(previous/"blind.npz",allow_pickle=False) as z:
                assert set(z.files)==set(arr) and all(np.array_equal(z[k],a) for k,a in arr.items())
    cohorts={}
    for scope,ids in (("full_bursts",full),("with_partial",all_ids)):
        area=unary_union([areas[g] for g in ids])
        assert area.is_valid and area.area>0
        km=area.area/1e6
        pooled=defaultdict(list)
        for g in ids:
            for arm,rows in peaks[g].items():pooled[arm].extend(rows)
        counts,arr=apply_rules(km,pooled,thresholds)
        dest=root/f"blind_{scope}.npz"
        tmp=dest.with_suffix(".part.npz")
        np.savez_compressed(tmp,**arr);tmp.replace(dest)
        cohorts[scope]=dict(groups=ids,area_km2=km,caps=[int(km//100),int(km//20)],
                     total_core_cells=sum(size[g] for g in ids),reports=counts,
                     blind_sha256=sha256(dest.read_bytes()).hexdigest())
    write(HERE/"blind.json",dict(scored_without_reference=True,confirmed_original_single_burst_replay=True,
          primary_cohort="full_bursts",primary_model="sea_background_rd__source",
          cohorts=cohorts,by_group={str(g):dict(cells=size[g],area_km2=areas[g].area/1e6,
          domain_sha256=sha256((root/f"domain_{g}.wkb").read_bytes()).hexdigest()) for g in all_ids}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
