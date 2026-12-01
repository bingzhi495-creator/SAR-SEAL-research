"""Development sensitivity: calibrate a cutoff in one acquisition and apply to the other."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_ground import curve,geocode,mark_scene,metrics,reference_by_product


def run(a):
    pieces={str(v['properties']['id']):prep(shape(v['geometry'])) for v in json.loads(a.footprints.read_text())['features']}
    sea=json.loads(a.water.read_text())['features'];regs={v['properties']['product']:prep(shape(v['geometry'])) for v in sea}
    areas={v['properties']['product']:v['properties']['area_km2'] for v in sea};truth=reference_by_product(a.source,regs)
    result={}
    for model,path in [('original',a.original),('original_history',a.original_history),('physics',a.physics),('physics_history',a.physics_history)]:
        gs=geocode(SimpleNamespace(validation=a.validation,safe=a.safe,predictions=path,format='projected'),regs,pieces)
        marked={s:mark_scene(truth[s],gs[s])[0] for s in regs};num={s:sum(o[0]=='ship' for o in truth[s]) for s in regs};by={}
        for s in regs:
            other,=set(regs)-{s};points=curve(marked[s],num[s],areas[s]); hit=next((p for p in points if p['recall']>=.8),None)
            eligible=[p for p in points if p['precision'] is not None and p['precision']>=.9 and p['fp_per_1000_km2']<=1]
            strict=max(eligible,key=lambda p:(p['recall'],p['threshold'])) if eligible else None
            def apply(p):
                if p is None:return None
                t=p['threshold'];counts=Counter(kind for z,kind in marked[other] if z>=t)
                return dict(calibration=p,other_acquisition=metrics(counts,num[other],areas[other],t))
            by[s]=dict(applied_to=other,first80=apply(hit),strict=apply(strict))
        result[model]=by
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('validation','safe','source','water','footprints','original','original-history','physics','physics-history','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
