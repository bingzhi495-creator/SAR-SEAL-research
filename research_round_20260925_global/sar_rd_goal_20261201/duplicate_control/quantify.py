"""Count identified neighboring reference ships and true duplicate separations at common cutoffs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from shapely.geometry import shape
from shapely.prepared import prep
from dedup import assign,Call,distances,info,neighbors,read
from score_ground import geocode,mark_scene,reference_by_product


def main(root,out):
    d=root/'duplicate_control';e=root/'engineering_local';pieces={str(x['properties']['id']):prep(shape(x['geometry'])) for x in read(e/'val_searchable.geojson')['features']}
    paths={'original':root/'polarimetric_rerank/private/filtered_1.json','diagnostic':d/'private/minimal.json'}
    if read(paths['original'])!=read(d/'private/val.json'):raise ValueError('Training-selected fallback should preserve all original outputs')
    result={}
    for domain,mask in [('ne','val_searchable_water.geojson'),('gshhg','val_water_gshhg_full.geojson')]:
        regions={x['properties']['product']:prep(shape(x['geometry'])) for x in read(e/mask)['features']}
        truth=reference_by_product(e/'SLCvalidation.csv',regions)
        baseline=read(root/f'polarimetric_rerank/ground_physics_history_{domain}.json'); threshold=baseline['first80']['threshold'];strict=baseline['best_budget']['threshold']
        candidates={k:geocode(SimpleNamespace(validation=root/'weak_ranking/val_private',safe=e/'safe_annotations',format='projected',predictions=p),regions,pieces) for k,p in paths.items()}
        by={};pool={k:[] for k in paths}
        for s,ref in truth.items():
            marks={}
            for k,raw in candidates.items():
                z=[Call(v,pt,chip,None,i) for i,(v,pt,chip) in enumerate(raw[s])];marks[k]=assign(ref,z)
                public=mark_scene(ref,raw[s])[0]
                if Counter((v,tag) for v,tag,*_ in marks[k])!=Counter(public):raise ValueError('Alignment with common evaluator failed')
            adjacent=neighbors(ref);q={'n_ship':sum(x[0]=='ship' for x in ref),'n_with_neighbor_400m':len(adjacent)}
            for label,t in [('strict',strict),('baseline_first80',threshold),('all',-1)]:
                orig,ds=info(marks['original'],t);new,dn=info(marks['diagnostic'],t)
                if label=='baseline_first80':pool['original'].extend(ds);pool['diagnostic'].extend(dn)
                q[label]=dict(original_hits=len(orig),diagnostic_hits=len(new),lost=len(orig-new),gained=len(new-orig),
                    original_adjacent_hits=len(orig&adjacent),diagnostic_adjacent_hits=len(new&adjacent),lost_adjacent=len((orig-new)&adjacent),
                    original_duplicate_separation=distances(ds),diagnostic_duplicate_separation=distances(dn))
            by[s]=q
        result[domain]={'acquisitions':by,'pooled_original_first80_separations':distances(pool['original']),
                        'pooled_diagnostic_at_same_threshold_separations':distances(pool['diagnostic'])}
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.root,a.out)
