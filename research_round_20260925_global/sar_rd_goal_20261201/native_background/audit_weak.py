"""Post-fit check of empty-XML training proposals against whole-product upstream reference records."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point,Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'historical_context'))
from suppress import corners,project_box,xyz
from build_source_event_map import collapse
from fit_background import groups_for_training,read


def run(root):
    dr=root/'native_background';local=dr/'private'; fit=read(dr/'fit.json'); cohort=read(local/'cohort.json'); scenes=set(cohort.values());gr=defaultdict(list)
    with (root/'engineering_local/SLCvalidation.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            s=row['SLC_product_identifier']
            if s in scenes:gr[(s,row['detect_id'])].append(row)
    data=defaultdict(list)
    for (s,ident),rows in gr.items():
        r,_=collapse(rows);coords={(float(v['detect_lat']),float(v['detect_lon'])) for v in rows}
        if len(coords)!=1:raise ValueError('Ambiguous upstream identity')
        role='unknown' if r['is_vessel'] is None or r['confidence'] not in ('HIGH','MEDIUM') else ('ship' if r['is_vessel'] else 'nonship')
        lat,lon=coords.pop();data[s].append((xyz(lat,lon),role,(lon,lat)))
    trees={s:cKDTree([r[0] for r in vals]) for s,vals in data.items()}; pred=read(local/'native_predictions.json');stats=Counter();a=Counter();keys=sorted(pred,key=int)
    # All ranked indices used by the fixed hard pool come from deterministic top-4 selection.
    if fit['new_raw_proposals']!=fit['new_usable_proposals']:
        raise ValueError('Reproduce valid-feature subset before interpreting audit')
    n=sum(len(pred[k]['scores']) for k in keys);pools=groups_for_training(keys,pred,cohort,np.full(n,'weak'),np.ones(n,bool),'weak')
    used={i for s,indices in pools.items() for i in indices[:fit['strata'][s]['replaced_with_native']]};offset=0;near_chips=set();inside=Counter();dist=[]
    for k in keys:
        s,lat,lon=corners(root/f'intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml')
        xy=np.array([project_box(b,lat,lon) for b in pred[k]['boxes']]).reshape(-1,3);foot=Polygon(zip(lon,lat))
        for j,near in enumerate(trees[s].query_ball_point(xy,200)):
            roles={data[s][i][1] for i in near};role='ship' if 'ship' in roles else 'unknown' if 'unknown' in roles else 'nonship' if 'nonship' in roles else 'no_reference'
            stats[role]+=1
            if role=='ship':
                near_chips.add(k);ss=[i for i in near if data[s][i][1]=='ship'];has_in=any(foot.covers(Point(*data[s][i][2])) for i in ss)
                inside['all_near_ship_with_source_center_inside_chart']+=int(has_in)
                if offset+j in used:
                    inside['used_near_ship_with_source_center_inside_chart']+=int(has_in)
                    dist.append(float(min(np.linalg.norm(xy[j]-data[s][i][0]) for i in ss)))
            if offset+j in used:a[role]+=1
        offset+=len(xy)
    out=dict(type='postfit_train_only_source_proximity_no_relabel',radius_m=200,all_training_proposals=dict(stats),used_weak_training_proposals=dict(a),charts_with_proposal_near_reference_ship=len(near_chips),
             nearby_upstream_centers_inside_xml_chart=dict(inside),median_distance_to_nearest_ship_in_used_near_cases=float(np.median(dist)) if dist else None)
    (dr/'weak_source_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
