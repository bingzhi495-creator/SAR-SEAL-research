"""Associate fixed blind boxes to exactly one eligible upstream event; keep private cases off release."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point,Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'historical_context'))
from suppress import xyz,project_box
from build_source_event_map import collapse


def read(p):return json.loads(p.read_text(encoding='utf8'))


def metadata(path):
    product=swath=None
    with path.open('rb') as f:
        for _,n in ET.iterparse(f,events=('end',)):
            if n.tag=='SARProduct':product=n.text
            if n.tag=='SLCSwath':swath=n.text
            if n.tag=='Corner_Coord':return product,swath,np.fromstring(n.findtext('Latitude'),sep=' '),np.fromstring(n.findtext('Longitude'),sep=' ')
    raise ValueError('Incomplete chip header')


def source(root,allowed):
    groups=defaultdict(list)
    with (root/'engineering_local/SLCvalidation.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['SLC_product_identifier'] in allowed:groups[(r['SLC_product_identifier'],r['detect_id'])].append(r)
    events=defaultdict(list)
    for (s,ident),rows in groups.items():
        r,_=collapse(rows); position={(float(x['detect_lat']),float(x['detect_lon'])) for x in rows}
        if len(position)!=1:raise ValueError('Upstream positional ambiguity')
        lat,lon=position.pop();events[s].append(dict(id=ident,pos=xyz(lat,lon),point=(lon,lat),role=r['is_vessel'],confidence=r['confidence'],swaths=r['swath_indices']))
    return events


def associate(root,split,props,events):
    folder='val' if split=='val' else 'train';trees={s:cKDTree([r['pos'] for r in pool]) for s,pool in events.items()};best={};stats=Counter()
    for k in sorted(props,key=int):
        s,swath,lat,lon=metadata(root/f'intake_local/full_labels/{folder}/DB_OPENSAR_VD_{k}.xml');foot=Polygon(zip(lon,lat));p=props[k]
        for idx in np.argsort(-np.array(p['scores']),kind='stable'):
            stats['proposals_seen']+=1;b=p['boxes'][idx];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            if min(cx,cy)<56 or max(cx,cy)>456:continue
            near=trees[s].query_ball_point(project_box(b,lat,lon),200)
            if split=='weak':
                if near:continue
                ident=k;y=None
            else:
                if len(near)!=1:continue
                ref=events[s][near[0]]
                if ref['confidence']!='HIGH' or ref['role'] is None or swath not in ref['swaths'] or not foot.covers(Point(*ref['point'])):continue
                ident=ref['id'];y=int(ref['role'])
            score=float(p['scores'][idx]);key=(s,ident)
            if key not in best or score>best[key]['detector_score']:
                best[key]=dict(scene=s,event=ident,chart=k,x=cx,y=cy,label=y,detector_score=score,proposal_index=int(idx))
            if split=='weak':break
    return [v for _,v in sorted(best.items())],stats


def run(root):
    dest=root/'candidate_identity';private=dest/'private';private.mkdir(exist_ok=True)
    tr=read(root/'foundation_rerank/private/train_proposals.json');va=read(root/'focused_adapt/private/phase_predictions.json');wa=read(root/'native_background/private/native_predictions.json')
    assert len(tr)==240 and len(va)==311 and len(wa)==240 and not(set(tr)&set(va) or set(tr)&set(wa) or set(va)&set(wa))
    train_scene=set(read(root/'intake_local/full_labels/train/patch_to_acquisition.json')['id_to_sar_product'].values()); val_scene=set(read(root/'intake_local/full_labels/val/patch_to_acquisition.json')['id_to_sar_product'].values());assert not train_scene&val_scene
    summary={}
    for split,props,prods in [('train',tr,train_scene),('weak',wa,train_scene),('val',va,val_scene)]:
        items,count=associate(root,split,props,source(root,prods));(private/(split+'.json')).write_text(json.dumps(items),encoding='utf8')
        summary[split]=dict(input_charts=len(props),input_candidates=sum(len(v['scores']) for v in props.values()),eligible=len(items),
                unique_charts=len({x['chart'] for x in items}),by_scene={s:dict(Counter('unverified' if r['label'] is None else 'ship' if r['label']==1 else 'nonship' for r in items if r['scene']==s)) for s in sorted(prods)})
    (dest/'admission.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8');print({k:r['eligible'] for k,r in summary.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
