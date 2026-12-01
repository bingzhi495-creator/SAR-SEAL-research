"""Suppress blind RD detections using only earlier, explicitly non-vessel training events."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_source_event_map import collapse
from score_ground import xyz


def timing(product):
    m=re.fullmatch(r'(S1[AB])_IW_SLC__1SDV_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_[A-Z0-9]+_[A-Z0-9]+',product)
    if not m:raise ValueError('Unexpected acquisition identifier')
    return datetime.strptime(m[2],'%Y%m%dT%H%M%S'), datetime.strptime(m[3],'%Y%m%dT%H%M%S'),m[1]+'/'+m[4]


def train_catalog(products_path,source):
    charts=json.loads(products_path.read_text(encoding='utf8'))['id_to_sar_product']
    products=set(charts.values())
    if len(products)!=10 or len(charts)!=2671:raise ValueError('Expected official training membership')
    grouped=defaultdict(list)
    with source.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            p=row['SLC_product_identifier']
            if p in products:grouped[(p,row['detect_id'])].append(row)
    catalog={p:[] for p in products}
    for (p,ident),rows in grouped.items():
        role,_=collapse(rows)
        if role['is_vessel'] is not False or role['confidence'] not in ('HIGH','MEDIUM'):continue
        coords={(float(r['detect_lat']),float(r['detect_lon'])) for r in rows}
        if len(coords)!=1: raise ValueError('Ambiguous source position')
        lat,lon=coords.pop();catalog[p].append([ident,lat,lon])
    return catalog


class History:
    def __init__(self,catalog,target):
        begin=timing(target)[0]
        if target in catalog:raise ValueError('Training-to-validation leakage')
        self.products=sorted(p for p in catalog if timing(p)[1]<begin)
        self.coords=[];self.passes=[];self.by_product={}
        for p in self.products:
            self.by_product[p]=len(catalog[p])
            for _,lat,lon in catalog[p]:
                self.coords.append((lat,lon));self.passes.append(timing(p)[2])
        self.tree=cKDTree(np.array([xyz(*c) for c in self.coords]).reshape(-1,3))

    def counts(self,coords):
        return [len({self.passes[i] for i in hits}) for hits in self.tree.query_ball_point(coords,100)]


def corners(path):
    # Stop as soon as the recording and footprint headers finish, before any object annotations.
    with path.open('rb') as f:
        for _,node in ET.iterparse(f,events=('end',)):
            if node.tag=='SARProduct': product=node.text
            if node.tag=='Corner_Coord':
                return product,np.fromstring(node.findtext('Latitude'),sep=' '),np.fromstring(node.findtext('Longitude'),sep=' ')
    raise ValueError('Missing acquisition header or corners')


def project_box(box,lat,lon):
    left,top,right,bottom=box;u=(left+right)/1022;v=(top+bottom)/1022
    weights=np.array([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v]);return xyz(float(weights@lat),float(weights@lon))


def main(args):
    catalog=train_catalog(args.train_products,args.source)
    predictions=json.loads(args.predictions.read_text(encoding='utf8'))
    if len(predictions)!=311:raise ValueError('Expected 311 blind predictions')
    args.private.mkdir(parents=True,exist_ok=True)
    (args.private/'catalog_private.json').write_text(json.dumps(catalog),encoding='utf8')
    out={1:{},2:{}};stats=defaultdict(Counter);indexes={}
    for key,pred in predictions.items():
        scene,lat,lon=corners(args.headers/f'DB_OPENSAR_VD_{key}.xml')
        if scene not in indexes:indexes[scene]=History(catalog,scene)
        n=len(pred['scores'])
        if n!=len(pred['boxes']):raise ValueError('Prediction length mismatch')
        coords=np.array([project_box(b,lat,lon) for b in pred['boxes']]).reshape(-1,3)
        counts=indexes[scene].counts(coords)
        stats[scene].update(charts=1,raw_calls=n)
        for rule in (1,2):
            take=[i for i,d in enumerate(counts) if d<rule]
            out[rule][key]={k:[pred[k][i] for i in take] for k in ('scores','boxes')}
            stats[scene][f'raw_suppressed_{rule}']+=n-len(take)
    for n,values in out.items():
        (args.private/f'filtered_{n}.json').write_text(json.dumps(values,separators=(',',':')),encoding='utf8')
    summary={s:dict(**c,prior_products=indexes[s].by_product,prior_events=len(indexes[s].coords),
                 distinct_historical_passes=len(set(indexes[s].passes))) for s,c in stats.items()}
    args.summary.write_text(json.dumps(dict(training_explicit_nonship_counts={p:len(v) for p,v in catalog.items()},
                            validation_filter_counts=summary),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('train-products','source','predictions','headers','private','summary'):
        p.add_argument('--'+key,required=True,type=Path)
    main(p.parse_args())
