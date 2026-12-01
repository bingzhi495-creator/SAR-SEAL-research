"""Audit historical geographic coverage and event identities after the blind veto is fixed."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import CRS,Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point,Polygon,shape
from shapely.ops import transform,unary_union
from shapely.prepared import prep

from suppress import History,timing
from score_ground import geocode,mark_scene,reference_by_product


def training_swaths(safe,catalog):
    footprints={}
    for product in catalog:
        polygons=[]
        for p in (safe/product).glob('IW*.xml'):
            rows=defaultdict(list)
            for q in ET.parse(p).getroot().findall('.//geolocationGridPoint'):
                rows[int(q.findtext('line'))].append((int(q.findtext('pixel')),float(q.findtext('longitude')),float(q.findtext('latitude'))))
            ordered=[sorted(row) for _,row in sorted(rows.items())]
            border=ordered[0]+[r[-1] for r in ordered[1:-1]]+list(reversed(ordered[-1]))+[r[0] for r in reversed(ordered[1:-1])]
            polygons.append(Polygon([(x,y) for _,x,y in border]).buffer(0))
        if len(polygons)!=3:raise ValueError('Missing training swath boundary')
        footprints[product]=unary_union(polygons)
    return footprints


def coverage(hist,catalog,footprints,water):
    mid=water.centroid
    crs=CRS.from_proj4(f'+proj=laea +lat_0={mid.y} +lon_0={mid.x} +datum=WGS84 +units=m')
    f=Transformer.from_crs(4326,crs,always_xy=True).transform
    region=transform(f,water); swaths=defaultdict(list); bubbles=defaultdict(list)
    for p in hist.products:
        key=timing(p)[2]
        swaths[key].append(transform(f,footprints[p]).intersection(region))
        for _,lat,lon in catalog[p]:
            q=Point(*f(lon,lat))
            if q.distance(region)<=100:bubbles[key].append(q.buffer(100).intersection(region))
    def stat(by_pass):
        geom=[unary_union(items) for items in by_pass.values()]
        geom=[g for g in geom if g.area>0]
        pair=unary_union([a.intersection(b) for a,b in combinations(geom,2)])
        return dict(overlapping_passes=len(geom),area_km2_1=unary_union(geom).area/1e6,area_km2_2=pair.area/1e6)
    return dict(approx_region_km2=region.area/1e6,nominal_source_swaths=stat(swaths),historical_nonship_100m=stat(bubbles))


def identities(events,calls):
    calls=sorted(calls,key=lambda row:-row[0]); used=set(); nonships=set();merged=set();counts=Counter()
    refs=cKDTree(np.array([o[1] for o in events]).reshape(-1,3)); tree=cKDTree(np.array([o[1] for o in calls]).reshape(-1,3))
    for j,(_,pt,patch) in enumerate(calls):
        if j in merged:continue
        for k in tree.query_ball_point(pt,75):
            if k>j and calls[k][2]!=patch:merged.add(k)
        near=sorted(refs.query_ball_point(pt,200),key=lambda k:np.linalg.norm(pt-events[k][1]))
        cand=next((k for k in near if events[k][0]=='ship' and k not in used),None)
        if cand is not None:used.add(cand);tag='tp'
        elif any(events[k][0]=='ship' for k in near):tag='duplicate'
        elif any(events[k][0]=='uncertain' for k in near):tag='ignored'
        elif any(events[k][0]=='nonship' for k in near):
            tag='explicit_nonship';nonships.add(next(k for k in near if events[k][0]=='nonship'))
        else:tag='unmatched'
        counts[tag]+=1
    if counts!=Counter(tag for _,tag in mark_scene(events,calls)[0]):raise ValueError('Reference assignment discrepancy')
    return used,nonships


def main(args):
    catalog=json.loads((args.private/'catalog_private.json').read_text()); latest=training_swaths(args.safe,catalog)
    footprints={str(v['properties']['id']):prep(shape(v['geometry'])) for v in json.loads(args.footprints.read_text())['features']}
    result={}
    for domain,water in [('ne',args.ne),('gshhg',args.gshhg)]:
        areas={v['properties']['product']:shape(v['geometry']) for v in json.loads(water.read_text())['features']}
        regions={k:prep(v) for k,v in areas.items()}; events=reference_by_product(args.source,regions)
        base=json.loads((args.outdir/f'ground_base_{domain}.json').read_text()); at80=base['first80']['threshold']
        calls={k:geocode(SimpleNamespace(predictions=pred,format='projected',safe=args.safe,validation=args.validation),regions,footprints)
               for k,pred in (('base',args.baseline),('once',args.private/'filtered_1.json'),('twice',args.private/'filtered_2.json'))}
        tables={}
        for scene,reg in areas.items():
            prior=History(catalog,scene); ev=events[scene]; n=prior.counts(np.array([o[1] for o in ev]).reshape(-1,3))
            stats=coverage(prior,catalog,latest,reg)
            stats['validation_event_history']={role:dict(Counter(min(count,2) for event,count in zip(ev,n) if event[0]==role)) for role in ('ship','nonship','uncertain')}
            for name,thresh in [('at_fixed_first80',at80),('at_all_outputs',-1e30)]:
                tagged={k:identities(ev,[c for c in grouped[scene] if c[0]>=thresh]) for k,grouped in calls.items()}
                old=tagged['base'][0]; outcomes={}
                for k,(s,ns) in tagged.items():
                    outcomes[k]=dict(hits=len(s),lost_vs_base=len(old-s),gained_vs_base=len(s-old),
                              unique_assigned_nonships=len(ns),remaining_nonships_by_distinct_previous_passes=dict(Counter(min(n[x],2) for x in ns)))
                stats[name]=outcomes
            tables[scene]=stats
        result[domain]=tables
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','validation','safe','baseline','footprints','ne','gshhg','private','outdir','out'):
        p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
