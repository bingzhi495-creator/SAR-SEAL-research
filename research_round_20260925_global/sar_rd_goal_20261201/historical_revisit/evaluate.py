"""Evaluate fixed date-distinct history rules on five explicitly whitelisted development dates."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0,str(ROOT/"tools_local"))
from pyproj import Geod
sys.path.insert(0,str(ROOT))
from make_searchable_sea import TO_METERS
from score_ground import curve, geocode, metrics, reference_by_product, xyz

DAYS = ("20200706","20200719","20200724","20200824","20200910")
MODES = ("baseline","one_date","two_dates")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name,data):
    (OUT/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


class History:
    def __init__(self):
        rows = read(ROOT/"rolling_origin/private/train_records.json")
        admitted = set(read(ROOT/"rolling_origin/geometry_summary.json")["accepted_products"])
        assert len(rows)==328 and len(admitted)==5 and {r["scene"] for r in rows}==admitted
        events = {}
        observations = Counter()
        for r in rows:
            scene = r["scene"]
            day = scene.split("_")[5][:8]
            assert day < DAYS[0]
            xml = ET.parse(r["xml"])
            nodes = xml.findall(".//List_of_ships/Ship")
            assert len(nodes)==len(r["objects"]) and xml.findtext("SARData/SARProduct")==scene
            for node,event in zip(nodes,r["objects"]):
                role = event["role"]
                centre = node.find("Centroid_Position")
                lon, lat = [float(centre.findtext(f)) for f in ("Longitude","Latitude")]
                assert role in ("ship","nonship","unknown")
                assert role=="unknown" or event["confidence"] in ("HIGH","MEDIUM")
                key = (scene,event["event"])
                record = (day,role,lon,lat)
                assert events.setdefault(key,record)==record
                observations[role] += 1
        pool = list(events.values())
        self.labels = [e[1] for e in pool]
        self.dates = [e[0] for e in pool]
        self.tree = cKDTree([xyz(lat,lon) for _,_,lon,lat in pool])
        self.audit = dict(distinct_events=dict(Counter(self.labels)),chart_observations=dict(observations),
                          by_date={d:dict(Counter(r for day,r,_,_ in pool if day==d)) for d in sorted(set(self.dates))})
        assert self.audit["distinct_events"]["nonship"]==318
        # Match score_ground's sphere. 180 polygon vertices approximate a 200 m footprint.
        sphere = Geod(a=6371008.8,b=6371008.8)
        bearings = np.arange(0.,360.,2.)
        radius = np.full(len(bearings),2*6371008.8*np.arcsin(200/(2*6371008.8)))
        discs = defaultdict(list)
        for day,role,lon,lat in pool:
            x,y,_ = sphere.fwd(np.full_like(bearings,lon),np.full_like(bearings,lat),bearings,radius)
            discs[day if role=="nonship" else "protect"].append(Polygon(np.column_stack([x,y])))
        protected = unary_union(discs.pop("protect"))
        dates = [unary_union(v) for v in discs.values()]
        one = unary_union(dates)
        two = unary_union([a.intersection(b) for a,b in combinations(dates,2) if a.intersects(b)])
        self.areas = {"one_date":one.difference(protected),"two_dates":two.difference(protected),
                      "any_historical_nonship":one}

    def lookup(self, points):
        # Columns: number of different nonship dates; protected by historical ship; protected by unknown.
        output = np.zeros((len(points),3),dtype=int)
        for i,near in enumerate(self.tree.query_ball_point(np.array(points).reshape(-1,3),200)):
            output[i] = (len({self.dates[j] for j in near if self.labels[j]=="nonship"}),
                         any(self.labels[j]=="ship" for j in near), any(self.labels[j]=="unknown" for j in near))
        return output


def admission(date):
    if date not in DAYS:
        raise ValueError("Unregistered date")
    if date in DAYS[:2]:
        paths = ROOT/"third_development_footprint/additional"/date/"private"
        native = ROOT/"third_development_signal/additional"/date/"private/native"
        pred = ROOT/"rolling_proposals/expanded"/date/"private/zero100.json"
    else:
        paths = ROOT/"later_acquisitions"/date/"private"
        native, pred = paths/"native", paths/"base_zero100.json"
    return paths,native,pred


def replay(events,calls,indices):
    # Keep retained candidate and matching identity for the loss / gain and removal audit.
    ranked = sorted(indices,key=lambda i:-calls[i][0])
    ctr = [calls[i] for i in ranked]
    positions = np.asarray([p for _,p,_ in ctr]).reshape(-1,3)
    truth = np.array([v[1] for v in events]).reshape(-1,3)
    refs, proposals = cKDTree(truth), cKDTree(positions)
    kept, used, blocked = [],set(),set()
    for j,(score,pos,chip) in enumerate(ctr):
        if j in blocked:
            continue
        blocked.update(q for q in proposals.query_ball_point(pos,75) if q>j and ctr[q][2]!=chip)
        near = sorted(refs.query_ball_point(pos,200),key=lambda q:np.linalg.norm(truth[q]-pos))
        ship = next((q for q in near if q not in used and events[q][0]=="ship"),None)
        if ship is not None:
            used.add(ship)
            label = "tp"
        elif any(events[q][0]=="ship" for q in near):
            label = "duplicate"
        elif any(events[q][0]=="uncertain" for q in near):
            label = "ignored"
        elif any(events[q][0]=="nonship" for q in near):
            label = "explicit_nonship"
        else:
            label = "unmatched"
        kept.append((score,label,ship,ranked[j]))
    return kept


def cuts(marks,n,area):
    points = curve([(s,k) for s,k,_,_ in marks],n,area)
    first = next((p for p in points if p["recall"]>=.8),None)
    budgets = [p for p in points if p["precision"] is not None and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1]
    best = max(budgets,key=lambda p:(p["recall"],p["threshold"]),default=None)
    return {k:v["threshold"] if v else None for k,v in (("first80",first),("best_budget",best))}


def eligible(neighbors,minimum):
    count,ship,unknown = neighbors.T
    return (count>=minimum) & (ship==0) & (unknown==0)


def measure(history,day,mask,locked):
    paths,native,pred = admission(day)
    spec = read(paths/"selection.json")
    scene = spec["product"]
    water, = read(paths/f"water_{mask}.geojson")["features"]
    sea = shape(water["geometry"])
    area = water["properties"]["area_km2"]
    regions = {scene:prep(sea)}
    events = reference_by_product(paths/"source.csv",regions)[scene]
    n = sum(k=="ship" for k,_ in events)
    pieces = {str(r["properties"]["id"]):prep(shape(r["geometry"])) for r in read(paths/"searchable.geojson")["features"]}
    args = SimpleNamespace(validation=native,safe=ROOT/"engineering_local/safe_annotations",predictions=pred,format="projected")
    calls = geocode(args,regions,pieces,len(spec["chart_ids"])).get(scene,[])
    if locked:
        floor = min(c for condition in locked.values() for c in condition.values() if c is not None)
        calls = [c for c in calls if c[0]>=floor]
    near = history.lookup([p for _,p,_ in calls])
    refs = history.lookup([p for _,p in events])
    omit = {"baseline":np.zeros(len(calls),bool),"one_date":eligible(near,1),"two_dates":eligible(near,2)}
    marked = {k:replay(events,calls,np.flatnonzero(~v)) for k,v in omit.items()}
    if not locked:
        assert day==DAYS[0] and mask=="ne"
        locked = {k:cuts(v,n,area) for k,v in marked.items()}
        assert locked["baseline"]==read(ROOT/"rolling_proposals/expanded/selection.json")["thresholds"]
        save("calibration",locked)
    ref_summary = {}
    for i,mode in enumerate(MODES[1:],1):
        ref_summary[mode] = {}
        for role in ("ship","nonship","uncertain"):
            select = np.array([kind==role for kind,_ in events])
            reached = (refs[:,0]>=i)&select
            ref_summary[mode][role] = dict(total=int(select.sum()),near_nonship_before_guard=int(reached.sum()),
                protected_by_ship=int((reached&(refs[:,1]>0)).sum()),protected_by_unknown=int((reached&(refs[:,2]>0)).sum()),
                in_suppression_zone=int((eligible(refs,i)&select).sum()))
    result = dict(area_km2=area,reference_counts=dict(Counter(t for t,_ in events)),history_at_reference=ref_summary,
                  footprint_km2={name:transform(TO_METERS,sea.intersection(poly)).area/1e6
                                 for name,poly in history.areas.items()},models={})
    for mode in MODES:
        output = {}
        for kind,ts in (("frozen_common",locked["baseline"]),("own",locked[mode])):
            output[kind] = {}
            for name,cut in ts.items():
                if cut is None:
                    output[kind][name] = None
                    continue
                all_rows = [r for r in marked["baseline"] if r[0]>=cut]
                kept = [r for r in marked[mode] if r[0]>=cut]
                before = {r[2] for r in all_rows if r[1]=="tp"}
                after = {r[2] for r in kept if r[1]=="tp"}
                counts = Counter(r[1] for r in kept)
                output[kind][name] = dict(score=metrics(counts,n,area,cut),
                    original_tp_lost=len(before-after),new_tp_gained=len(after-before),
                    directly_removed_original_events=dict(Counter(r[1] for r in all_rows if omit[mode][r[3]])))
        result["models"][mode] = output
    if day in DAYS[:2]:
        expected = {k:v["pooled"] for k,v in read(ROOT/"rolling_proposals/expanded"/day/"scores.json")["cases"][mask]["models"]["zero100"].items()}
    else:
        expected = read(ROOT/"later_acquisitions/scores.json")["dates"][day][mask]["working_points"]
    assert expected=={k:v["score"] for k,v in result["models"]["baseline"]["own"].items()}
    return result,locked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","apply"))
    args = parser.parse_args()
    history = History()
    if args.stage=="calibrate":
        save("history_counts",history.audit)
        result,locked = measure(history,DAYS[0],"ne",None)
        fine,_ = measure(history,DAYS[0],"gshhg",locked)
        save(DAYS[0],{"ne":result,"gshhg":fine})
    else:
        locked = read(OUT/"calibration.json")
        for day in DAYS[1:]:
            save(day,{mask:measure(history,day,mask,locked)[0] for mask in ("ne","gshhg")})


if __name__=="__main__":
    main()
