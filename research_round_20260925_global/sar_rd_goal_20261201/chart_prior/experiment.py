"""Test whether a single location per published chart can explain pixel-based detections."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point,shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT))
from rc_geolocation import ChipGeometry
from score_ground import metrics,xyz
from validation_miss_audit import diagnose,reference
from focused_ceiling.score import neighborhood


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")


def train_location():
    roster=read(ROOT/"rolling_origin/private/geometry.json")
    products=set(roster["accepted"])
    assert len(products)==5 and not products&{roster["calibration"],roster["target"]}
    source=read(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    charts=Counter(); used=Counter(); discarded=Counter(); observations={}; unique=set()
    coordinate_residuals=[]
    for k,scene in roster["chart_to_product"].items():
        assert scene in products
        xml=ET.parse(ROOT/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml")
        assert xml.findtext("SARData/SARProduct")==scene
        charts[scene]+=1
        for obj in xml.findall(".//List_of_ships/Ship"):
            c=obj.find("Centroid_Position")
            lat,lon=(float(c.findtext(f)) for f in ("Latitude","Longitude"))
            ref=source[scene][f"{lat:.7f},{lon:.7f}"]
            if ref["confidence"] not in ("HIGH","MEDIUM") or ref["is_vessel"] is not True:
                discarded["other_reference_role"]+=1
                continue
            pt=tuple((float(c.findtext("Scene_"+axis))-1)/511. for axis in ("Sample","Line"))
            if not np.isfinite(pt).all() or min(pt)<0 or max(pt)>1:
                discarded["outside_valid_chart_coordinates"]+=1
                continue
            key=(scene,k,ref["detect_id"])
            if key in observations:
                assert observations[key]==pt
                discarded["duplicate_same_chart_event"]+=1
                continue
            observations[key]=pt
            unique.add((scene,ref["detect_id"]))
            used[scene]+=1
            corner=xml.find("ProcessingData/Corner_Coord")
            relative=np.array([float(c.findtext("SARData_"+ax))-float(corner.findtext("SARData_"+ax).split()[0])
                for ax in ("Sample","Line")])
            coordinate_residuals.append(float(np.linalg.norm(relative-np.array(pt)*511.)))
    a=np.array(list(observations.values()))
    xy=np.median(a,axis=0)
    assert len(charts)==5 and len(charts)==len(used) and len(roster["chart_to_product"])==1372
    return xy,dict(input_charts=sum(charts.values()),acquisitions=5,per_acquisition_charts=dict(charts),
        per_acquisition_eligible_chart_event_positions=dict(used),eligible_chart_event_positions=len(a),
        distinct_scene_events=len(unique),excluded=dict(discarded),normalized_xy_median=xy.tolist(),
        normalized_xy_quartiles=np.quantile(a,[.25,.75],axis=0).tolist(),xy_center_span=511,
        eligible_centroids_consistent_with_scene_minus_corner=int(np.sum(np.array(coordinate_residuals)<1.e-6)),
        largest_pixel_difference_between_local_xml_and_scene_minus_corner=float(max(coordinate_residuals)),
        px_xy=(xy*511.).tolist(),prior_scope="each located, high/medium, source-positive published XML chart-event observation")


def project(day):
    evidence=ROOT/"third_development_footprint/additional"/day/"private"
    signal=ROOT/"third_development_signal/additional"/day/"private"
    roster=read(evidence/"selection.json")
    pieces={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(evidence/"searchable.geojson")["features"]}
    shapes=read(signal/"native_shapes.json")
    assert set(pieces)==set(shapes)==set(roster["chart_ids"])
    # File names only preserve the official scorer's chart ordering with tied scores. No image is opened.
    names=sorted(p.name for p in (signal/"native").glob("*-vh-*-VD_*_rescaled.npy"))
    keys=[re.search(r"VD_(\d+)_rescaled",name)[1] for name in names]
    assert set(keys)==set(pieces) and len(keys)==len(pieces)
    geo={}
    for key in keys:
        meta=ET.parse(signal/"native"/("DB_OPENSAR_VD_"+key+".xml")).getroot()
        assert meta.findtext("SARData/SARProduct")==roster["product"]
        geo[key]=ChipGeometry.from_metadata(meta,ROOT/"engineering_local/safe_annotations",shapes[key])
    return roster["product"],evidence,pieces,geo


def coordinates(geo,xy=None,boxes=None):
    assert (xy is None)!=(boxes is None)
    result=[]
    for k,g in geo.items():
        if xy is not None:
            u,v=np.array([[xy[0],xy[1]]]).T
            rank=[1.]
        else:
            pred=boxes[k]
            a=np.array(pred["boxes"]).reshape(-1,4)
            rank=pred["scores"]
            assert len(a)==len(rank)
            u=(a[:,0]+a[:,2])/2
            v=(a[:,1]+a[:,3])/2
        la,lo=g.geo(v,u)
        for score,lat,lon in zip(rank,la,lo):
            result.append((float(score),xyz(lat,lon),k,Point(lon,lat)))
    return result


def distance_summary(subset,events,tree):
    if not subset:
        return dict(n=0,near=0,proportion=None,median_m=None)
    ds=tree.query([events[i]["pos"] for i in sorted(subset)],k=1)[0]
    return dict(n=len(ds),near=int(np.sum(ds<=200)),proportion=float(np.mean(ds<=200)),median_m=float(np.median(ds)))


def main():
    xy,training=train_location()
    save(OUT/"train.json",training)
    anchor=read(ROOT/"focused_ceiling/result.json")
    out={}
    for day,cohort in (("20200706","calibration"),("20200719","target")):
        scene,evidence,pieces,geo=project(day)
        calls={name:coordinates(geo,xy=pos) for name,pos in (("midpoint",(255.5,255.5)),("learned",xy*511))}
        calls["rd"]=coordinates(geo,boxes=read(ROOT/"rolling_origin/private"/(cohort+"_boxes.json")))
        calls["focused"]=coordinates(geo,boxes=read(ROOT/"focused_ceiling/private"/day/"focused_boxes.json"))
        assert len(calls["midpoint"])==len(calls["learned"])==len(geo)
        all_center_tree=cKDTree([c[1] for c in calls["midpoint"]])
        result=dict(registered_charts=len(geo))
        for coast in ("ne","gshhg"):
            water,=read(evidence/f"water_{coast}.geojson")["features"]
            region=prep(shape(water["geometry"]))
            area=water["properties"]["area_km2"]
            events=reference(evidence/"source.csv",{scene:region})[scene]
            ships={i for i,e in enumerate(events) if e["role"]=="ship"}
            kept={m:[c[:3] for c in pool if pieces[c[2]].covers(c[3]) and region.covers(c[3])] for m,pool in calls.items()}
            sea_center_tree=cKDTree([c[1] for c in kept["midpoint"]])
            record=dict(area_km2=area,reference_ships=len(ships),chart_positions={},model_hits_near_midpoint={})
            for model in ("midpoint","learned"):
                near,maximum=neighborhood(kept[model],events,ships)
                hits,_,diag=diagnose(events,kept[model])
                tally=metrics(Counter(diag["benchmark_categories"]),len(ships),area,1.)
                assert len(hits)==tally["tp"]
                record["chart_positions"][model]=dict(before_water=len(geo),within_searchable_sea=len(kept[model]),
                    references_with_position_within_200m=len(near),maximum_one_to_one_before_dedup=maximum,
                    operating_point=tally)
            for stage in ("all_emitted","best_budget","first80"):
                detected={}
                for m in ("rd","focused"):
                    threshold=anchor["thresholds"][m].get(stage)
                    if threshold is None and stage!="all_emitted":
                        continue
                    pool=[c for c in kept[m] if stage=="all_emitted" or c[0]>=threshold]
                    hits,_,diag=diagnose(events,pool)
                    old=anchor["days"][day][coast]["domains"][m]
                    expected=old["lowest_emitted"] if stage=="all_emitted" else old["at_july06_locked_cut"][stage]
                    assert len(hits)==expected["tp"] and Counter(diag["benchmark_categories"])==Counter(expected["breakdown"])
                    detected[m]=hits
                groups=dict(detected)
                if set(detected)=={"rd","focused"}:
                    a,b=detected["rd"],detected["focused"]
                    groups.update(both=a&b,rd_only=a-b,focused_only=b-a,neither=ships-(a|b))
                record["model_hits_near_midpoint"][stage]={k:dict(all_chart_centers=distance_summary(s,events,all_center_tree),
                    valid_sea_centers=distance_summary(s,events,sea_center_tree)) for k,s in groups.items()}
            record["all_ships_near_midpoint"]={k:distance_summary(ships,events,t) for k,t in
                (("all_chart_centers",all_center_tree),("valid_sea_centers",sea_center_tree))}
            result[coast]=record
        out[day]=result
    save(OUT/"result.json",dict(scope="within supplied public crop rosters only",pixel_arrays_opened_by_control=0,
        score=1.,threshold=1.,threshold_selection="none, all ties always included",final_confirmations="unscored",days=out))
    print(training["eligible_chart_event_positions"],training["distinct_scene_events"],xy)
    for day,res in out.items():
        for coast in ("ne","gshhg"):
            print(day,coast,[(k,v["operating_point"]["tp"],v["operating_point"]["fp"]) for k,v in res[coast]["chart_positions"].items()])


if __name__=="__main__":
    main()
