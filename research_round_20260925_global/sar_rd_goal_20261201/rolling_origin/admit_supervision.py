"""Build supervised image and deduplicated proposal training rosters only after acquisition admission."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


def known_box(obj):
    b=obj.find("BoundingBox")
    try:
        coords=np.array([float(b.findtext(k)) for k in ("Left","Top","Right","Bottom")])
    except (TypeError,ValueError,AttributeError):
        return None
    xyxy=np.clip(coords-[1,1,0,0],0,512)
    return xyxy.tolist() if np.isfinite(xyxy).all() and np.all(xyxy[2:]>xyxy[:2]) else None


def xyz(values):
    coords=np.deg2rad(np.asarray(values))
    lat,lon=coords.T
    return 6371008.8*np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=1)


def clusters(events):
    if not events:
        return {"distinct_source_events":0,"connected_sites_within_200m":0}
    entries=list(events.items())
    pts=xyz([v for _,v in entries])
    parent=list(range(len(pts)))
    def group(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,j in cKDTree(pts).query_pairs(200):
        a,b=group(i),group(j)
        if a!=b:
            parent[b]=a
    sites=defaultdict(set)
    for i,((scene,_),_) in enumerate(entries):
        sites[group(i)].add(scene)
    return dict(distinct_source_events=len(entries),connected_sites_within_200m=len(sites),
                connected_sites_observed_in_multiple_acquisitions=sum(len(v)>1 for v in sites.values()))


def compare_earlier_pool(earlier_path,current):
    earlier={}
    for record in read(earlier_path):
        nodes=ET.parse(record["xml"]).findall(".//List_of_ships/Ship")
        for node,annotation in zip(nodes,record["objects"]):
            if annotation["role"]=="nonship":
                c=node.find("Centroid_Position")
                earlier[record["scene"],annotation["event"]]=(float(c.findtext("Latitude")),float(c.findtext("Longitude")))
    tree=cKDTree(xyz(list(earlier.values())))
    keys=list(current)
    distance,_=tree.query(xyz([current[k] for k in keys]))
    far={k:current[k] for k,d in zip(keys,distance) if d>200}
    return dict(previous_nonship_locations=clusters(earlier),shared_source_events=len(set(earlier)&set(current)),
                current_detects_beyond_200m_of_every_earlier_nonship=clusters(far),
                beyond_200m_count_per_acquisition=dict(Counter(k[0] for k in far)))


def run(a):
    root=a.study.resolve()
    manifest=read(a.manifest)
    products=set(manifest["accepted"])
    scene_by_id=manifest["chart_to_product"]
    sources=read(root/"engineering_local/train_val_event_map.json")["events_by_product"]
    sources={s:sources[s] for s in products}
    all_images={p.stem.split("_")[3]:p for p in (root/"slc_local/train").glob("*_SLC_VH.tiff")}
    if len(all_images)!=647:
        raise ValueError("Unexpected focused supervision pool")
    base=[]
    records=[]
    used=set()
    base_nonship={}
    rerank_nonship={}
    by_scene=defaultdict(Counter)
    for k in sorted(set(all_images)&set(scene_by_id),key=int):
        scene=scene_by_id[k]
        xml_path=root/"intake_local/full_labels/train"/("DB_OPENSAR_VD_"+k+".xml")
        xml=ET.parse(xml_path).getroot()
        if xml.findtext("SARData/SARProduct")!=scene:
            raise ValueError("Unexpected source product")
        objects, positives, ignores, nonships=[],[],[],{}
        stats=by_scene[scene]
        for s in xml.findall(".//List_of_ships/Ship"):
            pos=s.find("Centroid_Position")
            lat,lon=float(pos.findtext("Latitude")),float(pos.findtext("Longitude"))
            source=sources[scene][f"{lat:.7f},{lon:.7f}"]
            role="unknown"
            if source["confidence"] in ("HIGH","MEDIUM") and source["is_vessel"] is not None:
                role="ship" if source["is_vessel"] else "nonship"
            box=known_box(s)
            event=(scene,source["detect_id"])
            objects.append(dict(event=event[1],role=role,confidence=source["confidence"],box=box))
            stats["base_"+role+"_observations"]+=1
            if role=="nonship":
                nonships[event]=(lat,lon)
                base_nonship[event]=(lat,lon)
            elif role=="ship" and box is not None:
                positives.append(box)
            else:
                ignore=box
                if ignore is None:
                    x,y=float(pos.findtext("Scene_Sample"))-1,float(pos.findtext("Scene_Line"))-1
                    coords=np.clip([x-8,y-8,x+9,y+9],0,512)
                    if not np.isfinite(coords).all():
                        raise ValueError("Unlocated uncertain/boxless foreground")
                    ignore=coords.tolist()
                if ignore[2]>ignore[0] and ignore[3]>ignore[1]:
                    ignores.append(ignore)
        pool="ship" if positives else "nonship" if nonships else None
        if pool is None:
            raise ValueError("A previously admitted focused chart has no positive or explicit negative")
        base.append(dict(id=k, scene=scene, group=pool, path=str(all_images[k]), positive=positives, ignore=ignores))
        stats["base_"+pool+"_charts"]+=1
        stats["base_positive_boxes"]+=len(positives)
        stats["base_ignored_regions"]+=len(ignores)
        if not objects or any(o["box"] is None for o in objects):
            stats["rerank_excluded_unlocated"]+=1
            continue
        events={(scene,o["event"]) for o in objects}
        if len(events)!=len(objects) or events&used:
            stats["rerank_excluded_repeated_reference"]+=1
            continue
        used.update(events)
        rerank_nonship.update(nonships)
        records.append(dict(id=k,scene=scene,xml=str(xml_path),group=pool,objects=objects))
        stats["rerank_"+pool+"_charts"]+=1
        for o in objects:
            stats["rerank_"+o["role"]+"_objects"]+=1
    if set(by_scene)!=products or not records:
        raise ValueError("A geometry-selected product has no usable source charts")
    if a.verify_existing:
        if read(a.out/"base_records.json") != base or read(a.out/"train_records.json") != records:
            raise ValueError("Independent replay changed a frozen membership")
    else:
        write(a.out/"base_records.json",base)
        write(a.out/"train_records.json",records)
    total=sum(by_scene.values(),Counter())
    summary=dict(base_charts=len(base),rerank_charts=len(records),by_product=by_scene,counts=total,
                 base_nonship_locations=clusters(base_nonship),rerank_nonship_locations=clusters(rerank_nonship),
                 post_admission_comparison=compare_earlier_pool(root/"early_dual_inputs/private/train_records.json",rerank_nonship))
    write(a.summary,summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="by_product"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","manifest","out","summary"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--verify-existing",action="store_true")
    run(p.parse_args())
