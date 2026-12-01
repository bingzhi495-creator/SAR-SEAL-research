"""Audit event-level roles against focused pixel boxes on the 37 admitted training images."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"foundation_rerank"))
from rerank import training_targets, xyz

GEO_ROLES = ("ship","duplicate","nonship","background","ignore")
LABEL_ROLES = ("ship","nonship","unknown")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def pixel_metrics(pred, gt):
    width = np.maximum(np.minimum(pred[:,None,2:],gt[None,:,2:]) -
                       np.maximum(pred[:,None,:2],gt[None,:,:2]), 0)
    overlap = np.prod(width, axis=2)
    areas = np.prod(pred[:,2:]-pred[:,:2],axis=1)[:,None] + np.prod(gt[:,2:]-gt[:,:2],axis=1)[None,:]
    iou = overlap / (areas - overlap)
    centers = (pred[:,2:]+pred[:,:2])/2
    inside = np.all((centers[:,None,:]>=gt[None,:,:2]) & (centers[:,None,:]<gt[None,:,2:]), axis=2)
    return iou, inside


def assignments(root, pred, ranks, categories):
    objs = root.findall(".//List_of_ships/Ship")
    labels = xyz([float(s.findtext("Centroid_Position/Latitude")) for s in objs],
                 [float(s.findtext("Centroid_Position/Longitude")) for s in objs])
    corner = root.find("ProcessingData/Corner_Coord")
    u, v = (pred[:,0]+pred[:,2])/1022, (pred[:,1]+pred[:,3])/1022
    def interpolate(field):
        t = np.fromstring(corner.findtext(field), sep=" ")
        return (1-v)*((1-u)*t[0]+u*t[1]) + v*((1-u)*t[3]+u*t[2])
    loc = xyz(interpolate("Latitude"),interpolate("Longitude"))
    dist = np.linalg.norm(loc[:,None,:]-labels[None,:,:], axis=2)
    rows = [("background",None)]*len(pred)
    used = set()
    for j in np.argsort(-ranks,kind="stable"):
        near = [i for i in np.argsort(dist[j]) if dist[j,i] <= 200]
        available = next((i for i in near if categories[i]=="ship" and i not in used),None)
        if available is not None:
            used.add(available)
            rows[j] = ("ship",available)
        else:
            for name, source in (("duplicate","ship"),("ignore","unknown"),("nonship","nonship")):
                nearest = next((i for i in near if categories[i] == source),None)
                if nearest is not None:
                    rows[j] = (name,nearest)
                    break
    return rows


def aggregate(rows):
    result = {"candidates":len(rows), "charts":len({r["chart"] for r in rows})}
    for name in LABEL_ROLES:
        values = np.array([r[name]["max"] for r in rows])
        item = {"charts_with_reference_among_these_candidates": len({r["chart"] for r in rows if r[name]["present"]}),
                "candidates_on_charts_with_reference":sum(r[name]["present"] for r in rows),
                "max_iou_q25_median_q75":np.quantile(values,[.25,.5,.75]).tolist() if len(rows) else None}
        for measure in ("overlap_0.3","overlap_0.5","center_in_box"):
            hits = [r for r in rows if r[name][measure]]
            associated = {event for r in hits for event in r[name][measure]}
            item[measure] = {"candidates":len(hits),"charts":len({r["chart"] for r in hits}),
                             "distinct_reference_objects":len(associated)}
        result[name] = item
    return result


def run(args):
    records, preds = read(args.records), read(args.boxes)
    if len(records) != 37 or len(preds)!=37 or {r["id"] for r in records} != set(preds):
        raise ValueError("The audit requires only the fixed early training cohort")
    original = training_targets(records,preds)
    table = []
    by_event = defaultdict(lambda:{"primary":None,"duplicates":[]})
    gt_counts = Counter()
    for record in records:
        k = record["id"]
        gt_objs = record["objects"]
        root = ET.parse(record["xml"]).getroot()
        categories = [obj["role"] for obj in gt_objs]
        if any(cat not in LABEL_ROLES for cat in categories) or any(obj["box"] is None for obj in gt_objs):
            raise ValueError("Unexpected category or unlocated pixel label")
        boxes = np.array([obj["box"] for obj in gt_objs],dtype=float)
        xml_rows = root.findall(".//List_of_ships/Ship")
        if len(xml_rows)!=len(boxes):
            raise ValueError("Original XML object order differs")
        for i, node in enumerate(xml_rows):
            b = node.find("BoundingBox")
            original_box = np.clip(np.array([float(b.findtext(f)) for f in ("Left","Top","Right","Bottom")])-
                                   [1,1,0,0],0,512)
            if not np.array_equal(boxes[i],original_box):
                raise ValueError("Stored focused box differs from published XML")
        gt_counts.update(categories)
        chart_pred = np.asarray(preds[k]["boxes"],float).reshape(-1,4)
        scores = np.asarray(preds[k]["scores"],float)
        if np.any(boxes[:,2:]<=boxes[:,:2]) or np.any(chart_pred[:,2:]<=chart_pred[:,:2]):
            raise ValueError("Degenerate boxes")
        iou, centers = pixel_metrics(chart_pred,boxes)
        assigned = assignments(root,chart_pred,scores,categories)
        if [role for role,_ in assigned] != original[k]:
            raise ValueError("Independent geographic assignments disagree with original training labels")
        for i,(geo,match) in enumerate(assigned):
            row = {"role":geo,"chart":k,"product":record["scene"]}
            for role in LABEL_ROLES:
                ref = [j for j, r in enumerate(categories) if r==role]
                def events(indices):
                    return [gt_objs[j]["event"] for j in indices]
                row[role] = {"present":bool(ref),"max":float(max((iou[i,j] for j in ref),default=0)),
                             "overlap_0.3":events(j for j in ref if iou[i,j]>=.3),
                             "overlap_0.5":events(j for j in ref if iou[i,j]>=.5),
                             "center_in_box":events(j for j in ref if centers[i,j])}
            if geo in ("ship","duplicate"):
                obj = by_event[(record["scene"],gt_objs[match]["event"])]
                if geo=="ship":
                    if obj["primary"] is not None:
                        raise ValueError("Repeated first hit for a deduplicated source event")
                    obj["primary"]=float(iou[i,match])
                else:
                    obj["duplicates"].append(float(iou[i,match]))
            table.append(row)
    if len(table)!=1132:
        raise ValueError("Incomplete blind proposals")
    events = list(by_event.values())
    if any(r["primary"] is None for r in events):
        raise ValueError("A duplicate lacks its prior ship hit")
    comparison = {f"threshold_{t:.1f}":sum(r["primary"]<t and max(r["duplicates"],default=0)>=t for r in events)
                  for t in (.3,.5)}
    comparison.update(geo_hit_ships=len(events), with_duplicates=sum(bool(r["duplicates"]) for r in events),
                      duplicate_iou_strictly_greater=sum(max(r["duplicates"],default=-1)>r["primary"] for r in events))
    roles={name:aggregate([r for r in table if r["role"]==name]) for name in GEO_ROLES}
    out=dict(split="earlier training only",charts=len(records),candidates=len(table),source_pixel_boxes=dict(gt_counts),
             analytic_convention="maximum IoU across same-chip annotated boxes of each role; half-open point inclusion",
             geographic_assignment_reproduced_for_all_candidates=True,by_geographic_role=roles,
             duplicate_plus_weak_background=aggregate([r for r in table if r["role"] in ("duplicate","background")]),
             primary_vs_duplicate_same_reference=comparison)
    args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("Objects",gt_counts,"Roles",{k:v["candidates"] for k,v in roles.items()},"Pair-wise",comparison,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("records","boxes","out"):
        p.add_argument("--"+f,type=Path,required=True)
    run(p.parse_args())
