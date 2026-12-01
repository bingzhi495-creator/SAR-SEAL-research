"""Match aligned VH and VV detections without reading reference labels or geolocation."""
import sys
import numpy as np
from run import LOCAL, OUT, DATES, read, write


def combine(a, b):
    x=np.asarray(a["boxes"]).reshape(-1,4)
    y=np.asarray(b["boxes"]).reshape(-1,4)
    intersection=np.maximum(0,np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])).prod(axis=-1)
    union=(x[:,2:]-x[:,:2]).prod(axis=-1)[:,None]+(y[:,2:]-y[:,:2]).prod(axis=-1)[None,:]-intersection
    iou=np.divide(intersection,union,out=np.zeros_like(intersection,dtype=float),where=union>0)
    pairs=sorted(zip(*np.where(iou>=.30)),key=lambda ij:(-iou[ij],*ij))
    used_x,used_y=set(),set()
    boxes,scores=[],[]
    for i,j in pairs:
        if i in used_x or j in used_y:
            continue
        used_x.add(i)
        used_y.add(j)
        boxes.append(((x[i]+y[j])*.5).tolist())
        scores.append((a["scores"][i]+b["scores"][j])*.5)
    count=len(boxes)
    for v,used in ((a,used_x),(b,used_y)):
        for i in range(len(v["scores"])):
            if i not in used:
                boxes.append(v["boxes"][i])
                scores.append(v["scores"][i]*.5)
    assert len(boxes)==len(x)+len(y)-count
    return dict(boxes=boxes,scores=scores),count


def replay(split):
    from equal_budget_flights.score import geometry, mark, fixed, curve
    from paired_detector.frontier import summarize
    date=DATES[split]
    one,two=[read(LOCAL/m/(date+".json")) for m in ("vh","vv")]
    if set(one)!=set(two):
        raise ValueError("Mismatched chart roster")
    out={}
    total=0
    for k in sorted(one):
        out[k],n=combine(one[k],two[k])
        total+=n
    p=LOCAL/"paired"/(date+".json")
    write(p,out,compact=True)
    locks_file=OUT/"pair_thresholds.json"
    locks={} if split=="calibrate" else read(locks_file)
    report=dict(charts=len(out),pairs=total,emitted=sum(len(v["scores"]) for v in out.values()),by_coast={})
    for coast in ("ne","gshhg"):
        marks,n,area=mark(date,p,geometry(date,coast))
        if split=="calibrate" and coast=="ne":
            points=curve(marks,n,area)
            feasible=[v for v in points if v["precision"] is not None and v["precision"]>=.9 and v["fp_per_1000_km2"]<=1]
            picks={k:next((v for v in points if v["recall"]>=r),None) for k,r in (("coverage",.8),("half",.5))}
            picks["strict"]=max(feasible,key=lambda v:(v["recall"],v["threshold"]),default=None)
            locks={k:v["threshold"] if v else None for k,v in picks.items()}
            write(locks_file,locks)
        report["by_coast"][coast]=dict(reference_ships=n,area_km2=area,
            all_candidate_tp=sum(k=="tp" for _,k in marks),ap=summarize(marks,n,area)["interpolated_ap"],
            workpoints={k:fixed(marks,n,area,t) for k,t in locks.items()})
    write(OUT/(date+"_pair.json"),report)


if __name__=="__main__":
    replay(sys.argv[1])
