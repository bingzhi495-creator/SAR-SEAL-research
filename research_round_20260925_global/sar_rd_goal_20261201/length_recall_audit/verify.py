"""Independently reconcile author lengths, shared reference events, threshold ties, and missing-data bounds."""
from collections import defaultdict,Counter
import argparse,csv,json,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import Point

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_PUBLIC_RESEARCH_ROOT",HERE.parent))
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common,scan
SOURCE=("position_double_equal","random_double_equal")
PREFIX=("focused_initialization","random_initialization")
BINS=("under_50","50_to_under_100","100_and_up","unknown")

def get(p):
    return json.loads(p.read_bytes())

def cart(lon,lat):
    a,b=np.radians(lon),np.radians(lat)
    return np.stack((np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)),axis=-1)*6371008.8

def reference(day,data):
    aff=scan.geolibs()[0]
    folder,feat,sea,_,grid,_,forward,inverse=common(day)
    base=grid*aff.scale(2)
    masks={}
    cache=data/"dense_later_replay"/day
    for name in get(cache/"grid.json")["files"]:
        with np.load(cache/name) as tile:
            r,c,h,w=tile["core"]
            masks[tuple(map(int,name[:-4].split("_")))]=tile["domain"][r:r+h,c:c+w]
    with (folder/"source.csv").open(encoding="utf-8-sig",newline="") as stream:
        grouped=defaultdict(list)
        for row in csv.DictReader(stream):
            if row["SLC_product_identifier"]==feat["properties"]["product"]:
                grouped[row["detect_id"]].append(row)
    allrows=[]
    for ident,records in grouped.items():
        pos={(float(r["detect_lon"]),float(r["detect_lat"])) for r in records}
        assert len(pos)==1
        lon,lat=next(iter(pos))
        if not sea.covers(Point(lon,lat)):continue
        cls={r["is_vessel"].strip().lower() for r in records}
        conf={r["confidence"].upper().strip() for r in records}
        src={r["source"].strip() for r in records}
        num={float(r["vessel_length_m"]) for r in records if r["vessel_length_m"].strip()}
        num={v for v in num if v>0 and np.isfinite(v)}
        assert len(num)<=1
        length=next(iter(num),None)
        cat=BINS[np.searchsorted([50.,100.],length,side="right")] if length is not None else "unknown"
        role="uncertain"
        if conf in ({"HIGH"},{"MEDIUM"}) and cls in ({"true"},{"false"}):
            role="ship" if cls=={"true"} else "nonship"
        col,row=np.floor((~base)*forward.transform(lon,lat)).astype(int)
        key=(row//512*512,col//512*512)
        mask=masks.get(key)
        i,j=row-key[0],col-key[1]
        supported=mask is not None and 0<=i<mask.shape[0] and 0<=j<mask.shape[1] and mask[i,j]
        if role=="ship":assert len(src)==1
        allrows.append((day+"/"+ident,cart(lon,lat),role,cat,next(iter(conf)) if len(conf)==1 else None,
                        next(iter(src)) if len(src)==1 else None,supported))
    return allrows,base,inverse

def assignments(arr,refs,aff,inv,limit):
    assert np.all(arr[1:,0]<=arr[:-1,0])
    arr=arr[arr[:,0]>=limit]
    lon,lat=inv.transform(*(aff*(arr[:,2]+.5,arr[:,1]+.5)))
    points=cart(lon,lat); refpos=np.stack([x[1] for x in refs])
    kinds=np.array([x[2] for x in refs])
    matched={}
    rows=[]
    for start in range(0,len(points),128):
        for j,d in enumerate(cdist(points[start:start+128],refpos)):
            score=arr[start+j,0]
            idx=np.flatnonzero(d<=200)
            idx=idx[np.argsort(d[idx],kind="stable")]
            ships=[refs[i][0] for i in idx if kinds[i]=="ship"]
            chosen=next((s for s in ships if s not in matched),None)
            if chosen is not None:
                role="tp";matched[chosen]=score
            elif ships:role="duplicate"
            elif (kinds[idx]=="uncertain").any():role="ignored"
            elif len(idx):role="explicit_nonship"
            else:role="unmatched"
            rows.append((score,role))
    return matched,rows

def verify_table(events,table):
    count_checks=bound_checks=0
    for group,record in table.items():
        keep=[v for v in events if group=="all" or v[0]==group]
        n=len(keep)
        mask=Counter((a,b) for _,a,b in keep)
        assert record["events"]==n
        for bit,key in [((1,1),"both"),((1,0),"focused_initialization_only"),((0,1),"random_initialization_only"),((0,0),"neither")]:
            assert record[key]==mask[bit]
        for j,name in enumerate(PREFIX):
            hits=sum(v[j+1] for v in keep)
            assert hits==record[name+"_hits"] and n-hits==record[name+"_misses"]
            assert record[name+"_recall"]==(hits/n if n else None)
            if group in BINS[:3]:
                unknown=[v[j+1] for v in events if v[0]=="unknown"]
                # Exhaust all counts of missing hits and misses that can belong to this bin.
                ratios=[(hits+h)/(n+h+m) for h in range(sum(unknown)+1)
                        for m in range(len(unknown)-sum(unknown)+1) if n+h+m]
                assert record[name+"_bounds_with_unknown_lengths_given_nonempty_class"]==([min(ratios),max(ratios)] if ratios else None)
                bound_checks+=1
        count_checks+=1
    return count_checks,bound_checks

def main(data):
    saved=get(HERE/"results.json"); tests=[0,0]
    cut=saved["locked_and_diagnostic_thresholds"]
    locks=get(ROOT/"multidate_dense_control/thresholds_equal.json")["locks"]
    mem=defaultdict(list);total_coverage=Counter();all_hits=Counter();strict_above=Counter()
    area=0.;checked=0;ledgers=defaultdict(Counter)
    for day,date in saved["dates"].items():
        allrefs,aff,inv=reference(day,data)
        refs=[x for x in allrefs if x[-1]]
        ships={x[0]:x[3] for x in refs if x[2]=="ship"}
        area+=date["area_km2"]
        assert date["area_km2"]==get(data/"dense_later_replay"/day/"grid.json")["area_km2"]
        for scope,d in [("nominal",allrefs),("supported",refs)]:
            coverage=Counter((x[3],x[4],x[5]) for x in d if x[2]=="ship")
            published={(v["length_group"],v["confidence"],v["source"]):v["count"] for v in date["reference_counts"][scope]}
            assert coverage==published
            if scope=="supported":total_coverage.update(coverage)
        with np.load(data/"multidate_dense_control"/(day+"_equal.npz")) as npz:
            match={k:assignments(npz[k],refs,aff,inv,min(t for t in cut[k].values() if t is not None)) for k in SOURCE}
        for mode,work in date["workpoints"].items():
            hit=[]
            for k in SOURCE:
                t=cut[k][mode]
                if mode!="posthoc_same_80":assert t==locks[k][mode]
                if t is None:
                    assert work["counts"][k] is None
                    continue
                matched,roles=match[k]
                hits={i for i,s in matched.items() if s>=t}
                assert hits.issubset(ships)
                if mode=="posthoc_same_80":
                    all_hits[k]+=len(hits)
                    strict_above[k]+=sum(bool(s>t) for s in matched.values())
                tally=Counter(role for score,role in roles if score>=t)
                assert tally==work["counts"][k] and tally["tp"]==len(hits)
                ledgers[mode,k].update(tally)
                hit.append(hits);checked+=1
            if not hit:
                assert work["by_length"] is None
                continue
            assert len(hit)==2
            rows=[(group,e in hit[0],e in hit[1]) for e,group in ships.items()]
            tests=np.add(tests,verify_table(rows,work["by_length"]))
            mem[mode].extend(rows)
    for mode,work in saved["pooled"].items():
        if mem[mode]:
            tests=np.add(tests,verify_table(mem[mode],work["by_length"]))
            for k in SOURCE:
                assert work["counts"][k]["breakdown"]==ledgers[mode,k]
        else:assert work["by_length"] is None
    assert all(strict_above[k]<132 and all_hits[k]==132 for k in SOURCE)
    unknown=sum(n for (b,c,s),n in total_coverage.items() if b=="unknown")
    manual_missing=total_coverage["unknown","MEDIUM","manual"]
    nominal_n=sum(v["count"] for d in saved["dates"].values() for v in d["reference_counts"]["nominal"])
    known_manual=sum(n for (b,c,s),n in total_coverage.items() if b!="unknown" and s=="manual")
    co=saved["pooled"]["posthoc_same_80"]["by_length"]["all"]
    out=dict(ship_events_inside=sum(total_coverage.values()),nominal_ship_events=nominal_n,
        supports_area_km2=area,known_length=sum(total_coverage.values())-unknown,
        missing_length=unknown,missing_length_manual_medium=manual_missing,known_length_detection_source_manual=known_manual,
        date_model_operating_points_recounted=checked,date_and_pooled_length_rows_checked=int(tests[0]),
        exhaustive_missing_length_bounds_checked=int(tests[1]),independently_read_date_scoped_event_ids=True,
        posthoc_hits_per_model=dict(all_hits),hits_above_tied_score_groups=dict(strict_above),
        posthoc_shared=co["both"],focused_only=co["focused_initialization_only"],random_only=co["random_initialization_only"],neither=co["neither"],
        length_field="vessel_length_m",definition_url="https://huggingface.co/datasets/ConnorLuckettDSTG/SARFishSample/blob/main/README.md",
        field_definition="Vessel length in metres where AIS length is available. Detection source is a separate field.",
        bounds_scope="Sharp separately for each size class and model conditional on nonempty class; not simultaneous bounds across classes.")
    (HERE/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);main(p.parse_args().data)