"""Reference-first, geographically paired polarimetric observations on historical civil data."""
from collections import Counter,defaultdict
import argparse
import os
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT", str(HERE.parent)))
sys.path[:0]=[str(ROOT/"dense_later_replay"),str(ROOT)]
from grid import common,scan,inverse_bilinear,ChipGeometry
from build_source_event_map import collapse

DAYS=("20200824","20200910")
TYPES=("external","remaining")
RAD=12
ax=np.arange(-RAD,RAD+1)
rr,cc=np.meshgrid(ax,ax,indexing="ij")
dist=np.hypot(rr,cc)*20
CORE=dist<=80
RING=(dist>=120)&(dist<=240)


def read(p):
    return json.loads(p.read_bytes())


def missing(f):
    try:
        value=float(f)
        return value if np.isfinite(value) and value>0 else None
    except (TypeError,ValueError):
        return None


def metadata(rows):
    group,_=collapse(rows)
    boxes=defaultdict(set)
    lengths=[]
    for r in rows:
        try:
            t,l,b,rt=[float(r[k]) for k in ("top","left","bottom","right")]
            # The source SLC chart uses top > bottom. Use physical extent along either pixel axis.
            if np.isfinite([t,l,b,rt]).all() and 0<=min(t,l,b,rt) and b!=t and rt!=l:
                boxes[r["swath_index"]].add(float(np.sqrt(abs(b-t)*abs(rt-l))))
        except (TypeError,ValueError):
            pass
        length=missing(r.get("vessel_length_m"))
        if length is not None:
            lengths.append(length)
    conf=group["confidence"] or "missing"
    vessel=group["is_vessel"]
    role="uncertain" if conf not in ("HIGH","MEDIUM") or vessel is None else ("ship" if vessel else "nonship")
    return dict(role=role,confidence=conf,source=group["source"] or "missing",
                source_class="unlabelled" if vessel is None else ("ship" if vessel else "nonship"),
                box=(float(np.median([np.median(sorted(v)) for v in boxes.values()])) if boxes else None),
                length_m=(float(np.median(lengths)) if lengths else None))


def load_rows(day,data):
    Affine=scan.geolibs()[0]
    folder,feature,water,sea,grid,_,fwd,inv=common(day)
    base=grid*Affine.scale(2)
    geo=data/"multidate_dense_control"
    sea_ext=shapely.from_wkb((geo/(day+"_subdomain.wkb")).read_bytes())
    domains={"external":sea_ext,"remaining":sea.difference(sea_ext)}
    for v in domains.values():
        shapely.prepare(v)
    original=defaultdict(list)
    with (folder/"source.csv").open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["SLC_product_identifier"]==feature["properties"]["product"]:
                original[row["detect_id"]].append(row)
    src=data/"dense_later_replay"/day
    blocks={}
    for name in read(src/"grid.json")["files"]:
        with np.load(src/name) as z:
            r,c,h,w=z["core"]
            blocks[name[:-4]]=z["domain"][r:r+h,c:c+w]
    refs=[]
    expected=read(ROOT/"multidate_dense_control"/("scores_"+day+".json"))["scopes"]
    with np.load(geo/(day+"_domain.npz")) as ex:
        external={k:ex[k] for k in ex}
    for item,rows in sorted(original.items()):
        src_row=rows[0]
        lon,lat=float(src_row["detect_lon"]),float(src_row["detect_lat"])
        if not water.covers(Point(lon,lat)):
            continue
        x,y=fwd.transform(lon,lat)
        col,row=np.floor((~base)*(x,y)).astype(int)
        r,c=row//512*512,col//512*512
        key=f"{r}_{c}"
        within=key in blocks and 0<=row-r<blocks[key].shape[0] and 0<=col-c<blocks[key].shape[1]
        if not within or not blocks[key][row-r,col-c]:
            continue
        scope="external" if external[key][row-r,col-c] else "remaining"
        record=dict(**metadata(rows),scope=scope,x=x,y=y,row=row,col=col)
        sub=np.arange(-RAD*2,(RAD+1)*2)
        iy,ix=np.meshgrid(row*2+sub,col*2+sub,indexing="ij")
        xx,yy=grid*(ix+.5,iy+.5)
        record.update(lonlat=inv.transform(xx,yy),water=shapely.intersects_xy(domains[scope],xx,yy),
            margin=np.zeros(xx.shape),amp=np.zeros((2,*xx.shape)))
        refs.append(record)
    for scope in ("external_supported","full_supported"):
        scores=Counter(v["role"] for v in refs if scope=="full_supported" or v["scope"]=="external")
        assert scores==expected[scope]["roles"],(scores,expected[scope])
    return folder,refs,expected,fwd


def measure(day,data):
    folder,rows,expected,fwd=load_rows(day,data)
    centers=np.array([[v["x"],v["y"]] for v in rows])
    tree=cKDTree(centers)
    roster=sorted(read(folder/"selection.json")["chart_ids"],key=int)
    sizes=read(folder/"native_shapes.json")
    vv=ROOT/"later_polar_transfer/private"/day/"vv"
    visited=checked=0
    largest=0.
    for k in roster:
        xml=ET.parse(folder/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot()
        vh_geo=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",sizes[k])
        x,y=fwd.transform(vh_geo.longitudes,vh_geo.latitudes)
        bounds=np.c_[x,y]
        mid=bounds.mean(0)
        radius=np.linalg.norm(bounds-mid,axis=1).max()+550
        idx=tree.query_ball_point(mid,radius)
        if not idx:
            continue
        vv_geo=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/vv_safe",sizes[k])
        imgs=[np.load(path/(k+".npy"),allow_pickle=False) for path in (folder/"images",vv)]
        assert all(a.shape==(512,512) and np.isfinite(a).all() and (a>=0).all() for a in imgs)
        visited+=1
        nr,nc=np.indices((512,512))
        valid=(imgs[0]>0)&(imgs[1]>0)
        for sensor in (vh_geo,vv_geo):
            valid &= sensor.valid(sensor.pulse(nr),nc)
        for i in idx:
            record=rows[i]
            lon,lat=record["lonlat"]
            ay,ax=inverse_bilinear(vh_geo,lat,lon)
            a,b=np.clip(ay.astype(int),0,510),np.clip(ax.astype(int),0,510)
            ok=(ax>=0)&(ay>=0)&(ax<511)&(ay<511)&valid[a,b]&valid[a+1,b]&valid[a,b+1]&valid[a+1,b+1]
            margin=1+np.floor(64*np.minimum.reduce([ay,ax,511-ay,511-ax]))
            take=ok & record["water"] & (margin>record["margin"])
            if not take.any():
                continue
            record["margin"][take]=margin[take]
            for j,img in enumerate(imgs):
                measured=map_coordinates(img,(ay[take],ax[take]),order=1,prefilter=False)
                record["amp"][j,take]=measured
                yq,xq=ay[take][::83],ax[take][::83]
                ia,ib=yq.astype(int),xq.astype(int)
                dy,dx=yq-ia,xq-ib
                independent=((1-dy)*((1-dx)*img[ia,ib]+dx*img[ia,ib+1])+
                             dy*((1-dx)*img[ia+1,ib]+dx*img[ia+1,ib+1]))
                largest=max(largest,float(np.max(np.abs(measured[::83]/independent-1))))
                checked+=len(independent)
    for v in rows:
        size=2*RAD+1
        mask=(v.pop("margin")>0).reshape(size,2,size,2).all((1,3))
        values=v.pop("amp")**2
        power=values.reshape(2,size,2,size,2).mean((2,4))
        v.pop("water");v.pop("lonlat")
        v["status"]="measured"
        if not mask[RAD,RAD]:
            v["status"]="missing_centre"
        elif (mask&CORE).sum()<.9*CORE.sum():
            v["status"]="incomplete_core"
        elif (mask&RING).sum()<.9*RING.sum():
            v["status"]="incomplete_ring"
        else:
            core=power[:,mask&CORE]
            background=np.median(power[:,mask&RING],axis=1)
            v["vh"],v["vv"]=10*np.log10(np.quantile(core,.95,axis=1)/background)
            v["apparent"]=np.sqrt(1+np.sum(core[0]>background[0]*10**.6))
    assert largest<1e-6 and checked>0
    return rows,expected,dict(registered=len(roster),within_ref_query=visited,
        independent_bilinear_checks=checked,max_relative_bilinear_error=largest)


def equivalent_ratio(a,b):
    return max(a,b)/min(a,b) if a and b else np.inf


def match(rows,kind):
    ships=[p for p in rows if p["role"]=="ship" and p["status"]=="measured"]
    sites=[p for p in rows if p["role"]=="nonship" and p["status"]=="measured"]
    candidates=np.full((len(ships),len(sites)),np.inf)
    caliper=.5 if kind=="tight_vh" else 1.
    for i,a in enumerate(ships):
        for j,b in enumerate(sites):
            diff=abs(a["vh"]-b["vh"])
            if diff>caliper:continue
            if kind=="same_conf" and a["confidence"]!=b["confidence"]:continue
            if kind=="posthoc_local_20km" and np.hypot(a["x"]-b["x"],a["y"]-b["y"])>20000:continue
            if kind in ("box","apparent") and equivalent_ratio(a[kind],b[kind])>1.5:continue
            candidates[i,j]=diff
    price=(len(ships)+len(sites)+1)*2.
    cost=np.where(np.isfinite(candidates),candidates,3*price)
    priced=np.column_stack([cost,np.full((len(ships),len(ships)),price)])
    i,j=linear_sum_assignment(priced)
    pairs=[(ships[a],sites[b]) for a,b in zip(i,j) if b<len(sites)]
    graph=csr_matrix(np.isfinite(candidates))
    max_n=int((maximum_bipartite_matching(graph,perm_type="column")>=0).sum()) if graph.shape[0] and graph.shape[1] else 0
    assert max_n==len(pairs) and all(abs(p["vh"]-q["vh"])<=caliper for p,q in pairs)
    return pairs,dict(ships_with_any_candidate=int(np.isfinite(candidates).any(1).sum()),
        nonships_with_any_candidate=int(np.isfinite(candidates).any(0).sum()),compatible_pairs=int(np.isfinite(candidates).sum()),
        max_without_reuse=len(pairs))


def quant(vals):
    return np.round(np.quantile(vals,[.25,.5,.75]),4).tolist() if len(vals) else None


def stats(pairs):
    a,b=zip(*pairs) if pairs else ([],[])
    vh=np.array([p["vh"]-q["vh"] for p,q in pairs])
    vv=np.array([p["vv"]-q["vv"] for p,q in pairs])
    return dict(pairs=len(vh),vh_diff_quartiles=quant(vh),vh_abs_diff_median=float(np.median(abs(vh))) if len(vh) else None,
        vv_diff_quartiles=quant(vv),vv_minus_vh_diff_quartiles=quant(vv-vh),vv_ship_greater=int((vv>0).sum()),
        vv_ties=int((vv==0).sum()),residual_ship_greater=int((vv>vh).sum()),distance_km_quartiles=quant(
        [np.hypot(p["x"]-q["x"],p["y"]-q["y"])/1000 for p,q in pairs]),
        ship_confidence=dict(Counter(p["confidence"] for p in a)),nonship_confidence=dict(Counter(p["confidence"] for p in b)),
        matched_metric_length_fields=[sum(p["length_m"] is not None for p in source) for source in (a,b)],
        matched_ship_known_length_m_quartiles=quant([p["length_m"] for p in a if p["length_m"] is not None]),
        matched_author_size_ratio_quartiles=quant([equivalent_ratio(p["box"],q["box"]) for p,q in pairs if p["box"] and q["box"]]))


def report_refs(rows):
    out={}
    for role in ("ship","nonship","uncertain"):
        group=[p for p in rows if p["role"]==role]
        usable=[p for p in group if p["status"]=="measured"]
        out[role]=dict(count=len(group),measure_status=dict(Counter(p["status"] for p in group)),
            confidence=dict(Counter(p["confidence"] for p in group)),source=dict(Counter(p["source"] for p in group)),
            source_identity=dict(Counter(p["source_class"] for p in group)),with_author_box=sum(p["box"] is not None for p in group),
            reported_vessel_length=sum(p["length_m"] is not None for p in group),
            known_length_m_quartiles=quant([p["length_m"] for p in group if p["length_m"] is not None]),
            author_box_side_quartiles=quant([p["box"] for p in usable if p["box"]]),
            vh_contrast_quartiles=quant([p["vh"] for p in usable]),vv_contrast_quartiles=quant([p["vv"] for p in usable]))
    return out


def unmatched_order(rows):
    ships=[p for p in rows if p["role"]=="ship" and p["status"]=="measured"]
    nonships=[p for p in rows if p["role"]=="nonship" and p["status"]=="measured"]
    out={}
    if not ships or not nonships:return out
    for field in ("vh","vv","box","apparent"):
        diff=np.array([p[field]-q[field] for p in ships for q in nonships if p[field] is not None and q[field] is not None])
        if len(diff):
            out[field]=dict(probability_ship_higher_with_half_ties=float(np.mean((diff>0)+.5*(diff==0))),
                            smallest_absolute_pair_difference=float(np.abs(diff).min()))
    return out


def main(data):
    pooled=defaultdict(list)
    results={}
    kinds=("vh","tight_vh","box","apparent","same_conf","posthoc_local_20km")
    for day in DAYS:
        rows,expected,charts=measure(day,data)
        item={}
        for scope in TYPES:
            selected=[v for v in rows if v["scope"]==scope]
            sets={}
            for k in kinds:
                paired,matching_capacity=match(selected,k)
                pooled[(scope,k)].extend(paired)
                sets[k]=stats(paired)
                sets[k].update(matching_capacity)
            item[scope]=dict(references=report_refs(selected),matching=sets,all_measured_unmatched_order=unmatched_order(selected))
        results[day]=dict(domains=item,earlier_registered_scope_areas_and_counts=expected,measured_charts=charts)
    out=dict(dates=results,pooled={s:{k:stats(pooled[s,k]) for k in kinds} for s in TYPES},
         cell_m=20,subcell_m=10,formal_confirmation="unscored",no_detector_proposals_or_training=True)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
