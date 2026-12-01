"""Sample already-built common-coordinate maps at author events and pair without coherence scores."""
from collections import Counter,defaultdict
import argparse,csv,importlib.util,json,os,sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import Point
from blind import HERE,ROOT,DAYS,GRID,prepare_path,read,dump
sys.path[:0]=[str(ROOT/"dense_later_replay"),str(ROOT/"teacher_direct_rd"),str(ROOT/"ossdd_dense_detector"),str(ROOT)]
from grid import common,inverse_bilinear,ChipGeometry,scan
spec=importlib.util.spec_from_file_location("prior_reference_measures",HERE.parent/"polar_matched_reference"/"measure.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)

def refs(day,data):
    Affine=scan.geolibs()[0]
    if day=="20200724":
        _,folder,_,sea,props,grid,_,forward,_=scan.geometry(day)
        old=data/"ossdd_dense_detector"/day
    else:
        folder,feature,sea,_,grid,_,forward,_=common(day);props=feature["properties"]
        old=data/"dense_later_replay"/day
    base=grid*Affine.scale(2)
    masks={}
    for name in read(old/"grid.json")["files"]:
        with np.load(old/name) as a:
            r,c,h,w=a["core"];masks[name[:-4]]=a["domain"][r:r+h,c:c+w]
    external={}
    if day!="20200724":
        with np.load(data/"multidate_dense_control"/(day+"_domain.npz")) as a:
            external=dict(a)
    members=defaultdict(list)
    with (folder/"source.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["SLC_product_identifier"]==props["product"]:members[row["detect_id"]].append(row)
    rows=[]
    for key,group in sorted(members.items()):
        lon,lat=float(group[0]["detect_lon"]),float(group[0]["detect_lat"])
        if not sea.covers(Point(lon,lat)):continue
        x,y=forward.transform(lon,lat)
        c,r=np.floor((~base)*(x,y)).astype(int)
        rp,cp=r//512*512,c//512*512
        name=f"{rp}_{cp}"
        mask=masks.get(name)
        rr,cc=r-rp,c-cp
        if mask is None or rr>=mask.shape[0] or cc>=mask.shape[1] or not mask[rr,cc]:continue
        scope="july" if not external else ("isolated" if external[name][rr,cc] else "remainder")
        rows.append(dict(**prior.metadata(group),scope=scope,lon=lon,lat=lat,x=x,y=y,rank=None,status="not_on_blind_grid"))
    if day=="20200724":
        expected=read(ROOT/"ossdd_dense_detector"/(day+".json"))["inside_references"]
        assert Counter(v["role"] for v in rows)==expected
    else:
        expected=read(ROOT/"multidate_dense_control"/("scores_"+day+".json"))["scopes"]
        assert Counter(v["role"] for v in rows)==expected["full_supported"]["roles"]
        assert Counter(v["role"] for v in rows if v["scope"]=="isolated")==expected["external_supported"]["roles"]
    return rows,forward

def sample(day,data,qa):
    rows,forward=refs(day,data)
    xy=np.array([[r["x"],r["y"]] for r in rows])
    lookup=cKDTree(xy)
    files,folder=prepare_path(day)
    shapes=read(folder/"native_shapes.json")
    for path in files:
        from blind import PATTERN
        name=PATTERN.fullmatch(path.name)
        k,sw=name[7],int(name[6])
        if not qa["admitted_swaths"][str(sw)]:continue
        geom=ChipGeometry.from_metadata(ET.parse(path.with_name("DB_OPENSAR_VD_"+k+".xml")).getroot(),ROOT/"engineering_local/safe_annotations",shapes[k])
        x,y=forward.transform(geom.longitudes,geom.latitudes)
        corners=np.c_[x,y];mid=corners.mean(0)
        idx=lookup.query_ball_point(mid,np.linalg.norm(corners-mid,axis=1).max()+100)
        if not idx:continue
        same=[rows[i] for i in idx]
        ys,xs=inverse_bilinear(geom,np.array([p["lat"] for p in same]),np.array([p["lon"] for p in same]))
        inside=(ys>=0)&(xs>=0)&(ys<=511)&(xs<=511)
        if not inside.any():continue
        a,b=np.clip(np.rint((ys-2)/4).astype(int),0,len(GRID)-1),np.clip(np.rint((xs-2)/4).astype(int),0,len(GRID)-1)
        la,lo=geom.geo(GRID[a],GRID[b])
        xx,yy=forward.transform(lo,la)
        d=np.hypot(xy[idx,0]-xx,xy[idx,1]-yy)
        with np.load(data/HERE.name/day/(k+".npz")) as ar:
            v=ar["values"][:,a,b]
        margin=np.minimum.reduce((ys,xs,511-ys,511-xs))
        for j in np.flatnonzero(inside & (d<=60)):
            p=same[j]
            if not np.isfinite(v[:,j]).all() or (v[:2,j]<=0).any():
                if p["rank"] is None:p["status"]="no_common_four_window_support"
                continue
            rank=(float(margin[j]),-int(k))
            if p["rank"] is None or rank>p["rank"]:
                p.update(rank=rank,status="measured",swath=sw,location_error=float(d[j]),
                    vv=float(10*np.log10(v[0,j])),vh=float(10*np.log10(v[1,j])),
                    real=float(v[2,j]),phase=float(v[3,j]),shift=float(v[4,j]))
    return rows

def pairs(rows,mode):
    left=[r for r in rows if r["role"]=="ship" and r["status"]=="measured"]
    right=[r for r in rows if r["role"]=="nonship" and r["status"]=="measured"]
    caliper=2 if mode=="two_db_size" else 1
    cost=np.full((len(left),len(right)),np.inf)
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            if a["swath"]!=b["swath"]:continue
            if mode!="one_db_no_size" and prior.equivalent_ratio(a["box"],b["box"])>1.5:continue
            dp=abs(a["vv"]-b["vv"]),abs(a["vh"]-b["vh"])
            if max(dp)<=caliper:cost[i,j]=sum(dp)
    maximum=(len(left)+len(right)+1)*5
    aug=np.column_stack([np.where(np.isfinite(cost),cost,3*maximum),np.full((len(left),len(left)),maximum)])
    a,b=linear_sum_assignment(aug)
    result=[(left[i],right[j]) for i,j in zip(a,b) if j<len(right)]
    graph=np.isfinite(cost)
    feasible=int((maximum_bipartite_matching(csr_matrix(graph),perm_type="column")>=0).sum()) if graph.size else 0
    assert len(result)==feasible
    return result,dict(admissible_edges=int(graph.sum()),ships_with_any_partner=int(graph.any(1).sum()),
        nonships_with_any_partner=int(graph.any(0).sum()))

def summary(p):
    out=dict(pairs=len(p))
    for k in ("real","shift","phase"):
        diff=np.array([a[k]-b[k] for a,b in p])
        out[k]=dict(ship_higher=int((diff>0).sum()),ties=int((diff==0).sum()),median=float(np.median(diff)) if len(diff)>=2 else None,
                    q25_q75=np.quantile(diff,[.25,.75]).tolist() if len(diff)>=4 else None)
    for k in ("shift","phase"):
        diff=np.array([(a["real"]-a[k])-(b["real"]-b[k]) for a,b in p])
        out["real_minus_"+k]=dict(median=float(np.median(diff)) if len(diff)>=2 else None,ship_higher=int((diff>0).sum()))
    out["median_abs_vv_vh_difference_db"]=[float(np.median([abs(a[k]-b[k]) for a,b in p])) for k in ("vv","vh")] if p else None
    return out

def main(data):
    qa=read(HERE/"blind_grid.json")
    assert set(qa)==set(DAYS) and all(v["reference_rows_read"]==0 for v in qa.values())
    result={};pooled=defaultdict(list)
    for day in DAYS:
        rows=sample(day,data,qa[day]);by={}
        for scope in sorted({r["scope"] for r in rows}):
            subset=[r for r in rows if r["scope"]==scope]
            counts={}
            for role in ("ship","nonship","uncertain"):
                t=[r for r in subset if r["role"]==role]
                counts[role]=dict(total=len(t),status=dict(Counter(r["status"] for r in t)),confidence=dict(Counter(r["confidence"] for r in t)),
                    missing_box=sum(r["box"] is None for r in t))
            outcomes={}
            for method in ("one_db_size","one_db_no_size","two_db_size"):
                matched,capacity=pairs(subset,method)
                outcomes[method]=dict(**summary(matched),**capacity)
                if day!="20200724":pooled[scope,method].extend(matched)
            valid=[r["location_error"] for r in subset if r["status"]=="measured"]
            by[scope]=dict(reference=counts,matching=outcomes,reference_to_blind_grid_median_max_m=[np.median(valid),max(valid)] if valid else None)
        result[day]=by
    dump(HERE/"results.json",dict(by_day=result,later_pooled={s:{k:summary(pooled[s,k]) for k in ("one_db_size","one_db_no_size","two_db_size")} for s in ("isolated","remainder")},
        formal_confirmation="unscored",new_training=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);main(p.parse_args().data)