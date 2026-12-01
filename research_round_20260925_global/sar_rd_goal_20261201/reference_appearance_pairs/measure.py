"""Same-footprint focused VH and dual-polarization RD reference appearance on two development dates."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shape import coordinates,descriptor

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"focused_rd_agreement"))
import agree
from agree import DAYS,read,reference

BANDS = ("focused_vh","rd_vh","rd_vv")
GEOS = ("isolated","remainder")


def load_domain(folder,shape):
    domain = np.zeros((shape[0]//2,shape[1]//2),bool)
    for fname in read(folder/"grid.json")["files"]:
        r0,c0 = map(int,fname[:-4].split("_"))
        with np.load(folder/fname) as z:
            r,c,h,w = z["core"]
            domain[r0:r0+h,c0:c0+w] = z["domain"][r:r+h,c:c+w]
    return domain


def patch(src, vv, domain, r, c):
    edges = np.r_[r-12,c-12,r+13,c+13]
    if min(edges[:2])<0 or (edges[2:]>domain.shape).any():
        return None
    r0,c0,r1,c1 = edges
    sel = np.s_[2*r0:2*r1,2*c0:2*c1]
    obs = src[sel]
    vv_values = vv[sel].astype(float)
    d20 = domain[r0:r1,c0:c1]
    mask = np.repeat(np.repeat(d20,2,axis=0),2,axis=1)&(obs[:,:,0]>0)&(vv_values>0)
    power = 10**(np.stack([obs[:,:,2],obs[:,:,1],np.where(mask,vv_values-2048.,0.)])/10.)
    valid20 = mask.reshape(25,2,25,2).all((1,3))
    p20 = power.reshape(3,25,2,25,2).mean((2,4))
    check = (power[:,::2,::2]+power[:,::2,1::2]+power[:,1::2,::2]+power[:,1::2,1::2])/4
    assert np.allclose(p20,check,rtol=1e-14,atol=0) and np.array_equal(valid20,d20)
    return ((power,mask),(p20,valid20))


def extract(day,data,coverage=1.):
    registered,aff,inv = reference.reference(day,data)
    refs = [r for r in registered if r[-1]]
    isolated = {r[0] for r in agree.external_refs(day,data,refs,aff)}
    folder,feature,_,_,_,_,forward,_ = reference.common(day)
    ids,points = [],[]
    seen = set()
    with (folder/"source.csv").open(encoding="utf-8-sig",newline="") as stream:
        for item in csv.DictReader(stream):
            if item["SLC_product_identifier"]!=feature["properties"]["product"] or item["detect_id"] in seen:
                continue
            seen.add(item["detect_id"])
            ids.append(day+"/"+item["detect_id"])
            points.append([float(item["detect_lon"]),float(item["detect_lat"])])
    ix = {k:i for i,k in enumerate(ids)}
    ground_cart = reference.cart(*np.array(points).T)
    tree = cKDTree(ground_cart)
    with np.load(data/"paired_dense_teacher"/(day+"_calls.npz")) as z:
        result = []
        for arm in ("ordinary","focused_teacher"):
            limit = read(agree.SRC/"thresholds.json")["locks"][arm]["cal_recall80"]
            raw = z[arm]
            result.append(agree.evaluate(agree.locate(raw[raw[:,0]>=limit],aff,inv),refs))
    reported = [(r["ship_hits"],set(r["nearest"])) for r in result]
    info = read(HERE.parent/"focused_rd_agreement"/"results.json")["date_scopes"][day]["full_supported"]
    check = info["operating_points"]["cal_recall80"]["ordinary"]
    assert len(reported[0][0]&reported[1][0])==check["ships"]["both"]
    assert len(reported[0][1]&reported[1][1])==check["nonship_sites"]["both"]
    original = np.load(data/"dense_later_replay"/day/"cells10.npy",mmap_mode="r")
    vv_folder = data/"dense_polar_channels"/day
    vv = np.load(vv_folder/"vv10.npy",mmap_mode="r")
    assert original.shape[:2]==vv.shape
    domain = load_domain(vv_folder,vv.shape)
    out = []
    for key,xyz,role,_,conf,_,_ in refs:
        j = ix[key]
        assert np.linalg.norm(ground_cart[j]-xyz)<.01
        c,r = np.floor((~aff)*forward.transform(*points[j])).astype(int)
        images = patch(original,vv,domain,r,c)
        bright = {}
        for i,step in enumerate((10,20)):
            for k,band in enumerate(BANDS):
                spec = dict(status="incomplete_core") if images is None else descriptor(images[i][0][k],images[i][1],coordinates(step),step,coverage)
                bright[step,band] = spec
        kind = int(role=="nonship")
        shared = role in ("ship","nonship") and all(key in model[kind] for model in reported)
        out.append(dict(role=role,geo="isolated" if key in isolated else "remainder",confidence=conf,
                        common=shared,alone=len(tree.query_ball_point(xyz,200))==1,shapes=bright))
    return out,dict(area_km2=info["area_km2"], unassociated_rd_calls=check["models"]["rd"]["unmatched"],
                    unassociated_focused_calls=check["models"]["focused"]["unmatched"])


def supports(items):
    table = {}
    for role in ("ship","nonship","uncertain"):
        select = [r for r in items if r["role"]==role]
        spectra = {}
        for step in (10,20):
            stats = {k:Counter(r["shapes"][step,k]["status"] for r in select) for k in BANDS}
            complete = [r for r in select if measurable(r,step)]
            spectra[str(step)] = dict(channels=stats,all_three=len(complete),
                all_three_alone=sum(r["alone"] for r in complete), joint_model_reports_measured=sum(r["common"] for r in complete))
        table[role] = dict(total=len(select),joint_model_reports=sum(r["common"] for r in select),by_step=spectra)
    return table


def measurable(r,step):
    return all(r["shapes"][step,k]["status"]=="measured" for k in BANDS)


def pairs(items,all_contrasts):
    a,b = ([r for r in items if r["role"]==role and measurable(r,20)] for role in ("ship","nonship"))
    dist = np.full((len(a),len(b)),np.inf)
    for i,left in enumerate(a):
        for j,right in enumerate(b):
            x,y = (r["shapes"][20,"rd_vh"]["diameter"] for r in (left,right))
            if max(x,y)>1.5*min(x,y):
                continue
            d = [abs(left["shapes"][20,k]["contrast"]-right["shapes"][20,k]["contrast"])
                 for k in (BANDS if all_contrasts else ("rd_vh",))]
            if max(d)<=1:
                dist[i,j] = sum(d)
    price = 4*(len(a)+len(b)+1)
    c = np.column_stack((np.where(np.isfinite(dist),dist,3*price),np.full((len(a),len(a)),price)))
    i,j = linear_sum_assignment(c)
    p = [(a[x],b[y]) for x,y in zip(i,j) if y<len(b)]
    graph = np.isfinite(dist)
    bound = (maximum_bipartite_matching(csr_matrix(graph),perm_type="column")>=0).sum() if graph.size else 0
    assert len(p)==bound
    return p


def median(v):
    return float(np.median(v)) if len(v)>=3 else None


def compare(p,step):
    usable = [(a,b) for a,b in p if measurable(a,step) and measurable(b,step)]
    def vector(band,field):
        return np.array([a["shapes"][step,band][field]-b["shapes"][step,band][field] for a,b in usable])
    out = {}
    for k in BANDS:
        a,r = vector(k,"anisotropy"),vector(k,"radial40")
        out[k] = dict(ship_more_elongated=int((a>0).sum()), equal_elongation=int((a==0).sum()),
                      elongation_median_ship_minus_nonship=median(a),
                      ship_less_compact=int((r<0).sum()), equal_radial=int((r==0).sum()),
                      radial40_median_ship_minus_nonship=median(r),
                      both_shapes_within_point1=int(((abs(a)<=.1)&(abs(r)<=.1)).sum()),
                      median_absolute_contrast_gap_db=median(abs(vector(k,"contrast"))))
    allclose = np.ones(len(usable),bool)
    for k in BANDS:
        allclose &= (abs(vector(k,"anisotropy"))<=.1)&(abs(vector(k,"radial40"))<=.1)
    return dict(same_20m_pairs=len(p),measured_pairs=len(usable),channels=out,similar_on_all_six=int(allclose.sum()))


def main(data,partial):
    day_stats = {}
    combined = defaultdict(list)
    pop = []
    for day in DAYS:
        rows,ledger = extract(day,data,.9 if partial else 1.)
        pop.extend(rows)
        by_scope = {}
        for geo in GEOS:
            region = [r for r in rows if r["geo"]==geo]
            arms = {}
            for name,shared,tight in [("all",False,False),("joint_reports",True,False),("all_three_contrasts",False,True)]:
                p = pairs([r for r in region if r["common"] or not shared],tight)
                sub = [(a,b) for a,b in p if a["alone"] and b["alone"]]
                arms[name] = dict(grid20=compare(p,20),same_pairs_grid10=compare(p,10), no_other_reference_grid20=compare(sub,20))
                combined[geo,name].extend(p)
                combined["all_geographies",name].extend(p)
            by_scope[geo] = dict(reference_support=supports(region),matching=arms)
        day_stats[day] = dict(domains=by_scope,**ledger)
    pool = {}
    for (geo,name),p in combined.items():
        pool.setdefault(geo,{})[name] = dict(grid20=compare(p,20),same_pairs_grid10=compare(p,10),
                no_other_reference_grid20=compare([(a,b) for a,b in p if a["alone"] and b["alone"]],20))
    result = dict(dates=day_stats,pooled=pool,overall_support=supports(pop),no_training=True,confirmation_scored=False)
    result["core_coverage_fraction"] = .9 if partial else 1.
    result["posthoc_coverage_sensitivity"] = partial
    path = HERE/("coverage90.json" if partial else "results.json")
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--partial",action="store_true",help="Later documented 90 percent common-core sensitivity.")
    args=p.parse_args()
    main(args.data,args.partial)
