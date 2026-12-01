"""Independent raw-to-band, quadrilateral, within-chart randomization and ground scoring replay."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DAYS = ("20200719","20200724","20200824","20200910")
KINDS = ("tp","explicit_nonship","unmatched","duplicate","ignored")


def read(path):
    return json.loads(path.read_bytes())


def source(project, day):
    return project / ("third_development_signal/additional" if day==DAYS[0] else "later_acquisitions") / day / "private"


def signal(raw):
    # Bin measured FFT rows by their frequencies, then average each consecutive eight range samples.
    spec = np.fft.fftshift(np.fft.fft(raw.astype(np.complex128), axis=0, norm="ortho"), axes=0)
    power = spec.real**2+spec.imag**2
    bins = np.floor(64*(np.fft.fftshift(np.fft.fftfreq(len(raw)))+.5)).astype(int)
    view = np.array([power[bins==k].reshape(-1,64,8).mean(axis=(0,2)) for k in range(64)])
    return np.clip(10*np.log10(np.maximum(view/view.mean(),1.e-12)),-24,24)/24


def conv(x,w,b):
    padded = np.pad(x,((0,0),(1,1),(1,1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(1,2))
    return np.maximum(np.einsum("chwij,ocij->ohw",windows,w,optimize=True)+b[:,None,None],0)


def cnn(view, weight):
    values = view[None,:,:]
    for k in (0,3,6):
        values = conv(values,weight[f"layers.{k}.weight"],weight[f"layers.{k}.bias"])
        if k!=6:
            c,h,w = values.shape
            values = values.reshape(c,h//2,2,w//2,2).mean(axis=(2,4))
    assert values.shape==(24,16,16)
    result = {}
    for width in (4,8,16):
        band = []
        for left in range(17-width):
            block = values[:,:,left:left+width]
            pooled = np.r_[block.mean(axis=(1,2)), block.max(axis=(1,2))]
            band.append(float(expit((weight["fc.weight"]@pooled+weight["fc.bias"]).item())))
        result[width] = band
    return result


def feature_check(project,data,day,archive,weights):
    valid = np.flatnonzero(archive["valid"])
    chosen = valid[np.linspace(0,len(valid)-1,5,dtype=int)]
    chips = {int(p.name.split("-VD_")[1].split("_")[0]):p for p in (source(project,day)/"native").glob("*-vh-*-VD_*_rescaled.npy")}
    error = {str(width):0. for width in (4,8,16)}
    for i in chosen:
        raw = np.load(chips[archive["ids"][i]],mmap_mode="r",allow_pickle=False)
        assert raw.dtype==np.complex64 and raw.shape[1]==512 and np.isfinite(raw).all() and raw.any()
        x = signal(raw)
        for j, weight in enumerate(weights):
            for width, values in cnn(x,weight).items():
                err = float(np.max(abs(values-archive[f"width_{width}"][i,:,j])))
                error[str(width)] = max(error[str(width)],err)
    assert max(error.values())<2.e-6
    for width in (4,8,16):
        mat = archive[f"width_{width}"]
        assert np.isfinite(mat[valid]).all() and np.isnan(mat[~archive["valid"]]).all()
    with np.load(data/"weak_background_chart_rerank/derived"/(day+"_chart_scores.npz")) as z:
        assert np.array_equal(z["id"],archive["ids"]) and np.array_equal(z["valid"],archive["valid"])
        assert np.array_equal(z["empty"][valid],archive["width_16"][valid,0])
    return dict(real_chips=len(chosen),models=len(weights),probabilities_verified=len(chosen)*len(weights)*23,
                max_probability_error_by_width=error,whole_prior_exact_chips=len(valid))


def inverse(geom, points):
    # Independent Newton inversion using the four corner coordinates and an analytic Jacobian.
    p = np.column_stack((geom.longitudes,geom.latitudes))
    a, b, cross = p[1]-p[0], p[3]-p[0], p[2]-p[1]-p[3]+p[0]
    uv = np.linalg.solve(np.column_stack((a,b)),(points-p[0]).T).T
    for _ in range(3):
        u,v = uv.T
        jac = np.stack((a+v[:,None]*cross,b+u[:,None]*cross),axis=2)
        residual = p[0]+u[:,None]*a+v[:,None]*b+(u*v)[:,None]*cross-points
        uv -= np.linalg.solve(jac,residual[:,:,None])[:,:,0]
    u,v = uv.T
    rebuilt = p[0]+u[:,None]*a+v[:,None]*b+(u*v)[:,None]*cross
    return 511*u,511*v,float(np.max(np.abs(rebuilt-points)))


def associations(project,data,day,scope,archive,aff,inv):
    from rc_geolocation import ChipGeometry
    old = data/"native_rd_chart_rerank/derived"
    stem = day+"_"+scope
    with np.load(old/(stem+"_scores.npz")) as z:
        calls = z["base"]
    with np.load(old/(stem+"_association.npz")) as z:
        selected = z["selected"]
    with np.load(data/HERE.name/(stem+"_columns.npz")) as z:
        owner, col = z["source"],z["col"]
    assert np.array_equal(selected,owner) and np.array_equal(np.isfinite(col),owner>=0)
    coords = np.column_stack(inv.transform(*(aff*(calls[:,2]+.5,calls[:,1]+.5))))
    root = source(project,day)
    shapes = read(root/"native_shapes.json")
    maxcol,maxgeo = 0.,0.
    for chart in np.unique(owner[owner>=0]):
        key = archive["ids"][chart]
        xml = ET.parse(root/"native"/f"DB_OPENSAR_VD_{key}.xml").getroot()
        geom = ChipGeometry.from_metadata(xml,project/"engineering_local/safe_annotations",shapes[str(key)])
        idx = np.flatnonzero(owner==chart)
        c,r,geoerr = inverse(geom,coords[idx])
        maxcol = max(maxcol,float(np.max(abs(c-col[idx]))))
        maxgeo = max(maxgeo,geoerr)
        assert np.all(geom.valid(geom.pulse(r),c))
    assert maxcol<1.e-7 and maxgeo<1.e-8
    return calls,owner,col,coords,dict(all_candidate_rows=len(owner),with_nominal_column=int(np.isfinite(col).sum()),
                                        max_column_difference=maxcol,max_forward_degrees=maxgeo)


def closest_start(column, width):
    centers = 32*(np.arange(17-width)+width/2)-.5
    # At an exact midpoint choose the larger starting index, including the half-pixel convention.
    dist = abs(column[:,None]-centers[None,:])
    return 16-width-np.argmin(dist[:,::-1],axis=1)


def architecture_support():
    # Boolean propagation of the exact layers, tracing normalized input columns.
    dependency = np.eye(64,dtype=bool)
    for pool in (True,True,False):
        padded = np.pad(dependency,((1,1),(0,0)))
        dependency = padded[:-2] | padded[1:-1] | padded[2:]
        if pool:
            dependency = dependency[::2] | dependency[1::2]
    assert dependency.shape==(16,64)
    out = {}
    for width in (4,8,16):
        support = [int(8*dependency[j:j+width].any(axis=0).sum()) for j in range(17-width)]
        out[str(width)] = dict(nominal_raw_columns=32*width,minimum_architectural_span=min(support),
                               maximum_architectural_span=max(support))
    assert [(v["minimum_architectural_span"],v["maximum_architectural_span"]) for v in out.values()]==[(184,240),(312,368),(512,512)]
    return out


def adjustments(archive,owner,col,day):
    ok = owner>=0
    which = owner[ok]
    full = logit(archive["width_16"][which,0].mean(axis=1))
    output = dict(base=np.zeros(len(which)),whole=full)
    seed = np.random.Generator(np.random.PCG64(14531+int(day)))
    shuffle = np.arange(len(which))
    chart_groups = [np.flatnonzero(which==g) for g in np.unique(which)]
    for idx in chart_groups:
        shuffle[idx] = seed.permutation(idx)
    assert np.array_equal(np.sort(shuffle),np.arange(len(which))) and np.array_equal(which[shuffle],which)
    check = {}
    for w in (4,8):
        table = logit(archive[f"width_{w}"].mean(axis=2))
        start = closest_start(col[ok],w)
        direct = table[which,start]
        same = direct[shuffle]
        for idx in chart_groups:
            assert np.array_equal(np.sort(direct[idx]),np.sort(same[idx]))
        for method,values in (("registered",direct),("reflected",table[which,closest_start(511-col[ok],w)]),("shuffled",same)):
            output[f"{w}_{method}_difference"] = values-full
            if w==4:
                output[f"{w}_{method}_raw"] = values
        check[str(w)] = dict(charts_exact_histogram=len(chart_groups),eligible_candidates=len(which),
                             moved_candidate_rows=int(np.sum(shuffle!=np.arange(len(which)))),
                             changed_range_window=int(np.sum(start[shuffle]!=start)),
                             changed_logit=int(np.sum(direct!=same)))
    for k,v in output.items():
        val = np.zeros(len(owner)); val[ok] = v
        output[k] = val
    return output,check


def neighbors(coords,refs):
    lon,lat = np.deg2rad(coords.T)
    xyz = 6371008.8*np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
    pos = np.array([p for _,p in refs])
    near = [sorted(v,key=lambda j:np.linalg.norm(p-pos[j])) for p,v in zip(xyz,cKDTree(pos).query_ball_point(xyz,200))]
    return near,[k for k,_ in refs]


def mark(score,near,roles):
    order = np.argsort(-score,kind="stable")
    seen = set()
    kind = np.full(len(order),2,dtype="i1")
    for i in order:
        nearby = near[i]
        ship = next((r for r in nearby if roles[r]=="ship" and r not in seen),None)
        if ship is not None:
            seen.add(ship); kind[i]=0
        elif any(roles[r]=="ship" for r in nearby):
            kind[i]=3
        elif any(roles[r]=="uncertain" for r in nearby):
            kind[i]=4
        elif nearby:
            kind[i]=1
    return kind


def chart_pairs(kind,keep,owner,delta):
    groups = pairs = 0
    right = 0.
    for g in np.unique(owner[keep & (owner>=0)]):
        mask = keep & (owner==g)
        ps,ns = delta[mask & (kind==0)],delta[mask & (kind==1)]
        diff = ps[:,None]-ns
        if diff.size:
            groups+=1; pairs+=diff.size
            right += float(np.sum(diff>1.e-12)+.5*np.sum(abs(diff)<=1.e-12))
    return dict(pairs=pairs,correct_plus_half_ties=right,distinct_comparable_charts=groups)


def curve(banks,n,area,expected,locks,cal=False):
    scores = np.concatenate([s for s,_ in banks])
    roles = np.concatenate([k for _,k in banks])
    order = np.argsort(-scores,kind="stable")
    scores,roles = scores[order],roles[order]
    ends = np.flatnonzero(np.r_[np.diff(scores)!=0,True])
    count = np.cumsum(np.eye(5,dtype=int)[roles],axis=0)[ends]
    cut = scores[ends]
    tp = count[:,0]; fp = count[:,1:4].sum(axis=1)
    first = np.flatnonzero(5*tp>=4*n)
    actual = expected["ranking"]["first_group_at_recall80"]
    if len(first):
        i = first[0]
        assert actual["tp"]==tp[i] and actual["fp"]==fp[i] and abs(cut[i]-actual["threshold"])<2.e-12
        assert all(actual["breakdown"].get(k,0)==c for c,k in zip(count[i],KINDS))
    else:
        assert actual is None
    pr = tp/np.maximum(tp+fp,1)
    ap = float(np.sum(np.diff(np.r_[0,tp])/n*pr))
    assert abs(ap-expected["ranking"]["ap_step_noninterpolated"])<2.e-12
    if cal:
        strict = np.flatnonzero((tp>0)&(10*tp>=9*(tp+fp))&(1000*fp<=area))
        strict = strict[np.argmax(tp[strict])] if len(strict) else None
        indices = dict(cal_strict=strict,cal_best_f1=int(np.argmax(2*tp/(n+tp+fp))),
                       cal_recall80=int(first[0]) if len(first) else None)
        for k,j in indices.items():
            assert (locks[k] is None) if j is None else abs(locks[k]-cut[j])<2.e-12
    for name,v in locks.items():
        point = expected["locked"][name]
        if v is None:
            assert point is None
            continue
        idx = scores>=v
        c = np.bincount(roles[idx],minlength=5)
        assert point["tp"]==c[0] and point["fp"]==sum(c[1:4])
        assert all(point["breakdown"].get(k,0)==x for k,x in zip(KINDS,c))


def main(project,data):
    import torch
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    old.prior.scan.geolibs()
    from assess import reference_sets
    sys.path.insert(0,str(project))
    cal = read(HERE/"thresholds.json")
    late = read(HERE/"results.json")
    assert late["locked_sha256"]==hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()
    prior = read(HERE.parent/"weak_background_chart_rerank/thresholds.json")
    prev_late = read(HERE.parent/"weak_background_chart_rerank/results.json")
    for arm,previous in (("base","base"),("whole","empty_paired")):
        assert prior["locks"][previous]==cal["locks"][arm]
        for scope in ("full","sub"):
            assert late["pooled"][scope]["models"][arm]==prev_late["pooled"][scope]["models"][previous]
    weights = []
    for seed in (23,47,89):
        state = torch.load(data/"native_rd_empty_training"/f"empty_{seed}.pt",map_location="cpu",weights_only=True)
        weights.append({k:v.numpy().astype("f8") for k,v in state.items()})
    numerical,geometry,shuffle,within = {},{},{},{}
    pooled = defaultdict(lambda:defaultdict(list))
    daily_checks = locked_checks = 0
    for day in DAYS:
        early = day in DAYS[:2]
        with np.load(data/HERE.name/(day+"_bands.npz")) as z:
            archive = {k:z[k] for k in z.files}
        numerical[day] = feature_check(project,data,day,archive,weights)
        if early:
            _,entries,aff,inv = old.adapt.read_truth(day,data)
            valid = old.retained(entries,data/"dense_polar_channels"/day)
            scopes = {"cal":([(k,p) for k,p,r,c in valid if old.split(day,r,c)=="cal" and old.adapt.inside(r,c)],
                             cal["daily"][day+"_cal"]["area_km2"])}
        else:
            ss,aff,inv = reference_sets(day,data)
            scopes = {"full":ss["full_supported"],"sub":ss["external_supported"]}
        for scope,(refs,area) in scopes.items():
            stem=day+"_"+scope
            calls, owner, col, coords, geometry[stem] = associations(project,data,day,scope,archive,aff,inv)
            delta,shuffle[stem] = adjustments(archive,owner,col,day)
            near,roles=neighbors(coords,refs)
            n = roles.count("ship")
            expected = (cal if early else late)["daily"][stem]
            assert n==expected["ships"] and abs(area-expected["area_km2"])<1.e-8
            core = mark(calls[:,0],near,roles)
            use = calls[:,0]>=prior["locks"]["base"]["cal_recall80"]
            cmp = {}
            for arm,adjust in delta.items():
                score = calls[:,0].astype("f8")+adjust
                kind = core if arm=="base" else mark(score,near,roles)
                pooled[scope][arm].append((score,kind))
                if not early:
                    curve([(score,kind)],n,area,expected["models"][arm],cal["locks"][arm])
                    daily_checks+=1
                    row=chart_pairs(core,use,owner,adjust)
                    if row["pairs"]:
                        cmp[arm]=row
            if not early:
                assert cmp==late["within_chart_diagnostics"][stem]
                within[stem]=cmp.get("4_registered_difference",dict(pairs=0,correct_plus_half_ties=0.,distinct_comparable_charts=0))
    for scope,arms in pooled.items():
        src=(cal if scope=="cal" else late)["pooled"][scope]
        for arm,tables in arms.items():
            curve(tables,src["ships"],src["area_km2"],src["models"][arm],cal["locks"][arm],cal=(scope=="cal"))
            locked_checks+=1
    output=dict(sampled_raw_numpy_cnn=numerical,quadrilateral_and_safe=geometry,within_chart_permutations=shuffle,
                architectural_support_on_whole_image_normalized_inputs=architecture_support(),
                same_chart_primary=within,independent_daily_curves=daily_checks,
                independent_pooled_curves=locked_checks,calibration_locks_sha256_matches_late_record=True,
                original_ground_and_whole_baselines_equal_previous=True,
                learned_scattering_point_labels_used=False)
    (HERE/"verification.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path);parser.add_argument("data",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.project,args.data)
