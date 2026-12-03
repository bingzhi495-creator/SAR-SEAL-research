"""Score actual shorter VH apertures on already-proposed open maritime candidates."""
import argparse
import json
from math import ceil
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_short_vh_support"))
from short_support import BASE, DATES, window_parts

capacity = BASE.capacity
geometry_on_ground = BASE.geometry_on_ground
source_dir = BASE.source_dir
digest = BASE.digest
matched = BASE.matched

LAYOUTS = ((128, 33), (96, 25), (64, 17))
NAMES = ("long_center", "adaptive_center", "adaptive_scan", "aligned_halves", "misaligned_halves")
COL = {"long_center": 0, "adaptive_center": 0, "adaptive_scan": 1,
       "aligned_halves": 2, "misaligned_halves": 3}
WIDTHS = (0., .25, .5, 1.)


def column_contrast(samples):
    taper = np.hanning(samples.shape[1])[None, :, None]
    power = abs(np.fft.fft(samples * taper, norm="ortho", axis=1)) ** 2
    mean = power.mean(axis=(1, 2), keepdims=True)
    relative = np.divide(power, mean, out=np.zeros_like(power), where=mean > 0)
    linear = np.clip(relative, 10 ** -2.4, 10 ** 2.4)
    offset = np.arange(power.shape[2]) - power.shape[2] // 2
    bg = np.quantile(linear[:, :, abs(offset) >= 6], .75, axis=(1, 2))
    smooth = uniform_filter1d(linear, 3, axis=1, mode="wrap")
    smooth = uniform_filter1d(smooth, 3, axis=2, mode="nearest")
    return 10 * np.log10(smooth.max(axis=1) / bg[:, None])


def combine_half(a, b):
    return np.minimum(a, b).max(axis=1), np.minimum(a, np.roll(b, 4, axis=1)).max(axis=1)


def aperture_features(samples):
    col = samples.shape[2] // 2
    power = column_contrast(samples)
    first, second = np.split(samples, 2, axis=1)
    a, b = (column_contrast(x)[:, col-4:col+5] for x in (first, second))
    real, shift = combine_half(a, b)
    return np.column_stack((power[:,col-2:col+3].max(axis=1),power[:,col-4:col+5].max(axis=1),real,shift))


def instrument(r, project, data, day, points):
    world, lon, lat, zone, utm = geometry_on_ground(r, project, data, day, points)
    tree = cKDTree(world)
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    score = np.full((len(points), len(LAYOUTS), 4), np.nan)
    merit = np.full((len(points), len(LAYOUTS)), -np.inf)
    for path in sorted(source_dir(project, day).glob("*-vh-*-VD_*_rescaled.npy")):
        label = pattern.fullmatch(path.name)
        assert label is not None
        head = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{label[7]}.xml")).getroot()
        assert head.findtext("SARData/SARProduct").split("_")[5][:8] == day
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        assert raw.ndim == 2 and raw.shape[1] == 512 and raw.dtype == np.complex64
        prm = radar.sensor_parameters(head, radar.SAFE[1], len(raw))
        geo = prm[0]
        corners = utm(geo.longitudes, geo.latitudes, zone)
        middle = corners.mean(0)
        indexes = np.asarray(tree.query_ball_point(middle, np.linalg.norm(corners-middle,axis=1).max()+100),int)
        if not indexes.size:
            continue
        row, col = radar.inverse_bilinear(geo, lat[indexes], lon[indexes])
        inside = (row>=0)&(row<=511)&(col>=0)&(col<=511)
        indexes, row, col = indexes[inside], row[inside], col[inside]
        if not indexes.size:
            continue
        t = np.rint(geo.pulse(row)+.5).astype(int)
        x = np.rint(radar.phase_coordinates(prm,t-.5,row,col)[0]).astype(int)
        center = geo.valid(t, x)
        indexes, row, t, x = indexes[center], row[center], t[center], x[center]
        for j, (p, w) in enumerate(LAYOUTS):
            tt, xx, _, _, present = window_parts(geo,t,x,p,w)
            hh = w//2
            room = np.minimum.reduce((row, 511-row, t-p//2, len(raw)-t-p//2, x-hh, 511-hh-x))
            rows = np.flatnonzero(present & (room>merit[indexes,j]))
            for start in range(0,len(rows),32):
                look = rows[start:start+32]
                samples = raw[tt[look,:,None],xx[look,None,:]]
                good = np.isfinite(samples).all(axis=(1,2)) & np.any(samples[:,1:-1]!=0,axis=(1,2))
                use = look[good]
                if use.size:
                    score[indexes[use],j] = aperture_features(samples[good])
                    merit[indexes[use],j] = room[use]
    return score


def prepare(r, cfar, project, data, day, scopes):
    originals = {s:r.engine.original(data,day,s) for s in scopes}
    points, inv = np.unique(np.vstack([a[:,1:] for a in originals.values()]).astype(int),axis=0,return_inverse=True)
    spectrum = instrument(r,project,data,day,points)
    prepared = {}
    start = 0
    for scope, calls in originals.items():
        ix = inv[start:start+len(calls)]
        np.testing.assert_array_equal(calls[:,1:],points[ix])
        graph, _, _ = cfar.attach(r,data,project,day,scope,(calls,calls,None),day in DATES[:2])
        prepared[scope] = graph,calls,spectrum[ix]
        start += len(calls)
    print(day, "available native window",np.isfinite(spectrum[:,:,0]).sum(0).tolist(),flush=True)
    return prepared


def scales(early, cut):
    raw = np.concatenate([calls[:,0] for _,calls,_ in early.values()])
    pool = np.concatenate([z[calls[:,0]>=cut] for _,calls,z in early.values()])
    a,b,d = np.quantile(raw,[.25,.5,.75])
    per = []
    for j in range(len(LAYOUTS)):
        good = pool[np.isfinite(pool[:,j,0]),j]
        if not len(good):
            per.append(None)
            continue
        lo,mid,hi = np.quantile(good,[.25,.5,.75],axis=0)
        per.append([mid.tolist(),np.maximum(hi-lo,.125).tolist(),len(good)])
    return {"original":[float(b),float(d-a)],"windows":per}


def normalized_base(original, spec):
    return (original-spec["original"][0])/spec["original"][1]


def ranks(r, frames, arm, width, spec):
    out={}
    for day,(graph,original,values) in frames.items():
        calls=original.copy()
        calls[:,0] = normalized_base(calls[:,0],spec)
        if width:
            feature = COL[arm]
            remaining = np.ones(len(calls),bool)
            for j,normal in enumerate(spec["windows"]):
                if normal is not None:
                    hit = remaining & np.isfinite(values[:,j,feature])
                    scale = (values[hit,j,feature]-normal[0][feature])/normal[1][feature]
                    calls[hit,0] += width * np.tanh(scale)
                    remaining[hit] = False
                if arm == "long_center":
                    break
        out[day]=graph.mark(calls)
    return r.engine.rank_inputs(out)


def choose(r, cfar, frames):
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    api = r.engine.earlier_score
    spec = scales(frames,r.CUT)
    baseline = ranks(r,frames,"original",0.,spec)
    raw_cut = float(normalized_base(r.CUT,spec))
    base = api.snapshot(baseline,raw_cut,n,area)
    assert [base["days"][d]["tp"] for d in DATES[:2]] == [22,49]
    methods = {}
    for arm in ("original",*NAMES):
        trials = []
        for width in (WIDTHS if arm != "original" else (0.,)):
            rows = ranks(r,frames,arm,width,spec)
            day_cuts = [cfar.prefix_metrics({d:rows[d]},v["tp"])[1] for d,v in base["days"].items()]
            assert all(x is not None for x in day_cuts)
            hi = api.snapshot(rows,min(day_cuts),n,area)
            strict = api.snapshot(rows,api.summarize(rows,n,area)["area_precision90"],n,area)
            trials.append(dict(width=width, high=hi, strict=strict))
        hi = min(trials,key=lambda a:(a["high"]["fp"],a["width"]))
        ss = [a for a in trials if a["strict"] is not None]
        strict = min(ss,key=lambda a:(-a["strict"]["tp"],a["strict"]["fp"],a["width"])) if ss else None
        methods[arm]=dict(high=dict(width=hi["width"],point=hi["high"]),
                          strict=None if strict is None else dict(width=strict["width"],point=strict["strict"]),
                          trials=trials)
    return dict(scales=spec, old_nominal=base, methods=methods, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                late_reference_read_before_lock=False,formal_confirmation_scored=False)


def score_scope(r,cfar,frames,locked,n,area):
    api=r.engine.earlier_score
    spec=locked["scales"]
    target=ceil(.8*n)
    plain = ranks(r,frames,"original",0.,spec)
    baseline=api.snapshot(plain,locked["old_nominal"]["threshold"],n,area)
    results={}
    for arm, choices in locked["methods"].items():
        result={}
        for mode in ("high","strict"):
            choice=choices[mode]
            if choice is None:
                result[mode]=None
                continue
            rows=ranks(r,frames,arm,choice["width"],spec)
            cuts=api.summarize(rows,n,area)
            result[mode]=dict(selected_width=choice["width"],
                              frozen=api.snapshot(rows,choice["point"]["threshold"],n,area),
                              same_recall=matched(r,cfar,rows,target,n,area),
                              late_area=api.snapshot(rows,cuts["area"],n,area),
                              late_strict=api.snapshot(rows,cuts["area_precision90"],n,area))
        results[arm]=result
    covers={}
    for j, (p,w) in enumerate(LAYOUTS):
        covers[f"{p}x{w}"] = {
            day: {"proposals":int(np.isfinite(z[:,j,0]).sum()),
                  "original_high":int((np.isfinite(z[:,j,0])&(a[:,0]>=r.CUT)).sum()),
                  "best_matching":capacity(graph,a,np.isfinite(z[:,j,0]))}
            for day,(graph,a,z) in frames.items()}
    return dict(area=area,ship_references=n,target=target,original_nominal=baseline,coverage=covers,methods=results)


def run(project,data,out):
    sys.path[:0]=[str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    assert tuple(r.wind["EARLY"])+tuple(r.wind["LATE"])==DATES
    early={d:prepare(r,cfar,project,data,d,("full",))["full"] for d in DATES[:2]}
    lock=choose(r,cfar,early)
    r.engine.save(out/"lock.json",lock)
    print("July frozen", {k:(x["high"]["width"],x["strict"]["width"] if x["strict"] else None)
                         for k,x in lock["methods"].items()},flush=True)
    late={d:prepare(r,cfar,project,data,d,tuple(r.engine.SCOPES)) for d in DATES[2:]}
    results={s:score_scope(r,cfar,{d:a[s] for d,a in late.items()},lock,n,area)
             for s,(area,n) in r.engine.SCOPES.items()}
    base=results["full"]["original_nominal"]
    assert (base["tp"],base["fp"])==(136,631)
    r.engine.save(out/"results.json",dict(lock_sha256=digest(out/"lock.json"),scopes=results,
                                         formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="aperture_adaptive_verify_") as folder:
            temp=Path(folder)
            run(args.project,args.data,temp)
            files=("lock.json","results.json")
            assert all((temp/name).read_bytes()==(HERE/name).read_bytes() for name in files)
            (HERE/"verification.json").write_text(json.dumps({"byte_exact":{p:digest(HERE/p) for p in files},
                "formal_confirmation_scored":False},indent=2)+"\n",encoding="utf-8")
    else:
        assert not (HERE/"lock.json").exists()
        run(args.project,args.data,HERE)

