"""Cross-half empirical Doppler-bin tails under a frozen nonlinear false-alarm gate."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
steer = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_steering_filter/steering.py")))
ARMS = ("aligned_steering","shifted_reference","band_mixed","geometric_phase")
FREQUENCY = np.arange(steer.HALF)[:,None]
SAME = (FREQUENCY+np.arange(-2,3))%steer.HALF
SHIFT = (SAME+31)%steer.HALF
BROAD = (FREQUENCY+np.floor(np.arange(5)*steer.HALF/5).astype(int))%steer.HALF
OPTIONS = ((0.,0.),*((q,w) for q in (0.,.25,.5,.7) for w in (.125,.25,.5,1.,2.)))


def empirical_exceedance(target, guard, frequencies):
    train = guard[:,::-1,frequencies,:].reshape(*target.shape[:-1],1,-1)
    test = target[...,None]
    greater = np.count_nonzero(train>test,axis=-1)
    equal = np.count_nonzero(train==test,axis=-1)
    p = (1.+greater+.5*equal)/(train.shape[-1]+1)
    return (p<=.1).mean(axis=(1,2,3))


def phase_penalty(probability, onset, cap):
    return cap*np.maximum((probability-onset)/(1.-onset),0.)**2


def geometry(raw, radar, points, native):
    center,row,col = points.T
    ranges = col[:,None] + native.TAPS
    times = center.astype(int)[:,None] + np.arange(-steer.HALF,steer.HALF)
    bins,_,_ = native.radar.phase_coordinates(radar,times[:,:,None],row[:,None,None],ranges[:,None,:])
    valid = np.all((bins>=0)&(bins<511),axis=(1,2))
    valid &= (times[:,0]>=0)&(times[:,-1]<len(raw))
    geo = radar[0]
    valid &= np.all(geo.valid(geo.pulse(row)[:,None],ranges),axis=1)
    return valid,times,bins,ranges


def transform(samples, cycles):
    demodulated = samples*np.exp(-2j*np.pi*cycles)
    halves = demodulated.reshape(-1,2,steer.HALF,9)
    power = np.abs(np.fft.fft(halves*steer.TAPER,axis=2))**2
    return power[...,steer.CLOSE],power[...,steer.FAR]


def measure(channels, sensors, pos, native, steering_rate):
    (vv,vh),(vv_params,vh_params) = channels,sensors
    good,times,bins,ranges = geometry(vv,vv_params,pos,native)
    vh_ok,*_ = geometry(vh,vh_params,pos,native)
    good &= vh_ok
    out = np.full((len(pos),5),np.nan)
    if not good.any():
        return out
    times,bins = times[good],bins[good]
    idx = bins.astype(int)
    fraction = bins-idx
    samples = (1.-fraction)*vv[times[:,:,None],idx]+fraction*vv[times[:,:,None],idx+1]
    center,row,_ = pos[good].T
    midpoint = center-.5
    radar = native.radar
    _,f,k = radar.phase_coordinates(vv_params,midpoint[:,None],row[:,None],ranges[good])
    wavelength,prf = vv_params[3],vv_params[1]
    annotation = steering_rate(vv_params[0].safe_path,wavelength)/prf**2
    old,_,corr,_ = steer.phase_charges(times-midpoint[:,None],f,k,annotation)
    target,guard = transform(samples,corr)
    original_target,original_guard = transform(samples,old)
    out[good,0] = steer.broadband_contrast(samples)
    out[good,1:4] = np.column_stack([empirical_exceedance(target,guard,index)
                                      for index in (SAME,SHIFT,BROAD)])
    out[good,4] = empirical_exceedance(original_target,original_guard,SAME)
    return out


def readouts(day, needed, native, steering_rate):
    scopes = tuple(needed)
    unique,inverse = np.unique(np.vstack([needed[s] for s in scopes]).astype(int),
                               axis=0,return_inverse=True)
    files,_ = native.radar.raw_paths(day)
    locations,geometries = native.choose_crops(day,unique,files)
    by_crop = defaultdict(list)
    for i,(key,pos,_) in locations.items():
        by_crop[key].append((i,pos))
    result = np.full((len(unique),5),np.nan)
    for key,rows in by_crop.items():
        _,_,vv,vh,_ = files[key]
        channels = (np.load(vv,mmap_mode="r",allow_pickle=False),np.load(vh,mmap_mode="r",allow_pickle=False))
        for start in range(0,len(rows),32):
            i,pos = map(np.asarray,zip(*rows[start:start+32]))
            result[i] = measure(channels,geometries[key],pos,native,steering_rate)
    spans = np.cumsum([0]+[len(needed[s]) for s in scopes])
    by_scope = {s:result[inverse[a:b]] for s,a,b in zip(scopes,spans[:-1],spans[1:],strict=True)}
    print(day,{s:int(np.isfinite(x).all(1).sum()) for s,x in by_scope.items()},flush=True)
    return by_scope


def load():
    probe = runpy.run_path(str(PUBLIC/"west_ocn_native_compare/chirp_probe.py"))
    source = probe["ref"]["old"]["read_day"].__globals__

    def features(data,day,needed):
        return readouts(day,needed,probe["native"],probe["steering_from_annotation"])

    source["ARMS"] = ARMS
    source["raw_features"] = features
    return SimpleNamespace(**source)


def by_purpose(r, frames, arm, onset, cap):
    tagged = {}
    for day,(calls,graph,penalties,_) in frames.items():
        shifted = calls.copy()
        shifted[:,0] -= phase_penalty(penalties[arm],onset,cap)
        tagged[day] = graph.mark(shifted[shifted[:,0]>=r.CUT])
    return tagged


def strict_vote(r, dates, arm, onset, cap, n, area):
    score = r.engine.earlier_score
    raw = r.engine.rank_inputs(by_purpose(r,dates,arm,onset,cap))
    high = score.snapshot(raw,r.CUT,n,area)
    strict = score.snapshot(raw,score.summarize(raw,n,area)["cal_strict"],n,area)
    return {"onset":onset,"cap":cap,"high":high,"strict":strict}


def pref(row):
    strict = row["strict"]
    known = lambda x: x["breakdown"].get("explicit_nonship",0)
    low = (-strict["tp"],known(strict),strict["fp"]) if strict else (0,0,0)
    return (*low,known(row["high"]),row["high"]["fp"],row["cap"],-row["onset"])


def ship_ids(marked):
    return {(d,k) for d,rows in marked.items() for _,role,k,_ in rows if role=="tp"}


def select(r,calibration,n,area):
    baseline = strict_vote(r,calibration,ARMS[0],0.,0.,n,area)
    floor = {d:v["tp"] for d,v in baseline["high"]["days"].items()}
    assert floor == {"20200719":22,"20200724":49}
    chosen = {}
    for arm in ARMS:
        rows = [strict_vote(r,calibration,arm,q,w,n,area) for q,w in OPTIONS]
        acceptable = [row for row in rows if all(row["high"]["days"][d].get("tp",0)>=k
                                                for d,k in floor.items())]
        chosen[arm] = {"selected":min(acceptable,key=pref),"trials":rows}
    return baseline,floor,chosen


def stage(r, data, project, rows, models, n, area, scope, baseline, chosen):
    engine = r.engine
    score = engine.earlier_score
    frames = {d:r.candidate_frame(data,project,d,scope,x[scope],models) for d,x in rows.items()}
    orig = by_purpose(r,frames,ARMS[0],0.,0.)
    original = ship_ids(orig)

    def summary(tagged, early):
        bank = engine.rank_inputs(tagged)
        strict = early["strict"]
        matched = ship_ids(tagged)
        return {"original_high_cut":score.snapshot(bank,r.CUT,n,area),
                "july_strict_cut":score.snapshot(bank,strict["threshold"] if strict else None,n,area),
                "known_ship_turnover":{"gained":len(matched-original),"lost":len(original-matched)},
                "retrospective":engine.points(bank,n,area,engine.RETRO)}

    report = {"paired_support":{d:v[-1] for d,v in frames.items()},
              "ship_refs":n,"area_km2":area,"extra_budget":int(area//1000),
              "original":summary(orig,baseline),"arms":{}}
    for arm,run in chosen.items():
        selected = run["selected"]
        measured = by_purpose(r,frames,arm,selected["onset"],selected["cap"])
        equal = engine.rank_inputs(by_purpose(r,frames,arm,.25,.5))
        report["arms"][arm] = {"onset":selected["onset"],"cap":selected["cap"],
                               "locked":summary(measured,selected),
                               "equal_gate":score.snapshot(equal,r.CUT,n,area)}
    print(scope,{arm:(v["locked"]["original_high_cut"]["tp"],v["locked"]["original_high_cut"]["fp"])
                 for arm,v in report["arms"].items()},flush=True)
    return report


def run(data, project, output):
    r = load()
    e = r.engine
    early = {}
    for day in r.wind["EARLY"]:
        train = day == r.NATIVE
        early[day],y = r.read_day(data,project,day,("train","full") if train else ("full",),train)
        if train:
            models,training = r.fit(early[day]["train"],y)
    calibration = {d:r.candidate_frame(data,project,d,"full",x["full"],models) for d,x in early.items()}
    n,area = e.EXPECTED_TRAIN_AND_LOCK
    baseline,floor,chosen = select(r,calibration,n,area)
    receipt = {"training":training,"early_signal_support":{d:x[-1] for d,x in calibration.items()},
               "area_km2":area,"reference_ships":n,"per_date_high_hit_floor":floor,
               "original":baseline,"arms":chosen,"late_reference_read_before_lock":False}
    lock = output/"lock.json"
    e.save(lock,receipt)
    fingerprint = sha256(lock.read_bytes()).hexdigest()
    print("July lock",fingerprint,{arm:(v["selected"]["onset"],v["selected"]["cap"])
                                    for arm,v in chosen.items()},flush=True)

    rows = {d:r.read_day(data,project,d,tuple(e.SCOPES))[0] for d in r.wind["LATE"]}
    results = {scope:stage(r,data,project,rows,models,n,area,scope,baseline,chosen)
               for scope,(area,n) in e.SCOPES.items()}
    e.save(output/"results.json",{"july_lock_sha256":fingerprint,"method_uses_only_vv_signal":True,
                                "common_vv_vh_geometric_admission":True,"samples_saved":False,
                                "formal_confirmation_scored":False,"scopes":results})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    sys.path[:0] = [str(args.project/x) for x in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
