"""Compare fixed-capacity spectral alignment rules in known-object windows."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODES = ("brightness","signed","opposite","zero","average")
ROLE = {"True":1,"False":0}
MEMBER = re.compile(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy")


def format_result(path, data):
    path.write_bytes((json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))


def shifted(spectrum, offset):
    base = int(np.floor(offset))
    fraction = offset-base
    return np.roll(spectrum,base)*(1-fraction)+np.roll(spectrum,base+1)*fraction


def feature_sets(signal, shift_bins):
    if signal.shape!=(128,33) or not np.iscomplexobj(signal) or not np.isfinite(signal).all():
        raise ValueError("Expected a complete 128 by 33 complex window")
    mid = signal[32:96]
    whole = abs(np.fft.fft(mid*np.hanning(64)[:,None],axis=0,norm="ortho"))**2
    inside = np.quantile(whole[:,8:25],.95)
    outside = np.median(np.concatenate((whole[:,:8],whole[:,25:]), axis=1))
    floor = max(float(whole.max())*1e-12,1e-300)
    brightness = 10*np.log10((inside+floor)/(outside+floor))
    views = signal[4:124].reshape(3,40,33).astype(np.complex128)
    power = abs(np.fft.fft(views*np.hanning(40)[None,:,None],axis=1,norm="ortho"))**2

    def describe(p, step):
        core = p[:,:,8:25].mean(axis=2)
        flanks = np.concatenate((p[:,:,:8],p[:,:,25:]),axis=2).mean(axis=2)
        excess = np.maximum(core-flanks,0)
        norm = excess.sum(axis=1,keepdims=True)
        spectra = np.divide(excess,norm,out=np.full_like(excess,1/40),where=norm>0)
        aligned = [shifted(spectra[k],o) for k,o in enumerate((step,0,-step))]
        concentrated = [float(np.sum(q*q)) for q in spectra]
        pairs = [float(np.sqrt(aligned[i]*aligned[j]).sum()) for i,j in ((0,1),(1,2),(0,2))]
        avg = core.sum(axis=1)
        eps = max(float(avg.max())*1e-12,1e-300)
        envelope = [float(np.log((avg[i]+eps)/(avg[1]+eps))) for i in (0,2)]
        return np.array([brightness,*concentrated,*pairs,*envelope])

    return {
        "brightness":np.array([brightness]),
        "signed":describe(power,shift_bins),
        "opposite":describe(power,-shift_bins),
        "zero":describe(power,0.0),
        "average":describe(np.broadcast_to(power.mean(axis=0),power.shape),0.0),
    }


def azimuth_rate(geometry, label, column):
    from rc_geolocation import _annotation

    ann = _annotation(geometry.safe_path)
    if ann.findtext(".//adsHeader/polarisation") != "VH":
        raise ValueError("Expected the paired cross-polarized geometry")
    az_row = int(label.findtext("ProcessingData/Corner_Coord/SARData_Line").split()[0])
    burst_id = az_row // len(geometry.first_valid)
    node = ann.findall(".//azimuthFmRate")[burst_id]
    origin = float(node.findtext("t0"))
    coefficients = np.fromstring(node.findtext("azimuthFmRatePolynomial"),sep=" ")
    base = float(ann.findtext(".//imageInformation/slantRangeTime"))
    spacing = float(ann.findtext(".//rangePixelSpacing"))
    delay = base + 2*(geometry.first_sample-1+column)*spacing/299792458
    prf = float(ann.findtext(".//prf"))
    if prf <= 0:
        raise ValueError("Nonpositive PRF")
    return float(np.polynomial.polynomial.polyval(delay-origin,coefficients)),prf


def candidate(path, label, obj, safe_root):
    from rc_geolocation import ChipGeometry

    signal = np.load(path,mmap_mode="r",allow_pickle=False)
    if signal.ndim!=2 or signal.shape[1]!=512 or signal.dtype!=np.complex64:
        raise ValueError("Invalid native waveform format")
    geom = ChipGeometry.from_metadata(label,safe_root,signal.shape)
    c = obj.find("Centroid_Position")
    row = float(c.findtext("Scene_Line"))-1
    col = float(c.findtext("Scene_Sample"))-1
    pulse = float(geom.pulse(row))
    t,r = np.floor(np.array([pulse,col])+.5).astype(int)
    p,c = np.arange(t-64,t+64),np.arange(r-16,r+17)
    if not geom.valid(p[:,None],c[None,:]).all():
        return None
    values = signal[p[0]:p[-1]+1,c[0]:c[-1]+1]
    rate,prf = azimuth_rate(geom,label,col)
    return feature_sets(values, rate*(40/prf)*(40/prf))


def training(project, data):
    sys.path.insert(0,str(ROOT/"native_rd_crop_classification"))
    from prepare import census, native_locations

    _, admission = census(project)
    files = native_locations(project,data)
    groups = {}
    stats = defaultdict(Counter)
    for chip in sorted(admission,key=int):
        row = admission[chip]
        day = row["day"]
        name = str(row["label"])
        stats[day]["admitted_reference_"+name] += 1
        if chip not in files:
            stats[day]["unavailable_waveform_"+name] += 1
            continue
        label = ET.parse(project/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{chip}.xml").getroot()
        obj, = label.findall(".//List_of_ships/Ship")
        features = candidate(files[chip],label,obj,project/"engineering_local/safe_annotations")
        if features is None:
            stats[day]["incomplete_128x33_"+name] += 1
            continue
        product = label.findtext("SARData/SARProduct")
        swath = label.findtext("SARData/SLCSwath")
        if ROLE[obj.findtext("Is_Vessel")]!=row["label"] or swath!=row["swath"]:
            raise ValueError("Reference identity differs from prior intake")
        key = product,row["event"]
        priority = row["margin"],-int(chip)
        if key not in groups or priority>groups[key][0]:
            groups[key] = (priority,(product,swath,row["label"],features))
    return [r for _,r in groups.values()],stats


def validation(project):
    prefix = ROOT/"opensar_public_signal_prefix"
    sys.path.insert(0,str(ROOT/"local_rd_input"))
    spec = spec_from_file_location("public_opensar_prefix",prefix/"study.py")
    source = module_from_spec(spec)
    spec.loader.exec_module(source)
    labels = source.label_map(source.fetch_archive("val","labels")[0],"val")
    upstream = json.loads((project/"engineering_local/train_val_event_map.json").read_bytes())["events_by_product"]
    paths = {MEMBER.fullmatch(f.name)[1]:f for f in
             (project/"weak_ranking/val_private").glob("*-vh-*-VD_*_rescaled.npy")}
    if set(paths)!=set(labels):
        raise ValueError("Expected complete ordinary VH validation cache")
    groups = {}
    stats = defaultdict(Counter)
    for chip in sorted(labels,key=int):
        label = labels[chip]
        product = label.findtext("SARData/SARProduct")
        swath = label.findtext("SARData/SLCSwath")
        for obj in label.findall(".//List_of_ships/Ship"):
            role = ROLE.get(obj.findtext("Is_Vessel"))
            if role is None or obj.findtext("Confidence",default="").upper() not in ("HIGH","MEDIUM"):
                continue
            c = obj.find("Centroid_Position")
            lat,lon = (float(c.findtext(k)) for k in ("Latitude","Longitude"))
            ref = upstream[product][f"{lat:.7f},{lon:.7f}"]
            if ref["is_vessel"] is None:
                stats[product]["source_unknown_excluded"] += 1
                continue
            if ref["confidence"]!=obj.findtext("Confidence").upper() or int(ref["is_vessel"])!=role:
                raise ValueError("Source and release identities differ")
            stats[product]["high_or_medium_label_"+str(role)] += 1
            key = (product,ref["detect_id"])
            if key in groups:
                if groups[key][2]!=role:
                    raise ValueError("Disagreeing roles for a validation identity")
                continue
            features = candidate(paths[chip],label,obj,project/"engineering_local/safe_annotations")
            if features is not None:
                groups[key] = (product,swath,role,features)
    return list(groups.values()),stats


def arrays(rows,mode):
    return np.vstack([x[3][mode] for x in rows]), np.array([x[2] for x in rows])


def fit(rows, mode):
    x,y = arrays(rows,mode)
    group = [item[:3] for item in rows]
    counts = Counter(group)
    w = np.array([1/counts[key] for key in group])
    w *= len(w)/w.sum()
    mean = np.average(x,axis=0,weights=w)
    std = np.sqrt(np.average((x-mean)**2,axis=0,weights=w))
    std = np.where(std<1e-8,1,std)
    model = LogisticRegression(C=1.0,max_iter=2000,tol=1e-10,solver="lbfgs")
    model.fit((x-mean)/std,y,sample_weight=w)
    if model.n_iter_[0]>=2000:
        raise ValueError("Model did not converge")
    weights = np.r_[mean,std,model.coef_[0],model.intercept_]
    return weights, lambda z: model.decision_function((z-mean)/std)


def score(rows, mode, predictor):
    return predictor(arrays(rows,mode)[0])


def recall80(y,s):
    positives = np.sort(s[y==1])
    return float(positives[len(positives) - int(np.ceil(.8*len(positives)))])


def rank_counts(labels,values):
    d = values[labels==1,None]-values[labels==0]
    return dict(pairs=d.size,wins=int((d>0).sum()),ties=int((d==0).sum()))


def outcome(rows,s,threshold):
    parents = sorted({r[0] for r in rows})
    within = {}
    y = np.array([r[2] for r in rows])
    cutoff = recall80(y,s)
    def tally(mask, t):
        accepted = s>=t
        return dict(ships=int((mask & (y==1)).sum()),nonships=int((mask & (y==0)).sum()),
                    detected_ships=int((mask & (y==1) & accepted).sum()),
                    retained_nonships=int((mask & (y==0) & accepted).sum()))

    for parent in parents:
        idx = np.array([r[0]==parent for r in rows])
        swaths = sorted({r[1] for r in rows if r[0]==parent})
        data = {}
        for swath in swaths:
            keep = idx & np.array([r[1]==swath for r in rows])
            data[swath] = rank_counts(y[keep],s[keep])
        within[parent] = dict(operating_point=tally(idx,threshold),same_swath=data)
    all_ = [x for scene in within.values() for x in scene["same_swath"].values()]
    pairs,wins,ties = (sum(d[k] for d in all_) for k in ("pairs","wins","ties"))
    every = np.ones(len(y),dtype=bool)
    return dict(by_parent=within, locked=tally(every,threshold),
                posthoc_80_percent=tally(every,cutoff),
                within_parent_swath=dict(pairs=pairs,wins=wins,ties=ties,auc=(wins+.5*ties)/pairs))


def compute(project,data,output,lock):
    train,train_audit = training(project,data)
    by_parent = sorted({r[0] for r in train})
    models = {}
    receipt = {}
    for mode in MODES:
        oof_rows,oof_values = [],[]
        for parent in by_parent:
            other = [r for r in train if r[0]!=parent]
            fold = [r for r in train if r[0]==parent]
            _,predict = fit(other,mode)
            oof_rows.extend(fold)
            oof_values.extend(score(fold,mode,predict))
        oof_values = np.array(oof_values)
        labels = np.array([r[2] for r in oof_rows])
        threshold = recall80(labels,oof_values)
        weights,predict = fit(train,mode)
        models[mode] = (predict,threshold)
        receipt[mode] = dict(threshold=threshold,model_parameters_sha256=sha256(weights.astype("<f8").tobytes()).hexdigest(),
                             train_out_of_fold=outcome(oof_rows,oof_values,threshold))
    format_result(lock,dict(train_audit=train_audit,train_parent_count=len(by_parent),model=receipt))
    val,val_audit = validation(project)
    if set(by_parent) & {r[0] for r in val}:
        raise ValueError("Training and validation overlap")
    result = {mode:outcome(val,score(val,mode,predict),thr) for mode,(predict,thr) in models.items()}
    format_result(output,dict(val_audit=val_audit,validation_parent_count=len({r[0] for r in val}),
                             modes=result,formal_scored_area_km2=0))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("project","data","output","lock"):
        cli.add_argument(arg,type=Path)
    args = cli.parse_args()
    compute(args.project,args.data,args.output,args.lock)
