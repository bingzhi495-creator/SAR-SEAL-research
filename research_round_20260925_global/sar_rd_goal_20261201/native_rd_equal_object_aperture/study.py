"""Fit and compare equal-object native range–Doppler aperture schedules."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "native_rd_parent_teacher"
LENGTHS = (8, 16, 32, 64, 128)
ROUNDS = (300, 500)
SEEDS = (11, 29, 47)
BATCH = 24
LABELS = tuple(map(str,LENGTHS)) + ("mixed",)
FILES = ("lock.json", "results.json")


def centered(a, width):
    if width not in LENGTHS or a.shape[-2:] != (128,33):
        raise ValueError("Expected 128 measured pulses times 33 range columns")
    first = (128-width)//2
    return a[..., first:first+width, :]


def rd_features(x):
    if x.ndim != 2 or x.shape not in {(t,33) for t in LENGTHS} or not np.isfinite(x).all():
        raise ValueError("Expected a finite native window")
    tapered = np.asarray(x, dtype=np.complex128) * np.hanning(len(x))[:,None]
    energy = (np.abs(tapered)**2).sum()
    if energy <= 0:
        raise ValueError("Zero power after measured-window taper")
    power = np.abs(np.fft.fftshift(np.fft.fft(tapered,axis=0,norm="ortho"),axes=0))**2
    residual = abs(power.sum()/energy-1)
    core = power[:,14:19]
    sides = power[:,np.r_[0:11,22:33]]
    cap = max(float(power.mean())*1e-12,np.finfo(float).tiny)
    background = max(float(np.quantile(sides,.75)),cap)
    nearby = np.pad(power[:,13:20], ((1,1),(0,0)),mode="wrap")
    pooled = sliding_window_view(nearby,(3,3)).mean(axis=(-2,-1)).max()
    _,strong_col = np.unravel_index(core.argmax(),core.shape)
    strongest = core[:,strong_col]
    probability = strongest/strongest.sum()
    nonzero = probability[probability>0]
    entropy = -(nonzero*np.log(nonzero)).sum()/np.log(len(x))
    gains = 10*np.log10(np.maximum([core.max(),pooled,core.mean()],cap)/
                        [background,background,max(float(sides.mean()),cap)])
    return np.r_[gains,entropy],float(residual)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ordinary_cohort(project,data):
    sys.path.insert(0,str(PARENT))
    source = runpy.run_path(str(PARENT/"materialize.py"))
    candidates,_ = source["ordinary_selected"](project,data)
    origins = source["GROUPS"]
    fit = set(origins["fit"])
    pair = set(origins["acquisition_held_out"])
    labels, dates, beams, values = [],[],[],[]
    errors = []
    parents = {"fit":set(), "held":set(), "cal":set()}
    for row in candidates:
        raw = row["anchor"][3]
        with_window = np.load(raw,mmap_mode="r",allow_pickle=False)[row["bounds"][0]]
        if with_window.shape != (128,33) or with_window.dtype != np.complex64:
            raise ValueError("Ordinary common native source shape changed")
        features, parseval = zip(*(rd_features(centered(with_window,n)) for n in LENGTHS),strict=True)
        day = row["day"]
        parents["fit" if day in fit else "held" if day in pair else "cal"].add(row["parent"])
        dates.append(day)
        labels.append(row["label"])
        beams.append(row["iw"])
        values.append(features)
        errors.extend(parseval)
    day = np.asarray(dates)
    y = np.asarray(labels,dtype=int)
    wave = np.asarray(beams,dtype=int)
    used = Counter(zip(dates,labels,strict=True))
    original = json.loads((ROOT/"native_rd_parent_split_admission"/"admission.json").read_bytes())
    for date, item in original["by_date"].items():
        proof = item["counts_by_length"]["128"]
        assert used[date,1]==proof["physically_paired_ship"]
        assert used[date,0]==proof["physically_paired_explicit_nonship"]
    assert len(candidates)==306 and max(errors)<1e-12
    assert len(set.union(*parents.values()))==sum(len(v) for v in parents.values())
    receipts = dict(known_objects=len(y), partitions={k:len(v) for k,v in parents.items()},
                    by_day={str(k):dict(ship=used[k,1],explicit_nonship=used[k,0]) for k in sorted(set(dates))},
                    max_parseval_relative_error=max(errors), no_rows_or_waveforms_saved=True,
                    parent_data_receipt_sha256=digest(ROOT/"native_rd_parent_split_admission"/"admission.json"))
    return np.stack(values), y, day, wave, receipts


def make_dataset(x):
    mean = np.concatenate((x.mean(axis=0),x.mean(axis=(0,1))[None]))
    scale = np.maximum(np.concatenate((x.std(axis=0),x.std(axis=(0,1))[None])),1e-5)
    return mean,scale


def index_batches(labels,seed,steps):
    rng = np.random.default_rng(np.random.SeedSequence([seed,1]))
    sides = [rng.choice(np.flatnonzero(labels==role),(steps,BATCH//2)) for role in (0,1)]
    return np.column_stack(sides)


def train_and_score(x,y,targets,rounds,seed):
    steps=ceil(rounds*len(y)/BATCH)
    mean,scale=make_dataset(x)
    transposed=np.moveaxis(x,1,0)
    standardized=(transposed-mean[:-1,None])/scale[:-1,None]
    extra=(x-mean[-1])/scale[-1]
    batches=index_batches(y,seed,steps)
    length_index=np.random.default_rng(np.random.SeedSequence([seed,8])).integers(
        0,len(LENGTHS),size=(steps,BATCH))
    init=np.random.default_rng(seed).normal(0,.05,5)
    weights=np.tile(init,(len(LABELS),1))
    m,v=np.zeros_like(weights),np.zeros_like(weights)
    for idx,(pairs,widths) in enumerate(zip(batches,length_index,strict=True),start=1):
        rows=np.concatenate((standardized[:,pairs],extra[pairs,widths][None]),axis=0)
        logits=np.einsum("abf,af->ab",rows,weights[:,:-1])+weights[:,-1,None]
        errors=expit(logits)-y[pairs]
        grad=np.column_stack((np.einsum("abf,ab->af",rows,errors)/BATCH,errors.mean(axis=1)))
        m=.9*m+.1*grad
        v=.999*v+.001*grad**2
        lr=.00002+(.002-.00002)*(1+np.cos(np.pi*(idx-1)/(steps-1)))/2
        weights[:,:-1] *= 1-lr*.01
        weights -= lr*(m/(1-.9**idx))/(np.sqrt(v/(1-.999**idx))+1e-8)
    normalized=(targets[None]-mean[:,None,None])/scale[:,None,None]
    logits=np.einsum("atlf,af->atl",normalized,weights[:,:-1])+weights[:,-1,None,None]
    return logits,steps


def views(x,y,targets,rounds):
    seeds=[]
    for seed in SEEDS:
        logits,steps=train_and_score(x,y,targets,rounds,seed)
        seeds.append(logits)
    z=np.stack(seeds,axis=1)
    values={}
    for name in ("separate","only128","mixed"):
        for j,width in enumerate(LENGTHS):
            index=j if name=="separate" else (-2 if name=="only128" else -1)
            values[f"{name}/{width}/{rounds}"]=z[index,:,:,j]
    return values,steps


def report_points(output,x,y,dates,beam,cohort):
    api=runpy.run_path(str(PARENT/"evaluate.py"))
    fit=np.isin(dates,sorted(api["FIT"]))
    held=np.isin(dates,sorted(api["HELD"]))
    y_fit=y[fit]
    days=dates[fit]
    assert (len(y_fit),len(y[held]))==(137,156)
    api["require_parent_counts"](y_fit,days,api["FIT"],(93,44))
    out={}
    training={}
    for fold in np.unique(days):
        query=days==fold
        study=x[fit]
        receipts={}
        for rounds in ROUNDS:
            scores,steps=views(study[~query],y_fit[~query],study[query],rounds)
            receipts[rounds]=dict(rows=int((~query).sum()),updates=steps,slots=steps*BATCH)
            for name,a in scores.items():
                out.setdefault(name,np.full((len(SEEDS),len(days)),np.nan))[:,query]=a
        training[str(fold)]=receipts
        print("Fitted independent aperture fold",fold,receipts,flush=True)
    for j,width in enumerate(LENGTHS):
        for i,name in enumerate(("peak","pool")):
            out[f"physics_{name}/{width}"]=np.tile(x[fit,j,i],(len(SEEDS),1))
    choices={}
    for key,preds in out.items():
        assert np.isfinite(preds).all()
        threshold,point=api["best_at_recall"](y_fit,preds.mean(axis=0),api["minimum_ship_hits"](int(y_fit.sum())))
        choices[key]=dict(threshold=threshold,fold_out=point)
    lock=output/"lock.json"
    save(lock,dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),ordinary_cohort=cohort,folds=training,
                   seeds=SEEDS, batch_size=BATCH,parameters=5,choices=choices,held_used_to_choose_threshold=False,
                   formal_confirmation_scored=False))
    print("Fixed",len(choices),"operating points",flush=True)
    predicted={}
    last={}
    for budget in ROUNDS:
        values,steps=views(x[fit],y_fit,x[held],budget)
        predicted.update(values);last[budget]=dict(rows=int(fit.sum()),updates=steps,slots=steps*BATCH)
    for j,width in enumerate(LENGTHS):
        for i,name in enumerate(("peak","pool")):
            predicted[f"physics_{name}/{width}"]=np.tile(x[held,j,i],(len(SEEDS),1))
    yr,dr,br=y[held],dates[held],beam[held]
    api["require_parent_counts"](yr,dr,api["HELD"],(119,37))
    scores={}
    for name,preds in predicted.items():
        cut=choices[name]["threshold"]
        value=api["checkpoint"](yr,preds,dr,br,cut)
        if name.startswith("only128/"):
            budget=name.rsplit("/",1)[-1]
            source_cut=choices[f"only128/128/{budget}"]["threshold"]
            value["direct_128_frozen_threshold"]=api["point"](yr,preds.mean(axis=0),source_cut)
        scores[name]=value
    save(output/"results.json",dict(lock_sha256=digest(lock),final_fit=last,
            split_covers_locator_windows_only=True,by_arm=scores,formal_confirmation_scored=False))
    print("Scored",len(scores),"arms on four historical parent acquisitions",flush=True)


def save(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if any((HERE/f).exists()!=a.verify for f in FILES):
        p.error("Check expected first-run or existing verification receipts")
    with TemporaryDirectory(prefix="native_equal_aperture_",dir=a.data) as run:
        scratch=Path(run)
        report_points(scratch,*ordinary_cohort(a.project,a.data))
        for f in FILES:
            if a.verify:
                if (scratch/f).read_bytes()!=(HERE/f).read_bytes():
                    raise ValueError(f"Independent aperture study differed: {f}")
            else:
                (scratch/f).replace(HERE/f)
    if a.verify:
        save(HERE/"verification.json",dict(byte_exact={name:digest(HERE/name) for name in FILES},
                                           formal_confirmation_scored=False))


if __name__=="__main__":
    main()
