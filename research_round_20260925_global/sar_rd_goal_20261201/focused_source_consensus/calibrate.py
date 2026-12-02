"""Calibrate a local staggered-phase readout using measured historical focused VH only."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile
import torch

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT", "D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
WORK = DATA / HERE.name
sys.path.insert(0, str(ROOT / "denmark_source_transfer"))
from prepare_source import frames, native_inverse, samples
from model import network, relative, scores

OLD = 0.5868316292762756
SEEDS = (11, 29, 47)
CORNERS = ((-3,-3),(-3,3),(3,-3),(3,3))
OFFSETS = [(a,b) for a in (-9,-3,3,9) for b in (-9,-3,3,9)]
HEADS = ("anchor_logit_cubic", "consensus_logit")
AXES = ("centre", "anchor", "mean", "second")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def source():
    src = ROOT / "source_sea_background"
    model_meta = read(src/"source.json")["models"]["sea_background"]
    nets = []
    for seed in SEEDS:
        mod = network()
        mod.load_state_dict(torch.load(src/"private"/f"sea_background_{seed}.pt", map_location="cpu", weights_only=True))
        receipt = hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in mod.parameters())).hexdigest()
        assert receipt == model_meta["seeds"][str(seed)]["final_parameters_sha256"]
        nets.append(mod.eval())
    weak = np.load(src/"private/weak.npz", allow_pickle=False)
    old = np.load(ROOT/"denmark_source_transfer/private/coarse_source.npz", allow_pickle=False)
    scenes, days, cats, cubes, centres, comparisons = [], [], [], [], [], []
    for i, (entry, lab, ll) in enumerate(frames(DATA/"external_focused_objects")):
        if not entry["source_holdout"]:
            continue
        folder = DATA/"external_focused_objects"/entry["grd_measured"]
        field = weak["scene"] == i
        labels = np.r_[lab, np.full(field.sum(),2)]
        old_power = np.concatenate([old["power"][old["scene"]==i], weak["power"][field]])
        locs = np.vstack((ll,weak["ll"][field]))
        rc = np.rint(native_inverse(folder/"vh.xml",locs)[0]).astype(int)
        probabilities = np.full((len(nets),len(rc),len(OFFSETS)+1), np.nan)
        with tifffile.TiffFile(BytesIO((folder/"tiff_head.bin").read_bytes())) as tf:
            for j, offset in enumerate([(0,0),*OFFSETS]):
                power, good = samples(tf.pages[0], folder, tf.byteorder, rc + offset)
                power = power.astype(np.float32)
                if j == 0:
                    assert len(good)==len(rc)
                    np.testing.assert_array_equal(power, old_power)
                if len(good):
                    x = relative(power)
                    for k, net in enumerate(nets):
                        probabilities[k,good,j] = scores(net,x)
        cubes.append(probabilities[:,:,1:])
        centres.append(probabilities[:,:,0])
        cats.extend(labels)
        days.extend([entry["date"]]*len(labels))
        scenes.extend([i]*len(labels))
    cubes = np.concatenate(cubes, axis=1)
    centres = np.concatenate(centres, axis=1)
    day, labels = np.array(days), np.array(cats)
    # Reproduce all old fixed-threshold source selections before the new calibration.
    for group in ("calibration", "last_holdout", "all_holdout"):
        use = ((day!="20200620") if group=="calibration" else
               (day=="20200620") if group=="last_holdout" else np.ones(len(day),bool))
        sel = centres.mean(0).astype("float32").astype(float)>=OLD
        rows = {k:int((use & (labels==z) & sel).sum()) for k,z in (("ships",1),("explicit_nonships",0),("weak_background",2))}
        assert rows == model_meta[group]["selected"]
        comparisons.append(group)
    return day, labels, cubes, centres, dict(products=len(set(scenes)), dates=sorted(set(days)), original_power_exact=True,
        old_probability_threshold_source_counts_reproduced=comparisons)


def contextual(cube, centre):
    own_idx = [OFFSETS.index(v) for v in CORNERS]
    valid = np.isfinite(cube[:,own_idx]).any(axis=1)
    own = np.argmax(np.where(np.isfinite(cube[:,own_idx]),cube[:,own_idx],-np.inf),axis=1)
    features = np.full((len(cube),4), np.nan)
    full = np.zeros(len(cube),bool)
    features[:,0] = centre
    for row in np.flatnonzero(valid):
        y,x = CORNERS[own[row]]
        anchor = cube[row,OFFSETS.index((y,x))]
        raw = [[(0,0)], [(0,-6),(0,6)], [(-6,0),(6,0)], [(-6,-6),(-6,6),(6,-6),(6,6)]]
        values = []
        for pixels in raw:
            group = np.array([cube[row,OFFSETS.index((y+dy,x+dx))] for dy,dx in pixels])
            if np.isfinite(group).any():
                values.append(float(np.nanmean(group)))
        full[row] = len(values)==4
        features[row,1] = anchor
        features[row,2:4] = [np.mean(values),sorted(values)[-2]] if full[row] else anchor
    return features, full


def predictors(raw, head):
    p = np.clip(np.asarray(raw, dtype=float),1e-5,1-1e-5)
    logits = np.log(p) - np.log1p(-p)
    if head=="anchor_logit_cubic":
        x = logits[:,0]
        return np.column_stack((x,x**2,x**3))
    if head=="consensus_logit":
        return logits
    raise ValueError(head)


def apply(raw, head, pars):
    """raw[:,0:3] = own anchor probability, four-parity mean, second highest."""
    x = predictors(raw, head)
    v = ((x-np.asarray(pars["mean"]))/np.asarray(pars["scale"])) @ np.asarray(pars["weights"])+pars["intercept"]
    return 1./(1.+np.exp(-np.clip(v,-700,700)))


def fit(raw, y, head):
    a = predictors(raw,head)
    mean, scale = a.mean(0), a.std(0)
    scale[scale==0] = 1
    weights = np.empty(len(a))
    for label,total in ((1,.5),(0,.25),(2,.25)):
        weights[y==label] = len(a)*total/(y==label).sum()
    model = LogisticRegression(C=1.,solver="lbfgs",max_iter=1000,tol=1e-10).fit((a-mean)/scale, y==1,sample_weight=weights)
    pars = dict(mean=mean.tolist(),scale=scale.tolist(),weights=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    assert np.max(abs(model.predict_proba((a-mean)/scale)[:,1]-apply(raw,head,pars))) < 5e-14
    return pars


def threshold(y,p):
    for t in np.r_[np.unique(p),np.nextafter(p.max(),np.inf)]:
        if all(np.mean(p[y==k]>=t)<=.05 for k in (0,2)):
            return float(t)
    raise AssertionError("A threshold above all observations must qualify.")


def metrics(y,p,t):
    def at(cut):
        return {k:int(((p>=cut)&(y==v)).sum()) for k,v in (("ship",1),("explicit",0),("weak",2))}
    out = dict(locked=at(t),old_numerical_cut=at(OLD))
    for name,use in (("all",np.ones(len(y),bool)),("explicit",y!=2),("weak",y!=0)):
        truth = y[use]==1
        out[name] = dict(auc=float(roc_auc_score(truth,p[use])),ap=float(average_precision_score(truth,p[use])))
    return out


def intervals(y, predictions):
    rng = np.random.default_rng(3103)
    out = {}
    for name,filt in (("all",[0,1,2]),("explicit",[0,1]),("weak",[1,2])):
        vals = []
        for _ in range(1000):
            ix = np.concatenate([rng.choice(np.flatnonzero(y==k),size=(y==k).sum(),replace=True) for k in filt])
            yy = y[ix]==1
            b, c = (predictions[k][ix] for k in HEADS)
            vals.append((roc_auc_score(yy,c)-roc_auc_score(yy,b),average_precision_score(yy,c)-average_precision_score(yy,b)))
        out[name]=dict(auc_diff_ci95=np.percentile(np.asarray(vals)[:,0],[2.5,97.5]).tolist(),
                       ap_diff_ci95=np.percentile(np.asarray(vals)[:,1],[2.5,97.5]).tolist())
    return out


def run():
    torch.set_num_threads(1)
    WORK.mkdir(exist_ok=True,parents=True)
    day,y,cube,central,evidence = source()
    assert tuple(np.unique(day))==("20200427","20200527","20200620")
    readouts, parameters = {}, {}
    for mode in ("ensemble",*map(str,SEEDS)):
        if mode == "ensemble":
            measured, ctr = cube.astype(np.float32).mean(0).astype(float),central.astype(np.float32).mean(0).astype(float)
        else:
            n = SEEDS.index(int(mode))
            measured, ctr = cube[n], central[n]
        feat, full = contextual(measured,ctr)
        ok = np.isfinite(feat).all(1)
        train, held = (day!="20200620") & ok, (day=="20200620") & ok
        raw = feat[:,1:]
        models = {k:fit(raw[train],y[train],k) for k in HEADS}
        predictions = {k:feat[:,i] for i,k in enumerate(AXES)}
        for k in HEADS:
            predictions[k] = apply(raw,k,models[k])
        thresholds = {k:threshold(y[train],s[train]) for k,s in predictions.items()}
        rows = {}
        for name, use in (("calibration",train),("20200427",(day=="20200427")&ok),
                           ("20200527",(day=="20200527")&ok),("20200620",held)):
            rows[name] = {k:metrics(y[use],p[use],thresholds[k]) for k,p in predictions.items()}
        readouts[mode] = dict(item_counts_by_day={d:{k:dict(available=int((ok&(day==d)&(y==i)).sum()),
            full=int((full&(day==d)&(y==i)).sum()),original=int(((day==d)&(y==i)).sum()))
            for k,i in (("ship",1),("explicit",0),("weak",2))} for d in np.unique(day)},
            locked_thresholds=thresholds, measurements=rows)
        parameters[mode]=dict(models=models,thresholds=thresholds)
        if mode=="ensemble":
            readouts[mode]["source_holdout_consensus_minus_anchor_cubic"] = intervals(y[held],{k:p[held] for k,p in predictions.items()})
    private = WORK/"readout.json"
    write(private,dict(schema=1,uses_target_labels=False, inputs=["own_score","four_phase_mean","four_phase_second_highest"],
                       source_date_split=["20200427","20200527","20200620"],readouts=parameters))
    write(HERE/"results.json",dict(protocol_sha256=hashlib.sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        calibration_agreement_artifact_sha256=hashlib.sha256(private.read_bytes()).hexdigest(),source_evidence=evidence,
        source_domain="Focused VH at measured ground offsets; all classes use the same local four-anchor rule.",
        true_detector_area_km2=None,true_sea_precision=None,readouts=readouts))
    print("Completed historical focused-source readouts")


if __name__=="__main__":
    run()
