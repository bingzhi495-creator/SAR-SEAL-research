"""Cross-check site weights using great-circle links and score comparisons with held date/swath/class fixed."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import rankdata

from sites import ROOT,HERE,DAYS,read,put


def hav(a,b):
    r1,t1=np.deg2rad(a).T
    r2,t2=np.deg2rad(b).T
    p=np.sin((r1[:,None]-r2)/2)**2+np.cos(r1[:,None])*np.cos(r2)*np.sin((t1[:,None]-t2)/2)**2
    return 12742017.6*np.arcsin(np.sqrt(np.minimum(p,1)))


def geo(data,z,ex):
    labels={str(r["patch"]):r["objects"] for r in read(ROOT/"chart_detection/charts_private/train/index_private.json")}
    key=np.r_[z["key"],ex["key"]]
    day=np.r_[z["day"],ex["day"]]
    y=np.r_[z["y"],ex["y"]]
    weights=np.load(data/HERE.name/"weights.npz")
    report={}
    for pool in ("single","expanded"):
        rows=[];n0=len(z["y"])
        for i,k in enumerate(key):
            if day[i] not in DAYS[:5] or y[i] or (i>=n0 and pool=="single"):continue
            assert all(o["is_vessel"]==False for o in labels[k])
            xml=ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml")
            items=xml.findall(".//List_of_ships/Ship/Centroid_Position")
            assert len(items)==len(labels[k])
            rows.extend([(i,day[i],float(v.findtext("Latitude")),float(v.findtext("Longitude"))) for v in items])
        chip=np.array([r[0] for r in rows]);date=np.array([r[1] for r in rows]);xy=np.array([r[2:] for r in rows])
        d=hav(xy,xy)
        joined=((d<=200)&(date[:,None]!=date))
        components=[];remaining=set(range(len(rows)))
        while remaining:
            stack=[remaining.pop()];comp=set(stack)
            while stack:
                live=remaining.intersection(np.flatnonzero(joined[stack.pop()]))
                stack.extend(live);remaining-=live;comp|=live
            components.append(sorted(comp))
        ndate=np.ones(len(rows),int)
        for comp in components:ndate[comp]=len(set(date[comp]))
        original=weights[pool+"_raw"]
        assert all(abs(np.mean(1./ndate[chip==i])-original[i])<1.e-12 for i in set(chip))
        target=np.column_stack((z["lat"],z["lon"]))
        close=hav(target,xy).min(1)<=200
        assert np.array_equal(close,weights[pool+"_close"])
        report[pool]=dict(verified_negative_chips=len(set(chip)),recomputed_sites=len(components),
            all_531_proximity_masks_identical=True)
    return report


def manual_cut(y,s):
    candidates=[np.nextafter(float(s.max()),np.inf),*sorted(set(s),reverse=True)]
    return max(candidates,key=lambda t: (np.mean(s[y==1]>=t)+np.mean(s[y==0]<t),t))


def auc(y,s):
    p=int(y.sum());n=len(y)-p
    return (rankdata(s)[y==1].sum()-p*(p+1)/2)/(p*n)


def conditional(y,s,sub):
    num=0.;den=0
    for a in set(sub):
        use=sub==a
        n=int((y[use]==0).sum());p=int(y[use].sum())
        if n and p:
            num+=auc(y[use],s[use])*n*p;den+=n*p
    return num/den if den else None


def main(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        z={k:z[k] for k in z.files}
    with np.load(data/"native_rd_bag_expansion/derived/extra.npz") as ex:
        ex={k:ex[k] for k in ("key","day","y")}
    site=geo(data,z,ex);cache=data/HERE.name
    masks=np.load(cache/"weights.npz")
    far=np.load(data/"native_rd_crop_classification/derived/far.npy")
    cal=np.isin(z["day"],DAYS[5:7]);late=np.isin(z["day"],DAYS[7:])
    y=z["y"]; sub=np.array([a+b for a,b in zip(z["day"],z["swath"])])
    result=read(HERE/"results.json");cuts=read(HERE/"thresholds.json")
    with np.load(cache/"scores.npz") as src,np.load(cache/"calibration.npz") as cc:
        scores={k:src[k].astype("f8") for k in src.files}; source={k:cc[k].astype("f8") for k in cc.files}
    verified=0
    for k,s in scores.items():
        cut=manual_cut(y[cal],source[k])
        assert cuts[k]==cut
        pool=k.split("_")[1]
        near=masks[pool+"_close"]
        sets=dict(later=late,later_far=far,strict_far=masks["strict_far"],near_training_negative=late&near,
                  outside_training_negative=late&~near,**{d:z["day"]==d for d in DAYS[7:]})
        for g,m in sets.items():
            a=result[k][g]["metrics"]; yes=y[m]==1; pred=s[m]>=cut
            assert [int((yes&pred).sum()),int((~yes&pred).sum()),int((yes&~pred).sum()),int((~yes&~pred).sum())]==[a["tp"],a["fp"],a["fn"],a["tn"]]
            expected=conditional(y[m],s[m],sub[m]);reported=result[k][g]["stratified"]["auc_pair_weighted"]
            assert (expected is None and reported is None) or abs(expected-reported)<1.e-12
            verified+=1
    # Conditional on the held three dates and their observed swaths/class counts. Nearby facilities may repeat.
    rng=np.random.default_rng(7340)
    blocks=[]
    for st in sorted(set(sub[late])):
        a=np.flatnonzero(late&(sub==st)&(y==1));b=np.flatnonzero(late&(sub==st)&(y==0))
        if len(a) and len(b):
            aa=rng.choice(a,(2000,len(a)),replace=True);bb=rng.choice(b,(2000,len(b)),replace=True)
            blocks.append((aa,bb))
    def replicates(s):
        wins=0.;pairs=0
        for aa,bb in blocks:
            compare=s[aa][:,:,None]-s[bb][:,None,:]
            wins+=((compare>0)+.5*(compare==0)).sum((1,2));pairs+=aa.shape[1]*bb.shape[1]
        assert pairs==672
        return wins/pairs
    # Post-hoc location-only sensitivity at the already registered grouping radius.
    proximity_only={}
    for pool in ("single","expanded"):
        outside=(~masks[pool+"_close"]).astype("f8")
        yes=y[late]==1
        pred=outside[late].astype(bool)
        proximity_only[pool]=dict(tp=int((yes&pred).sum()),fp=int((~yes&pred).sum()),
            fn=int((yes&~pred).sum()),tn=int((~yes&~pred).sum()),auc=float(auc(y[late],outside[late])),
            conditional_auc=conditional(y[late],outside[late],sub[late]))
    differences={}
    for domain in ("focused","rd"):
        for pool in ("single","expanded"):
            t=f"{domain}_{pool}_true"
            for ref in ("uniform","permuted"):
                b=f"{domain}_{pool}_{ref}"
                delta=replicates(scores[t])-replicates(scores[b])
                obs=result[t]["later"]["stratified"]["auc_pair_weighted"]-result[b]["later"]["stratified"]["auc_pair_weighted"]
                differences[f"{domain}_{pool}_true_minus_{ref}"]=dict(paired_difference=obs,conditional_95pct=np.quantile(delta,[.025,.975]).tolist())
    put(HERE/"verification.json",dict(independent_geography=site,verified_score_scope_rows=verified,
            paired_bootstrap_within_late_date_swath_class=2000,bootstrap_seed=7340,
            conditional_auc_differences=differences,posthoc_coordinates_only_negative_neighbour_rule=proximity_only,
            independent_future_date_bounds=None))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)

