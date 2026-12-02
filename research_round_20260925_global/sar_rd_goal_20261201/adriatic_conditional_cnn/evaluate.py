"""Conditional frozen readout, with original radio/GRD receipts checked before scoring."""
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

import numpy as np
import requests
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
import torch
import zstandard

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"adriatic_static_geometry"
sys.path.insert(0,str(PREVIOUS))
import measure as prior
import structures
from pyproj import Geod
from metadata import P
SOURCE=P/"source_sea_background"
sys.path.insert(0,str(P/"denmark_source_transfer"))
from model import SEEDS, network, relative, scores

FIELDS=("focused","signed","opposite","frequency_mean")
BRANCHES=("sea_background","centered")
NODES=np.array([4,7,10])
RR,CC=np.meshgrid(NODES,NODES,indexing="ij")
GEOD=Geod(ellps="WGS84")


def read(path):
    return json.loads(path.read_bytes())


def trained():
    reference=read(SOURCE/"source.json")["models"]
    models={}
    thresholds={}
    for mode in BRANCHES:
        models[mode]=[]
        thresholds[mode]=reference[mode]["fixed_source_threshold"]
        for seed in SEEDS:
            m=network()
            state=torch.load(SOURCE/"private"/f"{mode}_{seed}.pt",weights_only=True,map_location="cpu")
            m.load_state_dict(state)
            digest=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
            assert digest==reference[mode]["seeds"][str(seed)]["final_parameters_sha256"]
            models[mode].append(m.eval())
    return models,thresholds


def reconstruct(plan):
    h=plan["h"];ch,w=h["ch"];row=plan["row"];n=plan["n"];p=h["packet"]
    t=np.arange(n)/plan["fs"]
    chirp=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t))
    chirp/=np.linalg.norm(chirp)
    block={}
    for i in plan["files"]:
        file=plan["folder"]/f"ordinary_{row}_{i}.zst"
        data=file.read_bytes()
        assert len(data)==plan["sizes"][i]
        raw=zstandard.ZstdDecompressor().decompress(data,max_output_size=ch*w*8)
        block[i]=np.frombuffer(raw,"<c8").reshape(ch,w)[:64]
    sites=[]
    for site,col,f,parts in plan["sites"]:
        samples=np.concatenate([block[i] for i in parts],axis=1)
        rc=fftconvolve(samples,chirp[::-1].conj()[None,:],mode="valid",axes=1)
        ap=rc*np.hanning(64)[:,None]
        power=np.abs(np.fft.fftshift(np.fft.fft(ap,axis=0,norm="ortho"),axes=0))**2
        u=col-min(parts)*w
        # Wrap frequency only. Fast-time support was independently admitted before samples.
        def spectrum(freq):
            coord=np.stack((np.mod(freq*p["pri"]*64+32,64),u))
            period=np.concatenate((power,power[:1]),axis=0)
            return map_coordinates(period,coord,order=1,mode="constant",cval=np.nan,prefilter=False)
        avg=power.mean(0)
        focused=site["grid"].reader()(site["overview"])
        fields=dict(focused=focused,signed=spectrum(f),opposite=spectrum(-f),
                    frequency_mean=np.interp(u,np.arange(len(avg)),avg))
        valid=site["water"].copy()
        for v in fields.values():
            valid&=np.isfinite(v)&(v>0)
        sites.append((site["llh"],valid,fields))
    return sites


def near(a,b):
    if a is None:
        return b is None
    if isinstance(a,dict):
        return set(a)==set(b) and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return bool(np.isclose(a,b,rtol=1e-10,atol=1e-12))
    return a==b


def materialize():
    # The previously published protocol kept these two registers only in memory.
    source={url:structures.bounded(url,cap) for url,cap in [(structures.PRE,200000),(structures.POST,4500000)]}
    saved={"coverage.json":False,"signals.json":False}
    all_sites=[]
    original=prior.measure
    def capture(plan):
        rows=reconstruct(plan)
        evidence,qa=original(plan)
        assert len(rows)==len(evidence)
        for (_,mask,fields),expected in zip(rows,evidence):
            for k,v in fields.items():
                ratio=10*np.log10(v[7,7]/np.median(v[prior.RING&mask]))
                assert abs(ratio-expected[k][0])<2e-9
        all_sites.extend(rows)
        return evidence,qa
    def receipt(name, current):
        assert near(current,read(PREVIOUS/name)),f"Prior admission or historic measurements changed in {name}"
        saved[name]=True
    def offline(session,request,**kwargs):
        raise RuntimeError("Reconstruction required an uncached radar or geometry resource")
    with patch.object(structures,"bounded",side_effect=lambda url,cap:source[url]), \
            patch.object(prior,"measure",side_effect=capture),patch.object(prior,"save",side_effect=receipt), \
            patch.object(requests.sessions.Session,"send",new=offline):
        prior.run()
    assert all(saved.values()) and len(all_sites)==17
    return all_sites


def obtain(sites,quad):
    values={k:[] for k in FIELDS}
    distances=[[],[]];indices=[]
    for i,(llh,valid,f) in enumerate(sites):
        if quad:
            coords=[np.stack((RR+y,CC+x)) for y in (-.75,.75) for x in (-.75,.75)]
            def sample(a):
                return np.mean([map_coordinates(a,c,order=1,prefilter=False) for c in coords],axis=0)
            ok=all(np.all(map_coordinates(valid.astype(float),c,order=1,prefilter=False)==1) for c in coords)
        else:
            sample=lambda a:a[RR,CC]
            ok=valid[RR,CC].all()
        if not ok:
            continue
        indices.append(i)
        locations=llh[RR,CC]
        for axis in (0,1):
            a,b=np.take(locations,[0,1],axis=axis),np.take(locations,[1,2],axis=axis)
            distances[axis].extend(GEOD.inv(a[...,0],a[...,1],b[...,0],b[...,1])[2].ravel())
        for k in FIELDS:
            values[k].append(sample(f[k]))
    bounds=[{"n":len(x),"p0_p50_p100_m":np.percentile(x,[0,50,100]).tolist()} if x else None for x in distances]
    return {k:np.asarray(v) for k,v in values.items()},indices,bounds


def crossed(a,b):
    return {"both_inferred_ship":int(sum(a&b)),"only_first_inferred_ship":int(sum(a&~b)),
            "only_second_inferred_ship":int(sum(~a&b)),"neither_inferred_ship":int(sum(~a&~b))}


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    models,threshold=trained()
    sites=materialize()
    results={};decisions={}
    for mode in ("point","quadrature"):
        values,ix,spacing=obtain(sites,mode=="quadrature")
        item={"admitted":len(ix),"missing":len(sites)-len(ix),"row_col_pitch_m":spacing,"models":{}}
        decisions[mode]=(ix,{})
        for arm in BRANCHES:
            counts={};classification={}
            for k in FIELDS:
                if len(ix):
                    x=relative(values[k])
                    prob=np.stack([scores(net,x) for net in models[arm]])
                    avg=prob.mean(0)
                else:
                    prob=np.empty((3,0));avg=np.empty(0)
                y=avg>=threshold[arm]
                counts[k]=dict(ship=int(y.sum()),not_ship=int(len(y)-y.sum()),
                               ship_by_seed=(prob>=threshold[arm]).sum(1).tolist(),
                               median_ensemble_probability=float(np.median(avg)) if len(avg) else None)
                classification[k]=y
            item["models"][arm]=dict(threshold=threshold[arm],counts=counts,
                focused_then_signed_RD=crossed(classification["focused"],classification["signed"]))
            decisions[mode][1][arm]=classification
        results[mode]=item
    old,a=decisions["point"];new,b=decisions["quadrature"]
    common,ia,ib=np.intersect1d(old,new,return_indices=True)
    moved={arm:{k:crossed(a[arm][k][ia],b[arm][k][ib]) for k in FIELDS} for arm in BRANCHES}
    record=dict(known_centers=17,selected_seeds=list(SEEDS),results=results,
        joint_support_comparison={"n":len(common),"point_then_quadrature":moved},
        input_provenance="Frozen 2020 focused VH; archived 2022 same-pass radar, on 17 known fixed infrastructure centers. No positive ship class, sea search, or identity of individual radar returns.",
        original_local_contrast_and_registry_receipts_match=True,added_radar_network_requests=0,
        blind_ship_precision=None,whole_sea_false_alarm_rate=None)
    (HERE/"results.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
