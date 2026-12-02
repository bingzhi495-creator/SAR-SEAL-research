"""Native joint range-Doppler energy at the same candidate across both polarizations."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"west_range_doppler_joint"),str(HERE.parent/"west_complete_rd_fallback")]
from axis_features import tracks
from extract_native import calls_for, choose_native_crops, radar, model, DAYS

ARMS=("marginal","joint","shift_joint")
BINS=(np.arange(-4,5)[None,:]+np.array([0,16])[:,None])%64
TAPER=np.hanning(64)
EPS=1e-15


def table_features(table):
    """Rows are frequency bins; columns are slant range samples."""
    total=table.sum(axis=(-2,-1))
    inverse=1./np.maximum(total,EPS)
    r=table[...,3:6].sum(axis=(-2,-1))*inverse
    f=table[...,3:6,:].sum(axis=(-2,-1))*inverse
    j=table[...,3:6,3:6].sum(axis=(-2,-1))*inverse
    std=np.sqrt(np.maximum(r*(1-r)*f*(1-f),0.))
    phi=np.clip((j-r*f)/np.maximum(std,EPS),-1.,1.)
    return np.stack((r,f,phi),axis=-1)


def paired_arms(a,b):
    marg=(a[:,0,:2]+b[:,0,:2])/2
    joint=np.column_stack((a[:,0,2],b[:,0,2]))
    wrong=np.column_stack((a[:,1,2],b[:,1,2]))
    return np.stack([np.column_stack((marg,v)) for v in (np.zeros_like(joint),joint,wrong)],axis=1)


def make_reader(checks):
    def read(dual):
        x=dual[:,0]
        h=x*TAPER[None,:,None]
        e=np.abs(np.fft.fft(h,axis=1)[:,BINS])**2
        y=table_features(e)
        if len(checks)<10:
            # Slow per-frequency dot products on deterministic support samples.
            basis=np.exp(-2j*np.pi*BINS[...,None]*np.arange(64)/64)
            direct=np.abs(np.einsum("bft,tr->bfr",basis,h[0]))**2
            delta=float(np.max(abs(table_features(direct)-y[0])))
            assert delta<1e-12
            checks.append(delta)
        return y
    return read


def scan(data,day):
    originals=calls_for(data,day)
    sites,inv=np.unique(np.vstack([a[:,1:] for a in originals.values()]).astype(int),axis=0,
                        return_inverse=True)
    sources,inventory=radar.raw_paths(day)
    assignments,geo=choose_native_crops(day,sites,sources)
    per_image=defaultdict(list)
    for i,(key,coord,width,nominal,_) in assignments.items():
        per_image[key].append((i,coord,nominal))
    product=np.zeros((len(sites),3,4),"f4")
    measured, nominal_ok=np.zeros((2,len(sites)),bool)
    beam=np.zeros(len(sites),np.uint8)
    QA=[]
    read=make_reader(QA)
    for key,on_image in per_image.items():
        swath,_,vv,vh,_=sources[key]
        raw=[np.load(f,mmap_mode="r",allow_pickle=False) for f in (vv,vh)]
        for start in range(0,len(on_image),64):
            indexes,coords,nom=zip(*on_image[start:start+64])
            coords=np.asarray(coords)
            ix=np.asarray(indexes)
            old_offset=np.zeros(len(ix),int)
            result=[tracks(ch,param,coords,old_offset,readout=read,readout_shape=(2,3),
                           pulse_count=64) for ch,param in zip(raw,geo[key],strict=True)]
            live=result[0][1]&result[1][1]
            supplied=ix[live]
            both=paired_arms(result[0][0],result[1][0])
            product[supplied]=both[live]
            measured[supplied]=True
            nominal_ok[supplied]=np.asarray(nom)[live]
            beam[supplied]=swath
    assert len(QA)==10 and np.isfinite(product).all()
    assert np.array_equal(product[:,0,:2],product[:,1,:2])
    assert np.array_equal(product[:,0,:2],product[:,2,:2])
    output,counts={},{}
    start=0
    for name,arr in originals.items():
        idx=inv[start:start+len(arr)]
        np.testing.assert_array_equal(sites[idx],arr[:,1:])
        start+=len(arr)
        prefix=name+"_"
        output[prefix+"calls"]=arr
        output[prefix+"features"]=product[idx]
        output[prefix+"measured"]=measured[idx]
        output[prefix+"nominal"]=nominal_ok[idx]
        output[prefix+"beam"]=beam[idx]
        counts[name]=dict(total=len(idx),measured=int(measured[idx].sum()),
                          source_64_nominal_center=int(nominal_ok[idx].sum()))
    (data/HERE.name).mkdir(exist_ok=True)
    np.savez_compressed(data/HERE.name/f"{day}_features.npz",**output)
    model.prior.HERE=HERE
    model.prior.put(f"geometry_{day}.json",dict(scopes=counts,independent_DFT_at_fixed_points=len(QA),
        maximum_normalized_statistic_error=max(QA), raw_capture_inventory=inventory,
        center_reference_rule="same static range track center with nine complete slant neighbors"))
    print(day,counts,max(QA),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("day",choices=DAYS)
    args=parser.parse_args()
    scan(args.data,args.day)

