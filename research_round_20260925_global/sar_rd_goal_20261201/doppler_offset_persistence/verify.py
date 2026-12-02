"""Recalculate blinded map cells from raw samples with a direct DFT and scalar passes."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from make import HERE,DAYS,SAFE,ORDER,PATTERN,prepare_path,sensor_parameters,geometry,dump
from blind import GRID


def one(path,day,data):
    k=PATTERN.fullmatch(path.name)[7]
    raw=np.load(path,mmap_mode="r",allow_pickle=False)
    hdr=ET.parse(path.with_name(f"DB_OPENSAR_VD_{k}.xml")).getroot()
    args=sensor_parameters(hdr,SAFE[1],len(raw))
    model=args[0]
    bins=np.arange(32)
    transform=np.exp(-2j*np.pi*np.outer(bins,bins)/32)/np.sqrt(32)
    start=(len(raw)-256)//2
    rng=np.random.default_rng([20261204,303,int(day),int(k)])
    changed=[rng.permutation(8) for _ in range(8)]
    with np.load(data/HERE.name/day/(k+".npz"),allow_pickle=False) as z:expected=z["values"]
    checked=0;matched_mask=0;error=0.
    joint=np.r_[0,ORDER]
    for ir in (6,25,56,70,94,112):
        for ic in (5,17,43,57,88,103):
            r,c=GRID[ir],GRID[ic]
            found=np.isfinite(expected[0,ir,ic])
            signal=[];opposite=[];weight=[];power=[]
            assert model.valid(model.pulse(r),c) or not found
            if not model.valid(model.pulse(r),c):matched_mask+=1;continue
            for j in range(8):
                begin=start+j*32
                f,range_value,w=geometry(args,begin+15.5,r,c)
                if not (.5<=range_value<510.5 and w>0):continue
                central=int(np.floor(range_value+.5))
                idx=int(np.floor(f*32+.5))
                near=(idx+joint)%32
                output=transform[near]@raw[begin:begin+32,central-1:central+2].astype("c16")
                power_bins=np.mean(abs(output)**2,axis=1)
                total=power_bins.sum()
                if total<=0:continue
                v=power_bins/total
                signal.append(v);opposite.append(v[np.r_[0,changed[j]+1]])
                power.append(np.mean(power_bins));weight.append(w)
            assert found==(len(weight)>=4)
            matched_mask+=1
            if not found:continue
            a=np.average(signal,axis=0,weights=weight)
            b=np.average(opposite,axis=0,weights=weight)
            p=np.average(power,weights=weight)
            got=np.array([p,a[1:].max(),b[1:].max(),p,a[0]])
            target=expected[:5,ir,ic]
            actual_error=float(np.max(abs(got-target)/np.maximum(abs(got),1e-15)))
            assert actual_error<2e-7
            assert expected[5,ir,ic]==abs(ORDER[a[1:].argmax()]) and expected[6,ir,ic]==abs(ORDER[b[1:].argmax()])
            assert expected[7,ir,ic]==len(weight)
            checked+=1
            error=max(error,actual_error)
    return checked,matched_mask,error


def run(data):
    out={}
    for day in DAYS:
        items,_=prepare_path(day)
        ind=(len(items)//8,len(items)//2,7*len(items)//8)
        counts=[one(items[i],day,data) for i in ind]
        out[day]=dict(charts=len(ind),values_checked=sum(a for a,b,c in counts),mask_bits_checked=sum(b for a,b,c in counts),
                    max_relative_scalar_error=max(c for a,b,c in counts))
    dump(HERE/"verification.json",dict(geometry_scope="identical windows to earlier concentration check",
         direct_float64_dft=True,finished_rank_chart_only=False,results=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)
