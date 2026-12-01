"""Independent direct signed-frequency DFT at real supported sites and fixed-candidate ledger checks."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.special import expit
from transfer import ARMS, score, design
from features import HERE, DAYS, GRID, SAFE, prepare_path, PATTERN, sensor_parameters, spectrum, banks, put, get

def independent(raw,params,y,x,unit_phase):
    geo,prf,dr,lamb,ka,first=params
    n=len(raw)
    start=(n-256)//2
    total=np.zeros((2,11));den=0.
    for j in range(8):
        t=start+32*j+15.5
        rel=(t-geo.pulse(y))/geo.aperture
        if abs(rel)>=.5:continue
        dt=first+t/prf-(geo.burst_row+y)*geo.line_interval
        center=int(np.floor(32*ka[x]*dt/prf+.5))
        r=x-lamb*ka[x]*dt**2/(4*dr)
        if not .5<=r<510.5:continue
        c=int(np.floor(r+.5))
        block=raw[start+32*j:start+32*j+32,c-1:c+2].astype("c16")
        freqs=np.arange(center-4,center+5)
        matrix=np.exp(-2j*np.pi*np.outer(freqs,np.arange(32))/32)/np.sqrt(32)
        w=(.5+.5*np.cos(2*np.pi*rel))**2
        for k,signal in enumerate((block,block*unit_phase[j])):
            powers=(abs(matrix@signal)**2).mean(axis=1)
            q=powers/powers.sum()
            v=np.r_[powers.mean(),1+(q*np.log(q)).sum()/np.log(9),q]
            total[k]+=w*v
        den+=w
    return total/den

def spectral_check(data,day):
    beams=set();maximum=0.;samples=0
    for path in prepare_path(day)[0]:
        match=PATTERN.fullmatch(path.name)
        beam,key=int(match[6]),match[7]
        if beam in beams:continue
        with np.load(data/"azimuth_spectrum_observability"/day/(key+".npz")) as f:
            rr,cc=np.where(np.isfinite(f["values"][0])&(f["values"][0]>0))
        if not len(rr):continue
        ix=np.linspace(0,len(rr)-1,min(3,len(rr)),dtype=int)
        rr,cc=GRID[rr[ix]],GRID[cc[ix]]
        raw=np.load(path,allow_pickle=False)
        head=ET.parse(path.with_name("DB_OPENSAR_VD_"+key+".xml")).getroot()
        prm=sensor_parameters(head,SAFE[1],len(raw))
        fixed=np.random.default_rng([20261203,549,int(day),int(key)])
        unit_phase=np.exp(2j*np.pi*fixed.random((8,32,1)))
        direct=np.stack([independent(raw,prm,y,x,unit_phase) for y,x in zip(rr,cc)])
        actual=spectrum(path,head,day,key,rr,cc)
        err=float(np.max(np.abs(direct-actual)))
        maximum=max(maximum,err);samples+=len(rr);beams.add(beam)
        if len(beams)>=3:break
    assert len(beams)>=1 and maximum<1e-10
    return dict(subswaths=len(beams),sites=samples,vh_phase_treatments=2,
                maximum_absolute_difference_all_9_ordered_shares_power_concentration=maximum)

def run(data):
    cache=data/HERE.name
    views={};agreement={}
    for day in DAYS:
        views[day]=spectral_check(data,day)
        records={}
        banks_by_date=banks(data,day)
        for bank,raw in banks_by_date.items():
            scores,valid,coords=score(data,day,bank)
            assert np.array_equal(raw[:,0],scores["baseline"]) and np.array_equal(raw[:,1:],coords)
            for model in ARMS[1:]:
                assert np.array_equal(scores[model][~valid],raw[~valid,0])
                assert np.max(np.abs(scores[model]-raw[:,0]))<=1.500001
            records[bank]=dict(candidates=len(coords),return_to_original=int((~valid).sum()))
        agreement[day]=records
    checks={}
    with np.load(cache/"july_train_anchors.npz") as z:
        d,y=z["measure"],z["label"];row=np.isfinite(d).all(axis=(1,2));d,y=d[row],y[row]
    weight=np.where(y,len(y)/(2*y.sum()),len(y)/(2*(len(y)-y.sum())))
    for arm in ARMS[1:4]:
        x=design(d,arm)
        with np.load(cache/(arm+".npz")) as z:
            x=(x-z["mu"])/z["std"];beta=z["beta"];bias=z["bias"]
        p=expit(x@beta+bias);err=weight*(p-y)
        grad=np.r_[x.T@err+beta/.5, err.sum()]/weight.sum()
        assert abs(grad).max()<.002
        checks[arm]=dict(maximum_absolute_regularized_weighted_mean_gradient=float(abs(grad).max()))
    baseline=get(HERE/"pooled.json")["full_supported"]["models"]["baseline"]
    assert baseline["ranking"]["first_group_at_recall80"]["tp"]==132
    assert baseline["ranking"]["first_group_at_recall80"]["fp"]==370
    put(HERE/"independent_checks.json",dict(physical_DFT=views,exact_fallback=agreement,
                                          july_balanced_regression_gradient=checks,
                                          original_132_of_165_baseline_extra=370))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)

