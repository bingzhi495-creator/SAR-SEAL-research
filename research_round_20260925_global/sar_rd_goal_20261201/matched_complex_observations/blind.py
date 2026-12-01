"""Make fixed geometry-only maps from paired complex samples before reading source reference events."""
from collections import defaultdict
import argparse,json,os,sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path[:0]=[str(HERE.parent/"complex_pol_support"),str(ROOT/"power_rd_projection"),str(ROOT/"local_rd_input"),str(ROOT)]
from check import PATTERN,crop,verify_safe,spectrum,moments,direct_block_check
from project_power import sensor_parameters
from frames import analyze
from scipy.interpolate import RegularGridInterpolator

DAYS=("20200724","20200824","20200910")
GRID=np.arange(2,512,4)
ROW,COL=np.meshgrid(GRID,GRID,indexing="ij")
SAFE=(ROOT/"engineering_local/vv_safe",ROOT/"engineering_local/safe_annotations")

def read(p):
    return json.loads(p.read_bytes())

def dump(p,o):
    p.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n",encoding="utf8")

def prepare_path(day):
    folder=ROOT/"later_acquisitions"/day/"private"
    files=sorted((folder/"native").glob("*-vh-*_rescaled.npy"),key=lambda p:int(PATTERN.fullmatch(p.name)[7]))
    assert set(read(folder/"selection.json")["chart_ids"])=={PATTERN.fullmatch(p.name)[7] for p in files}
    return files,folder

def geometry(param,t,row,col):
    geo,prf,spacing,wavelength,rate,first=param
    dt=first+t/prf-(geo.burst_row+row)*geo.line_interval
    freq=dt*rate[col]/prf
    rg=col-wavelength*rate[col]*dt**2/(4*spacing)
    relative=(t-geo.pulse(row))/geo.aperture
    weight=np.where(np.abs(relative)<.5,(.5+.5*np.cos(2*np.pi*relative))**2,0)
    return freq,rg,weight

def verify_intensity(raw,param,path):
    # A separate scalar/bilinear implementation on fixed ground-chart pixels, with the original padded 64-point FFT.
    z,centers=analyze(raw)
    power=np.abs(z)**2
    n=len(raw); r,c=np.meshgrid(np.array([19,91,187,251,319,411,487]),np.array([19,91,187,251,319,411,487]),indexing="ij")
    num,den=np.zeros(r.shape),np.zeros(r.shape)
    taper=np.hanning(64)**2
    for i,center in enumerate(centers):
        freq,rg,weight=geometry(param,center-.5,r,c)
        d=(32+64*freq)%64
        x=np.clip(rg,0,511)
        lo=np.floor(x).astype(int);hi=np.minimum(lo+1,511)
        f=np.floor(d).astype(int)%64;f1=(f+1)%64
        mix=d-np.floor(d);dx=x-lo
        v1=(1-mix)*power[i,f,lo]+mix*power[i,f1,lo]
        v2=(1-mix)*power[i,f,hi]+mix*power[i,f1,hi]
        support=weight*((rg>=0)&(rg<=511))
        pulse=center+np.arange(-32,32)
        ene=taper[(pulse>=0)&(pulse<n)].sum()/taper.sum()
        num+=support*((1-dx)*v1+dx*v2)/ene
        den+=support
    amp=np.sqrt(num/np.maximum(den,1e-12))
    origin=np.load(path,allow_pickle=False)[r,c]
    if not origin.max():return None
    return float(abs(amp-origin).max()/origin.max())

def make(day,path,folder,out,checked):
    match=PATTERN.fullmatch(path.name)
    ident,sw=match[7],int(match[6])
    head=path.with_name("DB_OPENSAR_VD_"+ident+".xml")
    product,ws,firstline=crop(head)
    assert ws==str(sw) and product.split("_")[-3]==match[4] and product.split("_")[-2].lower()==match[5]
    raw=[np.load(p,mmap_mode="r",allow_pickle=False) for p in (
        ROOT/"later_polar_transfer/private"/day/"native_vv"/(ident+".npy"),path)]
    assert raw[0].shape==raw[1].shape and raw[0].dtype==raw[1].dtype==np.complex64
    n=len(raw[0]); ref=ET.parse(head).getroot()
    pp=[sensor_parameters(ref,p,n) for p in SAFE]
    audit=None
    if sw not in checked:
        ann=[ET.parse(p/product/f"IW{sw}.xml") for p in SAFE]
        same,_=verify_safe(ann,match,sw,firstline)
        assert all(same.values()),[k for k,t in same.items() if not t]
        paths=[ROOT/"later_polar_transfer/private"/day/"vv"/(ident+".npy"),folder/"images"/(ident+".npy")]
        errs=[verify_intensity(s,p,f) for s,p,f in zip(raw,pp,paths)]
        if all(v is not None for v in errs):
            audit=dict(fixed_locations=49,safe_fields=len(same),max_rel_to_peak_vv_vh=errs)
            checked[sw]=audit
    x,y=map(spectrum,raw)
    p,q,c,rho=moments(x,y)
    rng=np.random.default_rng([20261202,int(day),int(ident)])
    phase=y*np.exp(2j*np.pi*rng.random(y.shape))
    _,_,_,randomized=moments(x,phase)
    _,_,_,wrong=moments(x,np.roll(y,128,axis=2))
    fields=np.stack([p,q,rho,randomized,wrong])
    tested=direct_block_check(*raw,c,rho)
    e=float(abs(np.abs(phase)**2-np.abs(y)**2).max()/max(np.max(np.abs(y)**2),1e-30))
    assert tested is None or tested<1e-10
    # Original Fourier sequence (unshifted) has DC in bin 0. Keep a block only when both physical paths agree.
    t0=(n-256)//2
    total=np.zeros((5,*ROW.shape));den=np.zeros(ROW.shape);looks=np.zeros(ROW.shape,dtype=np.uint8)
    both=np.logical_and.reduce([param[0].valid(param[0].pulse(ROW),COL) for param in pp])
    for j in range(8):
        t=t0+j*32+15.5
        freq,rg,w0=geometry(pp[0],t,ROW,COL)
        f2,r2,w1=geometry(pp[1],t,ROW,COL)
        def address(fd,r):
            # A measured DFT bin is represented by its nearest discrete center, then grouped in blocks of eight.
            return (np.floor(32*fd+.5).astype(int)%32)//8,np.clip(np.floor(r+.5).astype(int),0,511)//8
        f,b=address(freq,rg);g,c2=address(f2,r2)
        weight=np.minimum(w0,w1)
        values=fields[:,j,f,b]
        ok=both&(rg>=0)&(rg<=511)&(r2>=0)&(r2<=511)&(f==g)&(b==c2)&np.isfinite(values).all(0)&(weight>0)
        total+=np.where(ok[None],values,0)*weight[None]
        den+=np.where(ok,weight,0)
        looks+=ok
    ok=(looks>=4)&(den>0)
    local=np.divide(total,den[None],out=np.zeros_like(total),where=den[None]>0)
    # Blind maps, no identifiers or data points from the object table were input.
    np.savez_compressed(out/(ident+".npz"),values=np.where(ok,local,np.nan).astype("f4"),swath=sw)
    return int(ok.sum()),tested,e

def main(data):
    result={}
    for day in DAYS:
        files,folder=prepare_path(day)
        cache=data/HERE.name/day;cache.mkdir(parents=True,exist_ok=True)
        checked={};valid=[];direct=[];phase=[]
        for f in files:
            coverage,err,noise=make(day,f,folder,cache,checked)
            valid.append(coverage);phase.append(noise)
            if err is not None:direct.append(err)
        assert len(checked)==3
        admitted={k:max(v["max_rel_to_peak_vv_vh"])<=.001 for k,v in checked.items()}
        result[day]=dict(charts=len(files),with_any_support=sum(n>0 for n in valid),valid_sparse_sites=sum(valid),
            four_by_four_grid_full_sites=len(files)*ROW.size,swath_reference_checks=checked,admitted_swaths=admitted,
            direct_checks=len(direct),max_direct_moment_relative_error=max(direct,default=None),
            max_phase_control_power_relative_error=max(phase),reference_rows_read=0)
        dump(HERE/"blind_grid.json",result)
        print(day,{k:result[day][k] for k in ("charts","with_any_support","valid_sparse_sites","admitted_swaths")},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);main(p.parse_args().data)