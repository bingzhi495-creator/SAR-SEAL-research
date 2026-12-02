"""Read normalized nonzero Doppler offsets consistently across real measurement windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"azimuth_spectrum_observability"))
from spectrum_grid import DAYS,ROW,COL,SAFE,PATTERN,prepare_path,geometry,sensor_parameters,dump,read

ORDER=np.array([-4,-3,-2,-1,1,2,3,4])
ALL=np.r_[0,ORDER]


def one(args):
    day,path,cache,previous_file=args
    key=PATTERN.fullmatch(path.name)[7]
    raw=np.load(path,mmap_mode="r",allow_pickle=False)
    meta=ET.parse(path.with_name(f"DB_OPENSAR_VD_{key}.xml")).getroot()
    param=sensor_parameters(meta,SAFE[1],len(raw))
    assert raw.shape[1]==512 and raw.dtype==np.complex64 and len(raw)>=256
    start=(len(raw)-256)//2
    block=np.asarray(raw[start:start+256],dtype="c16").reshape(8,32,512)
    ft=np.fft.fft(block,axis=1,norm="ortho")
    p=np.abs(ft)**2
    p=(p+np.roll(p,1,axis=2)+np.roll(p,-1,axis=2))/3
    rng=np.random.default_rng([20261204,303,int(day),int(key)])
    permutes=[rng.permutation(len(ORDER)) for _ in range(8)]
    assert any(np.any(x!=np.arange(len(ORDER))) for x in permutes)
    geo=param[0]
    admitted=geo.valid(geo.pulse(ROW),COL)
    weight_sum=np.zeros(ROW.shape)
    count=np.zeros(ROW.shape,dtype="u1")
    response=np.zeros((len(ORDER),*ROW.shape))
    control=np.zeros_like(response)
    center=np.zeros(ROW.shape)
    average_power=np.zeros(ROW.shape)
    max_conservation_error=0.
    for j in range(8):
        t=start+j*32+15.5
        freq,r,w=geometry(param,t,ROW,COL)
        k=(np.floor(freq*32+.5).astype(int))%32
        bins=(k[None]+ALL[:,None,None])%32
        c=np.clip(np.floor(r+.5).astype(int),0,511)
        band=p[j,bins,c]
        total=band.sum(axis=0)
        valid=admitted&(r>=.5)&(r<510.5)&(w>0)&np.isfinite(total)&(total>0)
        frac=np.divide(band,total,out=np.zeros_like(band),where=total[None]>0)
        perm=np.r_[0,permutes[j]+1]
        fake=frac[perm]
        max_conservation_error=max(max_conservation_error,float(np.max(abs(frac.sum(0)-fake.sum(0)))))
        effective=w*valid
        response+=frac[1:]*effective
        control+=fake[1:]*effective
        average_power+=total*(effective/len(ALL))
        center+=frac[0]*effective
        weight_sum+=effective
        count+=valid
    mask=(count>=4)&(weight_sum>0)
    denom=np.maximum(weight_sum,1e-30)
    peak=response.max(0)/denom
    shuffled=control.max(0)/denom
    power=average_power/denom
    ground=np.stack((power,peak,shuffled,power,center/denom,abs(ORDER[response.argmax(0)]),
                     abs(ORDER[control.argmax(0)]),count))
    field=np.where(mask[None],ground,np.nan).astype("f4")
    assert (field[1:3,mask]>=0).all() and (field[1:3,mask]<=1).all()
    assert max_conservation_error<2e-15
    direct=np.exp(-2j*np.pi*np.outer(np.arange(32),np.arange(32))/32)@block[3,:,63:66]/np.sqrt(32)
    direct_error=float(abs(direct-ft[3,:,63:66]).max()/max(abs(direct).max(),1e-30))
    assert direct_error<1e-12
    with np.load(previous_file,allow_pickle=False) as z:old=z["values"][0]
    assert np.array_equal(mask,np.isfinite(old))
    assert np.allclose(field[0,mask],old[mask],rtol=2e-7,atol=0)
    np.savez_compressed(cache/f"{key}.npz",values=field)
    return dict(cells=int(mask.sum()),direct=direct_error,surrogate_conservation=max_conservation_error,
                base_power_max_relative_difference=float(np.max(abs(field[0,mask]-old[mask])/old[mask])) if mask.any() else 0.)


def main(data,workers):
    baseline=read(HERE.parent/"azimuth_spectrum_observability/blind.json")
    summaries={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for day in DAYS:
            files,_=prepare_path(day)
            out=data/HERE.name/day;out.mkdir(exist_ok=True,parents=True)
            key=lambda f:PATTERN.fullmatch(f.name)[7]
            previous=data/"azimuth_spectrum_observability"/day
            queue=((day,f,out,previous/f"{key(f)}.npz") for f in files)
            summary=list(pool.map(one,queue,chunksize=2))
            count=sum(r["cells"] for r in summary)
            assert len(files)==baseline[day]["charts"] and count==baseline[day]["sparse_sites"]
            summaries[day]=dict(charts=len(files),supported_cells=count,read_ship_labels=False,
                max_direct_dft_error=max(r["direct"] for r in summary),
                max_fraction_conservation_error=max(r["surrogate_conservation"] for r in summary),
                max_baseline_power_diff=max(r["base_power_max_relative_difference"] for r in summary))
            dump(HERE/"blind.json",summaries)
            print(day,summaries[day],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    p.add_argument("--jobs",type=int,default=3);a=p.parse_args();main(a.data,a.jobs)
