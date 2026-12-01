"""Blank-label fixed-grid azimuth spectral concentration and a pulse-phase surrogate."""
from concurrent.futures import ProcessPoolExecutor
import argparse,os,sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.special import xlogy

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'matched_complex_observations'))
from blind import DAYS,GRID,ROW,COL,SAFE,ROOT,geometry,prepare_path,sensor_parameters,PATTERN,dump,read

def stats(spec):
    p=np.abs(spec)**2
    # Three adjacent range pixels are averaged independently at each Doppler frequency.
    range_mean=(p+np.roll(p,1,axis=1)+np.roll(p,-1,axis=1))/3.
    total=np.zeros_like(p);plog=np.zeros_like(p)
    for offset in range(-4,5):
        tab=np.roll(range_mean,offset,axis=0)
        total+=tab;plog+=xlogy(tab,tab)
    valid=total>0
    entropy=np.zeros_like(total)
    entropy[valid]=np.log(total[valid])-plog[valid]/total[valid]
    concentration=np.where(valid,1-entropy/np.log(9),np.nan)
    assert not np.any((concentration< -1e-12)|(concentration>1+1e-12))
    return total/9.,concentration


def direct(block,tables):
    freqs=np.arange(1,10)
    vector=np.exp(-2j*np.pi*np.outer(freqs,np.arange(32))/32)/np.sqrt(32)
    spec=vector @ block[:,63:66]
    bands=(abs(spec)**2).mean(1)
    prob=bands/bands.sum()
    val=1+xlogy(prob,prob).sum()/np.log(9)
    real=tables[0][5,64];c=tables[1][5,64]
    return max(abs(bands.mean()-real)/max(bands.mean(),1e-30),abs(val-c))


def one(arg):
    day,path,cache=arg
    key=PATTERN.fullmatch(path.name)[7]
    raw=np.load(path,allow_pickle=False,mmap_mode='r')
    header=ET.parse(path.with_name('DB_OPENSAR_VD_'+key+'.xml')).getroot()
    prm=sensor_parameters(header,SAFE[1],len(raw))
    assert raw.shape[1]==512 and raw.dtype==np.complex64 and len(raw)>=256
    start=(len(raw)-256)//2
    block=np.asarray(raw[start:start+256],dtype='c16').reshape(8,32,512)
    rng=np.random.default_rng([20261203,549,int(day),int(key)])
    phase=block*np.exp(2j*np.pi*rng.random((8,32,1)))
    err_amp=float(np.max(abs(abs(block)-abs(phase)))/np.max(abs(block)))
    spectra=[np.fft.fft(v,axis=1,norm='ortho') for v in (block,phase)]
    energy=[(abs(s)**2).sum(1) for s in spectra]
    err_energy=float(np.max(abs(energy[0]-energy[1]))/np.max(energy[0]))
    geo=prm[0]
    good=geo.valid(geo.pulse(ROW),COL)
    tot=np.zeros((4,*ROW.shape));den=np.zeros(ROW.shape);looks=np.zeros(ROW.shape,np.int8)
    dft=0.
    for j in range(8):
        t=start+32*j+15.5
        f,rg,w=geometry(prm,t,ROW,COL)
        k=(np.floor(f*32+.5).astype(int))%32
        c=np.clip(np.floor(rg+.5).astype(int),0,511)
        rr,real=stats(spectra[0][j]);qq,fake=stats(spectra[1][j])
        if j==3:dft=max(direct(block[j],(rr,real)),direct(phase[j],(qq,fake)))
        row=np.stack([rr[k,c],real[k,c],fake[k,c],qq[k,c]])
        valid=good&(c>=1)&(c<=510)&(rg>=.5)&(rg<510.5)&(w>0)&np.isfinite(row).all(0)
        tot+=np.where(valid[None],row*w[None],0)
        den+=np.where(valid,w,0);looks+=valid
    ok=looks>=4
    field=np.divide(tot,den[None],where=ok[None],out=np.full_like(tot,np.nan)).astype('f4')
    np.savez_compressed(cache/(key+'.npz'),values=field)
    assert max(dft,err_amp,err_energy)<1e-10
    return int(ok.sum()),err_amp,err_energy,dft


def main(data,jobs):
    out={}
    qa=read(HERE.parent/'matched_complex_observations'/'blind_grid.json')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for day in DAYS:
            files,_=prepare_path(day)
            cache=data/HERE.name/day;cache.mkdir(exist_ok=True,parents=True)
            assert len(files)==qa[day]['charts'] and all(qa[day]['admitted_swaths'].values())
            result=np.array(list(pool.map(one,[(day,p,cache) for p in files],chunksize=2)))
            out[day]=dict(charts=len(files),sparse_sites=int(result[:,0].sum()),
                charts_with_any_support=int((result[:,0]>0).sum()),all_sites=len(files)*ROW.size,
                max_amplitude_relative_error=float(result[:,1].max()),max_parseval_relative_difference=float(result[:,2].max()),
                max_explicit_dft_relative_power_or_absolute_concentration_delta=float(result[:,3].max()),reference_points_used=0)
            dump(HERE/'blind.json',out);print(day,out[day],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--jobs',type=int,default=3)
    v=p.parse_args();main(v.data,v.jobs)
