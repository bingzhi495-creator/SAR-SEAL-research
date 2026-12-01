"""Recompute measured complex frames, phase controls and real-power ground-aligned projections."""
import argparse
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import numpy as np
import torch
from provenance_io import HERE,ROOT,DAYS,read,put,observed,polar_cache
sys.path[:0]=[str(ROOT/"power_rd_projection"),str(ROOT/"local_rd_input"),str(ROOT)]
from frames import analyze
from project_power import project,sensor_parameters
from rc_geolocation import _annotation


def ratio(a,b,mask=None):
    if mask is not None:a,b=a[mask],b[mask]
    a,b=np.asarray(a,dtype='f8'),np.asarray(b,dtype='f8')
    return float(np.sqrt(np.mean((a-b)**2)/np.mean(b**2)))


def scalar(power,centers,count,params,y,x):
    geom,prf,spacing,wavelength,rate,first=params
    frame=centers-.5
    dt=first+frame/prf-(geom.burst_row+y)*geom.line_interval
    rel=(frame-geom.pulse(y))/geom.aperture
    w=np.where(abs(rel)<.5,(.5+.5*np.cos(2*np.pi*rel))**2,0.)
    fc=np.mod(32+64*dt*rate[x]/prf,64)
    rc=x-wavelength*rate[x]*dt**2/(4*spacing)
    valid=(rc>=0)&(rc<=511)&(w>0)
    energy=np.hanning(64)**2
    total=den=0.
    for t in np.flatnonzero(valid):
        v=int(np.floor(fc[t]));c=int(np.floor(rc[t]))
        dv,dc=fc[t]-v,rc[t]-c
        source=0.
        for bin_,wv in ((v,1-dv),((v+1)%64,dv)):
            for col,wc in ((c,1-dc),(min(511,c+1),dc)):
                source+=wv*wc*float(power[t,bin_,col])
        offsets=centers[t]+np.arange(-32,32)
        frac=energy[(offsets>=0)&(offsets<count)].sum()/energy.sum()
        total+=source/frac*w[t];den+=w[t]
    return np.sqrt(max(total,0)/max(den,1e-12))


def test(data,day,key,pol):
    obs=observed(day);local=data/HERE.name
    raw=np.load(local/day/f"{pol}_{key}.npy",allow_pickle=False)
    head=ET.parse(obs/"native"/f"DB_OPENSAR_VD_{key}.xml").getroot()
    safe=ROOT/"engineering_local"/("safe_annotations" if pol=="vh" else "vv_safe")
    params=sensor_parameters(head,safe,len(raw))
    geom,prf,spacing,*_=params
    assert _annotation(geom.safe_path).findtext(".//adsHeader/polarisation")==pol.upper()
    orig=np.load((obs/"images" if pol=="vh" else polar_cache(day)/"vv")/f"{key}.npy")
    recipe=read(ROOT/"early_disjoint/calibrate/result.json")["selected"]
    assert (recipe["sign"],recipe["migrate"],recipe["bandwidth"])==(1,True,"single")
    S,centers=analyze(raw)
    P=np.square(np.abs(S)).astype("f4")
    sel=np.linspace(0,len(centers)-1,7,dtype=int)
    conv=[]
    for t in sel:
        ii=centers[t]+np.arange(-32,32)
        rc=np.zeros((64,7),dtype=raw.dtype)
        ok=(ii>=0)&(ii<len(raw))
        cols=np.linspace(0,511,7,dtype=int)
        rc[ok]=raw[ii[ok]][:,cols]
        ref=np.fft.fftshift(np.fft.fft(rc*np.hanning(64)[:,None],axis=0,norm='ortho'),axes=0)
        crop=S[t][:,cols]
        conv.append(float(np.max(np.abs(crop-ref)))/max(float(np.max(np.abs(ref))),1.e-15))
    assert max(conv)<2e-5
    # Parseval checks use pulse samples directly and do not call the production projector.
    # Full-aperture range–Doppler is a separate diagnostic from the network's indexed frames.
    whole=np.fft.fft(raw,axis=0,norm="ortho")
    total_spectral=np.sum(np.abs(whole)**2,axis=0)
    total_time=np.sum(np.abs(raw.astype("c16"))**2,axis=0)
    whole_parseval=ratio(total_spectral,total_time)
    padded=np.pad(raw,((32,31),(0,0)))
    windowed=[]
    for center in centers:
        burst=padded[center:center+64].astype("c16")*np.hanning(64)[:,None]
        windowed.append((np.abs(burst)**2).mean(axis=0))
    frame_parseval=ratio(P.mean(axis=1),np.asarray(windowed))
    assert whole_parseval<1.e-10 and frame_parseval<2.e-6
    stored_pack=(polar_cache(day)/"power"/f"{key}.npz" if pol=="vv" else obs/"packs"/f"{key}.npz")
    pack_err=pack_rel=None
    if stored_pack.is_file():
        with np.load(stored_pack,allow_pickle=False) as p:
            assert np.array_equal(p["centers"],centers)
            original_power=p["power"]
            pack_err=float(np.max(abs(original_power-P)))
            pack_rel=ratio(P,original_power)
            assert pack_rel<2.e-5
    def make(p,width):
        return project(p,centers,len(raw),head,safe,1,True,width)
    image=make(P,"single")
    assert image.any() and np.array_equal(image>0,orig>0)
    replay_abs=float(np.max(np.abs(image-orig)))
    replay_rel=ratio(image,orig)
    assert replay_rel<2.e-5
    archive_replay=None
    if pack_rel is not None:
        archive_replay=ratio(make(original_power,"single"),orig)
        assert archive_replay<2.e-5
        del original_power
    broad=make(P,"all")
    vals=np.column_stack(np.where(orig>0))
    check=vals[np.linspace(0,len(vals)-1,27,dtype=int)]
    so=np.array([scalar(P,centers,len(raw),params,int(y),int(x)) for y,x in check])
    direct_err=ratio(so,orig[check[:,0],check[:,1]])
    assert direct_err<.001
    rng=np.random.default_rng(20261201)
    signs=1.-2.*rng.integers(0,2,S.shape,dtype=np.int8)
    mod=S*signs.astype('f4')
    p2=np.square(np.abs(mod)).astype("f4")
    f_changed=np.count_nonzero((S!=mod)&(S!=0))/np.count_nonzero(S)
    assert np.array_equal(P,p2)
    after=make(p2,"single")
    assert np.array_equal(after,image)
    del mod,p2,signs
    flips=(1.-2.*rng.integers(0,2,raw.shape,dtype=np.int8)).astype("f4")
    modified=raw*flips
    assert np.array_equal(np.abs(raw),np.abs(modified))
    R,C=analyze(modified)
    delta=np.square(np.abs(R)).astype('f4')
    assert np.array_equal(C,centers)
    before=make(delta,"single")
    broad_before=make(delta,"all")
    ok=orig>0
    raw_power_delta=ratio(delta,P)
    broad_invariance=ratio(broad_before,broad)
    assert raw_power_delta>.01 and broad_invariance<1e-4
    result=dict(polarization=pol,native_rc_dtype=str(raw.dtype),native_rc_pulses=len(raw),
        native_range_bins=raw.shape[1],frame_count=len(centers),local_complex_fft_dtype=str(S.dtype),
        full_aperture_doppler_bins=len(raw),full_aperture_bin_spacing_hz=prf/len(raw),
        full_aperture_per_range_parseval_relative_rms=whole_parseval,
        frame_all_frequency_mean_vs_direct_windowed_pulse_energy_relative_rms=frame_parseval,
        power_dtype=str(P.dtype),stored_amplitude_dtype=str(orig.dtype),prf_hz=prf,
        frequency_bin_spacing_hz=prf/64,slowtime_hop_ms=16000/prf,nominal_window_ms=64000/prf,
        slant_range_pixel_spacing_m=spacing,positive_projection_cells=int(ok.sum()),
        replay_max_absolute_error=replay_abs,replay_relative_rms=replay_rel,
        stored_real_power_pack_max_abs_difference=pack_err,stored_real_power_pack_relative_rms=pack_rel,
        archive_real_power_projected_vs_stored_image_relative_rms=archive_replay,
        independent_fft_rel_max=max(conv),independent_projection_scalar_relative_rms_error=direct_err,
        all_frequency_mean_vs_matched_relative_rms=ratio(broad,image,ok),all_frequency_mean_vs_matched_pearson=float(np.corrcoef(broad[ok],image[ok])[0,1]),
        fraction_nonzero_complex_spectral_coefficients_changed=float(f_changed),
        changing_stft_phase_only_max_abs_projection_error=0.,
        changing_rc_phase_only_max_abs_input_envelope_error=0.,changing_rc_phase_only_relative_rms_change_in_64bin_power=raw_power_delta,
        changing_rc_phase_only_relative_rms_change_in_matched_projection=ratio(before,image,ok),
        changing_rc_phase_only_relative_rms_change_in_all_frequency_mean=broad_invariance)
    return result


def run(data):
    torch.set_num_threads(2)
    rows={}
    for day in DAYS:
        records=[test(data,day,k,pol) for k in read(data/HERE.name/f"{day}_sample.json") for pol in ("vh","vv")]
        rows[day]=records
        print(day,len(records),max(r["replay_max_absolute_error"] for r in records),flush=True)
    put(HERE/"signal_checks.json",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    run(p.parse_args().data)
