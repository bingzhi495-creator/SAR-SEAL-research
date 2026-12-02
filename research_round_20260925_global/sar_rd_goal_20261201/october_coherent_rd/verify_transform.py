"""Check phase sign, template normalization, and measured raw window provenance."""
from pathlib import Path

import numpy as np

from project_complex import ALL,DATA,HERE,OLD,geo,geometry,group_info,read,read_orbit,write


def trace():
    group=4
    packet,t,clock,power,rc=group_info(group)
    parts=read(HERE/f"group_{group}.json")["images"]
    key=next(iter(parts))
    doc,=list((OLD/"official_xml").glob("*"+key+"/annotation_vv.xml"))
    cfg=geo(packet,doc,doc.parent/"manifest.safe")
    orb=read_orbit(OLD/(OLD/"orbit_name.txt").read_text().strip())
    fc=cfg["carrier_hz"]
    rng=np.random.default_rng(20261207)
    source=DATA/HERE.name/"private"/str(group)/f"fields_{key}.npz"
    xy=np.load(source,allow_pickle=False)["xy"]
    # Use common grid centers for the unit-point check, no object-location input.
    from pyproj import Transformer
    lon,lat=Transformer.from_crs(3035,4326,always_xy=True).transform(*xy[rng.choice(len(xy),12,replace=False)].T)
    xyz=np.stack(Transformer.from_crs(4979,4978,always_xy=True).transform(lon,lat,np.zeros_like(lat)),axis=1)
    errors={}
    n128=np.arange(clock["starts"][2]-32,clock["starts"][2]+96)
    tau,f=geometry(xyz,t[n128],clock["origin"],orb,fc)
    _,fc_mid=geometry(xyz,clock["centered"][2:3],clock["origin"],orb,fc)
    strength={}
    for n,start in ((64,32),(128,0)):
        window=np.hanning(n)
        test=tau[:,start:start+n]
        focus_phase=np.exp(2j*np.pi*fc*(test-test.mean(axis=1,keepdims=True)))
        synthetic=focus_phase.conj()
        pstat=abs(np.sum(window))**2/np.sum(window**2)
        desired=np.abs(np.sum(synthetic*focus_phase*window,axis=1))**2/np.sum(window**2)
        opposite=np.abs(np.sum(synthetic*focus_phase.conj()*window,axis=1))**2/np.sum(window**2)
        assert np.max(abs(desired/pstat-1))<1e-14
        strength[str(n)]=dict(expected_constant_point_power=float(pstat),verified_abs_error=float(max(abs(desired-pstat))),
                              inverse_phase_median_relative_power=float(np.median(opposite)/pstat))
    calc=-fc*np.gradient(tau,t[n128],axis=1)
    errors["p95_frequency_difference_hz_predicted_vs_finite_diff"]=float(np.quantile(abs(calc[:,5:-5]-f[:,5:-5]),.95))
    assert errors["p95_frequency_difference_hz_predicted_vs_finite_diff"]<1
    # Replay the original discrete 64-bin template, including the original normalization constants.
    taps=np.hanning(64).astype("f4")
    k=int(clock["indices"][2]);i=int(clock["starts"][2])
    cut=np.arange(14,rc.shape[1]-14,757)
    probe=np.asarray(rc[i:i+64][:,cut],complex)*taps[:,None]
    fft=np.exp(-2j*np.pi*np.arange(-32,32)[:,None]*np.arange(64)/64)@probe
    new=np.asarray(abs(fft)**2/float(np.sum(taps.astype(float)**2)))
    old=power[k][:,cut]
    e=float(np.max(abs(old-new))/np.max(new))
    assert e<2e-6
    errors["measured_rd_direct_power_rel_peak_difference"]=e
    write(HERE/"verification.json",dict(points=len(xyz),group=group,synthetic_control=strength,
              sensor_geometry_cross_check=errors,match_scope="static-centred processing and inherited discrete template only"))


if __name__=="__main__":
    trace()
