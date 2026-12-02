"""Create power maps and seal the three windows on their common physical search support."""
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime,timedelta
from hashlib import sha256
from io import StringIO
import json

import numpy as np
from scipy.stats import spearmanr

from source import HERE,D,PUB,CACHE,OLD,READ,START,LENGTHS,signals,save,sample
import plane
import water

RADAR_FIELDS=tuple(k for k in water.CHANNELS if k!="focused")
COUNTIES=("34013","34017","34039","36085")
def digest(path):return sha256(path.read_bytes()).hexdigest()


def check_baseline(fields,mask,basis,xyz,focused,spacing):
    with np.load(OLD/"plane_cache.npz") as old:
        np.testing.assert_array_equal(old["basis"],basis)
        np.testing.assert_array_equal(old["xyz"],xyz)
        np.testing.assert_array_equal(old["focused"],focused)
        assert spacing==float(old["spacing"])
        errors={}
        for k in RADAR_FIELDS:
            valid=np.isfinite(old[k])&mask
            assert np.array_equal(np.isfinite(fields[k]),np.isfinite(old[k]))
            scale=np.max(abs(old[k][valid]))
            errors[k]=float(np.max(abs(fields[k][valid]-old[k][valid]))/scale)
            assert errors[k]<1.e-10
    return errors


def run():
    assert (HERE/"source.json").exists()
    z,p,meta=signals()
    epoch=datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
    target=READ(PUB/"newark_jan28_search/plane.json")
    with np.load(OLD/"plane_cache.npz") as old:
        xyz=old["xyz"]; basis=old["basis"]; focused=old["focused"]; active=old["active"];spacing=float(old["spacing"])
    grids={}
    reports={}
    candidate=active&np.isfinite(focused)&(focused>0)
    common=candidate.copy()
    for n in LENGTHS:
        sl=slice((256-n)//2,(256+n)//2)
        actual={s:v[sl] for s,v in p.items()}
        v=sample.calculate(meta[3],z[sl],actual)
        g=plane.transfer(xyz[candidate],actual,v,meta[3])
        left,right=map(float,actual["TxTime"][[0,-1]])
        times=[(epoch+timedelta(seconds=t)).isoformat() for t in (left,(left+right)/2,right)]
        fields={}
        for k in RADAR_FIELDS:
            restored=np.full(active.shape,np.nan)
            restored[candidate]=np.where(g["valid"],g[k],np.nan)
            fields[k]=restored
        grids[n]=fields
        valid=candidate&np.logical_and.reduce([np.isfinite(f)&(f>0) for f in fields.values()])
        common&=valid
        y=reports[str(n)]=dict(first_index=START+(64-n)//2,input_pulses=n,first_mid_last_transmit_utc=times,
            span_ms=(right-left)*1000,phase_and_timing=v["aq"],spectrum_shape=list(v["power"].shape),
            relative_range_spacing_m=float(np.diff(v["relative_range_m"])[0]),doppler_spacing_hz=float(np.diff(v["doppler_hz"])[0]),
            original_plane_valid=int(valid.sum()),drift_bins_median_p95=np.quantile(g["drift_bin"][g["valid"]],[.5,.95]).tolist())
        if n==64:
            assert target["first_mid_last_transmit_utc"]==times and target["spectrum_shape"]==y["spectrum_shape"]
            y["prior_field_max_relative_difference"]=check_baseline(fields,candidate,basis,xyz,focused,spacing)
        del v,g
    with np.load(OLD/"water_domain.npz") as old_domain:
        old_search=old_domain["scoreable"]
    shared=None
    stems={}
    for n in LENGTHS:
        folder=CACHE/f"n{n}";folder.mkdir(exist_ok=True)
        tmp=folder/"plane.npz"
        np.savez_compressed(tmp,xyz=xyz,basis=basis,active=common,spacing=spacing,focused=focused,**grids[n])
        assert all((D/"newark_phase_history"/f"tl_2024_{c}_areawater.zip").is_file() for c in COUNTIES)
        with redirect_stdout(StringIO()):
            water.lock(Namespace(plane=tmp,out=folder/"search.json",output_dir=folder,water_cache=D/"newark_phase_history",
                       counties=COUNTIES,epsg=32618))
        header=READ(folder/"search.json")
        with np.load(folder/"water_domain.npz") as f:
            mask=f["scoreable"]
            if shared is None:shared=mask
            assert np.array_equal(mask,shared)
        if n==64 and np.array_equal(mask,old_search):
            with np.load(OLD/"water_blind.npz") as b,np.load(folder/"water_blind.npz") as now:
                details={}
                for k in b.files:
                    assert np.array_equal(b[k][:,1:],now[k][:,1:])
                    err=float(np.max(abs(now[k][:,0]-b[k][:,0]),initial=0.))
                    assert err<1.e-8
                    details[k]=err
            reports["64"]["old_18_alarm_sets_same_positions"]=True
            reports["64"]["maximum_original_score_difference"]=max(details.values())
        stems[str(n)]=dict(header,domain_sha256=digest(folder/"water_domain.npz"))
    assert all(v["positions_sha256"]==digest(CACHE/f"n{k}"/"water_blind.npz") for k,v in stems.items())
    report=dict(spacing_m=spacing,active_plane_cells=int(common.sum()),windows=reports)
    save(HERE/"physics.json",report)
    save(HERE/"blind.json",dict(windows=stems,common_search_cells=int(shared.sum()),prior_cells=int(old_search.sum()),
         same_original_search_domain=bool(np.array_equal(old_search,shared)),all_windows_same_search_domain=True,
         all_alarms_bound_before_new_reference_access=True))


if __name__=="__main__":run()

