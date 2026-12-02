"""Simultaneously freeze all three nested CPI maps and alerts on their common measured support."""
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime,timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

from acquire import HERE,PUB,BASE,DATA,OLD,LOCK,WINDOW,ROW,READ,layout
ROOT=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path[:0]=[str(ROOT/"denmark_sar_teacher/private/geodeps"),str(ROOT/"tools_local")]
import plane,water,sample

def save(f,x):
    f.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")

def signal(src,base,meta,all_p,n):
    start=WINDOW-(n-64)//2
    lo=(256-n)//2
    p={k:v[lo:lo+n] for k,v in all_p.items()}
    raw=src.part(base+(start-WINDOW)*ROW,n*ROW)
    iq=np.frombuffer(raw,dtype=sample.FORMATS[meta[4]]).reshape(n,-1,2)
    z=iq[:,:,0].astype(float)+1j*iq[:,:,1].astype(float)
    z*=p.get("AmpSF",np.ones(n))[:,None]
    assert np.isfinite(z).all() and z.real.any() and z.imag.any()
    return z,p,start

def analyze(grid,n):
    src,meta,base,ps=layout()
    z,p,start=signal(src,base,meta,ps,n)
    sig=sample.calculate(meta[3],z,p)
    active=grid["active"]&np.isfinite(grid["focused"])&(grid["focused"]>0)
    f=plane.transfer(grid["xyz"][active],p,sig,meta[3])
    maps={"focused":grid["focused"]}
    for k in water.CHANNELS:
        if k=="focused":continue
        arr=np.full(active.shape,np.nan)
        arr[active]=np.where(f["valid"],f[k],np.nan)
        maps[k]=arr
    # Store a small independent physical check only in ordinary local scratch.
    yy=np.asarray([n//4,n//2,3*n//4])
    xx=np.array([len(sig["relative_range_m"])//4,len(sig["relative_range_m"])//2,3*len(sig["relative_range_m"])//4])
    folder=DATA/str(n);folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"audit.npz",delay=sig["relative_range_m"][xx]*2/sample.C,
       hz=sig["doppler_hz"][yy],matched_power=sig["power"][np.ix_(yy,xx)],fc=sig["centered_carrier_hz"])
    epoch=datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
    t=p["TxTime"]
    clocks=[(epoch+timedelta(seconds=float(s))).isoformat() for s in (t[0],(t[0]+t[-1])/2,t[-1])]
    receipt=dict(pulses=n,first_index=start,first_mid_last_utc=clocks,endpoint_elapsed_ms=float(np.ptp(t)*1e3),
       shape=list(sig["power"].shape),doppler_sample_hz=float(np.diff(sig["doppler_hz"])[0]),
       differential_range_sample_m=float(np.diff(sig["relative_range_m"])[0]),physics=sig["aq"],
       grid_ok=int(np.sum(f["valid"])),measured_pulses_hash=sha256(np.ascontiguousarray(z,"<c16")).hexdigest(),
       utc_rounding_to_microsecond=True)
    np.savez_compressed(folder/"maps.npz",**maps)
    return receipt,maps

def main():
    prior=read_old=READ(PUB/"newark_january_search/plane.json")
    assert sha256((OLD/"water_blind.npz").read_bytes()).hexdigest()==LOCK and (HERE/"source.json").is_file()
    touched=[64,128,256]
    with np.load(OLD/"plane_cache.npz") as z:
        grid={k:z[k] for k in z.files}
    maps={};info={}
    for n in touched:
        info[n],maps[n]=analyze(grid,n)
        if n==64:
            exact={k:bool(np.array_equal(maps[n][k],grid[k],equal_nan=True)) for k in water.CHANNELS}
            assert all(exact.values()) and info[n]["first_mid_last_utc"]==prior["first_mid_last_transmit_utc"]
    common=grid["active"].copy()
    for channels in maps.values():
        common&=np.logical_and.reduce([np.isfinite(a)&(a>0) for a in channels.values()])
    old_base=np.load(OLD/"water_domain.npz")
    original=old_base["scoreable"].copy()
    old_base.close()
    same=None;records={}
    for n in touched:
        folder=DATA/str(n)
        archive=folder/"combined_plane.npz"
        np.savez_compressed(archive,active=common,spacing=grid["spacing"],basis=grid["basis"],xyz=grid["xyz"],**maps[n])
        with redirect_stdout(io.StringIO()):
            water.lock(Namespace(plane=archive,out=folder/"blind_summary.json",output_dir=folder,water_cache=BASE/"newark_phase_history",
                    counties=("34013","34017","34039","36085"),epsg=32618))
        record=READ(folder/"blind_summary.json")
        assert sha256((folder/"water_blind.npz").read_bytes()).hexdigest()==record["positions_sha256"]
        with np.load(folder/"water_domain.npz") as k:mask=k["scoreable"]
        if same is None:same=mask.copy()
        assert np.array_equal(mask,same)
        stats=record["classes"]["water"]
        records[n]=dict(positions_sha256=record["positions_sha256"],all_positive_source_cells=int(common.sum()),
           all_four_sample_water_cells=stats["samples"],scoreable_water_cells=stats["local_background_cells"],
           original_positive_channel_counts=record["alarms"],water_rank_correlation=stats["raw_intensity_correlation"],
           water_local_score_rank_correlation=stats["local_contrast_correlation"])
    with np.load(OLD/"water_blind.npz") as old_alarm,np.load(DATA/"64/water_blind.npz") as new:
        exact_alarms=all(np.array_equal(old_alarm[k],new[k]) for k in old_alarm.files)
    if np.array_equal(same,original):assert exact_alarms
    save(HERE/"timing.json",info)
    save(HERE/"lock.json",dict(orig_sha256=LOCK,exact_64_observations=exact,exact_64_all_alert_arrays=exact_alarms,
       original_scoreable=int(original.sum()),intersect_original_scoreable=int((original&same).sum()),
       common_scoreable=int(same.sum()),all_CPI_had_same_scoreable_mask=True,windows=records,
       no_vessel_or_aid_records_used_for_search=True))
if __name__=="__main__":main()
