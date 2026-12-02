"""Compare fixed phase-history apertures on the same water cells without reading ship positions."""
from argparse import Namespace
from datetime import datetime,timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
DATA=BASE/HERE.name
ORIGINAL=BASE/"savannah_repeat_search"
PROJECT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
sys.path[:0]=[str(HERE.parent/"phase_history_rd"),str(PROJECT/"tools_local")]
import sample
import plane
import water
sys.path.insert(0,str(HERE.parent/"public_xband_phase_history"))
from admit import get
from requests.exceptions import RequestException

LABELS=("scene_centre","earlier","time_aligned","later")


class CachedPhaseFile(sample.PublicFile):
    def part(self,start,amount):
        blocks=[]
        for pos in range(start,start+amount,2**21):
            end=min(pos+2**21,start+amount)-1
            dest=DATA/"archive_ranges"/f"{pos}_{end}.bin"
            for attempt in range(4):
                try:
                    data,rec=get(self.url,dest,(pos,end))
                    break
                except RequestException:
                    if attempt==3:raise
                    time.sleep(1+attempt)
            assert self.etag in (None,rec["etag"]) and self.size in (None,rec["total"]) and rec["etag"]
            self.etag,self.size=rec["etag"],rec["total"]
            self.total_read+=len(data)
            blocks.append(data)
        return b"".join(blocks)


def save(name,d):
    (HERE/name).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")


def acquire(grid,radar,old):
    epoch=datetime.fromisoformat(radar["start_utc"].replace("Z","+00:00"))
    start,end=radar["tx_first_last_s"]
    source=CachedPhaseFile(radar["CPHD"])
    reference=datetime.fromisoformat("2025-01-12T03:08:35.000000+00:00")
    direct=(reference-epoch).total_seconds()
    original=(datetime.fromisoformat(old["first_mid_last_transmit_utc"][1])-epoch).total_seconds()
    targets=dict(scene_centre=(start+end)/2,earlier=original,time_aligned=direct,later=2*direct-original)
    focus=grid["active"] & np.isfinite(grid["focused"]) & (grid["focused"]>0)
    xyz=grid["xyz"][focus]
    records={}
    try:
        meta=sample.metadata(source)
        nv=int(meta[1].findtext("Data/Channel/NumVectors"))
        for label in LABELS:
            target=targets[label]
            requested=(epoch+timedelta(seconds=target)).isoformat()
            path=DATA/label;path.mkdir(exist_ok=True)
            if label=="earlier":
                records[label]=dict(first_mid_last_utc=old["first_mid_last_transmit_utc"],requested_utc=requested,
                    offset_from_requested_s=0.,first_vector=old["first_vector_index"],actual_pulses=64,added_echo_signal_bytes=0,
                    range_direct_relative_error=old["phase_and_timing"]["checked_fast_direct_rel_error"])
                continue
            estimate=round((target-start)/(end-start)*(nv-1))
            offset=max(0,min(nv-512,estimate-256))
            _,timing=sample.pvp_array(source,meta,offset,512)
            clock=np.asarray(timing["TxTime"])
            centres=(clock[63:]+clock[:-63])/2
            scores=np.abs(centres-target)
            local=int(np.argmin(scores))
            assert 0<local<len(scores)-1 and scores[local]<=np.median(np.diff(clock))*.501
            first=offset+local
            signal,p,actual=sample.read_window(source,meta,(first+32)/(nv-1))
            assert actual==first
            anti=sample.calculate(meta[3],signal,p)
            fields=plane.transfer(xyz,p,anti,meta[3])
            arrays={}
            for k in water.CHANNELS:
                if k=="focused":continue
                f=np.full(focus.shape,np.nan)
                f[focus]=np.where(fields["valid"],fields[k],np.nan)
                arrays[k]=f
            np.savez_compressed(path/"measurements.npz",**arrays)
            ts=np.asarray(p["TxTime"])
            middle=float((ts[0]+ts[-1])/2)
            times=[(epoch+timedelta(seconds=v)).isoformat() for v in (ts[0],middle,ts[-1])]
            records[label]=dict(first_mid_last_utc=times,requested_utc=requested,
                offset_from_requested_s=float(middle-target),first_vector=first,actual_pulses=len(ts),
                added_echo_signal_bytes=int(signal.size*8),range_direct_relative_error=anti["aq"]["checked_fast_direct_rel_error"])
        count=source.total_read
    finally:
        source.close()
    return dict(windows=records,new_header_and_signal_bytes=count,public_direct_report_precision_s=1,
                recorded_second="2025-01-12T03:08:35+00:00")


def run():
    DATA.mkdir(parents=True,exist_ok=True)
    with np.load(ORIGINAL/"plane_cache.npz") as z:
        grid={k:z[k] for k in z.files}
    radar=json.loads((HERE.parent/"independent_us_port_reference/radar_supplement.json").read_bytes())
    old=json.loads((HERE.parent/"savannah_repeat_search/plane.json").read_bytes())
    timing=acquire(grid,radar,old)
    save("timing.json",timing)
    maps={"earlier":{k:grid[k] for k in water.CHANNELS}}
    for lab in ("scene_centre","time_aligned","later"):
        with np.load(DATA/lab/"measurements.npz") as z:
            maps[lab]={k:z[k] for k in z.files}
        maps[lab]["focused"]=grid["focused"]
    common=grid["active"].copy()
    for signals in maps.values():
        common &= np.logical_and.reduce([np.isfinite(a)&(a>0) for a in signals.values()])
    with np.load(ORIGINAL/"water_domain.npz") as olddomain:
        earlier_searchable=olddomain["scoreable"]
    assert (common&earlier_searchable).sum()>0
    results={}
    baseline_mask=None
    for lab in LABELS:
        path=DATA/lab;local=path/"plane.npz"
        np.savez_compressed(local,active=common,spacing=grid["spacing"],basis=grid["basis"],xyz=grid["xyz"],**maps[lab])
        report=path/"candidate_lock.json"
        water.lock(Namespace(plane=local,out=report,output_dir=path,water_cache=BASE/"public_xband_phase_history/private",
                             counties=("13051","45053"),epsg=32617))
        out=json.loads(report.read_bytes())
        with np.load(path/"water_domain.npz") as z:mask=z["scoreable"]
        if baseline_mask is None:baseline_mask=mask
        assert np.array_equal(mask,baseline_mask)
        results[lab]=dict(positions_sha256=out["positions_sha256"],alarms=out["alarms"],
                          measured_water_correlation=out["classes"]["water"]["local_contrast_correlation"])
    # Compare underlying numerical arrays because ZIP envelope hashes may vary by implementation.
    with np.load(ORIGINAL/"water_blind.npz") as oldalarm,np.load(DATA/"earlier/water_blind.npz") as replay:
        identical=all(np.array_equal(oldalarm[k],replay[k]) for k in oldalarm.files)
    if np.array_equal(earlier_searchable,baseline_mask):assert identical
    save("lock.json",dict(old_searchable=int(earlier_searchable.sum()),common_scoreable=int(baseline_mask.sum()),
            same_domain_as_original=bool(np.array_equal(earlier_searchable,baseline_mask)),entire_old_alarm_table_reproduced=identical,
            all_four_search_masks_equal=True,windows=results))


if __name__=="__main__":
    run()

