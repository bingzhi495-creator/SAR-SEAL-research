"""Track already selected Norwegian peaks through a fixed hydrographic projection, without new peak search."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BLIND = BASE/"norway_06685c_blind_OS_CFAR"
MATCHED = BASE/"norway_06685c_hydrographic_matched_water"
HYDRO = BASE/"norway_06685c_hydrographic_echo_transfer"


def sha(body):
    return sha256(body).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name,data):
    p = HERE/name
    body = (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=body:
        raise ValueError("Immutable replay receipts differ")
    if not p.exists():
        p.write_bytes(body)
    return sha(body)


def gate(v, row, old, new, multiplier):
    old_l,old_h,old_f0,old_f1 = [int(k) for k in old]
    new_l,new_h,new_f0,new_f1 = [int(k) for k in new]
    old_n=(old_h-old_l+1)*(old_f1-old_f0+1)
    new_n=(new_h-new_l+1)*(new_f1-new_f0+1)
    lag = new_l<=v<=new_h
    freq = (row-new_f0)%64<=new_f1-new_f0
    if not old_l<=v<=old_h or (row-old_f0)%64>old_f1-old_f0:
        raise ValueError("Past committed alert lies outside its historical rectangle")
    bump = float(multiplier(new_n)/multiplier(old_n))
    return lag,freq,bump


def bounds_for_alarms(matched, hydro, detector, geo, data, prod, rf, group, rows, gauges, datum):
    ids,xyz,starts,tx,origin = rf
    where = {tuple(x):j for j,x in enumerate(ids)}
    selected = np.array([where[int(x//250),int(y//250)] for *_,x,y in rows])
    chosen = starts[selected]
    if selected.size != len(np.unique(selected)) or not np.array_equal(chosen,[r[2] for r in rows]):
        raise ValueError("A historical alert's cell or receive aperture changed")
    lon,lat,_,height,_ = matched["corner_height"](detector["P"],hydro,datum,gauges,geo[group],ids[selected],
        chosen,detector["S"].SOURCE.EPOCH.timestamp())
    elevated = detector["S"].GEO.xyz(lon,lat,height)
    old_xyz = xyz[selected]
    group_origin = origin[0 if group==30 else 1]
    raw_header = data["packets"][group][0]
    outcome={}
    for s in np.unique(chosen):
        mask=chosen==s
        t=tx[s:s+64]
        a,b=[detector["rectangles"](coords[mask],t,prod["orbit"],group_origin,1/raw_header["pri"],prod["carrier"])
             for coords in (old_xyz,elevated)]
        for x in (a,b):
            matched["confirm_bounds"](x,int(max(detector["RSH"])))
        for j,old,new in zip(np.flatnonzero(mask),a,b):
            peak=rows[j]
            lag,freq,mult=gate(peak[4],peak[3],old,new,detector["multiplier"])
            outcome[peak]=dict(same_range_bin=lag,same_folded_doppler_bin=freq,
                               passes_requested_Q=bool(peak[0]>mult),Q_multiplier_ratio=mult)
    return outcome


def summary(rows,check):
    v=[check[x] for x in rows]
    kept=sum(a["same_range_bin"] and a["same_folded_doppler_bin"] for a in v)
    passes=sum(a["same_range_bin"] and a["same_folded_doppler_bin"] and a["passes_requested_Q"] for a in v)
    return dict(n_original=len(v),same_native_bin_in_corrected_search=kept,
                fully_retained_same_bin_at_recounted_original_Q=passes,
                outside_new_range_only=sum(not a["same_range_bin"] and a["same_folded_doppler_bin"] for a in v),
                outside_new_folded_doppler_only=sum(a["same_range_bin"] and not a["same_folded_doppler_bin"] for a in v),
                outside_new_range_and_folded_doppler=sum(not a["same_range_bin"] and not a["same_folded_doppler_bin"] for a in v),
                same_bin_drops_at_recounted_Q=kept-passes,
                recomputed_Q_ratio_quantile_0_50_100=np.quantile([a["Q_multiplier_ratio"] for a in v],[0,.5,1]).tolist())


def run(cache):
    detector = runpy.run_path(str(BLIND/"detect.py"))
    matched = runpy.run_path(str(MATCHED/"study.py"))
    hydro = runpy.run_path(str(HYDRO/"study.py"))
    old = read(BLIND/"blind.json")
    reference = read(MATCHED/"audit.json")
    geometry_lock = read(MATCHED/"prelock.json")
    if reference["prelock_sha256"]!=sha((MATCHED/"prelock.json").read_bytes()) or (
            geometry_lock["previous_actual_wave_report_sha256"]!=sha((BLIND/"blind.json").read_bytes())):
        raise ValueError("Prior matched-area and blind alert source chain changed")
    cache=cache.resolve(strict=True)
    if cache.name!="private" or cache.parent.name!="norway_rd_search":
        raise ValueError("Use only registered ordinary public RFInject cache")
    chart=reference["EMODnet_actual_chart_receipt"]
    src=detector["S"]
    old_read=src.SOURCE.read

    def source_read(url,*args,**kwargs):
        try:
            body,receipt=detector["retry"](old_read,url,*args,**kwargs)
        except ValueError as error:
            if url!=chart["url"] or not any(str(error).endswith(f"({c})") for c in (502,503,504)):
                raise
            body,receipt=detector["retry"](old_read,url,*args,**(kwargs|{"params":kwargs["params"]|{"transport_check":"dec06"}}))
        if url==chart["url"] and receipt["sha256"]!=chart["sha256"]:
            raise ValueError("EMODnet does not reproduce the original water chart hash")
        return body,receipt

    # Check a folded positive member and an adjacent negative member, including exact old/new budget changes.
    assert gate(7,63,(5,10,-2,1),(6,9,-1,0),float)==(True,True,1/3)
    assert gate(5,62,(5,10,-2,1),(6,9,-1,0),float)==(False,False,1/3)
    with TemporaryDirectory(prefix="norway_old_alarms_href_") as td, ThreadPoolExecutor(max_workers=3) as pool:
        tide_f=pool.submit(hydro["read_tide"])
        datum_f=pool.submit(hydro["height_model"],Path(td)/"href.tif")
        gauges,tide=tide_f.result()
        datum,grid=datum_f.result()
        if [tide["sha256"],grid["sha256"]]!=geometry_lock["public_hydrographic_sources"]:
            raise ValueError("Hydrographic receipt source bytes changed")
        with patch.object(src.SOURCE,"read",source_read):
            data,geo,proof,prior_digest=detector["geometry"]()
            prod=data["production"]
            fixed={g:detector["lock_windows"](geo[g],prod) for g in src.GROUPS}
            for g,(ids,_,starts,*_) in fixed.items():
                if sha(np.column_stack((ids,starts)).astype("<i8").tobytes())!=geometry_lock["window_support_only_sha256"][str(g)]:
                    raise ValueError("Original previously matched cell/window list changed")
            locks=write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                executable_sha256=sha(Path(__file__).read_bytes()),
                blind_sha256=sha((BLIND/"blind.json").read_bytes()),matched_geometry_sha256=sha((MATCHED/"audit.json").read_bytes()),
                source_check_geometry_sha256=prior_digest,selected_alert_commitment=old["anonymous_blind_alert_commitment"],
                raw_waves_read_before_lock=0,AIS_open=False))
            print("Matched chart and clocks replayed. Scope locked before ordinary RF echoes.",flush=True)
            raw=[]
            raw_proof={}
            extra_metadata=[]
            for g in src.GROUPS:
                headers=data["packets"][g][0]
                sizes,stock=detector["inventory"](g)
                rc,rec=detector["range_data"](cache,g,headers,sizes)
                proposals,_,scanned=detector["detect_group"](g,geo[g],prod,headers,rc)
                del rc
                old_g=old["public_group_physics_and_source"][str(g)]
                if rec["ordered_group_sha256"]!=old_g["source"]["ordered_group_sha256"] or (
                        scanned["passed_cells"]!=old_g["scan"]["passed_cells"]):
                    raise ValueError("Genuine waveform source or historical group alerts differ")
                raw.extend(proposals)
                raw_proof[g]=rec
                extra_metadata+=[stock,rec["network_witness"]]
                print("Group",g,"exact original ordinary wave hashes and original alerts replayed.",flush=True)
        final,counts=detector["dedup"](raw)
        raw_hash=sha(np.asarray(final,dtype="<f8").tobytes())
        if raw_hash!=old["anonymous_blind_alert_commitment"] or counts!=old["dedup"]:
            raise ValueError("Original final alert row order or measurements differ from the immutable replay")
        conditions={}
        for g in src.GROUPS:
            part=[r for r in raw if r[1]==g]
            conditions.update(bounds_for_alarms(matched,hydro,detector,geo,data,prod,fixed[g],g,part,gauges,datum))
    out=dict(prelock_sha256=locks,old_final_immutable_measured_alerts_reproduced=True,prior_final_opaque_array_hash=raw_hash,
        original_dedup=counts,all_historical_before_dedup=summary(raw,conditions),historical_final=summary(final,conditions),
        summaries_per_group={g:summary([r for r in final if r[1]==g],conditions) for g in src.GROUPS},
        raw_provenance=raw_proof,local_public_echo_bytes=sum(r["cached_echo_bytes"] for r in raw_proof.values()),
        public_network_calibration_and_fixed_witness_bytes=sum(r["bytes"] for r in proof+extra_metadata)+tide["bytes"]+grid["bytes"],
        old_matched_ASF_water_km2=reference["conditional_area_same_original_window"]["focus_both"]["union_km2"],
        new_hydrographic_peaks_searched=False,official_AIS_opened=False,formal_confirmation_scored=False,raw_or_coordinates_persisted=False)
    write("audit.json",out)
    print(json.dumps({k:out[k] for k in ("all_historical_before_dedup","historical_final","summaries_per_group")},sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary_RFInject_cache",type=Path)
    run(p.parse_args().ordinary_RFInject_cache)
