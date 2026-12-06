"""Separate static mark echo contrasts from axis-wise compatibility of existing Norwegian alerts."""
import argparse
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
ARCHIVE = BASE/"norway_06685c_historical_marks_native"
MATCHED = BASE/"norway_06685c_hydrographic_matched_water"
HYDRO = BASE/"norway_06685c_hydrographic_echo_transfer"
AXIS = BASE/"denmark_0674b9_fixed_axis_frequency"
DEN = BASE/"denmark_0674b9_hydrographic_echo_replay"
HEIGHTS = np.array([0.,5.,15.])
TOL = {"primary":(2,1),"expanded":(4,2)}


def sha(body):
    return sha256(body).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name,data):
    p=HERE/name
    b=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("Immutable replay document differs")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def quant(value):
    return np.quantile(value,[0,.5,1]).tolist()


def paths(parts,mapping,g,start,mark):
    d,h,datum,gauges,prod=parts
    src=d["S"]
    cfg=mapping[g]
    ll=mark["coord"]
    receive=cfg["times"][start:start+64]
    h0=float(d["CORE"]["altitude"](cfg["heights"],*ll))
    hh=float(datum.transform(*ll,0.,errcheck=True)[2])+h["tide_at"](gauges,ll,src.SOURCE.EPOCH.timestamp()+receive.mean())[0]
    package={}
    for key,z in (("EGM96",h0),("HREF_tide",hh)):
        target=src.GEO.xyz(np.full(3,ll[0]),np.full(3,ll[1]),z+HEIGHTS)
        clocks=cfg["aperture"][0]
        offsets=[]
        curves=[]
        for tx in clocks:
            t=tx[start:start+64]
            dt=t-t.mean()
            a,_=src.GEO.two_way(prod["orbit"],target,t)
            f=(-2*prod["carrier"]/src.C)*(a@dt)/(dt@dt)
            offsets.append(f)
            curves.append(a)
        package[key]=(np.asarray(curves),np.asarray(offsets))
    return package


def reference_echo(marks,g,rc,part,geo,fixed,ax,den):
    d,_,_,_,prod=part
    src=d["S"]
    origin=fixed[g][-1][0 if g==30 else 1]
    dr=src.C/(2*src.FS)
    seen=[]
    for mark in marks:
        if g not in mark["windows"]:
            continue
        s=mark["windows"][g]
        p=paths(part,geo,g,s,mark)
        reading={}
        for method,(curves,_) in p.items():
            u=curves[0,0]
            w=ax["demodulate"](rc[s:s+64],u,u,origin,prod["carrier"],dr,src.C)
            reading[method]=den["comparisons"](ax,ax["os_plane"](w))
        seen.append((mark["code"],reading))
    return seen


def alert_pairs(alerts,marks,part,geo,fixed,data):
    detector,_,_,_,prod=part
    src=detector["S"]
    c=src.C
    carrier=prod["carrier"]
    dr=c/(2*src.FS)
    rows=[]
    for _,g,s,fr,lr,x,y in alerts:
        origin=fixed[g][-1][0 if g==30 else 1]
        pri=data["packets"][g][0]["pri"]
        for mark in marks:
            if g not in mark["windows"] or np.hypot(x-mark["xy"][0],y-mark["xy"][1])>240:
                continue
            sample=paths(part,geo,g,s,mark)
            readings={}
            for method,(curve,fd) in sample.items():
                lag=(curve.mean(axis=2)-origin)/dr
                bins=(fd*pri+.5)*64
                err_r=np.abs(lr-lag)
                err_f=np.abs((fr-bins+32)%64-32)
                v=err_f/(64*pri)*(c/carrier)/2
                checks={name:(
                    bool(np.any(err_r<=r)),bool(np.any(err_f<=f)),bool(np.any((err_r<=r)&(err_f<=f))))
                    for name,(r,f) in TOL.items()}
                readings[method]=dict(matching=checks,range_abs_min=float(err_r.min()),freq_abs_min=float(err_f.min()),
                    equivalent_range_velocity_m_s=float(v.min()),can_fit_with_velocity_6=bool(np.any((err_r<=4)&(v<=6))),
                    difference_due_to_clock_r_samples=float(np.max(abs(lag[0]-lag[1]))),
                    difference_due_to_clock_f_bins=float(np.max(abs(bins[0]-bins[1]))))
            rows.append(dict(same_window=s==mark["windows"][g],reading=readings))
    return rows


def summarized_echo(rows):
    output={}
    for model in ("EGM96","HREF_tide"):
        output[model]={}
        for shape in ("local_3x3","range_9"):
            v=[(k,r[model][shape]) for k,r in rows]
            output[model][shape]=dict(
                observations=len(v),passing_observations=sum(r["joint_pass"] for _,r in v),
                distinct_archival_marks_with_response=len({k for k,r in v if r["joint_pass"]}),
                central_dB_quantile_0_50_100=quant([r["central_db"] for _,r in v]),
                gap_to_strongest_displaced_dB_quantile_0_50_100=quant([r["over_strongest_displaced_db"] for _,r in v]))
    return output


def summarize_pairs(rows):
    out={}
    for method in ("EGM96","HREF_tide"):
        v=[r["reading"][method] for r in rows]
        m={}
        for tol in TOL:
            test=[w["matching"][tol] for w in v]
            m[tol]=dict(range_compatible=sum(r for r,f,z in test),doppler_compatible=sum(f for r,f,z in test),
                jointly_compatible=sum(z for r,f,z in test),neither=sum(not r and not f for r,f,z in test))
        q={k+"_min_median_max":quant([w[k] for w in v]) for k in ("range_abs_min","freq_abs_min",
           "equivalent_range_velocity_m_s","difference_due_to_clock_r_samples","difference_due_to_clock_f_bins")}
        out[method]=dict(criteria=m,compatible_under_expanded_range_and_6m_s_velocity=sum(w["can_fit_with_velocity_6"] for w in v))|q
    return dict(pairs=len(rows),alarm_window_equals_registered_mark_window=sum(v["same_window"] for v in rows),by_datum=out)


def run(cache):
    d=runpy.run_path(str(BLIND/"detect.py"))
    archive=runpy.run_path(str(ARCHIVE/"study.py"))
    hydro=runpy.run_path(str(HYDRO/"study.py"))
    ax=runpy.run_path(str(AXIS/"study.py"))
    den=runpy.run_path(str(DEN/"study.py"))
    raw_prev=read(BLIND/"blind.json")
    frozen=read(ARCHIVE/"prelock.json")
    matched_lock=read(MATCHED/"prelock.json")
    cache=cache.resolve(strict=True)
    if cache.name!="private" or cache.parent.name!="norway_rd_search":
        raise ValueError("Only original ordinary known public source")
    src=d["S"]
    old=src.SOURCE.read
    emod=read(MATCHED/"audit.json")["EMODnet_actual_chart_receipt"]

    def get(url,*a,**k):
        try:
            body,r=d["retry"](old,url,*a,**k)
        except ValueError as error:
            if url!=emod["url"] or not any(str(error).endswith(f"({v})") for v in (502,503,504)):
                raise
            body,r=d["retry"](old,url,*a,**(k|{"params":k["params"]|{"transport_check":"dec06"}}))
        if url==emod["url"] and r["sha256"]!=emod["sha256"]:
            raise ValueError("Original chart raster not reproduced")
        return body,r

    ax["synthetic"]()
    pdf,pdf_receipt=archive["archive_rows"](hydro)
    with TemporaryDirectory(prefix="norway_native_mark_height_") as tmp:
        gauges,water=hydro["read_tide"]()
        datum,hgrid=hydro["height_model"](Path(tmp)/"href.tif")
        if [water["sha256"],hgrid["sha256"]]!=matched_lock["public_hydrographic_sources"]:
            raise ValueError("Historical hydrographic inputs differ from existing locked geometry")
        with patch.object(src.SOURCE,"read",get):
            data,geo,proof,_=d["geometry"]()
            prod=data["production"]
            fixed={g:d["lock_windows"](geo[g],prod) for g in src.GROUPS}
            marks=archive["admit"](pdf,d,fixed)
            archive_digest=sha(json.dumps(marks,sort_keys=True,separators=(",",":")).encode())
            if archive_digest!=frozen["date_window_plan_sha256"] or len(marks)!=29 or sum(len(m["windows"]) for m in marks)!=31:
                raise ValueError("Exact prior chart and read-plan fixed windows differ")
            lock=write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                executable_sha256=sha(Path(__file__).read_bytes()),previous_alert_source_sha256=sha((BLIND/"blind.json").read_bytes()),
                previous_archival_window_plan=archive_digest,original_acquisition_date="2024-03-11",prelocked_views=31,
                original_waveform_before_commit=False,official_AIS_opened=False))
            print("29 archived fixed controls, 31 original windows prelocked before echoes.",flush=True)
            raw=[]
            local=[]
            source={}
            part=d,hydro,datum,gauges,prod
            for g in src.GROUPS:
                h=data["packets"][g][0]
                inventory,_=d["inventory"](g)
                rc,r=d["range_data"](cache,g,h,inventory)
                found,_,_=d["detect_group"](g,geo[g],prod,h,rc)
                if r["ordered_group_sha256"]!=raw_prev["public_group_physics_and_source"][str(g)]["source"]["ordered_group_sha256"]:
                    raise ValueError("Complete original actual public cache differs")
                local.extend(reference_echo(marks,g,rc,part,geo,fixed,ax,den))
                del rc
                raw.extend(found)
                source[g]=r
        final,dedup=d["dedup"](raw)
        committed=sha(np.asarray(final,dtype="<f8").tobytes())
        if committed!=raw_prev["anonymous_blind_alert_commitment"] or dedup!=raw_prev["dedup"]:
            raise ValueError("Original exact historical blind commitment did not reproduce")
        rechecked=alert_pairs(final,marks,part,geo,fixed,data)
        if len(rechecked)!=24:
            raise ValueError("Historic 240 m near pairs differ")
        axis=summarize_pairs(rechecked)
        for arm in axis["by_datum"].values():
            if any(v["jointly_compatible"] for v in arm["criteria"].values()):
                raise ValueError("Original static incompatibility result did not reproduce")
    result=dict(prelock_sha256=lock,historic_alarms_exact_array_hash=committed,archived_fixed_controls=len(marks),
        direct_native_static_echo=summarized_echo(local),old_proximity_acknowledged_as_geometry_only=axis,
        same_old_RFinject_objects_verified=source,local_echo_bytes=sum(v["cached_echo_bytes"] for v in source.values()),
        public_geometry_and_environment_bytes=sum(r["bytes"] for r in proof)+water["bytes"]+hgrid["bytes"]+pdf_receipt["website"]["bytes"],
        new_whole_scene_search=False,accepted_truth_negative_background_area=None,formal_confirmation_scored=False,
        vessel_or_fixed_object_identities_established_by_echo=False,raw_echo_or_position_saved=False)
    write("audit.json",result)
    print(json.dumps(dict(native_echo=result["direct_native_static_echo"],geometry=axis),sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary_RFInject_cache",type=Path)
    run(p.parse_args().ordinary_RFInject_cache)
