"""Independent clock, whole-cell search domain and fixed historical reference verification."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
PRIVATE=BASE/HERE.name
REPEAT=HERE.parent/"savannah_repeat_search"
spec=importlib.util.spec_from_file_location("independent_water_check",REPEAT/"verify.py")
check=importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def read(p):
    return json.loads(p.read_bytes())


def transmitter_times(label,record,meta):
    local=BASE/"independent_us_port_reference/savannah/newark"
    header=(local/"cphd.head").read_bytes().split(b"\x0c",1)[0].decode("ascii")
    params=dict(re.findall(r"^([A-Z_]+) := (\d+)",header,re.M))
    root=ET.parse(local/"cphd.xml")
    pvp=int(params["PVP_BLOCK_BYTE_OFFSET"])
    tag=root.find(".//{*}PVP/{*}TxTime")
    assert tag.findtext("{*}Format")=="F8"
    position=int(tag.findtext("{*}Offset"))*8
    stride=int(root.findtext(".//{*}NumBytesPVP"))
    channel=int(root.findtext(".//{*}PVPArrayByteOffset"))
    first=record["first_vector"]
    start=pvp+channel+first*stride
    end=start+64*stride-1
    assert pvp<=start<end<pvp+int(params["PVP_BLOCK_SIZE"])
    raw=None
    for path in (PRIVATE/"archive_ranges").glob("*_*.bin"):
        left,right=map(int,path.stem.split("_"))
        if not (pvp<=left<=start and end<=right<pvp+int(params["PVP_BLOCK_SIZE"])):continue
        with path.open("rb") as f:
            f.seek(start-left)
            raw=f.read(64*stride)
        break
    origin="local sealed PVP range"
    if raw is None:
        origin="anonymous PVP-only range"
        with requests.get(meta["CPHD"],headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                          stream=True,timeout=(15,30),auth=lambda r:r) as response:
            assert response.status_code==206 and response.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
            raw=response.content
    assert len(raw)==64*stride
    tx=np.ndarray(64,dtype=">f8",buffer=raw,offset=position,strides=(stride,))
    assert np.isfinite(tx).all() and np.all(np.diff(tx)>0)
    epoch=pd.Timestamp(meta["start_utc"])
    actual=[epoch+pd.to_timedelta(x,unit="s") for x in [tx[0],(tx[0]+tx[-1])/2,tx[-1]]]
    saved=[pd.Timestamp(v) for v in record["first_mid_last_utc"]]
    err=max(abs((a-b).value) for a,b in zip(actual,saved))/1.e9
    assert err<=5.1e-7 and record["actual_pulses"]==64
    nearest=None
    if label!="earlier":
        requested_s=(pd.Timestamp(record["requested_utc"])-epoch).value/1e9
        for path in (PRIVATE/"archive_ranges").glob("*_*.bin"):
            left,right=map(int,path.stem.split("_"))
            if not(pvp<=left<=start-stride and end+stride<=right<pvp+int(params["PVP_BLOCK_SIZE"])):continue
            with path.open("rb") as metadata:
                metadata.seek(start-stride-left)
                surrounding=metadata.read(66*stride)
            t=np.ndarray(66,dtype=">f8",buffer=surrounding,offset=position,strides=(stride,))
            errors=abs((t[:3]+t[63:])/2-requested_s)
            assert np.all(np.diff(t)>0) and np.argmin(errors)==1
            nearest=True
            break
        assert nearest
    return dict(vectors=64,timing_source=origin,maximum_utc_roundoff_s=err,mid_from_recorded_integer_second_s=
                (actual[1]-pd.Timestamp("2025-01-12T03:08:35Z")).value/1e9,nearest_window_among_neighbours=nearest),saved


def run():
    timing,lock,results=[read(HERE/n) for n in ["timing.json","lock.json","results.json"]]
    meta=read(HERE.parent/"independent_us_port_reference/radar_supplement.json")
    full=[pd.Timestamp(meta["start_utc"])+pd.to_timedelta(float(t),unit="s") for t in meta["tx_first_last_s"]]
    assert lock["same_domain_as_original"]
    within,geo=check.masks()
    with np.load(BASE/"savannah_repeat_search/water_domain.npz") as mask:
        grid={k:mask[k] for k in mask.files}
    out={};checked=0
    rules={"bracket_30s":"bracket30","bracket_60s":"bracket60","bracket_120s":"bracket120",
           "direct_short":"direct_short_aperture","direct_full":"direct_whole_aperture"}
    for label,record in timing["windows"].items():
        clock,t=transmitter_times(label,record,meta)
        folder=PRIVATE/label
        with np.load(folder/"water_domain.npz") as mask:
            assert all(np.array_equal(v,mask[k]) for k,v in grid.items())
        file=folder/"water_blind.npz"
        assert hashlib.sha256(file.read_bytes()).hexdigest()==lock["windows"][label]["positions_sha256"]
        pts=check.positions(within,t[1],full,(t[0],t[2]))
        saved=results["windows"][label]
        checked_dists={}
        with np.load(file) as alarms:
            for key in alarms.files:
                a=alarms[key]
                for rule,points in pts.items():
                    official=saved[rules[rule]]
                    assert len(points)==official["searchable"]
                    hits=check.tally(a,points)
                    assert hits==official["hits_at_20_50_120m"][key]
                    checked+=3
                if key.endswith("__cap20"):
                    assert len(pts["direct_full"])==1
                    lon,lat=check.INVERSE.transform(a[:,1],a[:,2])
                    x,y=pts["direct_full"][0]
                    dist=check.GEOD.inv(lon,lat,np.full(len(lon),x),np.full(len(lat),y))[2]
                    nearest=float(np.min(dist))
                    assert abs(nearest-saved["direct_whole_aperture"]["closest_of_20_m_from_fixed_direct_report"][key])<1e-4
                    checked_dists[key]=bool(nearest<=120)
        out[label]=dict(clock=clock,identical_mask=True,
                        fixed_direct_top20_within120m=checked_dists,
                        directly_reported_during_own_window=len(pts["direct_short"]))
    assert checked==1080
    return dict(windows=out,all_matched_gates_reproduced=checked,all_distance_checks_top20=24,
                common_water_grid_cells=geo["searchable_cells"],complete_cell_geodesic_km2=geo["geodesic_search_km2"],
                whole_second_report_precision_s=1,no_raw_signal_read=True,no_new_vessel_data=True)


if __name__=="__main__":
    (HERE/"verification.json").write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n",encoding="utf8")
