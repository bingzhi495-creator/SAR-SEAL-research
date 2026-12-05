"""Bound same-pass height effects with contemporaneous DMI gauges and the BSHC marine datum."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct
from unittest.mock import patch
import zlib

import numpy as np
from pyproj import Geod
import requests
from scipy.interpolate import RectBivariateSpline

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREVIOUS = BASE/"denmark_0674b9_sparse_motion_local_transfer"
AXIS = BASE/"denmark_0674b9_fixed_axis_frequency"
DMI = "https://opendataapi.dmi.dk/v2/oceanObs/collections/"
DMI_BOX = "12.3,55.42,13.18,56.08"
DMI_TIME = "2024-04-03T04:55:00Z/2024-04-03T05:55:00Z"
MARINE = "https://www.bshc.pro/wp-content/uploads/BSCD2000_v1_2023.zip"
ZIP_SIZE = 60_446_412
ENTRY = "BSCD2000.gtx"
GEOD = Geod(ellps="WGS84")


def sha(data):
    return sha256(data).hexdigest()


def bounded(url, cap, params=None, byte_interval=None):
    headers = {"Accept-Encoding":"identity"}
    if byte_interval:
        start,stop = byte_interval
        headers["Range"] = f"bytes={start}-{stop-1}"
    with requests.get(url,params=params,headers=headers,stream=True,timeout=25) as r:
        r.raise_for_status()
        if byte_interval and (r.status_code != 206 or r.headers.get("Content-Range") !=
                              f"bytes {start}-{stop-1}/{ZIP_SIZE}"):
            raise ValueError("BSHC archive must deliver exactly the admitted HTTP byte ranges")
        data = r.raw.read(cap+1)
        declared = r.headers.get("Content-Length")
        if len(data)>cap or (byte_interval and len(data)!=stop-start) or (
                declared is not None and len(data)!=int(declared)):
            raise ValueError("Unexpected public transfer length")
        return data,dict(url=r.url,status=r.status_code,bytes=len(data),sha256=sha(data),
                         content_range=r.headers.get("Content-Range"),etag=r.headers.get("ETag"))


def write(name,data):
    path = HERE/name
    body = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=body:
        raise ValueError("This delivery already has a different read; choose an isolated replay directory")
    if not path.exists():
        path.write_bytes(body)
    return sha(body)


def stations():
    common = dict(bbox=DMI_BOX,datetime=DMI_TIME)
    a,station_receipt = bounded(DMI+"station/items",40000,common|dict(status="Active",limit=100))
    b,obs_receipt = bounded(DMI+"observation/items",40000,common|dict(parameterId="sealev_dvr",limit=200))
    catalog,values=map(json.loads,(a,b))
    public = {x["properties"]["stationId"]:x for x in catalog["features"]}
    observations = {}
    if len(values["features"]) >= 200 or len(public) >= 100:
        raise ValueError("DMI region returned a truncated page")
    for obj in values["features"]:
        p=obj["properties"]
        sid=p["stationId"]
        coord=obj["geometry"]["coordinates"]
        if sid not in public or coord!=public[sid]["geometry"]["coordinates"] or p["parameterId"]!="sealev_dvr":
            raise ValueError("DMI observation/station or vertical datum mismatch")
        t=datetime.fromisoformat(p["observed"].replace("Z","+00:00")).timestamp()
        observations.setdefault(sid,[]).append((t,float(p["value"])/100,p.get("qcStatus")))
    if len(observations)!=4 or len(values["features"])!=23:
        raise ValueError("Contemporaneous public DMI gauge cohort changed")
    order=sorted(observations)
    selected={s:sorted(observations[s]) for s in order}
    stable=[(s, public[s]["geometry"]["coordinates"], selected[s]) for s in order]
    receipt=dict(requests=[station_receipt,obs_receipt],catalogue_stations=len(public),observed_values=len(values["features"]),
                 stable_measurement_sha256=sha(json.dumps(stable,separators=(",",":")).encode()),
                 reported_quality_flags=sorted({p[2] for row in selected.values() for p in row}),
                 station_ids=order)
    return selected,np.array([public[s]["geometry"]["coordinates"] for s in order]),receipt


def marine_grid():
    suffix_start=ZIP_SIZE-65536
    suffix,tail=bounded(MARINE,65536,byte_interval=(suffix_start,ZIP_SIZE))
    end=suffix.rfind(b"PK\x05\x06")
    _,disk,cd_disk,local_n,n,cd_size,cd_position,comment=struct.unpack_from("<4s4H2IH",suffix,end)
    if (disk,cd_disk,local_n,n,cd_size,cd_position,comment)!=(0,0,17,17,1760,60444630,0):
        raise ValueError("Unexpected published archive central directory")
    entries={}
    at=cd_position-suffix_start
    for _ in range(n):
        row=struct.unpack_from("<4s6H3I5H2I",suffix,at)
        if row[0]!=b"PK\x01\x02" or row[13]!=0:
            raise ValueError("Invalid or spanning BSCD2000 central directory member")
        name_len,extra,member_comment=row[10:13]
        name=suffix[at+46:at+46+name_len].decode("ascii")
        entries[name]=(row[4],row[7],row[8],row[9],row[-1])
        at+=46+name_len+extra+member_comment
    method,crc,compressed,clear_size,data_start=entries[ENTRY]
    if (method,compressed,clear_size,data_start)!=(8,4247619,6084944,0):
        raise ValueError("Unexpected downloadable marine GTX member")
    next_member=min(x[-1] for x in entries.values() if x[-1]>data_start)
    data,receipt=bounded(MARINE,next_member,byte_interval=(data_start,next_member))

    def extract(member,blob,offset):
        method,crc,comp,size,pos=entries[member]
        local=pos-offset
        if blob[local:local+4]!=b"PK\x03\x04" or method!=8:
            raise ValueError("Wrong ZIP member local signature or method")
        nl,el=struct.unpack_from("<HH",blob,local+26)
        if blob[local+30:local+30+nl].decode("ascii")!=member:
            raise ValueError("Wrong ZIP member local name")
        start=local+30+nl+el
        result=zlib.decompress(blob[start:start+comp],wbits=-15)
        if len(result)!=size or zlib.crc32(result)!=crc:
            raise ValueError("BSCD2000 archive member CRC mismatch")
        return result

    gtx=extract(ENTRY,data,data_start)
    readme=extract("README.txt",suffix,suffix_start)
    lat,lon,dy,dx,ny,nx=struct.unpack_from(">4d2i",gtx)
    if not (np.allclose([lat,lon,dy,dx],[53,8.5,.01,.02],rtol=0,atol=1e-9) and (
            (ny,nx)==(1351,1126))):
        raise ValueError(f"Unexpected published marine GTX grid data shape {(lat,lon,dy,dx,ny,nx)}")
    heights=np.frombuffer(gtx,dtype=">f4",offset=40).reshape(ny,nx)
    xlo,xhi,ylo,yhi=(175,245,220,340)
    cropped=heights[ylo:yhi,xlo:xhi]
    lats=lat+dy*np.arange(ylo,yhi)
    lons=lon+dx*np.arange(xlo,xhi)
    if not np.all(np.isfinite(cropped)) or np.min(cropped)<-100 or np.max(cropped)>100:
        raise ValueError("Nonphysical local offshore datum cells")
    interpolation=RectBivariateSpline(lats,lons,cropped,kx=3,ky=3)
    grid_info=dict(requests=[tail,receipt],member=ENTRY,grid_shape=[ny,nx],byte_order="big_endian",
                   spacing_deg=[dy,dx],grid_member_sha256=sha(gtx),readme_member_sha256=sha(readme),
                   grid_member_crc32=f"{crc:08x}",grid_member_integrity_verified=True,
                   archive_complete_downloaded=False)
    return interpolation,grid_info


def official_headers(dan,nor,prior,clock):
    src=dan["src"]
    geom=prior["read"](prior["MEASURE"]/"geometry.json")
    old=prior["read"](prior["OLD_G30"]/"results_lock.json")
    hashes={30:old["metadata_sha256"][1],33:geom["receipts"][1]["sha256"]}
    expected_orbit=next(r for r in geom["receipts"] if r["url"]==src.ORBIT)
    read=src.read

    def bounded_radio(*a,**k):
        return nor["retry"](read,*a,**k)

    def receive(g):
        root=dan["BASE"].replace("/burst_33/",f"/burst_{g}/")
        b,receipt=src.read(root+"zarr.json?iw2_prefix=1550000",1550000,prefix=1550000)
        if receipt["sha256"]!=hashes[g]:
            raise ValueError("The previously verified group header differs")
        packet=src.packets(b,759)
        keep=packet[695:759]
        h=keep[0]
        names=("rank","pri","swst","swath_number","range_decimation")
        if (h["swath_number"],h["range_decimation"])!=(11,11) or any(
                r["pri_count"]!=h["pri_count"]+i or not r["sync_marker_valid"] or r["error_flag"] or
                r["signal_type_name"]!="echo" or any(r[k]!=h[k] for k in names)
                for i,r in enumerate(keep)):
            raise ValueError("Public calibrated packet continuity changed")
        time=np.array([r["coarse_time"]-src.GPS_AT_EPOCH+r["fine_time"] for r in keep])
        if np.max(abs(time[[0,-1]]+src.EPOCH.timestamp()-np.asarray(clock[g])))>1e-6:
            raise ValueError("Official endpoints did not replay")
        first=packet[0]["coarse_time"]-src.GPS_AT_EPOCH+packet[0]["fine_time"]
        return h,time,first+(1548-1)*h["pri"]/2,receipt
    with patch.object(src,"read",bounded_radio), ThreadPoolExecutor(max_workers=3) as pool:
        pending=[(g,pool.submit(receive,g)) for g in clock]
        orbit,proof=pool.submit(src.orbit).result()
        windows={g:task.result() for g,task in pending}
    if proof["sha256"]!=expected_orbit["sha256"]:
        raise ValueError("The same-acquisition archived precise orbit differs")
    return geom["production"],windows,orbit,proof


def distances(coordinates,point):
    return GEOD.inv(coordinates[:,0],coordinates[:,1],
                    np.full(len(coordinates),point[0]),np.full(len(coordinates),point[1]))[2]


def interpolated_gauges(stations,t):
    result=[]
    for series in stations.values():
        times=np.array([a[0] for a in series])
        j=np.searchsorted(times,t)
        if not 0<j<len(times) or (times[j]-times[j-1])!=600 or max(t-times[j-1],times[j]-t)>600:
            raise ValueError("Required nearest 05:20 and 05:30 observed gauge sample missing")
        result.append(float(np.interp(t,times,[a[1] for a in series])))
    return np.array(result)


def idw(values,d):
    w=1/np.maximum(d,1)**2
    return float(values@w/w.sum())


def project(geo,old,orbit,window,metadata,reference,heights,carrier):
    h,t,center,_=window
    dt=t-t.mean()
    a=t-h["rank"]*h["pri"]
    tx_list=(a,a-h["swst"])
    estimate_clock=[]
    for tx in tx_list:
        ranges={name:old["path"](orbit,reference,tx,height) for name,height in heights.items()}
        offsets={name:values-ranges["zero"] for name,values in ranges.items()}
        observed=ranges["marine_plus_IDW_tide"]
        scatter=reference(tx,height=heights["marine_plus_IDW_tide"])
        _,az=geo.two_way(orbit,scatter,tx)
        angle=np.diag(az)-metadata["sweep_deg_s"]*(t-center)
        lo,hi=metadata["antenna_db_angle_degrees"]["6"]
        step=geo.C/(2*metadata["fs"])
        estimate_clock.append((observed,dict(margins=min(angle.min()-lo,hi-angle.max())-.05,
            ranges={k:float(np.median(v)/step) for k,v in offsets.items() if k!="zero"},
            shift_Doppler={k:float(-2*carrier/geo.C*np.dot(v,dt)/np.dot(dt,dt)) for k,v in offsets.items() if k!="zero"},
            raw_SWT=bool(angle.min()>=lo+.05 and angle.max()<=hi-.05))))
    summary=estimate_clock[0][1]
    return summary | dict(both_packet_clocks_with_existing_beam_margin=all(row[1]["raw_SWT"] for row in estimate_clock),
                          max_absolute_clock_range_sep_samples=float(np.max(abs(estimate_clock[0][0]-estimate_clock[1][0]))/step))


def run(archive):
    axis=runpy.run_path(str(AXIS/"study.py"))
    prior=runpy.run_path(str(PREVIOUS/"study.py"))
    transfer=runpy.run_path(str(prior["TRANSFER"]/"transfer.py"))
    clock,reference,plan,admitted=axis["prepare"](prior,transfer,archive)
    lock=write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
        executable_sha256=sha(Path(__file__).read_bytes()), fixed_AIS_sha256=sha((PREVIOUS/"prelock.json").read_bytes()),
        source_group_ids=[30,33],received_native_rows=[695,759], admitted=admitted,
        raw_echo_reads_before_or_after_commit=0))
    print("Locked two fixed reference windows; checking gauge, marine grid and official timing.",flush=True)
    nor=runpy.run_path(str(prior["BLIND"]/"detect.py"))
    old=runpy.run_path(str(prior["OLDER"]/"measure.py"))
    dan=runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        a=pool.submit(stations)
        b=pool.submit(marine_grid)
        c=pool.submit(official_headers,dan,nor,prior,clock)
        obs,gauges,dmi=a.result()
        datum,grid=b.result()
        meta,windows,orbit,orbit_proof=c.result()
    geo=dan["geo"]
    epoch=dan["src"].EPOCH.timestamp()
    carrier=5.405e9
    rows=[]
    groups={}
    for g,_,bound,mid in plan:
        a,b,xy0,xy1=bound
        p=xy0+(mid-a)/(b-a)*(xy1-xy0)
        levels=interpolated_gauges(obs,mid)
        spatial=distances(gauges,p)
        nearest=float(levels[spatial.argmin()])
        tide=idw(levels,spatial)
        height=float(datum.ev(p[1],p[0]))
        hypotheses=dict(zero=0.,marine_only=height,tide_only=tide,marine_plus_IDW_tide=height+tide,
                        marine_plus_nearest_tide=height+nearest,marine_low_gauge=height+min(levels),
                        marine_high_gauge=height+max(levels))

        def traj(t,height):
            relative=(np.asarray(t)-(a-epoch))/(b-a)
            c=xy0+relative[:,None]*(xy1-xy0)
            return geo.xyz(*c.T,height)

        results=project(geo,old,orbit,windows[g],meta,traj,hypotheses,carrier)
        rows.append(results | dict(heights=hypotheses, nearest_station_distance_km=float(min(spatial))/1000))
        groups[g]=dict(both_clock_beam_passing=results["both_packet_clocks_with_existing_beam_margin"],
                        distance_to_nearest_gauge_km_rounded=int(round(min(spatial)/1000)),
                        station_datum_nearest_height_cm_rounded=int(round(nearest*100)),
                        station_datum_IDW_tide_cm_rounded=int(round(tide*100)))
    quantile=prior["quantile"]
    q0=lambda key:quantile([row[key] for row in rows])
    q1=lambda key:{name:quantile([row[key][name] for row in rows]) for name in rows[0][key]}
    t=epoch+25
    # Evaluate spacing effects against known gauged points without any dependence on echo or AIS peak.
    known=interpolated_gauges(obs,t)
    leave=[]
    for i,pos in enumerate(gauges):
        idx=np.arange(len(gauges))!=i
        leave.append(abs(idw(known[idx],distances(gauges[idx],pos))-known[i]))
    receipt=dict(prelock_sha256=lock,official_ref=reference,dmi=dmi,offshore_marine_datum=grid,
        fixed_gauge_time_UTC="2024-04-03T05:25:00Z",
        gauge_05h25_m_DVR90_by_public_station=dict(zip(dmi["station_ids"],known.tolist())),
        leave_one_gauge_out_abs_error_m_min_median_max=quantile(leave),
        exact_raw_header_receipts=[w[-1] for w in windows.values()],exact_poe_orbit=orbit_proof,
        group_summaries=groups,observed_beam_direction_instrument_calibration=False,
        native_slant_height_scenarios_m_min_median_max=q1("heights"),
        calibrated_native_range_shifts_samples_min_median_max=q1("ranges"),
        geometry_Doppler_shifts_hz_min_median_max=q1("shift_Doppler"),
        old_beam_margin_after_0p05_deg_min_median_max=q0("margins"),
        clock_family_range_sep_native_samples_max_min_median_max=q0("max_absolute_clock_range_sep_samples"),
        exact_offshore_wave_height_or_ship_scattering_height_available=False,
        known_AIS_reference_count=2,new_RF_echo_reads=0,independent_radar_acquisition_count=1,
        formal_confirmation_scored=False,exact_positions_or_open_payloads_saved=False,
        total_new_public_bytes=sum(x["bytes"] for x in dmi["requests"]+grid["requests"]+[w[-1] for w in windows.values()]+
            [orbit_proof])+reference["live_directory_network_bytes"])
    write("audit.json",receipt)
    print(json.dumps({k:v for k,v in receipt.items() if "shift" in k or "tide" in k or k in ("group_summaries","total_new_public_bytes")},sort_keys=True),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_existing_official_DMA_archive",type=Path)
    run(parser.parse_args().ordinary_existing_official_DMA_archive)
