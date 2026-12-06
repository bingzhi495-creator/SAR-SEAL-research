"""Fixed Norwegian independent-tide native echo replay using exact historical short windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Geod, Transformer
import requests

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FIXED = BASE/"norway_06685c_fixed_AIS_echo_response"
DUAL = BASE/"norway_06685c_dual_aperture_motion_support"
AREA = BASE/"norway_06685c_focused_clock_water"
BLIND = BASE/"norway_06685c_blind_OS_CFAR"
DENMARK = BASE/"denmark_0674b9_hydrographic_echo_replay"
AXIS = BASE/"denmark_0674b9_fixed_axis_frequency"
TIDE = "https://vannstand.kartverket.no/tideapi.php"
HREF = "https://cdn.proj.org/no_kv_HREF2018B_NN2000_EUREF89.tif"
GAUGES = ("HFT","HVG","TOS")
TIDE_KW = dict(fromtime="2024-03-11T15:20",totime="2024-03-11T16:00",tzone=0,dst=0,
               interval=10,datatype="obs",refcode="nn2000",lang="en")
FROZEN_POINTS = tuple(product((69.98,70.15,70.32),(21.55,22.43,23.32)))
GEODESIC = Geod(ellps="WGS84")


def sha(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name, data):
    p=HERE/name
    b=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("Immutable research receipt differs")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def get(url,cap,params=None):
    with requests.Session() as sess:
        sess.auth=lambda r:r
        with sess.get(url,params=params,headers={"Accept-Encoding":"identity"},stream=True,timeout=20) as r:
            r.raise_for_status()
            b=r.raw.read(cap+1)
            if not 0<len(b)<=cap or (r.headers.get("Content-Length") and len(b)!=int(r.headers["Content-Length"])):
                raise ValueError("Invalid bounded authority response")
            return b,dict(url=r.url,bytes=len(b),sha256=sha(b),etag=r.headers.get("ETag"),http=r.status_code)


def read_tide():
    b,receipt=get(TIDE,12000,TIDE_KW|dict(tide_request="stationdata",stationcode=",".join(GAUGES)))
    xml=ET.fromstring(b)
    gauges={}
    for loc in xml.findall("./stationdata/location"):
        name=loc.get("code")
        rows=loc.find("data")
        if (rows.get("type"),rows.get("unit"),rows.get("reflevelcode"))!=("observation","cm","NN2000"):
            raise ValueError("Station records are not measured in centimetres relative to NN2000")
        entries=[]
        for r in rows.findall("waterlevel"):
            t=datetime.fromisoformat(r.get("time"))
            if r.get("flag")!="obs" or t.utcoffset().total_seconds()!=0:
                raise ValueError("Missing explicitly UTC observation sample")
            entries.append((t.timestamp(),float(r.get("value"))/100))
        target=(datetime(2024,3,11,15,20,tzinfo=timezone.utc).timestamp()+600*np.arange(5))
        if not np.array_equal([r[0] for r in entries],target):
            raise ValueError("Expected five original observed timestamps covering the overpass")
        gauges[name]=(np.array([float(loc.get("longitude")),float(loc.get("latitude"))]),entries)
    if set(gauges)!=set(GAUGES):
        raise ValueError("Some stipulated station data unavailable")
    return gauges,receipt


def location_probe(pair):
    lat,lon=pair
    b,p=get(TIDE,10000,TIDE_KW|dict(tide_request="locationdata",lat=lat,lon=lon))
    t=ET.fromstring(b)
    return p|dict(available_waterlevel_values=len(t.findall(".//waterlevel")),
                  nodata_reported=t.find(".//nodata") is not None)


def height_model(path):
    b,r=get(HREF,280000)
    if len(b)!=269504:
        raise ValueError("Published Kartverket transition grid changed")
    path.write_bytes(b)
    # EPSG uses the inverse shift for ellipsoid-to-NN2000. This forward grid shift is NN2000-to-ellipsoid.
    t=Transformer.from_pipeline(f"+proj=pipeline +step +proj=vgridshift +grids={path.as_posix()} +multiplier=1")
    x,y,z=t.transform(22.43,70.15,0.)
    if not 24<z<30 or abs(t.transform(x,y,z,direction="INVERSE")[2])>1e-7:
        raise ValueError("Official height-grid sign or round-trip transformation failed")
    return t,r


def tide_at(gauges,point,t):
    rows=[]
    for code in GAUGES:
        ll,values=gauges[code]
        dt,height=np.asarray(values).T
        if not dt[2]<=t<=dt[3]:
            raise ValueError("The exact native aperture must fall between observed 15:40 and 15:50 UTC")
        rows.append((GEODESIC.inv(*ll,*point)[2],np.interp(t,dt,height)))
    distance,h=np.asarray(rows).T
    w=1/distance**2
    return float(h@w/w.sum()),float(distance.min()/1000),h.tolist()


def track_interpolation(points,middle):
    a=max(t for t in points if t<=middle)
    b=min(t for t in points if t>=middle)
    if not a<b or max(middle-a,b-middle)>30 or len(points[a])!=1 or len(points[b])!=1:
        raise ValueError("Kystverket track no longer matches fixed two-sided geometry")
    x=np.array(next(iter(points[a])))
    y=np.array(next(iter(points[b])))

    def f(t):
        return x+(np.asarray(t)-a)[...,None]/(b-a)*(y-x)

    return f


def planned_models(base,dual,axis,data,geo,tracks,fixed,datum,gauges):
    src=base["src"]
    m=base["M"]
    core=m["STUDY"]["CORE"]
    n=dual["N"]
    observed=[]
    all_tiles=set()
    for g,key,p,_ in fixed:
        part=geo[g]
        h,t,*_=data["packets"][g]
        t=t[p["start"]:p["start"]+n]
        mid=float(t.mean())
        tx=t-h["rank"]*h["pri"]
        location=track_interpolation(tracks[key],mid)
        tide,closest,stations=tide_at(gauges,location(mid),src.SOURCE.EPOCH.timestamp()+mid)

        def xyzt(t_0, z_provider):
            ll=location(t_0)
            return src.GEO.xyz(*ll.T,z_provider(*ll.T))

        def href(lon,lat):
            return np.asarray(datum.transform(lon,lat,np.zeros_like(lon))[2])

        def egm96(lon,lat):
            return core["altitude"](part["heights"],lon,lat)

        cell=m["cell_at"](m["interpolated"](tracks[key],mid,30.)[0],250)
        x,y=np.asarray(cell)*250
        corners=m["STUDY"]["INVERSE"].transform(np.array([x,x,x+250,x+250]),np.array([y,y+250,y,y+250]))
        h_official=href(*corners)
        delta=h_official-egm96(*corners)
        if not np.all(np.isfinite(delta)) or np.max(abs(delta))>5 or np.max(abs(delta+tide))>5:
            raise ValueError("Hydrographic center lacks the exact prior ±5 m physical range and illumination support")
        o=data["production"]["orbit"]
        variants=dict(ellipsoid_zero=lambda x,y:np.zeros_like(x),existing_EGM96=egm96,
                      official_HREF2018B=href,HREF_plus_station_tides=lambda x,y:href(x,y)+tide)
        ranges={k:base["path"](o,lambda t_arg,_:xyzt(t_arg,fn),tx,0.) for k,fn in variants.items()}
        if not np.allclose(ranges["existing_EGM96"],p["models"]["moving"][0],rtol=0,atol=1e-8):
            raise ValueError("Legacy EGM96 ship trajectory calculation did not reproduce")
        dr=p["dr"]
        la=np.concatenate([(r-p["origin"])/dr for r in ranges.values()])
        first=int(np.floor(la.min()))+int(min(axis["LAGS"]))
        stop=int(np.floor(la.max()))+int(max(axis["LAGS"]))+2
        ref_n=round(src.FS*h["tx_pulse_length"])
        if first<0 or stop>23684-ref_n+1:
            raise ValueError("Original physical sampled RF bounds do not cover new comparisons")
        xr=tuple(range(min(first//1481,p["xr"][0]),max((stop+ref_n-2)//1481,p["xr"][-1])+1))
        all_tiles.update(product((g,),p["yr"],xr))
        observed.append(dict(group=g,key=key,old=p,xr=xr,h=h,ranges=ranges,tide=tide,closest=closest,
            station_values_m=stations,delta_height_corners_max=float(np.max(abs(delta+tide))),
            href_m=float(href(*location(mid))),egm_m=float(egm96(*location(mid)))))
    return observed,tuple(sorted(all_tiles))


def run(raw,geometry):
    old=runpy.run_path(str(FIXED/"measure.py"))
    dual=runpy.run_path(str(DUAL/"replay.py"))
    nor=runpy.run_path(str(BLIND/"detect.py"))
    ax=runpy.run_path(str(AXIS/"study.py"))
    den=runpy.run_path(str(DENMARK/"study.py"))
    src=old["src"]
    m=old["M"]
    cache=raw.resolve(strict=True)
    if cache.name!="private" or cache.parent.name!="norway_rd_search":
        raise ValueError("Only registered ordinary historical public RFInject cache")
    original_read=src.SOURCE.read
    with TemporaryDirectory(prefix="norway_2024_href_") as d, ThreadPoolExecutor(max_workers=6) as pool:
        r=pool.submit(read_tide)
        grid=pool.submit(height_model,Path(d)/"href.tif")
        sites=[pool.submit(location_probe,p) for p in FROZEN_POINTS]
        with patch.object(src.SOURCE,"read",lambda *a,**k:old["transient_retry"](original_read,*a,**k)):
            historic,extent,_=m["old_regions"](geometry)
            tracks,ais=nor["retry"](m["acquire"],extent)
            data=old["geometry_retry"]()
            _,keys=m["historic_keys"](tracks,historic,data["packets"])
            geo,metadata=m["cells_and_times"](data,read(AREA/"audit.json"))
            fixed,old_targets,old_lock=dual["plan"](old,data,tracks,keys,geo)
            if {str(k):v for k,v in old_lock["original_groups"].items()}!=read(DUAL/"prelock.json")["original_groups"] or (
                    old_lock["anonymous_storage_plan_sha256"]!=read(DUAL/"prelock.json")["anonymous_storage_plan_sha256"]):
                raise ValueError("Historic choices add a different geometry or storage domain")
            gauges,tide_receipt=r.result()
            datum,grid_receipt=grid.result()
            location_probes=[x.result() for x in sites]
            planned,targets=planned_models(old,dual,ax,data,geo,tracks,fixed,datum,gauges)
            if not 0<len(targets)<=80:
                raise ValueError("New physical sample range exceeds approved ordinary public object cap")
            lock=write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                executable_sha256=sha(Path(__file__).read_bytes()),historical_window_commitment=old_lock["anonymous_storage_plan_sha256"],
                gauge_source_sha256=tide_receipt["sha256"],official_HREF_source_sha256=grid_receipt["sha256"],
                anonymous_target_tiles_sha256=sha(json.dumps(targets,separators=(",",":")).encode()),
                planned_echo_tiles=len(targets),prior_tile_count=len(old_targets),before_echo_tile_count=0,
                pulse_windows=5,station_gauges=3,unique_AIS_keys=4))
            print("Five historic fixed pulses, three independent observed gauges and height support committed before echo.",flush=True)
            tiles,raw_proof=dual["wave"](old,nor,cache,targets)
    rows=[]
    historical=[]
    numeric=[]
    for q in planned:
        p=q["old"]
        g=q["group"]
        df=q["h"]
        xr=q["xr"]
        raw64=old["iq_frame"](tiles,g,p["start"],p["yr"],xr)
        t=np.arange(round(src.FS*df["tx_pulse_length"]))/src.FS
        chirp=np.exp(2j*np.pi*(df["tx_pulse_start_freq"]*t+.5*df["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
        rc,_,checks=src.API["SWANSEA"]["compress"](raw64,chirp)
        numeric.append(checks)
        origin=p["origin"]+xr[0]*1481*p["dr"]
        compare={}
        for name,lag in q["ranges"].items():
            w=ax["demodulate"](rc,lag,lag,origin,p["carrier"],p["dr"],src.C)
            compare[name]=den["comparisons"](ax,ax["os_plane"](w))
        a=q["ranges"]["existing_EGM96"]
        before=dual["surface"](rc,xr[0]*1481,a,a,p["carrier"],p["origin"],p["dr"],src.C)
        actual=dual["find"](before,0,0,True)
        controls=[dual["find"](before,i,j,True) for i,j in dual["CONTROL"]]
        historical.append((q["key"],bool(10*np.log10(actual)>=8 and actual>max(controls))))
        rows.append((q["key"],compare))
    old_counts=(sum(v for _,v in historical),len({k for k,v in historical if v}))
    if old_counts!=(3,3):
        raise ValueError("Old Norway measured 3x3 with its own controls failed exact 3/5 and 3/4 count replay")
    quantile=dual["quantile"]
    result={}
    paired={}
    for name in rows[0][1]:
        result[name]={}
        for shape in den["SHAPES"]:
            obs=[(key,x[name][shape]) for key,x in rows]
            result[name][shape]=dict(observation_pass=sum(v["joint_pass"] for _,v in obs),
                unique_known_keys_passing=len({k for k,v in obs if v["joint_pass"]}),
                central_db_min_median_max=quantile([v["central_db"] for _,v in obs]),
                margin_over_best_control_db_min_median_max=quantile([v["over_strongest_displaced_db"] for _,v in obs]))
    for shape in den["SHAPES"]:
        previous=[v["existing_EGM96"][shape]["joint_pass"] for _,v in rows]
        corrected=[v["HREF_plus_station_tides"][shape]["joint_pass"] for _,v in rows]
        paired[shape]=dict(gains=sum(b and not a for a,b in zip(previous,corrected)),
                           losses=sum(a and not b for a,b in zip(previous,corrected)))
    dr=planned[0]["old"]["dr"]
    receipt=dict(prelock_sha256=lock, historic_AIS_aggregate=ais, official_tide_gauges=tide_receipt,
        official_HREF2018B_grid=grid_receipt, neutral_location_probes=location_probes,
        measured_station_observations=15, previous_geometry_public_bytes=sum(x["bytes"] for x in metadata),
        raw_source=raw_proof, prior_norway_own_different_guard_rule_passing_observations=old_counts[0],
        prior_norway_own_different_guard_rule_passing_unique_keys=old_counts[1],
        physical_input_ranges=dict(station_tide_interpolation_m_min_median_max=quantile([q["tide"] for q in planned]),
            nearest_station_distance_km_min_median_max=quantile([q["closest"] for q in planned]),
            exact_station_readings_near_pass_m_min_median_max=quantile([h for q in planned for h in q["station_values_m"]]),
            HREF_plus_tides_ellipsoid_height_m_min_median_max=quantile([q["href_m"]+q["tide"] for q in planned]),
            HREF_plus_tides_minus_existing_EGM96_slant_samples_min_median_max=
                quantile([float(np.median(q["ranges"]["HREF_plus_station_tides"]-q["ranges"]["existing_EGM96"])/dr) for q in planned]),
            HREF_plus_tides_minus_true_ellipsoid_zero_slant_samples_min_median_max=
                quantile([float(np.median(q["ranges"]["HREF_plus_station_tides"]-q["ranges"]["ellipsoid_zero"])/dr) for q in planned]),
            HREF_plus_tides_minus_HREF_slant_samples_min_median_max=
                quantile([float(np.median(q["ranges"]["HREF_plus_station_tides"]-q["ranges"]["official_HREF2018B"])/dr) for q in planned]),
            max_height_departure_from_prior_EGM96_cell_corner_bound=max(q["delta_height_corners_max"] for q in planned)),
        five_observations_four_known_keys=True, strict_Danish_shape_controls=result, hydrography_vs_existing_EGM96=paired,
        maximum_match_filter_relative_error=max(x["direct_time_relative_error"] for x in numeric),
        maximum_Parseval_error=max(x["relative_parseval_error"] for x in numeric),
        qualifying_Radar_acquisitions=1, independent_of_Denmark=True, whole_scene_unknown=True,
        original_payloads_or_vessel_coordinates_saved=False, formal_confirmation_scored=False)
    write("audit.json",receipt)
    print(json.dumps({"results":result,"physical_inputs":receipt["physical_input_ranges"],
                      "paired":paired,"same_bursts_echo_count":raw_proof["checked_existing_objects"]},sort_keys=True),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_original_RFInject_cache",type=Path)
    parser.add_argument("ordinary_original_geographic_boundaries",type=Path)
    arguments=parser.parse_args()
    run(arguments.ordinary_original_RFInject_cache,arguments.ordinary_original_geographic_boundaries)
