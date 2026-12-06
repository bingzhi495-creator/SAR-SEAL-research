"""Estimate same-day interpolation errors and join to already scored support without echo reads."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy

import h5py
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from urllib3.exceptions import HTTPError as StreamingHTTPError

from check import bounded
from read_positions import DOWNLOAD


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WELSH = PUBLIC / "wales_82c1_blind_water"
GEO = PUBLIC / "celtic_82c1_georeferenced_rd"
FERRY = DOWNLOAD + "2020/12/SBCT_202012_7500V1.nc"
UTC = timezone.utc
LOCAL = Transformer.from_crs(4326,32630,always_xy=True)
FROM_LOCAL = Transformer.from_crs(32630,4326,always_xy=True)


def ferry():
    body, receipt = bounded(FERRY, 130_000, headers={"Range":"bytes=0-129999"})
    if body is None or receipt.get('content_range') != f"bytes 0-{len(body)-1}/{len(body)}":
        raise ValueError("Need authorized complete bounded SUMD ferry record")
    with h5py.File(BytesIO(body),'r') as f:
        names=list(f)
        time, lat, lon = [f[k][...].reshape(-1) for k in ("time","lat","lon")]
        fields = {k:f[k][...].reshape(-1) for k in names if k.lower() in {"spdc","speed","speed_over_ground","course","course_over_ground"}}
        detail_qc=f["common_variables_qc_L"][...]
        if b"row2=time_check row3=location_check" not in f["common_variables_qc_L"].attrs["row_meanings"]:
            raise ValueError("Unexpected quality semantics")
    begin=datetime(2020,12,3,tzinfo=UTC).timestamp()
    daily=(time>=begin)&(time<begin+86400)
    keep=daily & (detail_qc[:,1]==1) & (detail_qc[:,2]==1)
    t=time[keep]
    xy=np.array(LOCAL.transform(lon[keep],lat[keep])).T
    step=np.diff(t)
    segment_speed=np.linalg.norm(np.diff(xy,axis=0),axis=1)/step
    clock_gap=np.isclose(step[:-1],600,rtol=0,atol=1e-4)&np.isclose(step[1:],600,rtol=0,atol=1e-4)
    misses=np.linalg.norm(xy[1:-1]-(xy[:-2]+xy[2:])/2,axis=1)[clock_gap]
    trajectory_stats={
        'receipt':receipt, 'whole_day_rows':int(daily.sum()), 'passed_position_clock_qc':int(keep.sum()), 'published_fields':names,
        'observed_speed_m_s_q50_q90_q95_max':np.percentile(segment_speed,[50,90,95,100]).round(3).tolist(),
        'leave_one_20min_n':len(misses), 'leave_one_20min_m_q50_q90_q95_max':np.percentile(misses,[50,90,95,100]).round(2).tolist(),
    }
    return t, xy, fields, keep, trajectory_stats


def vessel_position(t,xy,at):
    right = int(np.searchsorted(t,at,side="right"))
    a,b=t[right-1],t[right]
    predicted = xy[right-1]+((at-a)/(b-a))*(xy[right]-xy[right-1])
    speed=np.linalg.norm(xy[right]-xy[right-1])/(b-a)
    east,north = xy[right]-xy[right-1]
    direction=(np.degrees(np.arctan2(east,north))+360)%360
    return predicted,dict(bracket_s=[round(at-a,6),round(b-at,6)], estimated_segment_m_s=round(float(speed),3),
                          estimated_segment_grid_bearing_deg=round(float(direction),2),
                          admissible_180_s_bilateral=bool(at-a<=180 and b-at<=180))


def support(ocean):
    old=runpy.run_path(str(WELSH/"study.py"))
    src=old["sources"]
    original_read=src.read
    def replay_read(url, cap, *, prefix=None, **kwargs):
        if prefix is None:
            return original_read(url,cap,**kwargs)
        body, receipt=bounded(url, cap, headers={"Range":f"bytes=0-{prefix-1}"})
        if body is None or receipt.get('content_range','') is None or not receipt['content_range'].startswith(f"bytes 0-{prefix-1}/") or len(body)!=prefix:
            raise RuntimeError("Public acquisition header prefix failed bounded verification")
        return body, receipt
    src.read = replay_read
    prior=json.loads((GEO/"results.json").read_bytes())
    target=json.loads((WELSH/"lock.json").read_bytes())
    with ThreadPoolExecutor(max_workers=3) as p:
        prod=p.submit(src.production)
        records=list(p.map(old["plan_group"],src.GROUPS))
        production=prod.result()
    old["geo"]["validate_geometry"](production)
    coverage,_,current=old["plan"](production,records,ocean,prior)
    for label in ("windows","union","metadata_sha256","production_lineage"):
        if current[label]!=target[label]:
            raise ValueError(f"Independent metadata-only supports differ for {label}")
    return old, coverage, {"sha256":sha256((WELSH/"lock.json").read_bytes()).hexdigest(),
                           "union_km2":{k:v["km2"] for k,v in current["union"].items()},
                           "echo_requests":0, "match_existing_window_and_support_hashes":True}



def nominal(t, xy):
    windows=json.loads((WELSH/"lock.json").read_bytes())["windows"]
    ids={19:"G3012742006-ASF",25:"G3012742028-ASF"}
    cmr="https://cmr.earthdata.nasa.gov/search/granules.json"
    out=[]
    for group,concept in ids.items():
        payload,receipt=bounded(cmr,33_000,params={"concept_id":concept,"page_size":1})
        if payload is None:
            out.append(dict(group=group,concept=concept,receipt=receipt,status="unavailable"))
            continue
        row,=json.loads(payload)["feed"]["entry"]
        if row["id"]!=concept or "_IW1_" not in row["title"] or "_VV_" not in row["title"]:
            raise ValueError("Wrong public burst concept")
        poly=unary_union([Polygon(np.fromstring(w,sep=" ").reshape(-1,2)[:,::-1]) for p in row['polygons'] for w in p])
        nomination=[]
        for window in windows:
            if window["group"]!=group:
                continue
            before,after=[datetime.fromisoformat(x).timestamp() for x in window["first_last_utc"]]
            pulse_center=(before+after)/2
            prediction,timing=vessel_position(t,xy,pulse_center)
            lon,lat=FROM_LOCAL.transform(*prediction)
            nomination.append(dict(row=window["row"], nominal_burst_contains_interpolation=poly.covers(Point(lon,lat)),
                                    timing=timing, recorded_packet_center_utc=datetime.fromtimestamp(pulse_center,UTC).isoformat()))
        out.append(dict(group=group,concept=concept,receipt=receipt,status="complete", windows=nomination))
    return out


def main():
    args=ArgumentParser(description=__doc__)
    args.add_argument("ocean",type=Path)
    args.add_argument("--nominal-only",action="store_true")
    opts=args.parse_args()
    if opts.nominal_only:
        t,xy,_,_,_=ferry()
        summary=HERE/"stena_vinga_support.json"
        base=json.loads(summary.read_bytes())
        base["check_official_nominal_footprints"]=nominal(t,xy)
        summary.write_text(json.dumps(base,indent=2)+"\n",encoding="utf-8")
        print(base["check_official_nominal_footprints"])
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending=pool.submit(support,opts.ocean)
        t,xy,fields,keep,result=ferry()
        benchmark=datetime(2020,12,3,18,6,32,tzinfo=UTC).timestamp()
        _, result['raw_middle_interpolation_clock']=vessel_position(t,xy,benchmark)
        day_speed={k:np.round(v[keep][np.isfinite(v[keep])],3).size for k,v in fields.items()}
        result['speed_or_course_valid_finite_rows']=day_speed
        print('interpolation',result,flush=True)
        try:
            old,coverage,proof=pending.result()
        except (RuntimeError, StreamingHTTPError) as error:
            result.update(geometry_retry_state=type(error).__name__, geometry_retry_detail=str(error).split(" for url",1)[0],scored_RD=False)
            (HERE/"stena_vinga_support.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
            return
    src=old["sources"]
    strict_step=old["STEP"]
    output=[]
    for poly,w,domains,_ in coverage:
        instant=src.EPOCH.timestamp()+float(np.mean(w['tx_time']))
        location, timing=vessel_position(t,xy,instant)
        ll=FROM_LOCAL.transform(*location)
        e,n=old["geo"]["equal_area"](*ll)
        cell=(int(np.floor(e/strict_step)),int(np.floor(n/strict_step)))
        ranges={}
        for domain,cells in domains.items():
            centers=(np.asarray(sorted(cells),dtype=float)+.5)*strict_step
            if not len(centers):
                ranges[domain]=dict(contains_grid=False, nearest_center_m=None)
                continue
            ec,nc=old['TO_LOCAL'].transform(*centers.T)
            distance=float(cKDTree(np.column_stack((ec,nc))).query(location)[0])
            ranges[domain]=dict(contains_grid=cell in cells, nearest_center_m=round(distance,2))
        output.append(dict(group=w['group'],row=w['row'],transmit_center_utc=datetime.fromtimestamp(instant,UTC).isoformat(),
                           in_nominal_official_burst=poly.covers(Point(*ll)),reference_timing=timing,evaluated_domains=ranges))
    result.update(proof=proof,burst_windows=output,scored_RD=False, positional_matches_are_interpolated_only=True)
    (HERE/"stena_vinga_support.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print('checks',output)


if __name__=="__main__":
    main()
