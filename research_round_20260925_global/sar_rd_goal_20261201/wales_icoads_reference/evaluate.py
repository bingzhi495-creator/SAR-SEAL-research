"""Check the public 2020-12-03 ICOADS day for contemporaneous ship reports."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
import requests
import shapely
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
DATA = ("https://thredds.rda.ucar.edu/thredds/dodsC/files/d548003/"
        "netcdf_r3.0.2_2020/IMMA1_R3.0.2_2020-12-03.nc")
ROWS = 166_887
TYPES = {"time":">f8","HR":">f4","lat":">f4","lon":">f4","PT":">i4"}
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CMR_ARGS = dict(collection_concept_id="C1214470561-ASF",
                temporal="2020-12-03T18:06:30Z,2020-12-03T18:06:32Z",
                bounding_box="-7,50.6,-2.5,53.2",page_size=30)
EPOCH = datetime(1662,10,15,12,tzinfo=timezone.utc)
DAY = datetime(2020,12,3,tzinfo=timezone.utc)
GATES = (120,300,900,1800)
TRANSFER_LIMIT = 4_050_000


def requested(url,limit,params=None):
    with requests.get(url,params=params,timeout=(9,35),stream=True) as response:
        response.raise_for_status()
        body=response.raw.read(limit+1,decode_content=True)
        if len(body)>limit or len(body)==0:
            raise ValueError("Unexpected size of the public data response")
        return body


def same_collection():
    raw=requested(CMR,300_000,CMR_ARGS)
    entries=json.loads(raw)["feed"]["entry"]
    selected=[p for p in entries if p["title"].endswith("82C1-RAW")]
    if len(selected)!=1 or selected[0]["id"]!="G1974046750-ASF":
        raise ValueError("Official RAW catalogue identity did not match the public example")
    item=selected[0]
    ring=item["polygons"][0][0]
    latlon=np.asarray([float(n) for n in ring.split()]).reshape(-1,2)
    polygon=Polygon(latlon[:,::-1])
    assert polygon.is_valid and not polygon.is_empty

    def utc(field):
        return datetime.fromisoformat(item[field].replace("Z","+00:00"))

    return item,polygon,utc("time_start"),utc("time_end"),sha256(raw).hexdigest()


def read_obs():
    query=",".join(f"{field}[0:1:{ROWS-1}]" for field in TYPES)
    raw=requested(DATA+".dods?"+query,TRANSFER_LIMIT)
    text,delimiter,body=raw.partition(b"\nData:\n")
    if not delimiter:
        raise ValueError("Missing DAP2 binary data marker")
    metadata=text.decode("ascii")
    current=0
    result={}
    for name,shape in TYPES.items():
        if f"{name}[obs = {ROWS}];" not in metadata:
            raise ValueError(f"The published observation count changed for {name}")
        if struct.unpack_from(">II",body,current)!=(ROWS,ROWS):
            raise ValueError(f"Unexpected array length of {name}")
        current+=8
        dtype=np.dtype(shape)
        result[name]=np.frombuffer(body,dtype=dtype,count=ROWS,offset=current)
        current+=ROWS*dtype.itemsize
    if current!=len(body):
        raise ValueError("A DAP array was truncated or an unexpected array was added")
    return result,len(raw),sha256(raw).hexdigest()


def counts(mask,pt):
    values=Counter(int(v) for v in pt[mask])
    return dict(all_observations=int(mask.sum()),explicit_ship_PT5=values.get(5,0),
                moored_buoy_PT6=values.get(6,0),coastal_station_PT14=values.get(14,0),
                by_platform_type=dict(sorted(values.items())))


def evaluate():
    item,region,start,end,digest=same_collection()
    mid=(start.timestamp()+end.timestamp())/2
    cfg=dict(id=item["id"],name=item["title"],time_start=start.isoformat(),time_end=end.isoformat(),
             longitude_latitude_bounds=region.bounds,geometry_wkb_sha256=sha256(region.wkb).hexdigest(),
             metadata_response_sha256=digest,public_obs=DATA+".html",
             windows_s_each_side=list(GATES),whole_day_rows=ROWS,only_definite_ship_platform_code=5)
    lock=HERE/"lock.json"
    lock.write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8",newline="\n")

    fields,size,obs_digest=read_obs()
    h=fields["HR"].astype(float)
    lon=(fields["lon"].astype(float)+180)%360-180
    lat=fields["lat"].astype(float)
    raw_time=fields["time"].astype(float)
    seconds=raw_time*86400+EPOCH.timestamp()
    midnight=DAY.timestamp()
    clock=np.isfinite(h) & (h>=0) & (h<24) & (np.abs(seconds-midnight-h*3600)<=1)
    good=clock & np.isfinite(lon) & np.isfinite(lat) & (lat>=-90) & (lat<=90)
    west,south,east,north=region.bounds
    inside_box=good & (west<=lon) & (lon<=east) & (south<=lat) & (lat<=north)
    inside=np.zeros(ROWS,dtype=bool)
    inside[inside_box]=shapely.intersects_xy(region,lon[inside_box],lat[inside_box])
    r={"catalogue_time":counts(inside & (seconds>=start.timestamp()) &
                                (seconds<=end.timestamp()),fields["PT"])}
    for width in GATES:
        r[f"within_{width}_s"]=counts(inside & (np.abs(seconds-mid)<=width),fields["PT"])
    nearest_pt5=np.abs(seconds[inside & (fields["PT"]==5)]-mid)
    result=dict(lock_sha256=sha256(lock.read_bytes()).hexdigest(),whole_publisher_day_read=True,
                data_response_bytes=size,dap_payload_sha256=obs_digest,clock_and_positions_valid=int(good.sum()),
                in_parent_bbox=int(inside_box.sum()),in_parent_polygon=counts(inside,fields["PT"]),
                nearest_explicit_ship_report_time_distance_s=None if not nearest_pt5.size else float(nearest_pt5.min()),
                in_fixed_time_windows=r,id_and_position_records_written=0,formal_scored=False,
                raw_data_saved=False)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({"inside":result["in_parent_polygon"],"windows":r,
                      "nearest_ship_s":result["nearest_explicit_ship_report_time_distance_s"],
                      "transfer":size,"valid_rows":int(good.sum())}))


if __name__=="__main__":
    evaluate()
