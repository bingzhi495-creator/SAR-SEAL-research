"""Audit one verified receiver archive member against a public civil Sentinel-1 IW overpass."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
from urllib.parse import urljoin,urlsplit
import zlib

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import Polygon
import zstandard


ARCHIVE = "https://dataverse.csuc.cat/api/access/datafile/226084"
ARCHIVE_LENGTH = 157399846
DOC = "https://dataverse.csuc.cat/api/access/datafile/557419"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAW = "S1A_IW_RAW__0SDV_20231218T061015_20231218T061047_051705_063E85_EC7F"
ZARR = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1a-iw-raw-s-vh-20231218t061015-20231218t061047-051705-063e85.zarr/burst_0/")
MEMBER = "202312/vessel_info_by_range_2023-12-17_to_2023-12-18.csv"


def read(url, cap, *, span=None, params=None):
    source = url
    headers = {"Accept-Encoding":"identity"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    for attempt in range(3):
        try:
            with requests.Session() as s:
                s.auth = lambda request:request
                for _ in range(3):
                    with s.get(url,params=params,headers=headers,timeout=(7,18),stream=True,allow_redirects=False) as r:
                        if r.is_redirect:
                            hop = urlsplit(urljoin(url,r.headers["Location"]))
                            assert hop.scheme=="https" and hop.hostname.startswith("cas-bridge.") and hop.hostname.endswith(".hf.co")
                            url = hop.geturl(); params = None
                            continue
                        expect = 206 if span else 200
                        assert r.status_code==expect
                        if span:
                            assert r.headers.get("Content-Range","").startswith(f"bytes {span[0]}-{span[1]}/")
                        body = r.raw.read(cap+1,decode_content=True)
                        assert len(body)<=cap and (not span or len(body)==span[1]-span[0]+1)
                        return body, {"source":r.url if source==url else source,"http":r.status_code,
                                      "Content-Range":r.headers.get("Content-Range"),"bytes":len(body),"sha256":sha256(body).hexdigest()}
        except requests.RequestException:
            if attempt==2:
                raise RuntimeError("Ordinary exact public transport failed") from None
    raise RuntimeError("Public redirect limit reached")


def archive():
    tail, tr = read(ARCHIVE,65536,span=(ARCHIVE_LENGTH-65536,ARCHIVE_LENGTH-1))
    assert tr["Content-Range"].endswith(f"/{ARCHIVE_LENGTH}")
    end = struct.unpack_from("<4s4H2IH",tail,tail.rfind(b"PK\x05\x06"))
    assert end[0]==b"PK\x05\x06" and end[1]==end[2]==end[-1]==0
    node = end[6]-(ARCHIVE_LENGTH-65536)
    for _ in range(end[4]):
        assert tail[node:node+4]==b"PK\x01\x02"
        name,extra,comment = struct.unpack_from("<3H",tail,node+28)
        label = tail[node+46:node+46+name].decode("utf8")
        if label==MEMBER:
            crc,size,plain = struct.unpack_from("<3I",tail,node+16)
            offset, = struct.unpack_from("<I",tail,node+42)
            break
        node+=46+name+extra+comment
    else:
        raise ValueError("Selected logical date member absent")
    assert size==11_710_172 and plain==103_300_863 and crc==3579535602
    header, hr = read(ARCHIVE,1024,span=(offset,offset+1023))
    n,x = struct.unpack_from("<2H",header,26)
    assert header[:4]==b"PK\x03\x04" and header[30:30+n].decode()==MEMBER and struct.unpack_from("<H",header,8)[0]==8
    start=offset+30+n+x
    data, dr = read(ARCHIVE,size,span=(start,start+size-1))
    assert dr["Content-Range"].endswith(f"/{ARCHIVE_LENGTH}")
    rows = zlib.decompress(data,-15)
    assert len(rows)==plain and zlib.crc32(rows)==crc
    return rows, {"month_tail":tr,"member_local_header":hr,"member_body":dr,"member_name":MEMBER,
                  "member_crc32":f"{crc:08x}","member_uncompressed_length":plain,
                  "full_verified_two_day_archive_member":True}


def official_sources():
    b, receipt = read(CMR,35000,params={"provider":"ASF","producer_granule_id":RAW})
    product,=[x for x in json.loads(b)["feed"]["entry"] if x["title"]==RAW+"-RAW"]
    coords = np.fromstring(product["polygons"][0][0],sep=" ").reshape(-1,2)[:,::-1]
    geo = Polygon(coords).buffer(0)
    return product,geo,receipt


def native_proof():
    b,r = read(ZARR+"zarr.json",12000,span=(0,11999))
    decoded=b.decode("ascii")
    m=re.search(r'\{\s*"packet_version_number"',decoded)
    head=json.JSONDecoder().raw_decode(decoded,m.start())[0]
    first = pd.Timestamp("1980-01-06T00:00:00Z")+pd.Timedelta(seconds=head["coarse_time"]-18+head["fine_time"])
    block, br = read(ZARR+"echo/zarr.json",5000)
    meta = json.loads(block)
    assert meta["data_type"]=="complex64" and meta["codecs"][-1]["name"]=="zstd"
    echo,er = read(ZARR+"echo/c/0/0",600000)
    h,w = meta["chunk_grid"]["configuration"]["chunk_shape"]
    vals=np.frombuffer(zstandard.ZstdDecompressor().decompress(echo,max_output_size=h*w*8),dtype="<c8")
    assert vals.size==h*w and np.isfinite(vals).all() and np.any(abs(vals)>0)
    return {"first_packet_utc":first.isoformat(),"swath_number":head["swath_number"],
            "raw_array_shape":meta["shape"],"finite_read_echo_complex_values":int(vals.size),
            "nonzero_read_echo_complex_values":int(np.count_nonzero(abs(vals)>0)),
            "source_receipts":[r,br,er]}


def references(body, geo, product):
    fields=["mmsi","receiver_timestamp","lat","lon","msg_type"]
    start, end = (pd.Timestamp(product[x]) for x in ("time_start","time_end"))
    middle = start+(end-start)/2
    windows = {"parent":[start,end],"plus_minus_30s":[middle-pd.Timedelta(seconds=30),middle+pd.Timedelta(seconds=30)],
               "plus_minus_180s":[middle-pd.Timedelta(seconds=180),middle+pd.Timedelta(seconds=180)]}
    geographic_valid=0
    all_rows=0
    scopes={k:{"all_available_receiver_records":0,"nominal_footprint_records":0,"unique_ids":set()} for k in windows}
    closest=None
    whole_date_hits=0
    for frame in pd.read_csv(BytesIO(body),usecols=fields,chunksize=80000):
        all_rows+=len(frame)
        frame=frame[frame.msg_type.isin((1,2,3,18,19,27))&frame.lat.between(-90,90)&frame.lon.between(-180,180)]
        stamp=pd.to_datetime(frame.receiver_timestamp,format="%Y-%m-%d %H:%M:%S UTC%z",utc=True,errors="coerce")
        stable=stamp.notna()
        frame=frame.loc[stable]; stamp=stamp.loc[stable]
        geographic_valid+=len(frame)
        for k,(lo,hi) in windows.items():
            mask=stamp.between(lo,hi)
            selected=frame.loc[mask]
            inside=shapely.covers(geo,shapely.points(selected.lon.to_numpy(),selected.lat.to_numpy()))
            scopes[k]["all_available_receiver_records"]+=len(selected)
            scopes[k]["nominal_footprint_records"]+=int(inside.sum())
            scopes[k]["unique_ids"].update(selected.loc[inside,"mmsi"].dropna().tolist())
        same_date=stamp.dt.date==start.date()
        frame=frame.loc[same_date]; stamp=stamp.loc[same_date]
        is_inside=shapely.covers(geo,shapely.points(frame.lon.to_numpy(),frame.lat.to_numpy()))
        whole_date_hits+=int(is_inside.sum())
        if np.any(is_inside):
            distance=(stamp[is_inside]-middle).abs().dt.total_seconds().min()
            closest=distance if closest is None else min(closest,distance)
    for scope in scopes.values():
        scope["unique_ids"]=len(scope["unique_ids"])
    return {"two_day_csv_all_rows":all_rows,"dynamic_valid_position_time_rows":geographic_valid,
            "coordinates_in_nominal_footprint_acquisition_UTC_day":whole_date_hits,
            "closest_nominal_footprint_report_to_center_seconds":closest,"windows":scopes}


def run():
    with ThreadPoolExecutor(max_workers=4) as pool:
        data = pool.submit(archive); raw = pool.submit(official_sources); wave = pool.submit(native_proof)
        doc = pool.submit(read,DOC,18000)
        source,geo,rr = raw.result(); radio=wave.result(); txt,dr = doc.result()
        assert b"Barcelona local time" in txt
        body,acq = data.result()
    return {"RAW":RAW,"RAW_CMR_granule":source["id"],"official_acquisition_UTC":[source["time_start"],source["time_end"]],
            "RAW_CMR_receipt":rr,"UPC_receiver_data_dictionary_receipt":dr,"UPC_two_day_member":acq,
            "time_and_spatial_checks":references(body,geo,source),"public_native_burst_access_control":radio,
            "formal_score_status":"not_run","reference_scope":"Barcelona shore-receiver subset; no claim of completeness"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    args.receipt.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
