from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
import argparse
import json
import math
import struct

import fitz
import openpyxl
import requests
from scipy.io import loadmat
from shapely.geometry import Point, Polygon

DATASET = "https://zenodo.org/api/records/3465461"
SUPPLEMENT = ("https://media.springernature.com/full/springer-static/esm/"
              "art%3A10.1038%2Fs41598-019-51222-9/MediaObjects/41598_2019_51222_MOESM1_ESM.pdf")
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NBS = "https://nbstds.met.no/thredds/"
BOX = (10.49, 56.06, 10.59, 56.14)
RECORDER = {"2016-08-17": [10.54069,56.09761], "2016-08-22": [10.54092,56.09752]}
COHORTS = {
    "013D40": ("2016-08-17T05:39:55Z", "2016-08-17T05:41:30Z"),
    "013D7A": ("2016-08-17T16:52:45Z", "2016-08-17T16:53:50Z"),
    "013FF7": ("2016-08-22T17:00:40Z", "2016-08-22T17:02:05Z"),
}
MAT_LEN = 57900291
MAT_LAST = 57900145


def fetch(url, maximum, params=None, byte_range=None):
    headers = {"Accept-Encoding":"identity"}
    if byte_range:
        start,end=byte_range
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(2):
        try:
            with requests.Session() as session:
                session.auth = lambda req: req
                with session.get(url,params=params,headers=headers,timeout=(5,8),
                                 stream=True,allow_redirects=False) as r:
                    data = r.raw.read(maximum if byte_range else maximum+1,decode_content=True)
                    if len(data)>maximum:
                        raise ValueError(f"Bound exceeded by {url}")
                    record={"url":r.url,"http":r.status_code,"bytes":len(data),
                            "sha256":sha256(data).hexdigest()}
                    if r.headers.get("Content-Range"):
                        record["content_range"]=r.headers["Content-Range"]
                    if r.headers.get("Location"):
                        record["redirect_host"]=urlsplit(r.headers["Location"]).hostname
                    if r.status_code not in (429,502,503,504) or attempt==1:
                        return data,record
        except requests.RequestException as e:
            if attempt==1:
                return b"",{"url":url,"error":type(e).__name__,"bytes":0}
    raise RuntimeError(url)


def verify_dataset():
    data,meta=fetch(DATASET,60_000)
    assert meta.get("http")==200
    doc=json.loads(data)
    assert doc["metadata"]["license"]["id"]=="cc-by-4.0"
    files={f["key"]:f for f in doc["files"]}
    mat=files["H19_Zenododata.mat"]
    xls=files["Hermannsenetal2019_OpenAccessData.xlsx"]
    assert mat["size"]==MAT_LEN and mat["checksum"]=="md5:930ff53875b3ca2fb383f18995461ec1"
    mat_url=mat["links"]["self"]
    with ThreadPoolExecutor(3) as pool:
        head_f=pool.submit(fetch,mat_url,128,{"offset":0},(0,127))
        end_f=pool.submit(fetch,mat_url,MAT_LEN-MAT_LAST,{"offset":MAT_LAST},(MAT_LAST,MAT_LEN-1))
        workbook_f=pool.submit(fetch,xls["links"]["self"],20_000)
        head,h=head_f.result()
        end,e=end_f.result()
        workbook,x=workbook_f.result()
    assert h.get("http")==e.get("http")==206
    assert h["content_range"]==f"bytes 0-127/{MAT_LEN}"
    assert e["content_range"]==f"bytes {MAT_LAST}-{MAT_LEN-1}/{MAT_LEN}"
    assert head.startswith(b"MATLAB 5.0 MAT-file") and struct.unpack_from("<II",end)==(15,138)
    decoded=loadmat(BytesIO(head+end))
    assert list(k for k in decoded if not k.startswith("__"))==["tracktime"]
    assert decoded["tracktime"].shape==(2,11)
    assert x.get("http")==200 and x["bytes"]==xls["size"]
    assert "md5:"+md5(workbook).hexdigest()==xls["checksum"]
    sheet=openpyxl.load_workbook(BytesIO(workbook),read_only=True,data_only=True).active
    content=[row for row in sheet.values if row[0] in ("Time periods","Deployment period 1","Deployment period 2")]
    assert len(content)==3 and "julianseconds" in content[0][2]
    assert "13.-16." in content[1][1] and "19.-22." in content[2][1]
    # Julian day-of-year 1 starts on Jan 1, so one-based seconds run from Dec 31.
    # The workbook specifies the encoding but omits the timezone. Evaluate all three offsets.
    epoch=datetime(2015,12,31,tzinfo=timezone.utc)
    pairs=[(int(a),int(b)) for a,b in decoded["tracktime"].T]
    nominal=[tuple(epoch+timedelta(seconds=x) for x in p) for p in pairs]
    assert all(a<b and a.date()==b.date() for a,b in nominal)
    assert {a.day for a,_ in nominal}=={13,14,15,16,19,20,21,22}
    return {"record":meta,"licensed_files":{k:{"bytes":v["size"],"checksum":v["checksum"]}
            for k,v in files.items()},"workbook":x,"mat_header":h,"mat_tracktime_only":e,
            "encoded_windows":pairs,"duration_s":sum(b-a for a,b in pairs),
            "published_timezone":"not stated in the workbook row for tracktime",
            "nominal_decoded_windows":[[utc(a),utc(b)] for a,b in nominal]},nominal


def verify_supplement():
    b,m=fetch(SUPPLEMENT,2_000_000)
    assert m.get("http")==200 and sha256(b).hexdigest()==(
        "f22d6025d3c3017c3344357cd7da502756965c9d9dd056bec9e9c9d9e29c4035")
    with fitz.open(stream=b,filetype="pdf") as pdf:
        assert len(pdf)==15
        s2=pdf[13].get_text()
        assert all(k in s2 for k in ("Total","198","164","34"))
        assert "6.75" in pdf[12].get_text()
        assert "prioritised" in pdf[1].get_text()
    return m|{"pages":15,"published_passes":198,"published_AIS_passes":34,
              "published_non_AIS_passes":164,"published_no_vessel_category_hours":6.75}


def raw_catalogue():
    x,y,u,v=BOX
    polygon=f"{x} {y},{u} {y},{u} {v},{x} {v},{x} {y}"
    start="2016-08-13T00:00:00Z"
    stop="2016-08-23T00:00:00Z"
    p={"$filter":"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') and "+
       f"ContentDate/Start ge {start} and ContentDate/Start lt {stop} and "+
       f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({polygon}))')",
       "$select":"Name,Id,ContentDate","$top":100}
    b,m=fetch(CDSE,60_000,p)
    j=json.loads(b)
    assert m.get("http")==200 and not j.get("@odata.nextLink")
    data=sorted(j["value"],key=lambda q:q["Name"])
    assert {q["Name"].split("_")[-1] for q in data}=={"2558.SAFE","5089.SAFE","093F.SAFE","82DA.SAFE","32A5.SAFE"}
    return m,data


def local_burst(item):
    take,(begin,end)=item
    p={"collection_concept_id":"C2709161906-ASF","bounding_box":",".join(map(str,BOX)),
       "temporal":begin+","+end,"page_size":28}
    b,m=fetch(ASF,250_000,p)
    assert m.get("http")==200
    data=json.loads(b)["items"]
    recorder=Point(RECORDER[begin[:10]])
    rows=[]
    for row in data:
        urn=row["umm"]
        regions=urn["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        polys=[Polygon([(v["Longitude"],v["Latitude"]) for v in q["Boundary"]["Points"]])
               for q in regions]
        if any(p.covers(recorder) for p in polys):
            rows.append({"name":urn["GranuleUR"],"id":row["meta"]["concept-id"],
                         "time":urn["TemporalExtent"]["RangeDateTime"]})
    assert len(data)<28
    return take,m|{"box_items":len(data),"recorder_point_items":sorted(rows,key=lambda x:x["id"])}


def access_date(day):
    route="nbsArchive/S1A/"+day.replace("-","/")+"/IW/"
    data,meta=fetch(NBS+"catalog/"+route+"catalog.xml",100_000)
    assert meta.get("http")==200
    return day,(meta,{n.attrib["name"]:n.attrib["urlPath"] for n in ET.fromstring(data).iter()
                       if n.tag.endswith("dataset") and "urlPath" in n.attrib})


def access_parent(item):
    p,row=item
    assert "fileServer" not in row
    payload,meta=fetch(NBS+"fileServer/"+row,64,byte_range=(0,63))
    return p["Name"],meta|{"zip_signature":payload[:4]==b"PK\x03\x04"}


def dt(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))


def utc(dt_value):
    return dt_value.isoformat().replace("+00:00","Z")


def compare(begin,end,windows):
    by_offset={}
    for offset in (0,1,2):
        shift=timedelta(hours=offset)
        shifted=[(a-shift,b-shift) for a,b in windows]
        gaps=[max((a-end).total_seconds(),(begin-b).total_seconds(),0) for a,b in shifted]
        by_offset[str(offset)]={"overlapping_windows":sum(x==0 for x in gaps),
                                "nearest_gap_s":round(min(gaps),6)}
    return by_offset


def run():
    with ThreadPoolExecutor(10) as pool:
        dataset_f=pool.submit(verify_dataset)
        supplement_f=pool.submit(verify_supplement)
        radar_f=pool.submit(raw_catalogue)
        burst_f={k:pool.submit(local_burst,(k,c)) for k,c in COHORTS.items()}
        date_f=pool.map(access_date,sorted(RECORDER))
        docs=dict(date_f)
        raw_meta,parents=radar_f.result()
        native_inputs=[(q,docs[q["ContentDate"]["Start"][:10]][1][q["Name"].replace(".SAFE",".zip")])
                       for q in parents]
        access=dict(pool.map(access_parent,native_inputs))
        bursts=dict(f.result() for f in burst_f.values())
        dataset,windows=dataset_f.result()
        supplement=supplement_f.result()
    comparisons={}
    for take,group in bursts.items():
        same=[p for p in parents if "_"+take+"_" in p["Name"]]
        rows=group["recorder_point_items"]
        if rows:
            unique={tuple(r["time"].values()) for r in rows}
            assert len(unique)==1
            span=next(iter(unique))
            comparable_parents=[p["Name"] for p in same if
                dt(p["ContentDate"]["Start"])<=dt(span[0]) and dt(span[1])<=dt(p["ContentDate"]["End"])]
            precision="ASF local burst"
        else:
            span=(min(p["ContentDate"]["Start"] for p in same),max(p["ContentDate"]["End"] for p in same))
            comparable_parents=[p["Name"] for p in same]
            precision="broader CDSE parent interval"
        checks=compare(*map(dt,span),windows)
        assert all(q["overlapping_windows"]==0 for q in checks.values())
        comparisons[take]={"time_basis":precision,"begin":span[0],"end":span[1],
                           "clock_intersecting_raw_parents":comparable_parents,
                           "offset_hours_subtracted_from_candidate_source_clock":checks}
    return {"author_public_dataset":dataset,"public_publisher_supplement":supplement,"public_cdse_query":raw_meta,
            "box_wgs84":BOX,"fixed_public_recorder_wgs84":RECORDER,"raw_parents":parents,
            "native_catalogues":{k:v[0] for k,v in docs.items()},"native_prefixes":access,"asf_exact_burst":bursts,
            "temporal_join":comparisons,"nominal_2km_disk_geometric_upper_bound_km2":4*math.pi,
            "native_zip_prefix_bytes_verified":sum(v["bytes"] for v in access.values() if v["zip_signature"]),
            "native_echo_science_bytes":0,"new_independently_scoreable_water_km2":0,
            "per_vessel_values_read":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    result=run()
    cli.parse_args().output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
