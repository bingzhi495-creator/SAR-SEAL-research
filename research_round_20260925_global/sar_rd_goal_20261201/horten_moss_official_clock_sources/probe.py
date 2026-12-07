"""Audit exact clocks and availability from public Horten–Moss sensor catalogues."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image
import requests
from shapely.geometry import Point, Polygon, box

CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR="https://cmr.earthdata.nasa.gov/search/granules.umm_json"
WFS="https://ogckart-sn1.atlas.vegvesen.no/datex_3_1/ows"
NBS="https://nbstds.met.no/thredds/"
KYST="https://kystdatahuset.kystverket.no/ws"
METEOR="https://norskmeteornettverk.no/data/index.php"
BOUNDS=(10.480,59.405,10.667,59.440)
TARGETS={
    "A8BD":("2026-12-05T17:01:46Z","2026-12-05T16:56:00Z","2026-12-05T17:07:00Z"),
    "0C85":("2026-12-06T16:53:48Z","2026-12-06T16:48:00Z","2026-12-06T17:00:00Z"),
    "194F":("2026-12-07T05:31:04Z","2026-12-07T05:26:00Z","2026-12-07T05:37:00Z"),
}
FIXED={
    "Horten_public_berth":(10.488057,59.41222),
    "Moss_public_berth":(10.654348,59.430486),
}


def read_once(url,params=None,body=None,byte_range=None,maxbytes=100_000):
    headers={"Accept-Encoding":"identity"}
    if byte_range is not None:
        headers["Range"]=f"bytes=0-{byte_range-1}"
        maxbytes=byte_range
    with requests.Session() as session:
        session.auth=lambda request:request
        with session.request("POST" if body else "GET",url,params=params,json=body,
                             timeout=(7,13), stream=True,allow_redirects=False,headers=headers) as r:
            payload=r.raw.read(maxbytes+1 if byte_range is None else maxbytes,decode_content=True)
            assert len(payload)<=maxbytes
            return payload, {"url":r.url,"http":r.status_code,"bytes":len(payload),
                             "sha256":sha256(payload).hexdigest(),
                             "content_range":r.headers.get("Content-Range")}


def read(url,params=None,**options):
    for attempt in range(3):
        try:
            payload,meta=read_once(url,params=params,**options)
            if meta["http"] not in (429,500,502,503,504) or attempt==2:
                return payload,meta
        except requests.RequestException:
            if attempt==2:
                raise
    raise RuntimeError("All public request attempts failed")


def records(sensor):
    bbox=box(*BOUNDS)
    ring=",".join(f"{x} {y}" for x,y in bbox.exterior.coords)
    match="(startswith(Name,'S1C_IW_RAW') or startswith(Name,'S1D_IW_RAW'))"
    prefix="Collection/Name eq 'SENTINEL-1' and "+match if sensor=="raw" else            "Collection/Name eq 'SENTINEL-2'"
    start="2026-12-07" if sensor=="raw" else "2026-12-05"
    filt=(f"{prefix} and ContentDate/Start ge {start}T00:00:00Z and "
          "ContentDate/Start lt 2026-12-08T00:00:00Z and "
          f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({ring}))')")
    data,meta=read(CDSE,{"$filter":filt,"$top":60,
                         "$select":"Name,Id,ContentDate,GeoFootprint,Online"})
    j=json.loads(data)
    assert meta["http"]==200 and not j.get("@odata.nextLink")
    products=[{k:v for k,v in row.items() if k!="GeoFootprint"} for row in j["value"]]
    return meta|{"products": products}


def nbs():
    url=NBS+"catalog/nbsArchive/S1C/2026/12/07/IW/catalog.xml"
    data,meta=read(url)
    if meta["http"] in (429,502,503,504):
        data,meta=read(url,{"refresh":1})
    assert meta["http"]==200
    paths=[d.attrib["urlPath"] for d in ET.fromstring(data).findall(".//{*}dataset")
           if any(d.attrib.get("name","").endswith(z+".zip") for z in ("41A3","194F"))]
    assert len(paths)==2
    out=[]
    for path in sorted(paths):
        content,w=read(NBS+"fileServer/"+path,byte_range=64)
        out.append(w|{"name":path.split("/")[-1],"zip_magic":content.startswith(b"PK\x03\x04")})
    return meta|{"bounded_product_prefixes":out}


def lookup_road_camera():
    params={"service":"WFS","version":"1.0.0","request":"GetFeature","typeName":"datex_3_1:Cctv",
            "maxFeatures":50,"outputFormat":"application/json","srsName":"EPSG:4326",
            "bbox":",".join(map(str,BOUNDS))+",EPSG:4326"}
    payload, receipt=read(WFS,params)
    doc=json.loads(payload)
    assert receipt["http"]==200
    rows=[]
    for entry in doc["features"]:
        props=entry["properties"]
        d=props["data"][0]["datex"]
        service,=d["cctvStillImageService"]
        video=d["cctvVideoService"]
        if isinstance(video,list):
            video=video[0] if video else {}
        rows.append({"public_record":props["recordId"],"fixed_map_point":entry["geometry"]["coordinates"],
                     "camera_record_version":d["cctvCameraRecordVersionTime"],
                     "looking_toward":d["cctvCameraOrientationDescription"],
                     "advertised_update_seconds":service["cctvStillImageUpdateFrequency"],
                     "declared_image_url":service["stillImageUrl"]["urlLinkAddress"],
                     "declared_video_url":(video.get("videoUrl") or {}).get("urlLinkAddress")})
    return receipt | {"matching_camera_records":rows}


def road_image(url,label,when=None):
    q={"timestamp":when} if when else None
    data,meta=read(url,q,maxbytes=220_000)
    assert meta["http"]==200
    im=Image.open(BytesIO(data))
    im.load()
    ex=im.getexif()
    deep=ex.get_ifd(34665)
    return label,meta|{"image_size":im.size,"exif_camera_clock":ex.get(306),
                       "exif_original_camera_clock":deep.get(36867),
                       "exif_utc_offset":deep.get(36881) or deep.get(36880)}


def iss(task):
    k,(_,a,b)=task
    p={"collection_concept_id":"C1214605380-SCIOPS","bounding_box":",".join(map(str,BOUNDS)),
       "temporal":a+","+b,"page_size":30}
    data,meta=read(CMR,p)
    assert meta["http"]==200
    rows=json.loads(data)["items"]
    assert len(rows)<30
    return k,meta|{"catalogue_image_entries":len(rows)}


def burst_query(camera, raw):
    p={"collection_concept_id":"C2709161906-ASF","bounding_box":",".join(map(str,BOUNDS)),
       "temporal":"2026-12-07T05:30:29Z,2026-12-07T05:31:31Z","page_size":25}
    data,meta=read(CMR,p)
    rows=[]
    nearby=FIXED|{"Moss_road_camera":camera}
    for r in json.loads(data)["items"]:
        u=r["umm"]
        geom=u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        polys=[Polygon([(i["Longitude"],i["Latitude"]) for i in z["Boundary"]["Points"]])
               for z in geom]
        t=u["TemporalExtent"]["RangeDateTime"]
        parents=[p["Name"] for p in raw if p["ContentDate"]["Start"]<=t["BeginningDateTime"]
                 and t["EndingDateTime"]<=p["ContentDate"]["End"]]
        rows.append({"granule":u["GranuleUR"],"concept_id":r["meta"]["concept-id"],
                     **t,"public_point_coverage":{k:any(p.covers(Point(v)) for p in polys)
                                                   for k,v in nearby.items()},
                     "exact_time_contains_in_level0":parents})
    assert meta["http"]==200 and len(rows)<25
    return meta|{"rows":rows}


def vts():
    data,meta=read(KYST+"/swagger/v1/swagger.json",maxbytes=800_000)
    doc=json.loads(data)
    routes=[p for p in doc["paths"] if any(q in p.lower() for q in
                                         ("vts","radar","cctv","camera","video"))]
    p=KYST+"/api/kystinfo/norvts-incidents-public"
    raw,list_meta=read(p,body={"startTime":"2026-12-06T16:48:00",
                              "endTime":"2026-12-06T17:00:00"})
    response=json.loads(raw) if raw else {}
    if isinstance(response,list):
        items=len(response)
    else:
        items=len(response.get("data") or []) if isinstance(response.get("data"),list) else None
    return meta|{"sensor_word_paths":sorted(routes),"documented_public_event_query":list_meta|
                  {"public_event_rows":items}}


def meteor():
    data,meta=read(METEOR,{"action":"get_stations"})
    stations=json.loads(data)
    station, = [k for k,v in stations.items() if v["station"]["code"]=="MOS"]
    raw, fov=read(METEOR,{"action":"get_camera_fovs"})
    cams=json.loads(raw)[station]
    return {"public_station_lookup":meta|{"station_count":len(stations),"Moss_id":station},
            "camera_orientation_lookup":fov|{"camera_count":len(cams),
                                            "closest_cardinal_west_azimuth":cams["cam5"]["centerAzimuth"],
                                            "west_camera_nominal_horizontal_fov":cams["cam5"]["fov"]},
            "historical_exposure_read":False}


def run():
    with ThreadPoolExecutor(max_workers=5) as pool:
        camera=pool.submit(lookup_road_camera)
        raw=pool.submit(records,"raw")
        optical=pool.submit(records,"optical")
        n=pool.submit(nbs)
        v=pool.submit(vts)
        m=pool.submit(meteor)
        space=pool.map(iss,TARGETS.items())
        road=camera.result()
        cam,=road["matching_camera_records"]
        r=raw.result()
        burst=pool.submit(burst_query,cam["fixed_map_point"],r["products"])
        tests={k:pool.submit(road_image,cam["declared_image_url"],k,value)
               for k,value in {"current":None,**{k:v[0] for k,v in TARGETS.items()}}.items()}
        images=dict(f.result() for f in tests.values())
        return {"npra_road_camera":road,"road_camera_jpegs":images,
                "all_four_camera_images_identical":len({h["sha256"] for h in images.values()})==1,
                "S1_raw_catalogue_Dec7":r,"S1_bursts_Dec7":burst.result(),
                "MET_NBS_anon_zip_prefixes_Dec7":n.result(),
                "Sentinel2_optical_catalogue_local_Dec5_7":optical.result(),
                "ISS_optical_catalogue_local_exact_windows":dict(space),
                "public_vts_documentation":v.result(),"Moss_meteor_camera_metadata":m.result(),
                "new_raw_measurement_bytes":0,"independently_scoreable_area_km2":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
