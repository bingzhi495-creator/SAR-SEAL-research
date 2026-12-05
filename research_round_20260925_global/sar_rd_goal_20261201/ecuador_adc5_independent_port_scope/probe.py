"""Check day-scale port and optical references for the Ecuador ADC5 RAW acquisition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
import unicodedata
from urllib.parse import urlsplit
import zipfile
import zlib

import requests
from shapely.geometry import Point, Polygon, shape
from shapely.ops import unary_union
from urllib3.util import Retry


ROOT = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
PORTS = ROOT + "PortWatch_ports_database/FeatureServer/0"
ACTIVITY = ROOT + "Daily_Ports_Data/FeatureServer/0"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
OPTICAL = "https://earth-search.aws.element84.com/v1/search"
RAW = "S1A_IW_RAW__0SDV_20220720T233651_20220720T233724_044190_054649_ADC5"
INEC = ("https://www.ecuadorencifras.gob.ec/documentos/web-inec/Estadisticas_Economicas/"
        "Estadistica de Transporte/ESTRA_2022/2022_ESTRA_DATOS_ABIERTOS.zip")
NUMBERS = {"port1028", "port2032", "port426"}
PORT_FIELDS = ("date","portid","portname","portcalls","portcalls_cargo","portcalls_tanker","portcalls_container")


def bounded(url, limit, query=None, requested_range=None):
    headers = {"Accept-Encoding":"identity"}
    target = 200
    if requested_range:
        headers["Range"] = requested_range
        target = 206
    with requests.Session() as sess:
        retry = Retry(total=2, backoff_factor=.5, status_forcelist=[502,503,504], allowed_methods={"GET"})
        sess.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
        with sess.get(url, params=query, headers=headers, auth=lambda req:req,
                      timeout=(8,18), stream=True) as res:
            if res.status_code != target:
                res.raise_for_status()
                raise ValueError(f"Expected {target}, received {res.status_code}")
            body = res.raw.read(limit+1, decode_content=True)
            if len(body)>limit:
                raise ValueError("Public response exceeded bounded size")
            proof = dict(url=requests.Request("GET",url,params=query).prepare().url,
                         status=res.status_code, bytes=len(body), sha256=sha256(body).hexdigest())
            if requested_range:
                proof["range_sent"] = requested_range
                proof["content_range"] = res.headers["Content-Range"]
                proof["etag"] = res.headers.get("ETag")
            return body, proof


def json_api(url, limit, query):
    body, proof = bounded(url, limit, query)
    data = json.loads(body)
    if "error" in data or data.get("exceededTransferLimit"):
        raise ValueError("Public request failed or exceeded its catalogue limit")
    return data, proof


def utctime(text):
    return datetime.fromisoformat(text.replace("Z","+00:00"))


def radar():
    data, proof = json_api(CMR, 60_000, {"producer_granule_id":RAW,"provider":"ASF","page_size":10})
    entry = data["feed"]["entry"][0]
    if entry["producer_granule_id"] != RAW:
        raise ValueError("Wrong Sentinel-1 product")
    polygons = []
    for group in entry["polygons"]:
        for ring in group:
            coords = [float(k) for k in ring.split()]
            polygons.append(Polygon(zip(coords[1::2],coords[::2])))
    area = unary_union(polygons)
    if not area.is_valid or area.is_empty:
        raise ValueError("Unusable nominal CMR geometry")
    return (utctime(entry["time_start"]), utctime(entry["time_end"])), area, proof


def ports(area):
    index, proof = json_api(PORTS+"/query", 12_000, {"f":"json","where":"ISO3='ECU'",
        "outFields":"portid,portname,ISO3,LOCODE","outSR":4326,"returnGeometry":"true"})
    points = {}
    all_ports = []
    for feature in index["features"]:
        label = feature["attributes"]
        location = Point(feature["geometry"]["x"],feature["geometry"]["y"])
        intersects = area.covers(location)
        all_ports.append(dict(port=label["portname"], portid=label["portid"], inside_raw_mother=intersects))
        if label["portid"] in NUMBERS and intersects:
            points[label["portid"]] = location
    if not {"port1028","port2032"}.issubset(points):
        raise ValueError("The two targeted Ecuador port controls lost their catalogue coverage")
    schema, schema_proof = json_api(ACTIVITY, 45_000, {"f":"json"})
    if [x["type"] for x in schema["fields"] if x["name"]=="date"] != ["esriFieldTypeDateOnly"]:
        raise ValueError("Unexpected date representation in the daily source")
    quoted = ",".join("'" + port + "'" for port in sorted(points))
    where = f"year=2022 AND month=7 AND day BETWEEN 19 AND 21 AND portid IN ({quoted})"
    data, data_proof = json_api(ACTIVITY+"/query", 24_000, {"f":"json","where":where,
        "outFields":",".join(PORT_FIELDS),"returnGeometry":"false"})
    rows = [item["attributes"] for item in data["features"]]
    expect = {(p,f"2022-07-{day:02d}") for p in points for day in (19,20,21)}
    observed = {(x["portid"],x["date"]) for x in rows}
    if observed != expect or len(rows)!=len(expect):
        raise ValueError("The intended daily control window was not complete")
    for row in rows:
        if row["portcalls"] != row["portcalls_cargo"]+row["portcalls_tanker"]:
            raise ValueError("Unexpected daily port class arithmetic")
    return points, dict(published_port_point_receipt=proof, ecuador_port_points=all_ports,
                        activity_schema=schema_proof, activity_receipt=data_proof,
                        date_precision="date_only", rows=sorted(rows,key=lambda x:(x["date"],x["portid"])),
                        event_times_or_coordinates_available=False)


def port_name(text):
    return "".join(
        char for char in unicodedata.normalize("NFD",str(text).upper())
        if char.isalnum()
    )


def inec():
    end, tail = bounded(INEC, 65_557, requested_range="bytes=-65557")
    at = int(tail["content_range"].split()[1].split("-")[0])
    with zipfile.ZipFile(io.BytesIO(end)) as archive:
        member, = [x for x in archive.infolist() if x.filename.rsplit("/",1)[-1].startswith("2022_TRANSPORTE_MAR")
                and x.filename.endswith("_BDD.csv")]
    absolute = member.header_offset+at
    local, local_proof = bounded(INEC, 30, requested_range=f"bytes={absolute}-{absolute+29}")
    name_size,extra_size = struct.unpack_from("<HH",local,26)
    if not local.startswith(b"PK\x03\x04") or member.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError("Unexpected maritime file encoding")
    first = absolute+30+name_size+extra_size
    compressed, data_proof = bounded(INEC, 300_000, requested_range=f"bytes={first}-{first+member.compress_size-1}")
    tags={r["etag"] for r in (tail,local_proof,data_proof)}
    if len(compressed) != member.compress_size or len(tags)>1:
        raise ValueError("The byte-range receipts do not belong to one archive version")
    raw = zlib.decompress(compressed, -15)
    if len(raw)!=member.file_size or zlib.crc32(raw)!=member.CRC:
        raise ValueError("Maritime data member failed ZIP cardinality and CRC checks")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    dialect = csv.Sniffer().sniff(text[:8000], delimiters=",;\t")
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    columns = [x.strip().upper() for x in reader.fieldnames]
    rows = [{key.strip().upper(): val for key,val in row.items()} for row in reader]
    if not {"PUERTO","MES_ENTRADA","MES_SALIDA"}.issubset(columns):
        raise ValueError("Official maritime columns were not recovered")
    target = ("BOLIVAR","POSORJA","GUAYAQUIL")
    period = [{"alias":alias,"official_port_labels":sorted({row["PUERTO"] for row in rows
                if alias in port_name(row["PUERTO"])}),
                "july_month_of_arrival_rows":sum(alias in port_name(row["PUERTO"]) and
                port_name(row["MES_ENTRADA"]) in {"7","07","JULIO"} for row in rows)}
              for alias in target]
    fields = [x for x in columns if re.search(r"MES|FECHA|HORA|DIA|DATE|TIME|DAY|UTC|LATIT|LONGIT|BERTH|MUELLE",x)]
    return dict(zip_archive_total_bytes=int(tail["content_range"].split("/")[-1]),
                central_directory_receipt=tail, local_header_receipt=local_proof, member_range_receipt=data_proof,
                maritime_csv_bytes=len(raw), decoded_rows=len(rows), fields=len(columns),
                time_or_position_named_fields=fields, july_port_arrival_month_aggregates=period)


def optics(point, clocks):
    begin,end=clocks
    span=(begin-timedelta(days=1),end+timedelta(days=1))
    west,south,east,north=point.buffer(.03).bounds
    box = ",".join(f"{x:.6f}" for x in (west,south,east,north))
    stac, stac_proof = json_api(OPTICAL, 350_000, {"collections":"sentinel-2-l2a,landsat-c2-l2",
        "bbox":box,"datetime":"/".join(t.isoformat() for t in span),"limit":100})
    proofs=[stac_proof]
    features={item["id"]:item for item in stac["features"]}
    for _ in range(2):
        next_page=[link for link in stac["links"] if link.get("rel")=="next"]
        if not next_page:
            break
        link, = next_page
        target = urlsplit(link["href"])
        origin = urlsplit(OPTICAL)
        if (target.scheme,target.netloc,target.path)!=(origin.scheme,origin.netloc,origin.path) or link.get("method","GET")!="GET":
            raise ValueError("Invalid same-author optical catalogue page")
        stac, page_proof = json_api(link["href"],350_000,None)
        proofs.append(page_proof)
        features.update({item["id"]:item for item in stac["features"]})
    if any(link.get("rel")=="next" for link in stac["links"]):
        raise ValueError("Optical catalogue page cap reached")
    candidates = []
    for item in features.values():
        if not shape(item["geometry"]).covers(point):
            continue
        t=utctime(item["properties"]["datetime"])
        gap=max(0,(begin-t).total_seconds(),(t-end).total_seconds())
        candidates.append(dict(id=item["id"],clock_utc=t.isoformat(),gap_to_raw_interval_s=gap))
    aster, aster_proof = json_api(CMR, 200_000, {"short_name":"AST_L1T","page_size":40,
        "temporal":",".join(t.isoformat() for t in span),"bounding_box":box})
    if len(aster["feed"]["entry"])>=40:
        raise ValueError("ASTER query requires another catalogue page")
    return dict(stac=proofs, stac_window_candidates=len(features), point_coverage=candidates,
                stac_point_matches_180s=sum(x["gap_to_raw_interval_s"]<=180 for x in candidates),
                aster=aster_proof, aster_bbox_candidates=len(aster["feed"]["entry"]),
                aster_reported_products=[dict(id=x["id"],begin=x["time_start"],end=x["time_end"])
                                         for x in aster["feed"]["entry"]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        national = pool.submit(inec)
        clocks,area,radar_proof = radar()
        points,activity = ports(area)
        paired = {port:pool.submit(optics,point,clocks) for port,point in points.items() if port!="port426"}
        result = dict(scene=RAW, radar_proof=radar_proof, inec=national.result(), daily_portwatch=activity,
                      optical={port:job.result() for port,job in paired.items()},
                      individual_vessel_labels_added=0, full_area_detector_scored=False,
                      disk_raw_reference_or_radar_payload_bytes=0)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
