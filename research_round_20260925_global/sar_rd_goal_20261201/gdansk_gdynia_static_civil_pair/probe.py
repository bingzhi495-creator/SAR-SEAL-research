"""Check Poland museum moorings, catalogue geometry and bounded public IQ access."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import fitz
from lxml import html
import numpy as np
from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon
from shapely.ops import transform
import zstandard


CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
BUCKET = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
RAW_LIST = (
    "S1A_IW_RAW__0SDV_20230615T162813_20230615T162846_048999_05E471_115F",
    "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7",
    "S1A_IW_RAW__0SDV_20241218T162811_20241218T162844_057049_0702E9_2AE9",
)
POINTS = {"soldek": Point(18.658685, 54.351207), "dar_pomorza": Point(18.552840, 54.519477)}
MAP_REFS = ("https://pomorskie.travel/obiekt/soldek-oddzial-nmm/",
            "https://www.outdooractive.com/en/poi/gdynia/dar-pomorza/807650431/")
METRIC = Transformer.from_crs(4326, 32634, always_xy=True).transform
WMS = "https://geogdansk.pl/server/services/Mapy_bazowe/ORTOFOTOMAPA_2024/MapServer/WMSServer"
WFS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WFS/Skorowidze"
CKAN = "https://ckan.multimediagdansk.pl/api/3/action/package_show"
ARCHIVE = "https://www.worldcam.pl/kamery/polska/gdynia/14005-skwer-kosciuszki-marina"
OPERATOR_TERMS = "https://static.webcamera.pl/webcamera/regulamin_230123.pdf"
RECORDS = {
    "soldek_berth_and_history": "https://nmm.pl/ship/soldek/",
    "dar_pomorza_berth": "https://nmm.pl/dar-pomorza/",
    "soldek_hours_2024": "https://nmm.pl/soldek-godziny-otwarcia-w-2024-roku/",
    "dar_pomorza_hours_2024": "https://nmm.pl/dar-pomorza-godziny-otwarcia-w-2024-roku/",
    "operator_actual_2024_boardings": "https://nmm.pl/2025/01/13/imponujace-wyniki-odwiedzin-w-2024-roku/",
    "gdynia_camera_operator": "https://task.gda.pl/en/multimedia/cameras",
}


def fetch(url, cap, *, query=None, span=None):
    headers = {"Accept-Encoding": "identity"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    proof = {"url": requests.Request("GET",url,params=query).prepare().url}
    try:
        with requests.get(url, params=query, headers=headers, auth=lambda req: req,
                          stream=True, timeout=(7, 12)) as response:
            success = response.status_code == (206 if span else 200)
            data = response.raw.read(cap+1 if success else min(cap,4096))
            proof.update(http=response.status_code, bytes=len(data), sha256=sha256(data).hexdigest())
            if span:
                proof["content_range"] = response.headers.get("Content-Range")
                if success and (len(data) != cap or not re.fullmatch(
                        fr"bytes {span[0]}-{span[1]}/\d+",proof["content_range"] or "")):
                    raise ValueError("Incorrect packet metadata range")
            complete = success and len(data) <= cap
            proof["complete_requested_content"] = complete
            return data if complete else None, proof
    except requests.exceptions.RequestException as exc:
        return None, {**proof, "http": None, "error": type(exc).__name__}


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def polygon(record):
    parts = []
    for group in record["polygons"]:
        for ring in group:
            values = [float(token) for token in ring.split()]
            parts.append(Polygon(zip(values[1::2], values[::2])))
    if len(parts) != 1 or not parts[0].is_valid:
        raise ValueError("Unexpected published footprint")
    return parts[0]


def geometry(raw):
    data, mother_receipt = fetch(CMR, 25_000, query=dict(provider="ASF", producer_granule_id=raw,page_size=10))
    rows = json.loads(data)["feed"]["entry"]
    shape = polygon(rows[0])
    first,last = [parse_time(rows[0][k]) for k in ("time_start","time_end")]
    if len(rows) != 2 or any(r["producer_granule_id"] != raw or not polygon(r).equals(shape) or
                             tuple(parse_time(r[k]) for k in ("time_start","time_end")) != (first,last) for r in rows):
        raise ValueError("Raw mother identity or clocks disagree")
    distance = {tag: dict(inside=shape.covers(p), boundary_distance_km=round(
        transform(METRIC,shape).boundary.distance(transform(METRIC,p))/1000,3)) for tag,p in POINTS.items()}
    temporal = ",".join(t.isoformat() for t in (first-timedelta(minutes=1),last+timedelta(minutes=1)))
    data, slc_receipt = fetch(CMR, 110_000, query=dict(collection_concept_id="C2709161906-ASF",page_size=100,
        bounding_box="18.50,54.31,18.71,54.56",temporal=temporal))
    entries = json.loads(data)["feed"]["entry"]
    if len(entries) >= 100:
        raise ValueError("Burst catalogue reached query cap")
    orbit_take = "_"+"_".join(raw.split("_")[7:9])+"_"
    ports = []
    for record in entries:
        if "_VV_" not in record["title"] or not any(orbit_take.lower() in url.get("href", "").lower()
            for url in record.get("links", [])):
            continue
        frame = polygon(record)
        a,b = (parse_time(record[k]) for k in ("time_start","time_end"))
        if b < first or a > last:
            continue
        for tag,p in POINTS.items():
            if frame.covers(p):
                ports.append(dict(site=tag, product=record["title"], catalogue_id=record["id"],
                                  begin_utc=a.isoformat(), end_utc=b.isoformat(),
                                  nominal_edge_distance_m=round(transform(METRIC,frame).boundary.distance(
                                      transform(METRIC,p)),2)))
    return dict(name=raw, raw_catalogue=mother_receipt, catalogue_ids=[i["id"] for i in rows],
                acquisition_utc=[t.isoformat() for t in (first,last)],
                acquisition_warsaw=[t.astimezone(ZoneInfo("Europe/Warsaw")).isoformat() for t in (first,last)],
                berth_point_footprints=distance, burst_catalogue=slc_receipt, burst_entries=len(entries), exact_take_vv=ports)


def waveform(group, entry):
    root = BUCKET+"s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr/"+f"burst_{group}/"
    packet, header_receipt = fetch(root+"zarr.json",8192, query={"instrument_prefix":8192}, span=(0,8191))
    packet_text = packet.decode("ascii")
    offset = packet_text.index("{",packet_text.index("[",packet_text.index('"metadata"')))
    header,_ = json.JSONDecoder().raw_decode(packet_text,offset)
    first = datetime(1980,1,6,tzinfo=timezone.utc)+timedelta(
        seconds=header["coarse_time"]-18, microseconds=header["fine_time"]*1e6)
    offset_ms = (first-parse_time(entry["begin_utc"])).total_seconds()*1000
    if not header["sync_marker_valid"] or header["error_flag"] or header["signal_type_name"] != "echo" or \
       header["swath_number"] != 10 or abs(offset_ms) > 2:
        raise ValueError("Published raw burst failed timing or packet checks")
    array_header, array_receipt = fetch(root+"echo/zarr.json",4096)
    array = json.loads(array_header)
    shape = array["chunk_grid"]["configuration"]["chunk_shape"]
    if array["data_type"] != "complex64" or array["shape"][1] != header["samples_per_line"] or \
       array["codecs"][0]["configuration"]["endian"] != "little" or array["codecs"][1]["name"] != "zstd":
        raise ValueError("Unexpected measured array type or storage layout")
    binary, echo_receipt = fetch(root+"echo/c/0/0",1_400_000)
    decoded = zstandard.ZstdDecompressor().decompress(binary,max_output_size=shape[0]*shape[1]*8)
    samples = np.frombuffer(decoded,dtype="<c8").reshape(shape)
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("Expected measured complex data")
    return dict(group=group, site=entry["site"], first_packet_utc=first.isoformat(),
                delta_from_vv_catalogue_ms=round(offset_ms,3), array_shape=array["shape"], chunk_shape=shape,
                finite_values=samples.size, nonzero_values=int(np.count_nonzero(samples)),
                source_packet=header_receipt, source_array=array_receipt, source_chunk=echo_receipt,
                chunk_location_ground_support_verified=False)


def independent_source(key,url):
    data, proof = fetch(url, 180_000)
    out = dict(proof=proof)
    if data is not None and "hours_2024" in key:
        words = " ".join(html.fromstring(data).text_content().split())
        out.update(contains_october_2024_service_period="2.09.2024 – 31.10.2024" in words,
                   contains_december_2024_public_closure="2.12.2024 – 31.12.2024" in words and
                                                         "zamknięty dla zwiedzających" in words)
    return key,out


def reference_archive():
    content,proof = fetch(ARCHIVE, 150_000)
    offered = []
    if content is not None:
        nodes = html.fromstring(content).xpath('//ul[contains(@class,"archive-slider")]')
        if nodes:
            offered = sorted(set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b",nodes[0].text_content())))
    rules, policy = fetch(OPERATOR_TERMS, 1_200_000)
    non_recording_statement = None
    if rules is not None:
        with fitz.open(stream=rules,filetype="pdf") as pdf:
            text = " ".join(pdf[0].get_text().split())
        non_recording_statement = "nie nagrywa i nie przechowuje obrazu z kamer" in text
    _, wms = fetch(WMS, 170_000, query={"SERVICE":"WMS","REQUEST":"GetCapabilities"})
    _, wfs = fetch(WFS, 170_000, query={"SERVICE":"WFS","REQUEST":"GetCapabilities","VERSION":"2.0.0"})
    catalogue, ck = fetch(CKAN, 12_000, query={"id":"ortofotomapa-2024"})
    listed = None if catalogue is None else WMS in [item["url"] for item in json.loads(catalogue)["result"]["resources"]]
    return dict(public_thumbnail_index=proof, visible_thumbnail_dates=offered, camera_source_policy=policy,
                statement_no_recording_or_storage=non_recording_statement, local_2024_ortho_index=ck,
                expected_municipal_service_listed=listed, municipal_2024_wms=wms, national_year_wfs=wfs,
                native_independent_target_exposures_obtained=0)


def main():
    with ThreadPoolExecutor(max_workers=10) as pool:
        radar = list(pool.map(geometry,RAW_LIST))
        catalogue_by_site = {item["site"]:item for item in radar[1]["exact_take_vv"]}
        joins = [pool.submit(waveform,g,catalogue_by_site[site]) for g,site in [(14,"dar_pomorza"),(17,"soldek")]]
        sources = [pool.submit(independent_source,key,url) for key,url in RECORDS.items()]
        archive = pool.submit(reference_archive)
        result = dict(parents=radar, named_berth_sources=MAP_REFS, raw_echo_chunks=[j.result() for j in joins],
            independent_sources=dict(s.result() for s in sources), archive=archive.result(),
            distinct_persistent_berthed_civil_ship_candidates=2,
            independently_confirmed_at_exact_radar_times=0, scorable_exact_ground_area_km2=None,
            independently_verified_moving_ship_labels=0, scored=False)
    Path(__file__).with_name("receipt.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
