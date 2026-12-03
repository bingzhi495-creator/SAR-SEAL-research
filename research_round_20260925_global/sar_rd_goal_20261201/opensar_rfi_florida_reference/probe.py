"""Anonymous, bounded OpenSAR RFI Florida inventory and time-resolved reference audit."""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import quote
import xml.etree.ElementTree as ET

import requests
from shapely.geometry import Polygon
from shapely.ops import unary_union
import zstandard

REVISION = "cade58383747941cbf2f96db4f75539facc9d7cf"
BASE = f"https://huggingface.co/datasets/opensar-insight/rfi-detection-dataset/resolve/{REVISION}/"
LABEL_SIZES = dict(train=469828, val=135865, test=55151)
RAW_TRAIN = BASE + "train/train_raw.tar.zst"
RAW_TRAIN_SIZE = 16_100_535_364
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
L1 = "S1A_IW_SLC__1SDV_20201216T233626_20201216T233654_035718_042E05_FEEA"
L0 = "S1A_IW_RAW__0SDV_20201216T233624_20201216T233657_035718_042E05_5764"
PMEL = "https://data.pmel.noaa.gov/pmel/erddap/tabledap/AIS2020_AIS.csv"
DMA = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/"
NCA = "https://kystdatahuset.kystverket.no/ws/api/ais/positions/within-bbox-time"


def bounded(url, maximum, params=None):
    for _ in range(3):
        try:
            with requests.get(url, params=params, stream=True, timeout=(5, 15)) as response:
                content = response.raw.read(maximum + 1, decode_content=True)
                assert len(content) <= maximum
                return response.status_code, content
        except (requests.RequestException, OSError) as exc:
            last_error = exc
    raise RuntimeError(type(last_error).__name__)


def exact_range(url, first, end, expected_total=None, previous_tag=None):
    for _ in range(3):
        try:
            headers = {"Range": f"bytes={first}-{end-1}", "Accept-Encoding": "identity"}
            if previous_tag:
                headers["If-Match"] = previous_tag
            with requests.get(url, headers=headers, stream=True, timeout=(5, 15)) as response:
                actual = response.headers.get("Content-Range", "")
                m = re.fullmatch(fr"bytes {first}-{end-1}/([0-9]+)", actual)
                tag = response.headers.get("ETag")
                assert response.status_code == 206 and tag and m
                total = int(m.group(1))
                assert expected_total is None or total == expected_total
                assert not previous_tag or tag == previous_tag
                assert response.headers.get("Content-Encoding", "identity") == "identity"
                assert int(response.headers["Content-Length"]) == end - first
                data = response.raw.read(end - first + 1)
                assert len(data) == end - first
                return data, dict(status=response.status_code, etag=tag, content_range=actual,
                                  bytes=len(data), source=url, sha256=sha256(data).hexdigest())
        except (requests.RequestException, OSError) as exc:
            last_error = exc
    raise RuntimeError(type(last_error).__name__)


def labels(split):
    url = BASE + f"{split}/{split}_labels.tar.zst"
    status, body = bounded(url, LABEL_SIZES[split])
    assert status == 200 and len(body) == LABEL_SIZES[split]
    groups = Counter()
    florida = []
    interference_values = Counter()
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(body)), mode="r|") as archive:
        for member in archive:
            if not (member.isfile() and member.name.endswith(".xml")):
                continue
            entry = ET.fromstring(archive.extractfile(member).read())
            product = entry.findtext(".//SARProduct").strip().removesuffix(".SAFE")
            groups[product] += 1
            if product != L1:
                continue
            outline = entry.find(".//Corner_Coord")
            lon = [float(x) for x in outline.findtext("Longitude").split()]
            lat = [float(x) for x in outline.findtext("Latitude").split()]
            poly = Polygon(zip(lon, lat))
            assert poly.is_valid
            florida.append(poly)
            interference_values.update(i.text for i in entry.findall(".//RFIDetection"))
    split_summary = dict(source=url, accepted_bytes=len(body), sha256=sha256(body).hexdigest(),
                         label_xml_count=sum(groups.values()), slc_per_scene=dict(sorted(groups.items())),
                         florida_xml_rfi_flags=dict(sorted(interference_values.items())))
    return split_summary, florida


def source_archive():
    head, head_meta = exact_range(RAW_TRAIN, 0, 262144, RAW_TRAIN_SIZE)
    assert head[:4] == bytes.fromhex("28b52ffd")
    tail, tail_meta = exact_range(RAW_TRAIN, RAW_TRAIN_SIZE-32, RAW_TRAIN_SIZE, RAW_TRAIN_SIZE, head_meta["etag"])
    uncompressed = zstandard.ZstdDecompressor().decompressobj().decompress(head)
    with tarfile.open(fileobj=io.BytesIO(uncompressed), mode="r|") as archive:
        for item in archive:
            if item.isfile():
                first = item
                break
    return dict(head=head_meta, tail=tail_meta, decoded_prefix_bytes=len(uncompressed),
                first_member=first.name, first_member_size=first.size,
                first_member_data_bytes_available=len(uncompressed)-first.offset_data,
                footer_has_standard_seekable_magic=tail[-4:]==bytes.fromhex("b1ea928f"),
                florida_echo_confirmed_read_bytes=0)


def catalog():
    params = [("provider", "ASF"), ("page_size", 10), ("producer_granule_id[]", L0), ("producer_granule_id[]", L1)]
    status, doc = bounded(CMR, 100000, params)
    assert status == 200
    records = defaultdict(list)
    for source in json.loads(doc)["feed"]["entry"]:
        stem = source["producer_granule_id"]
        records[stem].append(dict(cmr_concept=source["id"], utc=[source["time_start"],source["time_end"]],
                                  nominal_lat_lon_ring=source["polygons"][0][0]))
    assert set(records) == {L0,L1}
    initial = f"https://datapool.asf.alaska.edu/RAW/SA/{L0}.zip"
    hops = []
    for url in (initial, initial.replace("datapool.asf", "sentinel1.asf")):
        with requests.get(url, headers={"Range": "bytes=0-7", "Accept-Encoding":"identity"},
                          stream=True, allow_redirects=False, timeout=(5,15)) as r:
            hops.append(dict(status=r.status_code, destination=r.headers.get("Location", "").split("?",1)[0]))
    return dict(cmr_source=CMR, records=dict(records), initial=initial, raw_archive_anonymous_access=hops)


def data_window(bounds=None, start="2020-12-16T23:33:40Z", stop="2020-12-16T23:39:40Z", order=None):
    w = f"time,Lat,Lon&time>={start}&time<={stop}"
    if bounds:
        x0,y0,x1,y1 = bounds
        w += f"&Lon>={x0:.4f}&Lon<={x1:.4f}&Lat>={y0:.4f}&Lat<={y1:.4f}"
    if order:
        w += f'&{order}("time")'
    url = PMEL + "?" + quote(w, safe=",&")
    status, body = bounded(url, 300000)
    result = dict(query=w, status=status, bytes=len(body))
    if status == 404 and b"(nRows = 0)" in body:
        return result | dict(rows=0)
    assert status == 200
    reader = csv.reader(io.StringIO(body.decode("utf-8")))
    assert next(reader) == ["time", "Lat", "Lon"]
    assert next(reader)[0] == "UTC"
    utc = sorted(row[0] for row in reader)
    return result | dict(rows=len(utc), min_utc=utc[0] if utc else None, max_utc=utc[-1] if utc else None)


def public_day_files():
    sources = dict(zst="https://noaaocm.blob.core.windows.net/ais/csv2/csv2020/ais-2020-12-16.csv.zst",
                   zip="https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2020/AIS_2020_12_16.zip")
    out = {}
    for name,url in sources.items():
        prefix, evidence = exact_range(url,0,256)
        out[name] = evidence | dict(prefix_magic=prefix[:4].hex(), decoded_points=0)
    return out


def historic_north_checks():
    status, value = bounded(DMA, 12000, {"list-type":"2","prefix":"aisdk-2020","max-keys":10})
    assert status == 200
    count = int(ET.fromstring(value).findtext("{*}KeyCount"))
    daily_status, day = bounded(DMA + "aisdk-2020-09-28.zip", 5000)
    payload = dict(bbox="3.704,57.468,8.6152,59.7373",start="202007190552",end="202007190600",minSpeed=0)
    with requests.post(NCA, json=payload, stream=True, timeout=(5,20)) as r:
        data = r.raw.read(300001,decode_content=True)
        assert len(data)<=300000 and r.status_code==200
        norway = json.loads(data)
    return dict(denmark=dict(source=DMA, live_prefix_key_count=count, day_status=daily_status,
                             date="2020-09-28", day_object_code=ET.fromstring(day).findtext("Code")),
                south_norway=dict(query=payload, source=NCA, status=200, success=norway["success"],
                                  returned_track_vertices=len(norway["data"]) if isinstance(norway["data"],list) else None))


def run():
    with ThreadPoolExecutor(8) as pool:
        labels_jobs = {s:pool.submit(labels,s) for s in LABEL_SIZES}
        raw_job = pool.submit(source_archive)
        catalog_job = pool.submit(catalog)
        historic_job = pool.submit(historic_north_checks)
        official_day_job = pool.submit(public_day_files)
        all_splits = {}
        florida = []
        for split,f in labels_jobs.items():
            a,b = f.result()
            all_splits[split] = a
            florida.extend(b)
        shape = unary_union(florida)
        bounds = (-83.974,25.222,-81.756,26.732)
        assert Polygon([(bounds[0],bounds[1]),(bounds[2],bounds[1]),(bounds[2],bounds[3]),(bounds[0],bounds[3])]).covers(shape)
        tests = dict(crop_near=pool.submit(data_window,bounds),
                     parent_near=pool.submit(data_window,(-84.4239,24.6556,-81.4563,27.0967)),
                     nationwide_near=pool.submit(data_window),
                     crop_20_min=pool.submit(data_window,bounds,"2020-12-16T23:26:40Z","2020-12-16T23:46:40Z"),
                     closest_before=pool.submit(data_window,bounds,"2020-12-16T21:36:40Z","2020-12-16T23:36:40Z","orderByMax"),
                     closest_after=pool.submit(data_window,bounds,"2020-12-16T23:36:40Z","2020-12-17T01:36:40Z","orderByMin"))
        ais = {name:f.result() for name,f in tests.items()}
        result = dict(dataset_revision=REVISION, sources=all_splits, florida_source_label_count=len(florida),
                      florida_xml_union_wsen=shape.bounds, official_product=catalog_job.result(),
                      raw_archive=raw_job.result(), pmel_source=PMEL, pmel_queries=ais,
                      official_noaa_day_objects=official_day_job.result(), other_historic=historic_job.result(),
                      ais_individual_rows_written=0, waveforms_written=0, engineering_full_area_eligible=False)
    return result


if __name__ == "__main__":
    result = run()
    with Path(__file__).with_name("receipt.json").open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"florida_label_count":result["florida_source_label_count"],"pmel":result["pmel_queries"],
                      "first_member":result["raw_archive"]["first_member"],"other":result["other_historic"]}),flush=True)
