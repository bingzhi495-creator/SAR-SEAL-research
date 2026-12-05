"""Bounded actual Swansea IW2 acquisition inputs for the area audit."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import csv
import json
import re
import runpy
import zlib

import numpy as np
import requests
import tifffile
import shapely
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
SWANSEA = runpy.run_path(str(HERE.parent / "swansea_iw2_calibrated_rd" / "measure.py"))
GEO = SWANSEA["load"]("swansea_area_celtic", "celtic_82c1_georeferenced_rd", "measure.py")
HIST = SWANSEA["load"]("swansea_area_native", "swansea_static_vessel_native", "verify_berths.py")
SOURCE = GEO.sources
BATHY = "https://ows.emodnet-bathymetry.eu/wcs"
CHART_BOUNDS = (-5.08, 51.39, -3.72, 51.74)
GRID_URL = "https://cdn.proj.org/us_nga_egm96_15.tif"
TIDE = "https://uhslc.soest.hawaii.edu/erddap/tabledap/global_hourly_gesla.csv"
TIDE_QUERY = ("station_name,station_code,agency_id,time,sea_level,flag1,flag2"
              "&latitude>=51.55&latitude<=51.60&longitude>=356.0&longitude<=356.05"
              "&time>=2020-12-03T17:00:00Z&time<=2020-12-03T19:15:00Z")


def geoid_range(start, length):
    last = start + length - 1
    hdr = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{last}"}
    with requests.get(GRID_URL, params={"swansea_area_bytes": f"{start}-{last}"}, headers=hdr,
                      auth=lambda request: request, timeout=(8, 16), stream=True) as resp:
        interval = resp.headers.get("Content-Range", "")
        if resp.status_code != 206 or interval != f"bytes {start}-{last}/2710815":
            raise ValueError(f"Not the declared EGM96 byte range: {resp.status_code}, {interval}")
        data = resp.raw.read(length + 1, decode_content=False)
    if len(data) != length:
        raise ValueError("EGM96 response differs from declared byte range")
    return data, dict(url=GRID_URL, http=206, content_range=interval, bytes=length, sha256=sha256(data).hexdigest())


def geoid_tile():
    header, prefix = geoid_range(0, 16384)
    with tifffile.TiffFile(BytesIO(header)) as dataset:
        p = dataset.pages[0]
        if (p.shape != (721, 1440) or p.tilewidth != 256 or p.tilelength != 256
                or int(p.predictor) != 3 or int(p.compression) != 8
                or p.geotiff_tags["GTRasterTypeGeoKey"] != 2):
            raise ValueError("Unexpected EGM96 GeoTIFF coverage or predictor")
        idx = 2
        start, size = p.dataoffsets[idx], p.databytecounts[idx]
    contents, receipt = geoid_range(start, size)
    packed = np.frombuffer(zlib.decompress(contents), dtype=np.uint8).reshape(256, 1024)
    reordered = np.cumsum(packed, axis=1, dtype=np.uint8).reshape(256, 4, 256).swapaxes(1, 2)
    tile = np.ascontiguousarray(reordered).view(">f4").reshape(256, 256)
    return tile, [prefix, receipt]


def undulation(tile, lon, lat):
    x, y = (lon + 180) / .25 - 512, (90 - lat) / .25
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    if np.min(i) < 0 or np.min(j) < 0 or np.max(i) >= 255 or np.max(j) >= 255:
        raise ValueError("Coordinates leave the bounded EGM96 tile")
    u, v = x - i, y - j
    return (1-v) * ((1-u)*tile[j,i] + u*tile[j,i+1]) + v * ((1-u)*tile[j+1,i] + u*tile[j+1,i+1])


def bathymetry():
    query = {"service": "wcs", "version": "1.0.0", "request": "GetCoverage",
             "coverage": "emodnet:mean", "crs": "EPSG:4326", "BBOX": ",".join(map(str,CHART_BOUNDS)),
             "format": "image/tiff", "interpolation": "nearest", "resx": ".001041667", "resy": ".001041667"}
    data, receipt = SOURCE.read(BATHY, 1_800_000, params=query, class_="bathymetry")
    with tifffile.TiffFile(BytesIO(data)) as ds:
        page = ds.pages[0]
        tags = page.geotiff_tags
        raw = page.asarray()
        transform = np.array(tags["ModelTransformation"])
        if tags["GeographicTypeGeoKey"] != 4326 or tags["GTRasterTypeGeoKey"] != 1 or raw.dtype != np.float32:
            raise ValueError("Chart GeoTIFF geometry or depth layout differs")
        if not np.allclose(transform[:2,3], [CHART_BOUNDS[0], CHART_BOUNDS[3]]):
            raise ValueError("Unexpected chart origin")
    return raw, transform, receipt


def catalogue():
    q = {"concept_id":"G3012741605-ASF","page_size":1}
    body, receipt = SOURCE.read(SOURCE.CMR, 8_000, params=q)
    item, = json.loads(body)["feed"]["entry"]
    if item["id"] != q["concept_id"] or item["title"] != HIST.BURST_TITLE:
        raise ValueError("Unexpected focused burst record")
    polygons = [Polygon(np.fromstring(s, sep=" ").reshape(-1,2)[:,::-1])
                for polygon in item["polygons"] for s in polygon]
    polygon = shapely.union_all(polygons)
    return polygon, {key: item[key] for key in ("id","title","time_start","time_end")}, receipt


def beam_table():
    with ThreadPoolExecutor(max_workers=2) as pool:
        ins_job = pool.submit(SOURCE.open_aux, ("AUX_INS", SOURCE.AUX["AUX_INS"]))
        cal_job = pool.submit(SOURCE.open_aux, ("AUX_CAL", SOURCE.AUX["AUX_CAL"]))
        _, ins, receipt_ins = ins_job.result()
        _, cal, receipt_cal = cal_job.result()
    swath, = [p for p in ins.findall(".//swathParams") if p.findtext("swath") == "IW2"]
    sweep = float(swath.findtext("radarParams/azimuthSteeringRate"))
    node, = [x.find("azimuthAntennaPattern") for x in cal.findall(".//calibrationParams")
             if x.findtext("swath") == "IW2" and x.findtext("polarisation") == "VV"]
    gain = np.fromstring(node.findtext("values"), sep=" ")
    step = float(node.findtext("azimuthAngleIncrement"))
    if len(gain) != int(node.find("values").get("count")) or len(gain)%2 != 1 or not np.isfinite(gain).all() or sweep <= 0:
        raise ValueError("Unexpected IW2 azimuth steering or beam table")
    angle = (np.arange(len(gain)) - len(gain) // 2) * step
    return sweep, {d:GEO.crossings(angle,gain,d) for d in (3,6)}, [receipt_ins,receipt_cal]


def tide():
    # Public station metadata uses local chart datum and local mAOD. No datum reconciliation here.
    from urllib.parse import quote
    url = TIDE + "?" + quote(TIDE_QUERY,safe=",&")
    try:
        data, receipt = SOURCE.read(url, 120_000, class_="independent_tide")
    except (RuntimeError, ValueError) as exc:
        return {"verified":False,"reason":str(exc),"station_window":TIDE_QUERY}, []
    rows = [r for r in csv.DictReader(data.decode("utf-8-sig").splitlines()) if str(r.get("time","")).endswith("Z")]
    named = [r for r in rows if "mumble" in r["station_name"].lower()]
    usable = [r for r in named if r["flag1"] == "1" and r["flag2"] == "1"]
    return {"verified":bool(named),"quality_accepted":usable, "other_station_rows":len(rows)-len(named),
            "quality_rejected_rows":len(named)-len(usable),
            "provider_datum_unreconciled_to_EGM96":True}, [receipt]


def address_trace(wave):
    lo, hi = HIST.HEADER_INTERVAL
    source_receipt = next(item for item in wave["receipts"] if f"swansea_header_{lo}_{hi}" in item["url"])
    length = hi-lo+1
    hdr = {"Accept-Encoding":"identity", "Range":f"bytes={lo}-{hi}"}
    with requests.get(source_receipt["url"],headers=hdr,auth=lambda r:r,timeout=(8,16),stream=True) as response:
        if response.status_code != 206 or response.headers.get("Content-Range") != source_receipt["content_range"]:
            raise ValueError("Independent packet address read changed HTTP bounds")
        data = response.raw.read(length+1,decode_content=False)
    if len(data) != length or sha256(data).hexdigest() != source_receipt["sha256"]:
        raise ValueError("Independent packet address read changed source bytes")
    info = data.decode("utf-8")
    decoder = json.JSONDecoder()
    addresses = {}
    first_pri = wave["header"]["pri_count"]
    for match in re.finditer(r'{\s*"packet_version_number"',info):
        try:
            item,_ = decoder.raw_decode(info,match.start())
        except ValueError:
            continue
        if HIST.ROWS[0] <= item["pri_count"]-first_pri < HIST.ROWS[1]:
            addresses[item["pri_count"]-first_pri] = item.get("azimuth_beam_address")
    codes = [addresses[i] for i in range(*HIST.ROWS)]
    valid = [c for c in codes if isinstance(c,int) and 0<=c<=1023]
    summary = dict(valid_packet_addresses=len(valid), observed_unique_addresses=sorted(set(valid)),
                   first_last=[codes[0],codes[-1]], first_stored_packet=wave["header"].get("azimuth_beam_address"),
                   address_to_angle_definition_available=False)
    return summary, source_receipt | {"data_class":"packet_address_independent_re_read"}


def load():
    futures = {}
    with ThreadPoolExecutor(max_workers=7) as pool:
        for function, args in ((SWANSEA["production"],(SOURCE,)),(SWANSEA["as_receipt_window"],(SOURCE,HIST)),
                               (geoid_tile,()),(bathymetry,()),(catalogue,()),(beam_table,()),(tide,())):
            futures[function.__name__] = pool.submit(function,*args)
        output = {}
        for key, future in futures.items():
            output[key] = future.result()
            print(f"Source complete {key}", flush=True)
    return output


if __name__ == "__main__":
    received = load()
    print("Measured sources available", flush=True)
