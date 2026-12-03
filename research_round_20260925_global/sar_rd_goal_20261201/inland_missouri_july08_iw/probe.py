"""Bounded admission using public 2025 NOAA AIS, ASF IW and USGS Missouri River."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
import csv
import json
import sys

import requests
import shapely
from shapely.geometry import Point, Polygon, shape
from shapely.ops import unary_union
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "independent_open_pair_novel"))
from boston_pair import aggregate, get, projected_area, ranged, session

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-07-08.csv.zst"
NHD = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/9/query"
RAW = "S1A_IW_RAW__0SDV_20250708T001344_20250708T001424_059985_0773A9_614D"
AOI = Polygon([(-96.4249,42.7402),(-95.8186,40.3759),(-92.9316,40.6484),(-93.4282,43.0158)])
TIMES = ("2025-07-08T00:13:44.853Z", "2025-07-08T00:14:24.113Z")
CAP = 5 * 1024**2
BLOCK = 1024**2


def radar():
    params = dict(provider="ASF", producer_granule_id=RAW)
    binary = get(CMR, 80000, params)
    rows = json.loads(binary)["feed"]["entry"]
    row, = [x for x in rows if x["title"] == RAW + "-RAW"]
    assert row["id"] == "G3601939993-ASF" and (row["time_start"], row["time_end"]) == TIMES
    sequence = list(map(float, row["polygons"][0][0].split()))
    p = Polygon(list(zip(sequence[1::2], sequence[::2])))
    assert p.equals(AOI)
    return dict(raw_id=row["id"], source_title=row["title"], times_utc=TIMES, metadata_bytes=len(binary),
                metadata_sha256=sha256(binary).hexdigest(), footprint_wsen=p.bounds)


def river():
    params = dict(f="geojson",where="GNIS_Name='Missouri River'",geometryType="esriGeometryEnvelope",
                  geometry=",".join(map(str, AOI.bounds)),inSR=4326,outSR=4326,
                  spatialRel="esriSpatialRelIntersects",returnGeometry="true",outFields="FCode",
                  geometryPrecision=6,maxAllowableOffset=.00003)
    binary = get(NHD, 750000, params)
    doc = json.loads(binary)
    assert doc.get("type") == "FeatureCollection" and not doc.get("exceededTransferLimit")
    features = doc["features"]
    assert 1 <= len(features) < 1000
    full = unary_union([shapely.make_valid(shape(f["geometry"])) for f in features])
    geom = AOI.intersection(full)
    assert not geom.is_empty
    return geom, dict(positive_features=len(features), bytes=len(binary), sha256=sha256(binary).hexdigest(),
        source=NHD, map_river_inside_nominal_radar_km2=projected_area(geom, AOI.centroid.y, AOI.centroid.x))


def ais_prefix():
    begin, end = (datetime.fromisoformat(t.replace("Z", "+00:00")) for t in TIMES)
    mid = begin + (end-begin) / 2
    low = (mid - timedelta(seconds=180)).isoformat()[:19]
    high = (mid + timedelta(seconds=180)).isoformat()[:19]
    x0,y0,x1,y1 = AOI.bounds
    tracks = defaultdict(set)
    totals = Counter()
    codec = zstandard.ZstdDecompressor().decompressobj()
    pending = b""
    digest = sha256()
    tag = None
    header = None
    first = None
    last = None
    latest = None
    first_observed = None
    accepted = 0

    for offset in range(0,CAP,BLOCK):
        with session() as client:
            raw, obj_bytes, newtag = ranged(client, AIS, offset, BLOCK, tag)
        if not tag:
            tag = newtag
        assert tag and newtag == tag
        accepted += len(raw)
        digest.update(raw)
        content = pending + codec.decompress(raw)
        if b"\n" not in content:
            pending = content
            continue
        text, pending = content.rsplit(b"\n",1)
        reader = csv.reader(StringIO(text.decode("utf-8-sig")))
        if header is None:
            header = next(reader)
            fields = {a.casefold(): i for i,a in enumerate(header)}
            wanted = ("mmsi", "base_date_time", "longitude", "latitude", "vessel_type", "sog")
            alt = ("mmsi", "basedatetime", "lon", "lat", "vesseltype", "sog")
            idx = [fields[a] if a in fields else fields[b] for a,b in zip(wanted,alt)]
        for row in reader:
            if len(row) != len(header):
                totals["malformed"] += 1
                continue
            stamp = row[idx[1]].replace(" ","T")[:19]
            if not (len(stamp) == 19 and stamp.startswith("2025-07-08T")):
                totals["unparsed_clock"] += 1
                continue
            totals["decoded_rows"] += 1
            first = min(first, stamp) if first else stamp
            first_observed = first_observed or stamp
            last = max(last,stamp) if last else stamp
            if latest and stamp < latest:
                totals["nonmonotone_clock_steps"] += 1
            latest = stamp
            if not low <= stamp <= high:
                continue
            totals["national_rows_in_window"] += 1
            try:
                lon,lat = map(float,(row[idx[2]],row[idx[3]]))
            except ValueError:
                totals["invalid_window_fix"] += 1
                continue
            if not x0-.01 <= lon <= x1+.01 or not y0-.01 <= lat <= y1+.01:
                continue
            totals["expanded_bbox_window_rows"] += 1
            inside = AOI.covers(Point(lon, lat))
            if inside:
                totals["nominal_parent_window_rows"] += 1
            try:
                ident = int(row[idx[0]])
            except ValueError:
                totals["invalid_nearby_key"] += 1
                continue
            vessel = int(row[idx[4]]) if row[idx[4]].strip().isdigit() else -1
            try:
                speed = float(row[idx[5]])
            except ValueError:
                speed = 0.
            t = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
            tracks[ident].add((t.timestamp(),lon,lat,vessel,speed))
        print("prefix", accepted, first,last,totals.get("nominal_parent_window_rows",0),flush=True)
        if latest and latest >= "2025-07-08T00:23:00":
            break
    assert tag and first and last
    counts = dict(totals)
    for key in ("national_rows_in_window","expanded_bbox_window_rows","nominal_parent_window_rows",
                "nonmonotone_clock_steps","unparsed_clock","malformed","invalid_window_fix"):
        counts.setdefault(key,0)
    return tracks, (begin,end), dict(source=AIS, raw_etag=tag, object_bytes=obj_bytes,
        accepted_contiguous_prefix_bytes=accepted, prefix_sha256=digest.hexdigest(),
        first_decoded_row=first_observed,min_time=first,max_time=last,last_decoded_row=latest,
        window_utc=[low,high], reached_late_comparison_limit=latest is not None and latest>high,
        decoded_prefix_only=True, complete_full_day=False, counts=counts)


def run():
    with ThreadPoolExecutor(3) as pool:
        cp=pool.submit(radar)
        water=pool.submit(river)
        ais=pool.submit(ais_prefix)
        rad=cp.result()
        tracks,times,read=ais.result()
        try:
            geom,mask=water.result()
        except (AssertionError, ValueError, OSError, requests.RequestException) as failure:
            geom,mask=None,dict(error=type(failure).__name__)
    refs=aggregate(tracks,AOI,geom,times)
    state=dict(radar=rad,source=read,mapped_water=mask,anonymous_qualifiers=refs,
               individual_rows_saved=0,individual_ids_saved=0,science_samples_read=0)
    with (HERE/"missouri_receipt.json").open("x",encoding="utf-8") as f:
        json.dump(state,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(state,sort_keys=True),flush=True)


if __name__=="__main__":
    run()

