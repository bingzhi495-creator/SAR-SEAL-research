"""Audit a bounded all-type NOAA AIS prefix against a measured public Boston aperture."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from math import cos, radians
from pathlib import Path
import sys

import requests
from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import transform, unary_union
import zstandard

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "sf_federal_water_mask"))
from sf_nhd_water import common_outline
from boston_pair import AIS, aggregate, get, ranged_once, session

EXPECTED_SIZE = 231_226_004
ETAG = "0x8DE89A8F1184170"
SPAN = 1024 ** 2
CAP = 28 * SPAN
WORKERS = 8
MASSGIS = ("https://services1.arcgis.com/hGdibHYSPO59RG1h/arcgis/rest/services/"
           "Massachusetts_Water_Features/FeatureServer/8/query")


def fetch(start):
    errors = Counter()
    for _ in range(2):
        try:
            with session() as client:
                body, size, tag = ranged_once(client, AIS, start, SPAN, ETAG)
            if size != EXPECTED_SIZE or tag != ETAG:
                raise ValueError("Official NOAA object size or ETag changed")
            return body, errors
        except (requests.RequestException, OSError) as failure:
            errors[type(failure).__name__] += 1
    return None, errors


def water_domain(common):
    query = dict(f="geojson", where="POLY_CODE=8", geometryType="esriGeometryEnvelope",
                 geometry=",".join(f"{v:.9f}" for v in common.buffer(.002).bounds), inSR=4326, outSR=4326,
                 spatialRel="esriSpatialRelIntersects", outFields="POLY_CODE", returnGeometry="true",
                 geometryPrecision=6, maxAllowableOffset=.000018)
    raw = get(MASSGIS, 950_000, query)
    document = json.loads(raw)
    features = document.get("features", [])
    if (document.get("type") != "FeatureCollection" or not features or len(features)>=1000
            or document.get("exceededTransferLimit") or document.get("properties", {}).get("exceededTransferLimit")):
        raise ValueError("Map response is not a complete feature collection")
    if any(item["properties"]["POLY_CODE"] != 8 for item in features):
        raise ValueError("A MassGIS layer feature is outside the bay/ocean scope")
    water = unary_union([make_valid(shape(item["geometry"])) for item in features]).intersection(common)
    if water.is_empty:
        raise ValueError("No mapped bay/ocean within the measured-product geometry")
    x,y = common.centroid.coords[0][:2]
    mx = 111319.491 * cos(radians(y))
    my = 111132.954
    projected = transform(lambda a,b: ((a-x)*mx, (b-y)*my), water)
    inner = projected.buffer(-20)
    inner_water = transform(lambda a,b: (a/mx+x,b/my+y), inner)
    return inner_water, dict(marine_water_km2=projected.area/1e6, inward_20m_water_km2=inner.area/1e6,
                             source=MASSGIS,source_query=query,feature_count=len(features),source_bytes=len(raw),
                             source_sha256=sha256(raw).hexdigest())


def finite_prefix(common, interval):
    center = interval[0] + (interval[1]-interval[0])/2
    lo = center - timedelta(seconds=180)
    hi = center + timedelta(seconds=180)
    lo_text, hi_text = (stamp.strftime("%Y-%m-%d %H:%M:%S") for stamp in (lo,hi))
    west,south,east,north = common.buffer(.018).bounds
    context = zstandard.ZstdDecompressor()
    codec = context.decompressobj()
    digest = sha256()
    tracks = defaultdict(set)
    frame_count = 0
    pending = b""
    columns = None
    complete_blocks = []
    national = Counter()
    errors = Counter()
    failed_offset = None
    received_bytes = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {offset: pool.submit(fetch,offset) for offset in range(0,CAP,SPAN)}
        for offset in range(0,CAP,SPAN):
            raw, failed = jobs.pop(offset).result()
            errors.update(failed)
            if raw is None:
                failed_offset = offset
                break
            digest.update(raw)
            received_bytes+=len(raw)
            decoded = [pending]
            while raw:
                decoded.append(codec.decompress(raw))
                raw = codec.unused_data if codec.eof else b""
                if codec.eof:
                    frame_count += 1
                    codec = context.decompressobj()
            joined = b"".join(decoded)
            if b"\n" not in joined:
                pending = joined
                continue
            text,pending = joined.rsplit(b"\n",1)
            reader = csv.reader(io.StringIO(text.decode("utf-8-sig"), newline=""))
            if columns is None:
                columns = next(reader)
                names = [name.lower().replace("_", "") for name in columns]
                mmsi,clock,lon,lat,vessel_type,sog = (names.index(next(name for name in names if name in candidates))
                    for candidates in (("mmsi",),("basedatetime",),("lon","longitude"),("lat","latitude"),("vesseltype",),("sog",)))
            block = Counter()
            first,last = None,None
            for row in reader:
                if len(row)!=len(columns):
                    block["malformed_rows"] += 1
                    continue
                block["parsed_rows"] += 1
                stamp = row[clock].replace("T"," ")[:19]
                first = stamp if first is None else min(first,stamp)
                last = stamp if last is None else max(last,stamp)
                if not lo_text<=stamp<=hi_text:
                    continue
                when = datetime.fromisoformat(stamp).replace(tzinfo=lo.tzinfo)
                if not lo<=when<=hi:
                    continue
                block["national_rows_in_window"] += 1
                try:
                    x,y = float(row[lon]),float(row[lat])
                except ValueError:
                    continue
                if not (west<=x<=east and south<=y<=north):
                    continue
                block["padded_outline_window_rows"] += 1
                key = row[mmsi].strip()
                if len(key)!=9 or not key.isascii() or not key.isdecimal():
                    block["invalid_identity_rows"] += 1
                    continue
                try:
                    code = int(float(row[vessel_type]))
                except (TypeError, ValueError, OverflowError):
                    code = -1
                try:
                    speed = float(row[sog])
                except (TypeError, ValueError):
                    speed = -1.
                tracks[key].add((when.timestamp(),x,y,code,speed))
            national.update(block)
            complete_blocks.append(dict(start_byte=offset, total_decoded=dict(block), first_utc=first,last_utc=last))
            if received_bytes%(4*SPAN)==0:
                print(f"{received_bytes//SPAN} MiB compressed; {national['national_rows_in_window']} target-time records; "
                      f"{national['padded_outline_window_rows']} in expanded radar vicinity",flush=True)
        for job in jobs.values():
            job.cancel()
    return tracks,dict(source=AIS,etag=ETAG,official_object_bytes=EXPECTED_SIZE,
                       verified_contiguous_bytes=received_bytes,contiguous_sha256=digest.hexdigest(),
                       planned_cap_bytes=CAP,range_exact_span_bytes=SPAN,first_unavailable_byte=failed_offset,
                       failure_types=dict(errors),formal_window_coverage_proven=False,columns=columns,
                       full_frames_decoded=frame_count,aggregate=dict(national),blocks=complete_blocks)


def run():
    prior = json.loads((PUBLIC / "independent_open_pair_novel/boston_pair.json").read_bytes())
    radar = prior["radar"]
    a,_,b = (datetime.fromisoformat(t) for t in radar["tx_ref_times_utc"])
    geom = common_outline(radar)
    print(f"Confirmed {radar['geometry_area_km2']['three_way_common']:.3f} km2 common outline",flush=True)
    with ThreadPoolExecutor(2) as pool:
        wai = pool.submit(water_domain,geom)
        ais = pool.submit(finite_prefix,geom,(a,b))
        try:
            wet,wr = wai.result()
        except (requests.RequestException, ValueError, OSError, AssertionError) as failure:
            wet,wr = None,dict(failure_type=type(failure).__name__)
        tracks,ar = ais.result()
    res = dict(radar=radar,ais=ar,massgis_water=wr,prior_science_sample_only=True,
               original_radar_signal_bytes_read=0,original_ais_rows_written=0,formal_scoring=False,
               read_prefix_reference_counts=aggregate(tracks,geom,wet,(a,b)))
    (HERE/"result.json").write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in res.items() if k in ('massgis_water','read_prefix_reference_counts')}),flush=True)


if __name__ == "__main__":
    run()
