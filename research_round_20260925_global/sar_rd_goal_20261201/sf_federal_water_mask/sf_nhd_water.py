"""Replay official Umbra metadata and USGS NHD marine water in two Bay scenes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import math

import pyarrow.parquet as pq
import requests as http
import shapely
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "independent_open_pair_novel"
sys.path.insert(0, str(PRIOR))
from boston_pair import aggregate, get, outline, parse_xml, projected_area, ranged, session
from sf_pair import FETCH, H3, COLUMNS

SERVICE = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer"
CLASSES = ((9, 44500, "SeaOcean"), (12, 49300, "Estuary"))
CASES = ("sf_dec05", "sf_dec06")
BANDS_M = (0, 20, 50)


def common_outline(record):
    nominal = record["source"]
    alternate = nominal.replace("https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/",
                                "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/")
    with ThreadPoolExecutor(2) as pool:
        catalog = pool.submit(fetch_catalog, (nominal, alternate))
        cphd_result = pool.submit(cphd_metadata, record)
        sicd = sicd_metadata(record)
        cphd, doc = cphd_result.result(), catalog.result()
    assert cphd.findtext("CollectionID/CoreName") == sicd.findtext("CollectionInfo/CoreName") == record["core_name"]
    assert cphd.findtext("Global/Timeline/CollectionStart") == sicd.findtext("Timeline/CollectStart") == record["start_utc"]
    geom = outline(cphd, "SceneCoordinates/ImageAreaCornerPoints")
    geom = geom.intersection(outline(sicd, "GeoData/ImageCorners"))
    geom = geom.intersection(shapely.force_2d(shape(doc["geometry"])))
    expected = record["geometry_area_km2"]["three_way_common"]
    assert geom.is_valid and abs(projected_area(geom, geom.centroid.y, geom.centroid.x) - expected) < 1e-8
    return geom


def fetch_catalog(endpoints):
    for uri in endpoints:
        try:
            return json.loads(get(uri, 96000))
        except http.RequestException as failure:
            last_failure = failure
    raise last_failure


def cphd_metadata(record):
    with session() as client:
        raw, size, tag = ranged(client, record["cphd"], 0, 1024)
        assert size == record["cphd_total_bytes"]
        header = raw.split(b"\x0c\n", 1)[0].decode("ascii")
        assert header.startswith("CPHD/")
        fields = dict(line.split(" := ", 1) for line in header.splitlines() if " := " in line)
        length = int(fields["XML_BLOCK_SIZE"])
        assert 0 < length <= 192000
        return parse_xml(ranged(client, record["cphd"], int(fields["XML_BLOCK_BYTE_OFFSET"]), length, tag)[0])


def sicd_metadata(record):
    with session() as client:
        prefix, total, tag = ranged(client, record["sicd"], 0, 2048)
        assert total == record["sicd_total_bytes"] and prefix.startswith(b"NITF02.10")
        tail = ranged(client, record["sicd"], total - 262144, 262144, tag)[0]
    return parse_xml(re.search(rb"<SICD\b.*?</SICD>", tail, re.S).group(0))


def federal_polygons(decision_region, layer, code, category):
    url = f"{SERVICE}/{layer}/query"
    params = dict(f="geojson", where=f"FCode={code}", geometryType="esriGeometryEnvelope",
                  inSR=4326, outSR=4326, spatialRel="esriSpatialRelIntersects", outFields="FCode",
                  geometry=",".join(f"{v:.9f}" for v in decision_region.bounds), returnGeometry="true",
                  geometryPrecision=6, maxAllowableOffset=0.000018)
    raw = get(url, 950000, params)
    doc = json.loads(raw)
    assert doc.get("type") == "FeatureCollection" and not doc.get("exceededTransferLimit")
    features = doc["features"]
    assert len(features) < 1000
    for feature in features:
        attrs = {key.casefold(): value for key, value in feature["properties"].items()}
        assert int(attrs["fcode"]) == code
    data = [shapely.make_valid(shape(f["geometry"])) for f in features]
    return unary_union(data), dict(query_url=url, fcode=code, category=category,
                                  feature_count=len(features), bytes=len(raw), sha256=sha256(raw).hexdigest())


def reference_tracks(outline_geo, scene, interval):
    begin, end = interval
    mid = begin + (end - begin) / 2
    low, high = mid - timedelta(seconds=180), mid + timedelta(seconds=180)
    x0, y0, x1, y1 = outline_geo.buffer(.018).bounds
    query = dict(path=H3, min_lng=x0, min_lat=y0, max_lng=x1, max_lat=y1, contain="overlap",
                 time_min=low.isoformat(), time_max=high.isoformat(), columns=COLUMNS)
    binary = get(FETCH, 180000, query)
    table = pq.read_table(BytesIO(binary), columns=COLUMNS)
    tracks = defaultdict(set)
    found = 0
    for row in table.to_pylist():
        now = row["BaseDateTime"]
        now = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
        if not low <= now <= high or any(row[key] is None for key in ("MMSI", "LAT", "LON")):
            continue
        found += 1
        code = int(row["VesselType"]) if row["VesselType"] is not None else -1
        speed = float(row["SOG"]) if row["SOG"] is not None else 0
        tracks[row["MMSI"]].add((now.timestamp(), float(row["LON"]), float(row["LAT"]), code, speed))
    prior = scene["ais"]
    assert table.num_rows == prior["response_rows"] and found == prior["valid_requested_time_rows"]
    unmasked = aggregate(tracks, outline_geo, None, interval)
    assert unmasked == scene["refs"]
    return tracks, replay_receipt(binary, prior)


def replay_receipt(binary, prior):
    digest = sha256(binary).hexdigest()
    return {"sha256": digest, "byte_identical_to_prior_response": digest == prior["response_sha256"],
            "prior_unmasked_counts_reproduced": True}


def calculate_case(scene, geom, waters):
    interval = tuple(datetime.fromisoformat(scene["radar"]["tx_ref_times_utc"][idx]) for idx in (0, 2))
    try:
        tracks, receipt = reference_tracks(geom, scene, interval)
    except (AssertionError, OSError, ValueError, http.RequestException) as failure:
        tracks, receipt = None, dict(verified=False, failure_type=type(failure).__name__)
    lat, lon = geom.centroid.y, geom.centroid.x
    xfactor = 111319.491 * math.cos(math.radians(lat))
    yfactor = 111132.954
    to_m = lambda x, y: ((x - lon) * xfactor, (y - lat) * yfactor)
    to_deg = lambda x, y: (x / xfactor + lon, y / yfactor + lat)
    union = transform(to_m, unary_union(waters))
    by_band = {}
    for dist in BANDS_M:
        mask = transform(to_deg, union.buffer(-dist) if dist else union).intersection(geom)
        by_band[dist] = dict(area_km2=projected_area(mask, lat, lon), counts=aggregate(tracks, geom, mask, interval) if tracks is not None else None)
    by_class = {}
    for (_, _, category), water in zip(CLASSES, waters):
        mask = geom.intersection(water)
        by_class[category] = dict(area_km2=projected_area(mask, lat, lon),
                                  counts=aggregate(tracks, geom, mask, interval) if tracks is not None else None)
    return dict(core=scene["radar"]["core_name"], pvp_interval_utc=[d.isoformat() for d in interval],
                common_km2=projected_area(geom, lat, lon), source_water_by_class=by_class,
                NHD_marine_inward_buffer_m=by_band, references_replay=receipt)


def run():
    old = json.loads((PRIOR / "sf_pair.json").read_text(encoding="utf-8"))
    scenes = {case: old["scenes"][case] for case in CASES}
    with ThreadPoolExecutor(4) as pool:
        geom_jobs = {case: pool.submit(common_outline, scene["radar"]) for case, scene in scenes.items()}
        geometries = {case: job.result() for case, job in geom_jobs.items()}
        print("Reproduced both exact metadata intersections", flush=True)
        region = box(*unary_union(list(geometries.values())).buffer(.002).bounds)
        requests = [pool.submit(federal_polygons, region, *category) for category in CLASSES]
        parsed = [job.result() for job in requests]
        waters, layers = zip(*parsed)
        print("Verified NHD query response for both source classes", flush=True)
        jobs = {case: pool.submit(calculate_case, scene, geometries[case], waters)
                for case, scene in scenes.items()}
        by_case = {case: job.result() for case, job in jobs.items()}
    assert all(x["NHD_marine_inward_buffer_m"][0]["area_km2"] > 0 for x in by_case.values())
    report = dict(scenes=by_case, NHD_layers=layers, NHD_query_bbox_wsen=region.bounds,
                  source_semantics="NHD mapped SeaOcean and Estuary polygons, live map; no 2024 tide or radar support",
                  waveform_bytes_fetched=0, individual_positions_saved=0, full_RD_scored=False)
    outfile = HERE / "result.json"
    with outfile.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    for case, row in by_case.items():
        print(case, row["common_km2"], {k: (v["area_km2"], v["counts"]["tight_union"]["civil_water"] if v["counts"] else None)
               for k, v in row["source_water_by_class"].items()},
              {k: (v["area_km2"], v["counts"]["tight_union"]["civil_water"] if v["counts"] else None)
               for k, v in row["NHD_marine_inward_buffer_m"].items()}, flush=True)


if __name__ == "__main__":
    run()

