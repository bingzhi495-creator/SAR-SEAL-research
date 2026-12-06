"""Check the official AGEA 2022 time and footprint metadata at Ancona's waterfront."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET

import requests
import shapely
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union


HERE = Path(__file__).resolve().parent
API = "https://geoportale.agea.gov.it/image/rest/services/AgEA/Ortofoto_AgEA_2022/ImageServer"
BBOX = (13.49, 43.59, 13.55, 43.65)


def xml_metadata(objectid):
    url = f"{API}/{objectid}/info/metadata"
    with requests.get(url, timeout=(7, 15), auth=lambda query: query, stream=True) as response:
        response.raise_for_status()
        raw = response.raw.read(55_001, decode_content=True)
        if len(raw) > 55_000:
            raise ValueError("AGEA XML exceeds metadata limit")
        receipt = dict(bytes=len(raw), http=response.status_code, sha256=sha256(raw).hexdigest())
    root = ET.fromstring(raw)
    tags = {v.tag for v in root.iter()}
    times = {v.tag: v.text for v in root.iter() if v.text and v.text.strip()
             and any(word in v.tag.lower() for word in ("date", "time", "acqui", "flight", "period", "temp"))}
    archive_tags = {"CreaDate", "CreaTime", "SyncDate", "SyncTime", "ModDate", "ModTime", "mdDateSt"}
    return objectid, dict(receipt=receipt, timestamp_tags=times,
                          unclassified_time_values=sorted(times.keys()-archive_tags),
                          has_acquisition_container=any(x.lower() in {"acquisition", "mi_acquisitioninformation",
                              "acquisitioninformation", "timeperiod", "tempelt", "dataqual"} for x in tags))


def run(cache):
    tools = runpy.run_path(str(HERE / "probe.py"))
    registry = runpy.run_path(str(tools["REGISTRY"]))["registry"](cache)
    e642, = [value for name, value in registry.items() if name.endswith("_E642")]
    area = tools["area"]
    bounded = box(*BBOX)
    if not e642.contains(bounded):
        raise ValueError("expected pilot area to be inside the E642 footprint")
    query = dict(where="category=1", geometry=",".join(map(str, BBOX)), geometryType="esriGeometryEnvelope",
                 inSR=4326, outSR=4326, outFields="objectid,name,productname,tag,regione",
                 spatialRel="esriSpatialRelIntersects", f="json")
    get = tools["request"]
    service, service_receipt = get(API, params={"f": "json"})
    count, count_receipt = get(API + "/query", params={**query,"returnCountOnly":"true"})
    listing, listing_receipt = get(API + "/query", params={**query,"resultRecordCount":25,"returnGeometry":"true"})
    features = listing["features"]
    if count["count"] != len(features) or listing.get("exceededTransferLimit") or not features:
        raise ValueError("AGEA waterfront directory response incomplete")
    geoms, records = [], []
    for row in features:
        coordinates = row["geometry"]
        if coordinates["spatialReference"]["wkid"] != 4326 or len(coordinates["rings"]) != 1:
            raise ValueError("unexpected geometry for AGEA waterfront pilot")
        geom, fields = shapely.make_valid(Polygon(coordinates["rings"][0])), row["attributes"]
        geoms.append(geom.intersection(bounded))
        records.append(dict(objectid=fields["objectid"], item_name=fields["name"], region=fields["regione"]))
    ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    sea = shapely.make_valid(shape(ocean["geometry"]))
    with ThreadPoolExecutor(4) as workers:
        clocks = dict(workers.map(xml_metadata, [x["objectid"] for x in records]))
    source_tiles = unary_union(geoms)
    return dict(pilot_bbox=list(BBOX), inside_nominal_radar=True, tile_count=len(records), records=records,
                pixel_size_m=service["pixelSizeX"], service_has_time_info=bool(service.get("timeInfo")),
                tile_union_in_pilot_km2=area(source_tiles), nominal_ocean_in_tile_union_km2=area(source_tiles.intersection(sea)),
                tiles_with_candidate_exposure_times=sum(bool(v["unclassified_time_values"] or v["has_acquisition_container"])
                                                        for v in clocks.values()), item_clock_audit=clocks,
                service_receipt=service_receipt, count_receipt=count_receipt, listing_receipt=listing_receipt,
                engineering_water_km2=0, image_pixels_read=0, radar_signal_bytes=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(json.dumps({k:v for k,v in result.items() if k.startswith(("tile_count","tile_union", "nominal_ocean", "pixel_size", "tiles_with"))}))


if __name__ == "__main__":
    main()