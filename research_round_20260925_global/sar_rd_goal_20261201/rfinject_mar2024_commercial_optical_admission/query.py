"""Anonymous same-day CMR commercial-optical and open STAC footprint admission."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from pyproj import Transformer
import requests
from shapely import make_valid
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CDSE = "https://stac.dataspace.copernicus.eu/v1/search"
EARTH = "https://earth-search.aws.element84.com/v1/search"
PLANET = "C2112982481-CSDA"
CAP = 450_000
SCENES = {
    "Norway_06685C": {
        "day": "2024-03-11",
        "official_asf_bursts": ("G2893285837-ASF", "G2893286673-ASF"),
        "nominal_receiver_reference_times_utc": ("2024-03-11T15:43:45.354604Z", "2024-03-11T15:43:48.111105Z"),
    },
    "Denmark_0674B9": {
        "day": "2024-04-03",
        "official_asf_bursts": ("G2918421520-ASF", "G2918401293-ASF"),
        "nominal_receiver_reference_times_utc": ("2024-04-03T05:25:02.287010Z", "2024-04-03T05:25:05.045288Z"),
    },
}
SOURCES = ("NASA_CSDA_any", "NASA_CSDA_PlanetScope", "CDSE_Sentinel_2", "EarthSearch_Landsat")
EQ = Transformer.from_crs(4326, 6933, always_xy=True)
BACK = Transformer.from_crs(6933, 4326, always_xy=True)


def request(url, method="GET", params=None, payload=None, decode=True):
    for proxy in (True, False):
        try:
            with requests.Session() as s:
                s.trust_env = proxy
                with s.request(method, url, params=params, json=payload, stream=True, allow_redirects=False,
                               headers={"Accept-Encoding": "identity"}, auth=lambda req: req,
                               timeout=(8, 15)) as r:
                    body = r.raw.read(CAP + 1, decode_content=True)
                    code, count = r.status_code, r.headers.get("CMR-Hits")
            if len(body) > CAP:
                raise ValueError("Bounded metadata query exceeded cap")
            record = dict(url=url, method=method, params=params, payload=payload, http=code,
                          bytes=len(body), sha256=sha256(body).hexdigest(), catalog_hit_header=count)
            value = json.loads(body) if decode and code == 200 else None
            return value, record
        except (requests.RequestException, HTTPError):
            continue
    raise RuntimeError(f"No bounded public response for {url}")


def cmr_footprint(item):
    geometry = item["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
    parts = []
    for p in geometry.get("GPolygons", []):
        exterior = [(z["Longitude"], z["Latitude"]) for z in p["Boundary"]["Points"]]
        interiors = [
            [(z["Longitude"], z["Latitude"]) for z in inner["Points"]]
            for inner in p.get("ExclusiveZone", {}).get("Boundaries", [])
        ]
        parts.append(make_valid(Polygon(exterior, interiors)))
    for z in geometry.get("BoundingRectangles", []):
        parts.append(box(z["WestBoundingCoordinate"], z["SouthBoundingCoordinate"],
                         z["EastBoundingCoordinate"], z["NorthBoundingCoordinate"]))
    if not parts:
        raise ValueError("Timestamped record did not supply a polygon or bounding rectangle")
    return unary_union(parts)


def obtain_scene(registration):
    parts, receipts = [], []
    for key in registration["official_asf_bursts"]:
        answer, audit = request(CMR, params={"concept_id": key, "page_size": 1})
        if answer is None or len(answer["items"]) != 1:
            raise ValueError(f"Missing exact ASF burst {key}")
        item, = answer["items"]
        if item["meta"]["concept-id"] != key or "_VH_" not in item["umm"]["GranuleUR"]:
            raise ValueError("Official metadata does not describe the registered VH burst")
        parts.append(cmr_footprint(item))
        receipts.append(audit)
    return unary_union(parts), receipts


def interval(raw):
    if "RangeDateTime" in raw:
        r = raw["RangeDateTime"]
        return r["BeginningDateTime"], r["EndingDateTime"]
    return raw["SingleDateTime"], raw["SingleDateTime"]


def stamp(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def candidate(entry, cmr):
    if cmr:
        u = entry["umm"]
        a, b = interval(u["TemporalExtent"])
        return (entry["meta"]["concept-id"], entry["meta"]["collection-concept-id"], a, b,
                cmr_footprint(entry), u.get("CloudCover"))
    p = entry["properties"]
    a = p.get("start_datetime") or p.get("datetime")
    b = p.get("end_datetime") or p.get("datetime")
    return entry["id"], entry["collection"], a, b, shape(entry["geometry"]), p.get("eo:cloud_cover")


def search(source, geometry=None, day=None):
    bbox = list(geometry.bounds) if geometry is not None else None
    period = (day + "T00:00:00Z", day + "T23:59:59.999Z") if day else None
    if source.startswith("NASA"):
        q = {"provider": "CSDA", "page_size": 15 if day else 1}
        if source.endswith("PlanetScope"):
            q["collection_concept_id"] = PLANET
        if period:
            q["temporal"] = ",".join(period)
        if bbox:
            q["bounding_box"] = ",".join(f"{x:.7f}" for x in bbox)
        body, receipt = request(CMR, params=q)
        n = body["hits"] if body is not None else None
        rows = body["items"] if body is not None else []
        is_paged = n is not None and n > len(rows)
        cmr = True
    else:
        collection = "sentinel-2-l2a" if source.startswith("CDSE") else "landsat-c2-l2"
        url = CDSE if source.startswith("CDSE") else EARTH
        q = {"collections": [collection], "limit": 15 if day else 1}
        if period:
            q["datetime"] = "/".join(period)
        if bbox:
            q["bbox"] = bbox
        body, receipt = request(url, "POST", payload=q)
        rows = body["features"] if body is not None else []
        n = body.get("numberMatched") if body is not None else None
        is_paged = any(x.get("rel") == "next" for x in body.get("links", [])) if body is not None else False
        cmr = False
    return rows, dict(catalogue_returned_n=len(rows), catalog_matching_n=n, next_page=is_paged, received=receipt), cmr


def area(geometry):
    return float(transform(EQ.transform, geometry).area / 1e6)


def denmark_registered_water():
    b = HERE.parent
    paths = (b/"denmark_other_iw2_admission"/"grid30_500_common_minus6.json",
             b/"denmark_april_iw2_focused_reference"/"grid500_common_minus6.json")
    arrays = [json.loads(x.read_bytes())["centers_6933"] for x in paths]
    if [len(z) for z in arrays] != [24, 18]:
        raise ValueError("Prior Danish registered water parent grid does not match")
    return transform(BACK.transform, unary_union([
        box(x-250,y-250,x+250,y+250) for group in arrays for x,y in group
    ]))


def assess(raw, cmr, scene, geom, water):
    candidates = []
    for row in raw:
        name, collection, begin, end, shape_, cloud = candidate(row, cmr)
        first, last = stamp(begin), stamp(end)
        delta = min(max(first - stamp(t), stamp(t)-last, 0.)
                    for t in scene["nominal_receiver_reference_times_utc"])
        intersection = geom.intersection(shape_)
        candidates.append(dict(record=name, collection=collection, optical_start_utc=begin,
            optical_end_utc=end, closest_radar_gap_s=delta, provider_cloud_cover=cloud,
            nominal_overlap_km2=area(intersection), exact_registered_water_overlap_km2=(
                area(water.intersection(shape_)) if water is not None else None
            )))
    return sorted(candidates, key=lambda q: (q["closest_radar_gap_s"], -q["nominal_overlap_km2"]))


def run():
    observed, controls = {}, {}
    water = denmark_registered_water()
    with ThreadPoolExecutor(max_workers=4) as pool:
        controls_pending = {s: pool.submit(search,s) for s in SOURCES}
        for name, scene in SCENES.items():
            geom, receipts = obtain_scene(scene)
            exact = water if name.startswith("Denmark") else None
            uses = {s: pool.submit(search,s,geom,scene["day"]) for s in SOURCES}
            routes = {}
            for source, job in uses.items():
                rows, receipt, cmr = job.result()
                out = assess(rows, cmr, scene, geom, exact)
                intersecting = [r for r in out if r["nominal_overlap_km2"] > 0]
                covered = [r for r in out if (r["exact_registered_water_overlap_km2"] or 0.) > 0]
                usable = receipt["received"]["http"] == 200 and not receipt["next_page"]
                routes[source] = receipt | dict(metadata_candidates=out, nominal_overlap_n=(
                    len(intersecting) if usable else None), nominal_overlap_180s_n=(
                    sum(r["closest_radar_gap_s"] <= 180 for r in intersecting) if usable else None),
                    exact_wet_grid_overlap_n=len(covered) if exact is not None and usable else None)
                print(name, source, receipt["received"]["http"], receipt["catalogue_returned_n"],
                      routes[source]["nominal_overlap_180s_n"], flush=True)
            observed[name] = scene | dict(ASF_public_burst_metadata=receipts, search_bounds_wgs84=list(geom.bounds),
                nominal_burst_union_km2=area(geom), exact_wet_grid_km2=area(exact) if exact is not None else None,
                routes=routes)
        for source, f in controls_pending.items():
            rows, receipt, is_cmr = f.result()
            controls[source] = receipt | dict(first_test_record=(
                rows[0]["meta"]["concept-id"] if is_cmr else rows[0]["id"]) if rows else None)
    entry = dict(scenes=observed, control=controls, same_day_optical_assets_opened=False,
                 measured_optical_ship_count=None, independent_whole_population_truth=None,
                 formal_confirmation_read=False, formal_confirmation_scored=False)
    with (HERE/"receipt.json").open("x", encoding="utf8") as out:
        json.dump(entry, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    run()
