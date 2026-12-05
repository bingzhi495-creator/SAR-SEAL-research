"""Intersect public Cerema aerial coverage and shot clocks with ordinary RFInject footprints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import requests
from shapely import make_valid
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box, shape
from shapely.ops import transform, unary_union

BASE = "https://geolittoral.din.developpement-durable.gouv.fr/telechargement/couches_sig/"
RF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
ARCHIVES = {
    "nadir": "N_nadir_olv3_guy_P_052020_shape.zip",
    "flight": "N_axe_vol_olv3_guy_L_052020_shape.zip",
    "rgb_tiles": "N_ta_rvb_olv3_guy_S_052020_shape.zip",
}
NORMANDY = "S1B_IW_RAW__0SDV_20201227T060640_20201227T060713_024884_02F5F6_CAB1"
GUYANE = "S1A_IW_RAW__0SDV_20250119T092143_20250119T092216_057511_07152B_5659"
TIMES = re.compile(r"\d{8}T\d{6}")


def read_public(url, cap, params=None, endpoint_type="data"):
    headers = {"Accept-Encoding": "identity", "User-Agent": "Civil Maritime Research Archive Check/1.0"}
    with requests.get(url, params=params, headers=headers, stream=True,
                      auth=lambda request: request, timeout=(7, 13)) as response:
        body = bytearray()
        for chunk in response.iter_content(8192):
            body.extend(chunk)
            if len(body) > cap:
                raise ValueError(f"Read exceeds configured boundary for {url}")
        receipt = {
            "url": url, "params": params, "http": response.status_code, "type": endpoint_type,
            "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
            "service_content_type": response.headers.get("Content-Type"),
        }
    return bytes(body), receipt


def read_dbf(raw):
    count, header_len, row_len = struct.unpack_from("<IHH", raw, 4)
    fields = [
        (raw[i:i + 11].split(b"\0")[0].decode("ascii"), raw[i + 16])
        for i in range(32, header_len - 1, 32)
    ]
    rows = []
    for index in range(count):
        start = header_len + index * row_len
        if raw[start:start + 1] != b" ":
            raise ValueError("Unexpected deleted or truncated DBF row")
        offset = start + 1
        row = {}
        for name, width in fields:
            row[name] = raw[offset:offset + width].decode("cp1252").strip()
            offset += width
        rows.append(row)
    return rows


def read_shapes(raw, expected):
    shapes = []
    index = 100
    while index < len(raw):
        _, words = struct.unpack_from(">ii", raw, index)
        record = raw[index + 8:index + 8 + 2 * words]
        index += 8 + 2 * words
        kind, = struct.unpack_from("<i", record)
        if kind != expected:
            raise ValueError("Unexpected Shapefile geometry")
        if kind == 1:
            shapes.append(Point(*struct.unpack_from("<2d", record, 4)))
        elif kind in (3, 5):
            n_parts, n_points = struct.unpack_from("<2i", record, 36)
            starts = list(struct.unpack_from(f"<{n_parts}i", record, 44)) + [n_points]
            points = list(struct.iter_unpack("<2d", record[44 + 4 * n_parts:]))
            if len(points) != n_points:
                raise ValueError("Expected complete line or tile geometry")
            parts = [points[a:b] for a, b in zip(starts, starts[1:])]
            if kind == 3:
                shapes.append(LineString(parts[0]) if n_parts == 1 else MultiLineString(parts))
            elif n_parts == 1:
                shapes.append(make_valid(Polygon(parts[0])))
            else:
                raise ValueError("Expected single-ring RGB index quadrangles")
    if index != len(raw):
        raise ValueError("Inconsistent Shapefile byte lengths")
    return shapes


def archive(which):
    raw, receipt = read_public(BASE + ARCHIVES[which], 100_000)
    if receipt["http"] != 200:
        raise ValueError(receipt)
    with ZipFile(BytesIO(raw)) as zip_file:
        if zip_file.testzip() is not None:
            raise ValueError("Invalid archive checksum")
        members = {entry[-4:]: entry for entry in zip_file.namelist() if entry.endswith((".dbf", ".shp", ".prj"))}
        projection = zip_file.read(members[".prj"]).decode("ascii")
        if "RGFG95_UTM_zone_22N" not in projection or '["central_meridian",-51]' not in projection:
            raise ValueError("Unexpected French Guiana CRS")
        rows = read_dbf(zip_file.read(members[".dbf"]))
        shapes = read_shapes(zip_file.read(members[".shp"]), {"nadir": 1, "flight": 3, "rgb_tiles": 5}[which])
        if len(rows) != len(shapes):
            raise ValueError("Attribute and geometry feature counts differ")
    return rows, shapes, receipt


def ordinary_parents(cache):
    all_entries = {}
    for path in sorted(cache.glob("cmr*.json")):
        all_entries.update(json.loads(path.read_text(encoding="utf-8-sig")))
    if len(all_entries) != 144:
        raise ValueError("Expected 144 CMR parents")
    results = {
        name: unary_union([make_valid(Polygon(ring)) for ring in item["points"]])
        for name, item in all_entries.items()
    }
    cdse = json.loads((cache / "cdse_20250331T094256.json").read_text(encoding="utf-8-sig"))["value"][0]
    results[cdse["Name"].removesuffix(".SAFE")] = make_valid(shape(cdse["GeoFootprint"]))
    return results


def utm(lon, lat):
    """GRS80 UTM 22N series for the French Guiana regional frame."""
    a, f, k = 6_378_137.0, 1 / 298.257222101, 0.9996
    e2 = f * (2 - f)
    e4, e6 = e2 ** 2, e2 ** 3
    ep2 = e2 / (1 - e2)
    longitude, latitude = math.radians(lon + 51), math.radians(lat)
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    n = a / math.sqrt(1 - e2 * sin_lat ** 2)
    t = math.tan(latitude) ** 2
    c = ep2 * cos_lat ** 2
    a_lon = longitude * cos_lat
    m = a * ((1 - e2/4 - 3*e4/64 - 5*e6/256) * latitude
             - (3*e2/8 + 3*e4/32 + 45*e6/1024) * math.sin(2 * latitude)
             + (15*e4/256 + 45*e6/1024) * math.sin(4 * latitude) - 35*e6/3072 * math.sin(6 * latitude))
    x = 500_000 + k * n * (a_lon + (1-t+c) * a_lon**3 / 6 + (5-18*t+t**2+72*c-58*ep2) * a_lon**5 / 120)
    y = k * (m + n * math.tan(latitude) * (a_lon**2 / 2 + (5-t+9*c+4*c**2) * a_lon**4 / 24
                + (61-58*t+t**2+600*c-330*ep2) * a_lon**6 / 720))
    return x, y


def sun_elevation(utc, lon, lat):
    day = utc.timetuple().tm_yday
    minutes = utc.hour * 60 + utc.minute + utc.second / 60
    year_days = datetime(utc.year, 12, 31).timetuple().tm_yday
    g = 2 * math.pi / year_days * (day - 1 + (minutes / 60 - 12) / 24)
    ct, sn = math.cos, math.sin
    eq = 229.18 * (.000075 + .001868*ct(g) - .032077*sn(g) - .014615*ct(2*g) - .040849*sn(2*g))
    decl = .006918 - .399912*ct(g) + .070257*sn(g) - .006758*ct(2*g) + .000907*sn(2*g) - .002697*ct(3*g) + .00148*sn(3*g)
    hour_angle = math.radians((minutes + eq + 4 * lon) / 4 - 180)
    phi = math.radians(lat)
    return math.degrees(math.asin(sn(phi)*sn(decl) + ct(phi)*ct(decl)*ct(hour_angle)))


def interval(product):
    return [datetime.strptime(p, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for p in TIMES.findall(product)[:2]]


def utc_exposure_survey(rows):
    date = Counter(row["date"] for row in rows)
    valid = [row for row in rows if re.fullmatch(r"[0-2]\dh[0-5]\d", row["heure_utc"])]
    altitude = [float(row["a_solaire"]) for row in rows if row["a_solaire"]]
    return {
        "total_exposures": len(rows), "exposures_by_date": dict(sorted(date.items())),
        "minute_clock_exposures": len(valid), "clock_second_components_provided": 0,
        "first_exposure_utc_minute": min(row["date"] + " " + row["heure_utc"] for row in valid),
        "last_exposure_utc_minute": max(row["date"] + " " + row["heure_utc"] for row in valid),
        "min_max_provider_solar_elevation_degrees": [min(altitude), max(altitude)],
    }


def narrow_geometry(cache, radar, date_counts, nadirs, tiles):
    country = box(-56, 2, -50, 7.5)
    coverage = unary_union(tiles)
    ocean_doc = json.loads((cache / "ocean.json").read_text(encoding="utf-8-sig"))
    ocean = unary_union([make_valid(shape(f["geometry"])).intersection(country) for f in ocean_doc["features"]])
    ocean_projected = transform(utm, ocean.segmentize(.02))
    projected_water = coverage.intersection(ocean_projected)
    rows = []
    for name, ground in sorted(radar.items()):
        if not ground.intersects(country):
            continue
        footprint = transform(utm, ground.intersection(country).segmentize(.02))
        common = footprint.intersection(coverage)
        common_water = footprint.intersection(projected_water)
        first, _ = interval(name)
        rows.append({
            "raw_parent": name, "common_rgb_index_area_km2": common.area / 1e6,
            "common_nominal_water_area_km2": common_water.area / 1e6,
            "nadir_centers_in_raw_footprint": sum(footprint.covers(point) for point in nadirs),
            "distance_raw_footprint_to_rgb_coverage_km": footprint.distance(coverage) / 1000,
            "same_utc_day_exposure_count": date_counts.get(first.strftime("%Y%m%d"), 0),
            "closest_published_exposure_day_distance_days": min(
                abs((first.date() - datetime.strptime(d, "%Y%m%d").date()).days) for d in date_counts),
        })
    return rows, {"rgb_index_union_area_km2": coverage.area / 1e6,
                  "rgb_index_nominal_open_water_km2": projected_water.area / 1e6}


def cylindrical_equal_area(lon, lat):
    semimajor = 6_378_137.0
    e2 = 0.0066943799901413165
    eccentricity = math.sqrt(e2)
    standard = math.radians(30)
    k = math.cos(standard) / math.sqrt(1 - e2 * math.sin(standard) ** 2)
    sine = math.sin(math.radians(lat))
    q = (1 - e2) * (sine / (1 - e2 * sine ** 2) + math.atanh(eccentricity * sine) / eccentricity)
    return semimajor * k * math.radians(lon), semimajor * q / (2 * k)


def normandy_water_area(cache, raw_parent):
    ocean_doc = json.loads((cache / "ocean.json").read_text(encoding="utf-8-sig"))
    ocean = unary_union([make_valid(shape(feature["geometry"])).intersection(raw_parent)
                         for feature in ocean_doc["features"]])
    return transform(cylindrical_equal_area, ocean.segmentize(.02)).area / 1e6


def array_metadata(cache, product):
    acquisition = TIMES.search(product)[0].lower()
    names = json.loads((cache / "names.json").read_text(encoding="utf-8-sig"))
    collection, = [name for name in names if acquisition in name]
    body, receipt = read_public(RF + collection + "/burst_0/echo/zarr.json", 6000, endpoint_type="public RFInject array descriptor")
    info = json.loads(body)
    return {"receipt": receipt, "zarr_array_shape": info["shape"], "declared_type": info["data_type"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    cache = args.catalogue_cache
    radar = ordinary_parents(cache)
    with ThreadPoolExecutor(max_workers=6) as executor:
        future = {kind: executor.submit(archive, kind) for kind in ARCHIVES}
        rf = {name: executor.submit(array_metadata, cache, name) for name in (NORMANDY, GUYANE)}
        rows, centers, nadir_receipt = future["nadir"].result()
        flights, _, flight_receipt = future["flight"].result()
        _, tiles, tiles_receipt = future["rgb_tiles"].result()
        raw_access = {name: request.result() for name, request in rf.items()}
    exposure = utc_exposure_survey(rows)
    spatial, coverage = narrow_geometry(cache, radar, exposure["exposures_by_date"], centers, tiles)
    normandy_box = box(-0.7, 49.2, 2.4, 50.2)
    normandy = radar[NORMANDY].intersection(normandy_box)
    sunlight = [
        sun_elevation(moment, p[0], p[1])
        for moment in interval(NORMANDY)
        for polygon in (normandy.geoms if isinstance(normandy, MultiPolygon) else [normandy])
        for p in polygon.segmentize(.02).exterior.coords
    ]
    receipt = {
        "ordinary_parent_count": len(radar), "exposures": exposure,
        "archives": {"nadir": nadir_receipt, "flight": flight_receipt, "rgb_index": tiles_receipt},
        "flight_lines": len(flights), "rgb_index_tiles": len(tiles),
        "rgb_index_coverage": coverage, "guyane_region_screen": spatial, "raw_public_metadata": raw_access,
        "normandy_declared_catalogue_geometry": {
            "product": NORMANDY, "minimum_maximum_sun_elevation_deg_boundary": [min(sunlight), max(sunlight)],
            "nominal_raw_parent_open_water_km2": normandy_water_area(cache, radar[NORMANDY]),
        },
        "additional_time_and_space_admitted_optical_water_km2": 0,
        "matched_vessel_truth_and_scores_calculated": False,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

