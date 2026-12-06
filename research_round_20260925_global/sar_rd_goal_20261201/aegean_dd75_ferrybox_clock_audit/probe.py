"""Verify ordinary public read-only Aegean FerryBox route and exact SAR metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import runpy

import openpyxl
import requests
import shapely
from shapely.geometry import LineString, Polygon

HERE = Path(__file__).resolve().parent
INVENTORY = runpy.run_path(str(HERE.parent / "new_public_reference_intake" / "check_overlap.py"))
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAW = "S1A_IW_RAW__0SDV_20221025T161527_20221025T161559_045601_0573D8_DD75"
XLSX = "https://www.ferrybox.org/imperia/md/images/ferryboxusergroup/hcmr_piraeus-heraklion_poseidonfb_2019.xlsx"
NOAA = "https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:0312025"
AEGEAN = "https://zenodo.org/api/records/18267789"
REPORT = (
    "https://www.ferrybox.com/imperia/md/assets/microsites/ferrybox_workshop/"
    "ferrybox_workshop_2022/frangoulis_constantin_hcmr.pdf#page=4"
)


def metadata(url, cap, params=None):
    with requests.get(url, params=params, timeout=(7, 13), stream=True,
                      auth=lambda req: req, allow_redirects=False) as r:
        r.raise_for_status()
        assert r.status_code == 200
        data = r.raw.read(cap + 1, decode_content=True)
        assert len(data) <= cap
        return data, dict(url=r.url, bytes=len(data), http=r.status_code,
                          sha256=sha256(data).hexdigest())


def route():
    data, log = metadata(XLSX, 30_000)
    assert len(data) == 20_661
    with BytesIO(data) as buffer:
        sheetbook = openpyxl.load_workbook(buffer, read_only=True, data_only=True)
        sheet = sheetbook.active
        rows = list(sheet.values)
        title = sheet.title
        sheetbook.close()
    header, *table = rows
    assert header == ("latitude", "longitude") and len(table) == 483
    points = [(lon, lat) for lat, lon in table]
    logged = dict(log, sheet_title=title, total_points=len(points),
                  columns=header, per_point_timestamp_column=False)
    return points, logged


def exact_parent():
    payload, log = metadata(CMR, 20_000, {"provider": "ASF", "producer_granule_id": RAW})
    source, = [row for row in json.loads(payload)["feed"]["entry"] if row["title"] == RAW + "-RAW"]
    coords = [float(v) for v in source["polygons"][0][0].split()]
    footprint = Polygon(zip(coords[1::2], coords[::2]))
    assert footprint.is_valid
    return footprint, {
        "record": source["id"], "times_utc": [source["time_start"], source["time_end"]],
        "producer_product": RAW, "receipt": log,
    }


def source_intervals():
    data, noaa_rec = metadata(NOAA, 90_000)
    text_noaa = data.decode(errors="replace")
    assert "2023-08-02" in text_noaa and "2023-09-05" in text_noaa
    aegean_data, ais_rec = metadata(AEGEAN, 90_000)
    item = json.loads(aegean_data)
    description = item["metadata"]["description"]
    assert re.search(r"July to September 2024", description, re.I)
    return {
        "noaa_same_ferry_archive_metadata": dict(noaa_rec, published_time_scope=["2023-08-02", "2023-09-05"]),
        "syros_ais_archive_metadata": dict(ais_rec, published_time_scope="July–September 2024",
                                           openly_listed_files=len(item.get("files", []))),
        "hcmr_2022_operator_status_primary_source": dict(
            url=REPORT, operator_workshop_date="2022-09-28 to 2022-09-29",
            stated_expectation_month="2022-11", observed_reactivation_date=None,
        ),
    }


def route_length_km(geometry):
    distance = 0.0
    for segment in shapely.get_parts(geometry):
        points = list(segment.coords)
        for (lon1, lat1), (lon2, lat2) in zip(points, points[1:]):
            lat1, lat2 = math.radians(lat1), math.radians(lat2)
            delta_lon = math.radians(lon2-lon1)
            a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(delta_lon/2)**2
            distance += 2 * 6371.0088 * math.asin(math.sqrt(a))
    return distance


def main(inventory, output):
    times, entries = INVENTORY["read_inventory"](inventory)
    with ThreadPoolExecutor(max_workers=3) as pool:
        r1, r2, r3 = [pool.submit(f) for f in (route, exact_parent, source_intervals)]
        positions, route_log = r1.result()
        geometry, parent = r2.result()
        sources = r3.result()
    logged_geometry = Polygon(entries[RAW]["points"][0])
    assert geometry.equals(logged_geometry)
    line = LineString(positions)
    points = shapely.points(positions)
    candidates = []
    for name, entry in sorted(entries.items()):
        footprint = Polygon(entry["points"][0])
        intersection = line.intersection(footprint)
        if not intersection.is_empty:
            candidates.append(dict(
                product=name,
                route_points_inside_nominal_footprint=int(shapely.covers(footprint, points).sum()),
                historical_route_line_intersection_km=route_length_km(intersection),
            ))
    assert [c["product"] for c in candidates] == [RAW]
    assert candidates[0]["route_points_inside_nominal_footprint"] == 32
    report = dict(
        catalogue_zarr_names=len(times),
        catalogue_exact_nominal_footprints=len(entries),
        route_source=route_log,
        nominal_route_geometry_intersections=candidates,
        selected_scientific_footprint=parent,
        dated_source_comparison=sources,
        timestamped_same_pass_vessel_positions_obtained=None,
        same_burst_ship_identity_verified=False,
        full_water_visible_label_reference=False,
        native_radar_science_payload_read_bytes=0,
        route_positions_retained=0,
    )
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(candidates, parent["record"], parent["times_utc"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("ordinary_catalogue_cache", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    main(a.ordinary_catalogue_cache, a.output)
