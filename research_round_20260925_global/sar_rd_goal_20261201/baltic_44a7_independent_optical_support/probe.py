"""Check independent public optical catalogue coverage and locked blind review for 44A7."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import asin, cos, degrees, pi, radians, sin
from functools import partial
from pathlib import Path
import runpy
import sys

import requests
from shapely.geometry import Point, shape


ROOT = Path(__file__).resolve().parents[1]
NAMES = ("ENMAP_HSI_L2A", "DESIS_HSI_L2A", "AST_L1T", "EMITL1BRAD")
DLR = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/{}/items"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


def stamp(instant):
    return instant.isoformat().replace("+00:00", "Z")


def optical(source, request, cmr_polygons, area=None, start=None, stop=None):
    stac = source.endswith("_L2A")
    limit = 10 if area is not None else 1
    params = {"limit" if stac else "page_size": limit}
    if not stac:
        params["short_name"] = source
    if area is not None:
        params["bbox" if stac else "bounding_box"] = ",".join(map(str, area.bounds))
        params["datetime" if stac else "temporal"] = ("/" if stac else ",").join(map(stamp, (start, stop)))
    payload, provenance = request(DLR.format(source) if stac else CMR, params, cap=500_000)
    data = json.loads(payload)
    if stac:
        features = data["features"]
        polygons = [shape(feature["geometry"]) if feature.get("geometry") else None for feature in features]
        additional_page = any(link.get("rel") == "next" for link in data.get("links", []))
    else:
        features = data["feed"]["entry"]
        polygons = [cmr_polygons(feature) for feature in features]
        additional_page = len(features) == limit
    valid = [polygon for polygon in polygons if polygon is not None and not polygon.is_empty and polygon.is_valid]
    overlaps = None if area is None else sum(geom.intersection(area).area > 0 for geom in valid)
    return dict(provenance, returned_items=len(features), usable_footprints=len(valid),
                incomplete_target_page=area is not None and additional_page, overlapping_items=overlaps)


def iss_catalogue(area, start, stop):
    from probe import intersecting_tiles
    from tiles import tile, ring_polygon

    locations = list(intersecting_tiles(area, 7))
    if len(locations) > 8:
        raise ValueError("The fixed public catalogue budget allows no more than eight ISS map tiles")
    day = start.date()
    receipts = []
    same_day, near = set(), set()
    for z, x, y in locations:
        receipt, layers = tile(z, x, y, 500_000)
        receipts.append(dict(receipt, tile=[z, x, y], features=sum(len(values) for _, _, values in layers)))
        for _, extent, features in layers:
            for attrs, kind, encoded in features:
                if kind != 3 or not {"MRF", "epoch_time"} <= set(attrs):
                    continue
                instant = datetime.fromtimestamp(attrs["epoch_time"], timezone.utc)
                if instant.date() != day:
                    continue
                polygon = ring_polygon(encoded, z, x, y, extent)
                if polygon is not None and area.intersection(polygon).area > 0:
                    same_day.add(attrs["MRF"])
                    if start - timedelta(seconds=180) <= instant <= stop + timedelta(seconds=180):
                        near.add(attrs["MRF"])
    complete = all(record["status"] == 200 and not record["truncated"] for record in receipts)
    return dict(complete_public_tile_reads=complete, tile_receipts=receipts,
                day_overlaps=len(same_day) if complete else None, near_overlaps=len(near) if complete else None)


def ordinary(folder, file):
    data = (ROOT / folder / file).read_bytes()
    parsed = json.loads(data)
    if parsed.get("formal_confirmation_scored") is not False:
        raise ValueError("Expected the ordinary public exploratory summary")
    return parsed, sha256(data).hexdigest()


def review():
    folder = "baltic_44a7_paired_reader_pilot"
    reader, reader_digest = ordinary(folder, "reader_lock.json")
    pairs, _ = ordinary(folder, "results.json")
    triad, _ = ordinary(folder, "triad.json")
    panel, _ = ordinary("baltic_44a7_focused_blind_corpus", "coverage.json")
    status = json.loads((ROOT / "baltic_44a7_professional_adjudication_dry_run" / "aggregate.json").read_bytes())
    status = status["actual_review_status"]
    if reader_digest != pairs["reader_lock_sha256"]:
        raise ValueError("Pilot mark lock is not the one checked for AIS proximity")
    roles = reader["reader_one_role"], reader["reader_two_role"]
    if set(roles) != {"independent_visual_model_pass"}:
        raise ValueError("Unexpected pilot reader roles")
    per_source = {}
    for suffix, rows in reader["visual_pairs_50_m"].items():
        per_source[suffix] = dict(rows, common_pixels=reader["source_review_scope"][suffix]["common_reviewed_pixels"])
    agreement = {}
    for radius in (50, 100):
        matched_rows = reader[f"visual_pairs_{radius}_m"].values()
        paired = sum(row["one_to_one"] for row in matched_rows)
        marks = sum(row["reader_one"] + row["reader_two"] for row in matched_rows)
        same_label = sum(row["same_label"] for row in matched_rows)
        agreement[str(radius)] = dict(paired=paired, reader_marks=marks, mark_set_dice=2 * paired / marks,
                                      same_label_given_pair=same_label / paired)
    exposed = sum(row["both_vessel_like"] for row in per_source.values())
    near_ais = pairs["strict_ais_to_both_vessel_like_pairs"]["200"]
    if exposed < near_ais or near_ais != triad["both_vessel_like"]["200"]["all_same_triplet"]:
        raise ValueError("The linked pilot reports disagree")
    return dict(roles=roles, by_source=per_source, agreement=agreement, matched_vessel_like_in_ais_neighbourhood=near_ais,
                matched_vessel_like_without_ais_neighbourhood=exposed-near_ais,
                exact_raw_child_display_area_km2=panel["joint_valid_area_km2"],
                complete_professional_reviews=status["verified_professional_completed_exports"],
                added_external_vessel_references=0)


def sun_elevation(instant, longitude, latitude):
    """Approximate unrefracted solar-center elevation using NOAA's series."""
    local_hour = instant.hour + instant.minute / 60 + instant.second / 3600
    fraction = 2 * pi / 366 * (instant.timetuple().tm_yday - 1 + (local_hour - 12) / 24)
    timing = 229.18 * (0.000075 + 0.001868*cos(fraction) - 0.032077*sin(fraction)
                       - 0.014615*cos(2*fraction) - 0.040849*sin(2*fraction))
    declination = (0.006918 - 0.399912*cos(fraction) + 0.070257*sin(fraction) - 0.006758*cos(2*fraction)
                   + 0.000907*sin(2*fraction) - 0.002697*cos(3*fraction) + 0.00148*sin(3*fraction))
    hour_angle = radians((60 * local_hour + timing + 4 * longitude) / 4 - 180)
    lat = radians(latitude)
    return degrees(asin(sin(lat) * sin(declination) + cos(lat) * cos(declination) * cos(hour_angle)))


def solar(area, start, stop):
    xmin, ymin, xmax, ymax = area.bounds
    divisions = 40
    locations = [(xmin + i*(xmax-xmin)/divisions, ymin + j*(ymax-ymin)/divisions)
                 for i in range(divisions + 1) for j in range(divisions + 1)]
    locations = [(x, y) for x, y in locations if area.covers(Point(x, y))]
    locations.extend(area.exterior.coords)
    values = [sun_elevation(time, *location) for location in locations for time in (start, stop)]
    return dict(approximate_deg_range=[min(values), max(values)], sampled_locations=len(locations),
                uses_actual_catalogue_footprint=True, frames_or_visible_sensitivity_examined=False)


def screen(cache):
    inventory = runpy.run_path(str(ROOT / "sarfish_holdout_honduras_reference" / "probe.py"))
    scenes = inventory["registry"](cache)
    product, = [name for name in scenes if name.endswith("_44A7")]
    area = scenes[product]
    _, begin_text, end_text = inventory["parse"](product)
    begin, end = map(inventory["utc"], (begin_text, end_text))
    margin = timedelta(seconds=180)
    day_start = begin.replace(hour=0, minute=0, second=0, microsecond=0)
    day_stop = day_start + timedelta(days=1) - timedelta(microseconds=1)

    sys.path.insert(0, str(ROOT / "iss_optical_overlap_probe"))
    sys.path.insert(1, str(ROOT / "non_sar_catalogue_coastal_screen"))
    from probe import controlled
    from screen import cmr_polygons, request
    query = partial(optical, request=request, cmr_polygons=cmr_polygons)

    def bounded(function, arguments, options):
        for attempt in range(3):
            try:
                return function(*arguments, **options)
            except requests.RequestException as error:
                if attempt == 2:
                    return {"error": type(error).__name__}
            except (OSError, ValueError, KeyError) as error:
                return {"error": type(error).__name__}

    jobs = [(name, "control", query, (name,), {}) for name in NAMES]
    jobs += [(name, "raw_plus_180_s", query, (name,), dict(area=area, start=begin-margin, stop=end+margin)) for name in NAMES]
    jobs += [(name, "full_day", query, (name,), dict(area=area, start=day_start, stop=day_stop)) for name in NAMES]
    jobs += [("ISS", "registered_footprints", iss_catalogue, (area, begin, end), {}), ("ISS", "control", controlled, (), {})]
    with ThreadPoolExecutor(6) as pool:
        pending = {(name, mode): pool.submit(bounded, function, args, options) for name, mode, function, args, options in jobs}
    catalogues = {name: {} for name in (*NAMES, "ISS")}
    for (name, mode), result in pending.items():
        catalogues[name][mode] = result.result()
    return dict(product=product, raw_interval_utc=[begin.isoformat(), end.isoformat()],
                footprint_bounds_wgs84=area.bounds, catalogue=catalogues, review=review(),
                solar_geometry=solar(area, begin, end), scientific_echo_bytes=0,
                optical_image_pixel_bytes=0, scored=False)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(screen(args.cache), indent=2, allow_nan=False) + "\n", encoding="utf-8")
