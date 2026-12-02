"""Discover and range-check four temporally eligible GRD visits per registered scene."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import shape


ROOT = Path(__file__).resolve().parent
STAC = "https://earth-search.aws.element84.com/v1"
ITEMS = STAC + "/collections/sentinel-1-grd/items/"
HOST = "sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"
CUTOFF = datetime(2020, 7, 19, tzinfo=timezone.utc)
COLLECTION = "sentinel-1-grd"
MIN_COVERAGE = 0.999
METADATA_LIMIT = 850000


def metadata(url, params=None):
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, params=params, stream=True, timeout=(6, 12)) as response:
            response.raise_for_status()
            raw = response.raw.read(METADATA_LIMIT + 1, decode_content=True)
    assert len(raw) <= METADATA_LIMIT
    return json.loads(raw)


def item_url(product):
    return ITEMS + product.rsplit("_", 1)[0]


def acquisition_time(product):
    return datetime.strptime(product.split("_")[4], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def range_check(url, expected_prefixes):
    with requests.Session() as session:
        session.trust_env = False
        options = {"Range": "bytes=0-15", "Accept-Encoding": "identity"}
        with session.get(url, headers=options, stream=True, timeout=(6, 12)) as response:
            response.raise_for_status()
            observed = response.headers.get("Content-Range", "")
            assert response.status_code == 206 and observed.startswith("bytes 0-15/"), url
            header = response.raw.read(16)
            assert len(header) == 16 and header.startswith(expected_prefixes), url
    return int(observed.rsplit("/", 1)[-1])


def object_url(candidate, polarization):
    value = urlsplit(candidate["assets"][polarization]["href"])
    assert value.scheme == "s3" and value.netloc == "sentinel-s1-l1c" and not value.query
    assert value.path.endswith(f"/measurement/iw-{polarization}.tiff")
    return "https://" + HOST + value.path


def assets_for(candidate, retained_fraction):
    asset = {"stac_item": ITEMS + candidate["id"], "scene_overlap_fraction": retained_fraction}
    for pol in ("vh", "vv"):
        measurement = object_url(candidate, pol)
        annotation = measurement.rsplit("/", 2)[0] + f"/annotation/iw-{pol}.xml"
        image_size = range_check(measurement, (b"II", b"MM"))
        xml_size = range_check(annotation, (b"<?xml", b"<product"))
        if pol == "vh":
            asset.update(product=measurement.split("/")[-3], measurement=measurement, annotation=annotation,
                         measurement_bytes=image_size, annotation_bytes=xml_size)
        else:
            asset.update(vv_measurement=measurement, vv_annotation=annotation,
                         vv_measurement_bytes=image_size, vv_annotation_bytes=xml_size)
    return asset


def visit(scene, product, footprint, cycles_before):
    time = acquisition_time(product) - timedelta(days=12 * cycles_before)
    absolute = scene["absolute_orbit"] - 175 * cycles_before
    day = time.date().isoformat()
    result = metadata(STAC + "/search", {
        "collections": COLLECTION, "limit": 100,
        "bbox": ",".join(map(str, footprint.bounds)),
        "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z",
    })
    assert result["numberMatched"] == len(result["features"]), day
    eligible = {}
    takes = set()
    platform = product.split("_", 1)[0]
    for feature in result["features"]:
        props = feature["properties"]
        if (not feature["id"].startswith(f"{platform}_IW_GRDH_1SDV_")
            or props.get("sat:absolute_orbit") != absolute
            or props.get("sat:relative_orbit") != scene["relative_orbit"]
            or props.get("sat:orbit_state") != scene["orientation"]
            or not {"vh", "vv"}.issubset(feature["assets"])):
            continue
        overlap = footprint.intersection(shape(feature["geometry"]))
        if overlap.is_empty or not overlap.area:
            continue
        takes.add(str(props["s1:datatake_id"]))
        eligible[feature["id"]] = feature, overlap
    assert len(takes) == 1 and eligible, (day, platform, absolute, takes)
    choices = []
    uncovered = footprint
    while uncovered.area / footprint.area > 1 - MIN_COVERAGE and eligible:
        best = min(eligible, key=lambda key: (-eligible[key][1].intersection(uncovered).area, key))
        candidate, coverage = eligible.pop(best)
        choices.append((candidate, round(coverage.area / footprint.area, 8)))
        uncovered = uncovered.difference(coverage)
    found_fraction = 1 - uncovered.area / footprint.area
    assert found_fraction >= MIN_COVERAGE, (day, found_fraction)
    return day.replace("-", ""), absolute, takes.pop(), round(found_fraction, 8), choices


def main():
    originals = json.loads((ROOT.parent / "west_grd_novelty" / "sources.json").read_text(encoding="utf-8"))
    cases = {}
    for day, scene in originals.items():
        product = scene["groups"][-1][0]["product"]
        item = metadata(item_url(product))
        begin = acquisition_time(product)
        start = (begin - CUTOFF) // timedelta(days=12) + 1
        cases[day] = (scene, product, shape(item["geometry"]), start)
    with ThreadPoolExecutor(max_workers=12) as workers:
        visits = {
            day: [workers.submit(visit, scene, product, footprint, cycle)
                  for cycle in range(start + 3, start - 1, -1)]
            for day, (scene, product, footprint, start) in cases.items()
        }
        all_assets = {}
        history = {}
        for day, pending in visits.items():
            entries = [future.result() for future in pending]
            assert len({entry[2] for entry in entries}) == 4
            history[day] = entries
            for *_, choices in entries:
                for candidate, fraction in choices:
                    if candidate["id"] not in all_assets:
                        all_assets[candidate["id"]] = workers.submit(assets_for, candidate, fraction)
        result = {}
        for day, entries in history.items():
            scene, product, _, _ = cases[day]
            groups = []
            for date, absolute, take, coverage, choices in entries:
                assets = []
                for candidate, fraction in choices:
                    asset = all_assets[candidate["id"]].result().copy()
                    asset["scene_overlap_fraction"] = fraction
                    assets.append(asset)
                groups.append({"date": date, "absolute_orbit": absolute, "datatake_id": take,
                               "catalogue_footprint_overlap_fraction": coverage, "assets": assets})
            result[day] = {"reference_stac_item": item_url(product), "relative_orbit": scene["relative_orbit"],
                           "orientation": scene["orientation"], "platform": product.split("_", 1)[0],
                           "history": groups}
    output = ROOT / "history_sources.json"
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved != result:
            raise ValueError("Live catalogue results differ from the existing history manifest")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    return result


if __name__ == "__main__":
    for reference_day, cases in main().items():
        print(reference_day, [(entry["date"], len(entry["assets"]),
                              entry["catalogue_footprint_overlap_fraction"]) for entry in cases["history"]])
