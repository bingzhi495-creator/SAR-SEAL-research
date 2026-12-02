"""Resolve anonymous Sentinel-1 GRD sources for the four development dates only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_seed_consensus"))
from early_reference import SCENE_FILES, inverse_utm, read

HOST = "sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"
QUERY = "https://earth-search.aws.element84.com/v1/search"
LATE = ("20200824", "20200910")


def verify_asset(product, measurement, annotation):
    m, a = urlparse(measurement), urlparse(annotation)
    for url in (m, a):
        assert url.scheme == "https" and url.netloc == HOST and not url.query
    assert m.path.endswith(f"/{product}/measurement/iw-vh.tiff")
    assert a.path.endswith(f"/{product}/annotation/iw-vh.xml")
    return dict(product=product, measurement=measurement, annotation=annotation)


def element_asset(candidate):
    key = candidate["assets"]["vh"]["href"]
    obj = urlparse(key)
    assert obj.scheme == "s3" and obj.netloc == "sentinel-s1-l1c" and obj.path.startswith("/GRD/")
    url = "https://" + HOST + obj.path
    return verify_asset(obj.path.split("/")[-3], url,
                        url.removesuffix("measurement/iw-vh.tiff") + "annotation/iw-vh.xml")


def when(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def current_early(data, project, day, registered):
    slc = read(project / SCENE_FILES[day])["product"].split("_")
    time = lambda i: datetime.strptime(slc[i], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    begin, end = time(5), time(6)
    orbit = int(slc[7])
    from source_candidates import candidates

    calls, zone, origin = candidates(data, project, day, "full")
    xy = origin + 20 * np.column_stack([calls[:, 2] + .5, -calls[:, 1] - .5])
    xy = np.array([xy.min(axis=0), xy.max(axis=0)])
    latlon = inverse_utm(xy, zone)
    lat0, lon0 = latlon.min(axis=0) - .07
    lat1, lon1 = latlon.max(axis=0) + .07
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    params = dict(collections="sentinel-1-grd", bbox=f"{lon0},{lat0},{lon1},{lat1}", limit=100,
                  datetime=iso(begin - timedelta(minutes=4)) + "/" + iso(end + timedelta(minutes=4)))
    response = requests.get(QUERY, params=params, timeout=35)
    response.raise_for_status()
    report = response.json()
    total = report.get("numberMatched", report.get("context", {}).get("matched"))
    if total is not None and total != len(report["features"]):
        raise ValueError(f"GRD catalogue search incomplete for {day}: {len(report['features'])}/{total}")
    options = []
    for feature in report["features"]:
        p = feature["properties"]
        if (not feature["id"].startswith(slc[0] + "_IW_GRDH_1SDV_") or "vh" not in feature["assets"]
                or p["sat:absolute_orbit"] != orbit or p["sat:relative_orbit"] != registered["relative_orbit"]
                or p["sat:orbit_state"] != registered["orientation"] or p["platform"] != registered["platform"]):
            continue
        t0, t1 = when(p["start_datetime"]), when(p["end_datetime"])
        overlap = (min(t1, end) - max(t0, begin)).total_seconds()
        if overlap > 0:
            options.append((overlap, feature["id"], feature))
    if not options:
        raise ValueError(f"No anonymous same-pass GRD VH for {day}")
    overlap, _, feature = max(options, key=lambda x: x[:2])
    return element_asset(feature), dict(zone=zone, absolute_orbit=orbit, overlap_seconds=overlap,
                                        relative_orbit=registered["relative_orbit"], orientation=registered["orientation"])


def early(data, project, day, registered):
    current, record = current_early(data, project, day, registered)
    groups = []
    for offset, group in zip((12, 24), registered["historical_passes"], strict=True):
        assert group["days_before"] == offset and record["absolute_orbit"] - group["absolute_orbit"] == 175 * offset // 12
        parts = [verify_asset(a["identifier"], a["vh_measurement"], a["vh_measurement"].removesuffix("measurement/iw-vh.tiff") + "annotation/iw-vh.xml")
                 for a in group["source_products"]]
        groups.append(parts)
    return dict(**record, groups=[*groups, [current]])


def late(archive, day):
    row = read(archive / f"inventory_{day}.json")
    current = row["current"]
    assert 32600 < row["epsg"] < 32700
    groups = []
    for offset, group in zip((12, 24), row["cycles"], strict=True):
        assert group["nominal_days_before"] == offset
        parts = group["parts"]
        for part in parts:
            assert (when(current["start"]).date() - when(part["start"]).date()).days == offset
            assert current["absolute_orbit"] - part["absolute_orbit"] == 175 * offset // 12
            assert all(part[key] == current[key] for key in ("relative_orbit", "orientation", "platform"))
        groups.append([verify_asset(a["product"], a["vh"], a["annotation"]) for a in parts])
    return dict(zone=row["epsg"] - 32600, absolute_orbit=current["absolute_orbit"],
                relative_orbit=current["relative_orbit"], orientation=current["orientation"],
                groups=[*groups, [verify_asset(current["product"], current["vh"], current["annotation"])]])


def run(data, project, archive, target):
    historical = read(project / "archive_background/inventory.json")
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {day: executor.submit(early, data, project, day, historical[day]) for day in SCENE_FILES}
        sources = {day: item.result() for day, item in futures.items()}
    sources.update({day: late(archive, day) for day in LATE})
    for day, v in sources.items():
        for lag, group in zip((12, 24, 0), v["groups"], strict=True):
            assert all(datetime.strptime(a["product"].split("_")[4][:8], "%Y%m%d").date()
                       == datetime.strptime(day, "%Y%m%d").date() - timedelta(days=lag) for a in group)
    target.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    run(args.data, args.project, args.archive, HERE / "sources.json")

