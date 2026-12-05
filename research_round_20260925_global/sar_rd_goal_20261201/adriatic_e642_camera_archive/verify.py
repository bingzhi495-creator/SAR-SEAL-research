"""Query the public metadata and current camera positive controls for Adriatic E642."""
import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin

import requests
from shapely.geometry import Point, Polygon

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
RAW = "S1A_IW_RAW__0SDV_20221006T051943_20221006T052016_045317_056AF5_E642-RAW"
SLC_BURSTS = "C2709161906-ASF"
ISPRA = "https://videomonitoraggio.isprambiente.it/"
CNR = "https://www.irbim.cnr.it/sitoss-dettagli/stazione-meteo-marina-senigallia/"
SGS = "https://iris.univpm.it/retrieve/e18b8790-f02d-d302-e053-1705fe0a27c8/Tesi_Perugini.pdf#page=47"
ARPAE = "https://www.arpae.it/it/arpae/amministrazione-trasparente/performance/relazione-performance-e-relazione-annuale-attivita-anno-2023-2.pdf#page=198"
SEARCH_BBOX = "13.16,43.66,13.28,43.78"


def initial_url(response):
    return (response.history[0] if response.history else response).request.url


def fetch(session, url, *, params=None, cap=230_000, prefix=False):
    headers = {"Range": "bytes=0-4095", "Accept-Encoding": "identity"} if prefix else {}
    with session.get(url, params=params, headers=headers, stream=True, timeout=(9, 14)) as response:
        body = bytearray()
        for chunk in response.iter_content(4096):
            body.extend(chunk)
            if prefix:
                break
            if len(body) > cap:
                raise ValueError("Response exceeds the registered byte cap")
        response.raise_for_status()
        return bytes(body), {
            "url": initial_url(response),
            "status": response.status_code,
            "bytes_read": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "content_type": response.headers.get("Content-Type"),
            "content_range": response.headers.get("Content-Range"),
        }


def instant(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def extent(item):
    return item["umm"]["TemporalExtent"]["RangeDateTime"]


def covers(item, point):
    shape = item["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    return any(
        Polygon([(p["Longitude"], p["Latitude"]) for p in ring["Boundary"]["Points"]]).covers(point)
        for ring in shape
    )


def check_geotiming(session, points):
    data, parent_receipt = fetch(session, CMR, params={"provider": "ASF", "granule_ur": RAW})
    parent, = json.loads(data)["items"]
    if parent["umm"]["GranuleUR"] != RAW:
        raise ValueError("Expected CMR scientific RAW, no sibling metadata substitution")
    timerange = extent(parent)
    start = instant(timerange["BeginningDateTime"])
    end = instant(timerange["EndingDateTime"])
    pad = timedelta(seconds=5)
    query = {
        "collection_concept_id": SLC_BURSTS,
        "temporal": f"{(start-pad).isoformat()},{(end+pad).isoformat()}",
        "bounding_box": SEARCH_BBOX,
        "page_size": 25,
    }
    data, group_receipt = fetch(session, CMR, params=query)
    items = json.loads(data)["items"]
    if len(items) >= 25:
        raise ValueError("Need CMR pagination")
    vh = [item for item in items if "_VH_" in item["umm"]["GranuleUR"]]
    hourly_end = start.replace(minute=10, second=0, microsecond=0)
    coverage = {}
    for name, point in points.items():
        matching = [item for item in vh if covers(item, point)]
        coverage[name] = {
            "in_parent": covers(parent, point),
            "vh_bursts_covering_station_point": [
                {"concept_id": item["meta"]["concept-id"], **extent(item)}
                for item in matching
            ],
        }
    return {
        "scientific_parent": parent["meta"]["concept-id"],
        "parent_window": timerange,
        "parent_receipt": parent_receipt,
        "camera_area_bbox_wgs84": SEARCH_BBOX,
        "focused_catalogue_total": len(items),
        "focused_catalogue_vh_count": len(vh),
        "measured_station_points_only": coverage,
        "focused_catalogue_receipt": group_receipt,
        "known_sgs_acquisition_schedule": {
            "documentation": SGS,
            "published_daylight_full_frame_duration_mins": 10,
            "relative_to_top_of_hour": "first ten minutes",
            "published_shore_distance_limit_m": 700,
            "circle_upper_bound_km2_for_documented_distance_only": round(math.pi * 0.7**2, 6),
            "gap_from_nominal_end_of_recording_to_parent_start_seconds": (start-hourly_end).total_seconds(),
            "target_day_configuration_or_frames_independently_verified": False,
        },
    }


def check_cameras(session):
    page, station_receipt = fetch(session, ISPRA + "senigallia.html")
    text = page.decode("utf-8", errors="replace")
    point = re.search(r"marker=(\d+\.\d+),(\d+\.\d+)", text)
    latest = re.search(r"Ultima immagine - (\d{4}-\d{2}-\d{2} ore \d{2}:\d{2})", text)
    video = re.search(r'<source src="([^"]+ultimi7giorni.mp4)"', text)
    image = re.search(r'<img id="senigallia01_img" src="([^"]+)"', text)
    if not all((point, latest, video, image)):
        raise ValueError("Publisher's station page changed")
    archive, archive_receipt = fetch(session, ISPRA + "analysis_results/?C=N;O=A")
    names = re.findall(rb'href="(senigallia[^"\s<>]+)"', archive)
    dates = sorted({match.decode() for name in names for match in re.findall(rb"(?<!\d)20\d{6}(?!\d)", name)})
    jpg, jpg_receipt = fetch(session, urljoin(ISPRA, image[1]), prefix=True)
    mp4, mp4_receipt = fetch(session, urljoin(ISPRA, video[1]), prefix=True)
    if jpg_receipt["status"] != 206 or not jpg.startswith(b"\xff\xd8\xff"):
        raise ValueError("Expected an anonymously readable current camera JPEG")
    if mp4_receipt["status"] != 206 or mp4[4:8] != b"ftyp":
        raise ValueError("Expected an anonymously readable recent camera MP4")
    cnr, cnr_receipt = fetch(session, CNR)
    cnr_last = re.search(rb'data-rmm-webcam="([^"]+/SNGVideo_last\.mp4)"', cnr)
    if not cnr_last:
        raise ValueError("Publisher's IRBIM camera page changed")
    positions = {
        "ISPRA_Senigallia_shore_station": Point(float(point[2]), float(point[1])),
        "IRBIM_Senigallia_surface_platform": Point(13 + 12.5/60, 43 + 45.3/60),
    }
    return positions, {
        "ISPRA_station_page": station_receipt,
        "ISPRA_latest_displayed_time": latest[1],
        "ISPRA_latest_JPEG_control_first_4096": jpg_receipt,
        "ISPRA_last_7_days_MP4_control_first_4096": mp4_receipt,
        "ISPRA_public_derived_output_directory": archive_receipt,
        "ISPRA_senigallia_links_in_directory": len(names),
        "ISPRA_senigallia_dates_in_link_names": dates,
        "ISPRA_target_day_link_count": sum(b"20221006" in name for name in names),
        "IRBIM_station_page": cnr_receipt,
        "IRBIM_last_only_published_webcam_href": cnr_last[1].decode(),
        "ARPAE_installation_2023_report": ARPAE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with requests.Session() as session:
        points, sources = check_cameras(session)
        geometry = check_geotiming(session, points)
    result = {
        "scope": "historical access and nominal space/time screening, no frame archive or echo outside scope",
        "radar_geometry": geometry,
        "public_source_checks": sources,
        "independent_scene_overlap_km2_admitted": 0,
        "independent_vessel_labels_admitted": 0,
        "detector_score_computed": False,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
