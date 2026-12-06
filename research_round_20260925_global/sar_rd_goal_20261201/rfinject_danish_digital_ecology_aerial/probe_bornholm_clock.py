"""Verify the public camera-associated Bornholm airplane clock without reading movies or object logs."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote
from xml.etree import ElementTree

from probe import S1_TIME, fetch


AZURE = "https://stdpozpublicexportprd.blob.core.windows.net/energio-bornholm"
PREFIX = "3209 Birds/ENOE_WSP_WPG_DAS/ENOE_WSP_WPG_DAS_RAW/"
ROW_CLOCK = re.compile(r",\s*([A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d\d:\d\d:\d\d)\.\d+")
MAX_FILES = 180
MAX_TOTAL_GPS_BYTES = 70_000_000


def azure_list(prefix, delimiter=None):
    params = {"restype": "container", "comp": "list", "prefix": prefix, "maxresults": 500}
    if delimiter:
        params["delimiter"] = delimiter
    body, receipt = fetch(AZURE, 390_000, params)
    xml = ElementTree.fromstring(body)
    if xml.findtext("NextMarker"):
        raise ValueError("Anonymous listing hit the bounded page limit")
    folders = [item.findtext("Name") for item in xml.findall("./Blobs/BlobPrefix")]
    objects = {item.findtext("Name"): int(item.findtext("Properties/Content-Length"))
               for item in xml.findall("./Blobs/Blob")}
    return folders, objects, receipt


def relevant_logger(path):
    # The aircraft GPS sidecar is paired to the survey camera's .seq name.
    # Standalone AIS, generic system logs and unrelated objects are excluded.
    return path.endswith("_gps.txt") and not any(folder.casefold() == "snap" for folder in PurePosixPath(path).parts)


def file_clock(job):
    day, path, size = job
    body, receipt = fetch(AZURE + "/" + quote(path), size)
    if len(body) != size:
        raise ValueError("Anonymous list and aircraft sidecar lengths differ")
    last_date = datetime.fromisoformat(day).date()
    text = body.decode("utf-8-sig")
    rows = [line for line in text.splitlines() if line.strip()]
    timestamps = []
    for line in rows:
        match = ROW_CLOCK.search(line)
        if match is None:
            if line.lstrip().startswith("#"):
                continue
            raise ValueError(f"Unrecognized aircraft time row in {PurePosixPath(path).name}")
        ts = datetime.strptime(f"{last_date.year} {match[1]}", "%Y %a %b %d %H:%M:%S")
        if ts.date() != last_date:
            raise ValueError(f"Aircraft time row falls outside the survey date in {PurePosixPath(path).name}")
        timestamps.append(ts)
    if not timestamps or timestamps != sorted(timestamps):
        raise ValueError(f"Aircraft time records are unavailable or not monotone in {PurePosixPath(path).name}")
    return day, timestamps[0], timestamps[-1], len(timestamps), receipt


def interval_distance(start_a, end_a, start_b, end_b):
    return int(max(timedelta(), start_b - end_a, start_a - end_b).total_seconds())


def parse_sar_time(name):
    match = S1_TIME.search(name)
    return tuple(datetime.strptime(token, "%Y%m%dT%H%M%S") for token in match.groups())


def run(screen):
    region = "Bornholm Energy Island"
    dates = next(report["date_strings"] for report in screen["reports"] if report["area"] == region)
    folders, _, listing = azure_list(PREFIX, "/")
    if {path.removeprefix(PREFIX).strip("/") for path in folders} != {day.replace("-", "") for day in dates}:
        raise ValueError("Public Bornholm listing and the official report are out of agreement")
    candidates = {event["day"]: sorted({row["name"] for provider in event["results"] for row in provider["matches"]})
                  for event in screen["official_raw_metadata"] if event["area"] == region}
    candidates = {day: names for day, names in candidates.items() if names}

    with ThreadPoolExecutor(max_workers=5) as workers:
        prefixes = [PREFIX + day.replace("-", "") + "/" for day in candidates]
        listings = list(workers.map(azure_list, prefixes))
    jobs = []
    results = {}
    for day, (folders, blobs, request) in zip(candidates, listings):
        suffix_counts = Counter(PurePosixPath(path).suffix.lower() for path in blobs)
        sidecars = {path: size for path, size in blobs.items()
                    if relevant_logger(path) and path.removesuffix("_gps.txt") + ".seq" in blobs}
        if not sidecars or ".seq" not in suffix_counts or folders:
            raise ValueError("Expected a complete staged camera list and aircraft GPS pairs")
        jobs.extend((day, path, size) for path, size in sidecars.items())
        results[day] = dict(files=len(blobs), extension_counts=dict(suffix_counts),
                            camera_sequences_with_gps=len(sidecars),
                            largest_video_bytes=max(size for path, size in blobs.items() if path.endswith(".seq")),
                            catalogue_request=request)
    if len(jobs) > MAX_FILES or sum(size for _, _, size in jobs) > MAX_TOTAL_GPS_BYTES:
        raise ValueError("Exceeded bounded aircraft GPS sampling")
    with ThreadPoolExecutor(max_workers=10) as workers:
        clocks = list(workers.map(file_clock, jobs))
    for day, names in candidates.items():
        actual = [(start, stop, rows, request) for observed, start, stop, rows, request in clocks if observed == day]
        min_start = min(start for start, _, _, _ in actual)
        max_stop = max(stop for _, stop, _, _ in actual)
        pairs = []
        for name in names:
            start, stop = parse_sar_time(name)
            separation = interval_distance(start, stop, min_start, max_stop)
            allowed_clock_delta = timedelta(hours=2)
            conservative_gap = interval_distance(start, stop, min_start - allowed_clock_delta,
                                                 max_stop + allowed_clock_delta)
            pairs.append(dict(name=name, utc_start=start.isoformat(), utc_stop=stop.isoformat(),
                              gap_as_printed_seconds=separation, gap_even_if_clock_shifted_two_hours_seconds=conservative_gap))
        results[day].update(earliest_logged_camera_associated_time=min_start.isoformat(),
                            latest_logged_camera_associated_time=max_stop.isoformat(),
                            elapsed_text_clock_source="Azure per-camera aircraft GPS sidecars", camera_files=len(actual),
                            camera_gps_row_count=sum(rows for _, _, rows, _ in actual),
                            gps_receipts=[request for _, _, _, request in actual], sar=pairs)
    return dict(schema=1, folder_readout=listing, bornholm_dated_camera_folders=len(dates),
                camera_sar_date_candidates=results, sidecar_bytes=sum(size for _, _, size in jobs),
                total_paired_sidecars=len(jobs), aircraft_position_rows_released=0, movie_bytes_read=0,
                ais_bytes_read=0, official_native_payload_downloaded=False,
                zero_within_plus_minus_180_s=all(item["gap_even_if_clock_shifted_two_hours_seconds"] > 180
                     for result in results.values() for item in result["sar"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = run(json.loads(args.screen.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({day: {"files": info["camera_files"], "rows": info["camera_gps_row_count"],
                            "nearest_gap_seconds": min(row["gap_even_if_clock_shifted_two_hours_seconds"]
                                                       for row in info["sar"]),
                            "earliest": info["earliest_logged_camera_associated_time"],
                            "latest": info["latest_logged_camera_associated_time"]}
                      for day, info in data["camera_sar_date_candidates"].items()}, ensure_ascii=False))
