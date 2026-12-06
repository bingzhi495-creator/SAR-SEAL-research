"""Screen public Danish HiDef camera clocks against same-day Sentinel-1 IW RAW intervals."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote
from xml.etree import ElementTree

import openpyxl
import requests


BASE = "https://stdpozpublicexportprd.blob.core.windows.net/"
SITES = {
    "kattegat-2": ("Kattegat II/1200 Environmental assessments and permits/", (1212, 1213), "KAT", 72),
    "kriegers-flak-2": ("Kriegers Flak II/3200 Environmental assessments and permits/", (3212, 3213), "KF2", 71),
    "hesseloe": ("Hesselø_South/2200 Environmental assessments and permits/", (2211, 2212), "HES", 72),
}
GPS_TIME = re.compile(r",\s*([A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d\d:\d\d:\d\d)\.\d+")
CAMERA_TIME = re.compile(r",\s*([A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d\d:\d\d:\d\d)\s+(\d{4})\.\d+")
NAME_TIME = re.compile(r"(?:^|/)(\d\d)-(\d\d)-(\d\d)\.\d{3}\.seq$")
S1_TIME = re.compile(r"(\d{8}T\d{6})_(\d{8}T\d{6})")
COUNT_LIMIT = 2000
READ_WINDOW = 4096
NMEA_WINDOW = 72_000
DAY_PADDING = 7200


def get(url, cap, params=None, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        headers["Range"] = byte_range
    for direct in (True, True, False):
        try:
            with requests.Session() as session:
                session.trust_env = not direct
                with session.get(url, params=params, stream=True, headers=headers,
                                 auth=lambda request: request, timeout=(6, 16)) as r:
                    r.raise_for_status()
                    if byte_range is not None and r.status_code != 206:
                        raise ValueError("Public object did not honor a byte-range request")
                    body = r.raw.read(cap + 1, decode_content=True)
                    if len(body) > cap:
                        raise ValueError("Exceeded bounded anonymous public transfer")
                    receipt = dict(url=r.url, status=r.status_code, bytes=len(body), sha256=sha256(body).hexdigest())
                    if byte_range is not None:
                        receipt.update(requested_range=byte_range, content_range=r.headers.get("Content-Range"))
                    return body, receipt
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if not direct:
                raise


def list_day(site, prefix):
    body, receipt = get(BASE + site, 1_500_000,
                        {"restype": "container", "comp": "list", "prefix": prefix, "maxresults": COUNT_LIMIT})
    xml = ElementTree.fromstring(body)
    if xml.findtext("NextMarker"):
        raise ValueError("Public catalogue exceeded bounded listing")
    rows = {node.findtext("Name"): int(node.findtext("Properties/Content-Length"))
            for node in xml.findall("./Blobs/Blob")}
    return rows, receipt


def fragments(site, path, byte_count, window=READ_WINDOW):
    url = BASE + site + "/" + quote(path)
    if byte_count <= 2 * window:
        data, receipt = get(url, byte_count)
        if len(data) != byte_count:
            raise ValueError("Anonymous object length disagrees with the catalogue")
        return [data], [receipt]
    data = []
    receipts = []
    for start, stop in ((0, window - 1), (byte_count - window, byte_count - 1)):
        payload, receipt = get(url, window, byte_range=f"bytes={start}-{stop}")
        if len(payload) != window or receipt["content_range"] != f"bytes {start}-{stop}/{byte_count}":
            raise ValueError("Public server returned an unexpected byte range")
        data.append(payload)
        receipts.append(receipt)
    return data, receipts


def survey_clock(site, path, byte_count, day):
    if byte_count > 100_000:
        raise ValueError("Survey clock workbook exceeds bounded size")
    body, receipt = get(BASE + site + "/" + quote(path), byte_count)
    workbook = openpyxl.load_workbook(BytesIO(body), data_only=True, read_only=True)
    try:
        approval = workbook["Flight Approval"]
        when = approval["C9"].value
        if isinstance(when, datetime) and when.date().isoformat() != day:
            return dict(survey_date=when.date().isoformat(), included=False, evidence=receipt)
        labels = tuple(approval[cell].value for cell in ("B35", "B36", "B37", "B38"))
        if labels != ("Take-off", "On-survey", "Off-survey", "Landing"):
            raise ValueError("Unexpected survey workbook labels")
        cover = [approval[cell].value for cell in ("C35", "C36", "C37", "C38")]
        if not all(isinstance(value, time) for value in cover) or cover != sorted(cover):
            raise ValueError("Missing or unordered technical flight time fields")
        technical_times = [value.isoformat() for value in cover]
        return dict(survey_date=day, included=True, takeoff=technical_times[0], on_survey=technical_times[1],
                    off_survey=technical_times[2], landing=technical_times[3], evidence=receipt)
    finally:
        workbook.close()


@lru_cache(maxsize=100_000)
def human_time(year, stamp):
    return datetime.strptime(f"{year} {stamp}", "%Y %a %b %d %H:%M:%S")


def camera_clock(site, path, byte_count, day):
    pieces, receipts = fragments(site, path, byte_count)
    regex = GPS_TIME if path.endswith("_gps.txt") else CAMERA_TIME
    times = []
    for index, piece in enumerate(pieces):
        lines = piece.decode("ascii", errors="ignore").splitlines()
        if len(pieces) == 2:
            lines = lines[:-1] if index == 0 else lines[1:]
        for line in lines:
            match = regex.search(line)
            if match:
                if path.endswith(".csv") and match[2] != day[:4]:
                    continue
                times.append(human_time(day[:4], match[1]))
    hours = [value for value in times if value.date().isoformat() == day]
    return dict(source="aircraft_gps" if regex is GPS_TIME else "camera_frame_clock", evidence=receipts,
                format_matching_rows=len(times), matching_survey_date_rows=len(hours),
                first=min(hours).isoformat() if hours else None, last=max(hours).isoformat() if hours else None)


def nmea_clock(site, path, size, day, window=NMEA_WINDOW):
    pieces, evidence = fragments(site, path, size, window=window)
    timestamps = []
    for index, piece in enumerate(pieces):
        lines = piece.splitlines()
        if len(pieces) == 2:
            lines = lines[:-1] if index == 0 else lines[1:]
        for line in lines:
            match = re.search(rb"\$[A-Z]{2}RMC,([^*]+)\*([0-9A-Fa-f]{2})", line)
            if match is None:
                continue
            crc = 0
            for char in match[0][1:match[0].find(b"*")]:
                crc ^= char
            if crc != int(match[2], 16):
                continue
            fields = match[1].split(b",")
            if len(fields) >= 9 and fields[1] == b"A" and len(fields[8]) == 6 and fields[0][:6].isdigit():
                value = datetime.strptime((fields[8] + fields[0][:6]).decode("ascii"), "%d%m%y%H%M%S")
                if value.date().isoformat() == day:
                    timestamps.append(value)
    return dict(evidence=evidence, accepted_utc_rows=len(timestamps), first_utc=min(timestamps).isoformat() if timestamps else None,
                last_utc=max(timestamps).isoformat() if timestamps else None,
                all_rows_in_time_order=timestamps == sorted(timestamps), full_logger_bytes_read=len(pieces) == 1)


def select_ranges(rows, coverage_prefix):
    # Choose the earliest and latest sequence-start file from each numbered camera in each sortie.
    paths_by_cam = {}
    gps = csv = sequences = 0
    for path in rows:
        match = NAME_TIME.search(path)
        if match is None or not path.startswith(coverage_prefix):
            continue
        directory = PurePosixPath(path).parent
        if not re.fullmatch(r"Cam[1-4]", directory.name, re.IGNORECASE):
            continue
        sequences += 1
        gps_path = path.removesuffix(".seq") + "_gps.txt"
        csv_path = path.removesuffix(".seq") + ".csv"
        gps += int(gps_path in rows)
        csv += int(csv_path in rows)
        available = [item for item in (gps_path, csv_path) if item in rows and rows[item] > 0]
        if available:
            paths_by_cam.setdefault(directory, []).append((tuple(int(val) for val in match.groups()), available))
    selected = set()
    for items in paths_by_cam.values():
        ordered = sorted(items)
        selected.update(ordered[0][1])
        selected.update(ordered[-1][1])
    return sorted(selected), dict(camera_sequences=sequences, paired_gps= gps, paired_camera_csv=csv,
                                  camera_directories_with_timed_sequences=len(paths_by_cam))


def second_gap(t0, t1, start, end, pad=0):
    allowance = timedelta(seconds=pad)
    return max(timedelta(), t0 - end - allowance, start - t1 - allowance).total_seconds()


def check_day(job):
    area, day, names = job
    year = int(day[:4]) - 2022
    site = "kriegers-flak-2" if area == "Kriegers Flak II" else ("kattegat-2" if year == 1 else "hesseloe")
    root, ids, key, zone = SITES[site]
    das = f"IDW_BBM_WSP_WPB_{key}_DAS"
    prefix = root + f"{ids[year - 1]} Birds (Year {year})/{das}/{das}_RAW/Zone{zone}_M{day[5:7]}"
    rows, source = list_day(site, prefix)
    sheets = [(path, size) for path, size in rows.items() if path.endswith("Survey Log.xlsx")]
    if not sheets:
        raise ValueError(f"No official technical flight workbook on {day}")
    selected = []
    counters = Counter()
    nmea = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        workbooks = list(workers.map(lambda job: survey_clock(site, *job, day), sheets))
        active = [(path, result) for (path, _), result in zip(sheets, workbooks) if result["included"]]
        if not active:
            raise ValueError(f"No matching actual survey clock on {day}")
        for path, info in active:
            section = str(PurePosixPath(path).parent) + "/"
            files, counts = select_ranges(rows, section)
            selected.extend(files)
            counters.update(counts)
            logger = section + "GPS-Log.log"
            if logger in rows:
                nmea.append(workers.submit(nmea_clock, site, logger, rows[logger], day))
        if len(selected) > 36:
            raise ValueError("Candidate camera range request limit exceeded")
        endpoints = list(workers.map(lambda path: camera_clock(site, path, rows[path], day), selected))
        nmea = [future.result() for future in nmea]
    day_clock = datetime.fromisoformat(day)
    active_times = [item for _, item in active]
    survey_start = day_clock.replace(hour=0, minute=0) + timedelta(seconds=time_seconds(min(x["on_survey"] for x in active_times)))
    survey_stop = day_clock + timedelta(seconds=time_seconds(max(x["off_survey"] for x in active_times)))
    takeoff = day_clock + timedelta(seconds=time_seconds(min(x["takeoff"] for x in active_times)))
    landing = day_clock + timedelta(seconds=time_seconds(max(x["landing"] for x in active_times)))
    camera_start = [datetime.fromisoformat(x["first"]) for x in endpoints if x["first"]]
    camera_stop = [datetime.fromisoformat(x["last"]) for x in endpoints if x["last"]]
    nmea_start = [datetime.fromisoformat(x["first_utc"]) for x in nmea if x["first_utc"]]
    nmea_stop = [datetime.fromisoformat(x["last_utc"]) for x in nmea if x["last_utc"]]
    if not camera_start:
        raise ValueError(f"No timestamp from matched public camera sidecars on {day}")
    padded_lower, padded_upper = min([survey_start] + camera_start), max([survey_stop] + camera_stop)
    comparisons = []
    for name in names:
        raw_start, raw_stop = [datetime.strptime(value, "%Y%m%dT%H%M%S") for value in S1_TIME.search(name).groups()]
        raw_pair = (raw_start, raw_stop)
        comparisons.append(dict(name=name, utc_start=raw_start.isoformat(), utc_stop=raw_stop.isoformat(),
            camera_or_survey_plus_minus_two_hours_gap_s=second_gap(*raw_pair, padded_lower, padded_upper, DAY_PADDING),
            camera_or_survey_as_printed_gap_s=second_gap(*raw_pair, padded_lower, padded_upper),
            survey_log_on_off_as_printed_gap_s=second_gap(*raw_pair, survey_start, survey_stop),
            aircraft_gnss_sampled_utc_extent_gap_s=second_gap(*raw_pair, min(nmea_start), max(nmea_stop)) if nmea_start else None,
            entire_flight_as_printed_gap_s=second_gap(*raw_pair, takeoff, landing)))
    return dict(day=day, area=area, portal_container=site, listing=source, camera_inventory=dict(counters),
                technical_flight_logs=workbooks, camera_sample_endpoints=endpoints, gnss_utc_endpoints=nmea,
                camera_or_survey_bounds_as_printed=[padded_lower.isoformat(), padded_upper.isoformat()],
                sar=comparisons)


def time_seconds(label):
    value = time.fromisoformat(label)
    return value.hour * 3600 + value.minute * 60 + value.second


def run(prev):
    items = prev["official_raw_metadata"]
    jobs = []
    for item in items:
        names = sorted({row["name"] for provider in item["results"] for row in provider["matches"]})
        if item["area"] != "Bornholm Energy Island" and names:
            jobs.append((item["area"], item["day"], names))
    if len(jobs) != 9 or sum(len(names) for _, _, names in jobs) != 17:
        raise ValueError("Unexpected or incomplete previously verified Sentinel catalogue")
    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(check_day, jobs))
    return dict(schema=1, acquisition_threshold_s=180, padding_when_camera_utc_unknown_s=DAY_PADDING,
                results=results, movie_bytes_read=0, ais_bytes_read=0, raw_iq_bytes_read=0, scoreable_new_field_count=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior_catalogue", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(json.loads(args.prior_catalogue.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in result["results"]:
        print(item["day"], item["camera_or_survey_bounds_as_printed"],
              item["camera_inventory"], [min((row[key] for row in item["sar"] if row[key] is not None), default=None)
                     for key in ("camera_or_survey_plus_minus_two_hours_gap_s", "camera_or_survey_as_printed_gap_s",
                                 "aircraft_gnss_sampled_utc_extent_gap_s")])
