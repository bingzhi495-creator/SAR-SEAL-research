"""Recover the August 26 typed-AIS reference for two preselected civil scenes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from hashlib import sha256
from pathlib import Path
import struct
import sys
from threading import Lock
from time import monotonic
import zlib

import pandas as pd
import pyarrow.parquet as parquet
import requests
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREVIOUS = PUBLIC / "charleston_capella_august_admission"
sys.path.insert(0, str(PREVIOUS))
DAYS = {"2024-08-26": (202452879, 1453729, 1871965, "62fe9f8e")}

DAY = "2024-08-26"
ARCHIVE = "https://zenodo.org/records/22169952/files/national_port_ais_2024.zip"
ARCHIVE_SIZE = 521436964
MEMBER = "year=2024/month=08/pings_2024-08-26.parquet"
ORIGINAL_RECEIPT = PUBLIC / "capella_august_cross_port_intake/intake.json"
RANGE_BYTES = 65_536
CAP = 1_454_000
MATCHED_KEYS = ("etag", "pvp_utc", "phase_metadata_bytes", "modeled_water_centers",
                "modeled_water_area_km2", "modeled_max_hann_fwhm_m",
                "planned_exact_offsets_sha256", "planned_range_count",
                "planned_range_bytes_each", "official_cphd_total_bytes")


def recover_day():
    loc, packed, plain, crc = DAYS[DAY]
    comparison = next(x for x in json.loads(ORIGINAL_RECEIPT.read_bytes())["ais_member_receipts"]
                      if x["day"] == DAY)
    expected = comparison["exact_member"]
    if expected[1] - expected[0] + 1 != packed or comparison["crc"] != crc:
        raise ValueError("The two preregistered archive references disagree")
    stats = dict(archive=ARCHIVE, day=DAY, member=MEMBER, body_cap_bytes=CAP,
                 exact_body_bytes=0, requests=0, complete_ranges=0, status="not_verified")
    guard = Lock()
    start = monotonic()
    deadline = start + 95

    def exact(first, stop):
        buf = bytearray()
        with requests.Session() as session:
            session.trust_env = False
            for _ in range(2):
                if monotonic() >= deadline:
                    break
                requested = f"{first + len(buf)}-{stop}"
                with guard:
                    stats["requests"] += 1
                try:
                    with session.get(ARCHIVE, params={"download": 1, "verified_segment": requested},
                                     headers={"Range": "bytes=" + requested, "Accept-Encoding": "identity"},
                                     stream=True, timeout=(5, 9), allow_redirects=False) as response:
                        if (response.status_code != 206 or response.headers.get("Content-Range")
                                != f"bytes {requested}/{ARCHIVE_SIZE}"):
                            continue
                        for chunk in response.iter_content(4096):
                            with guard:
                                stats["exact_body_bytes"] += len(chunk)
                                if stats["exact_body_bytes"] > CAP or len(buf) + len(chunk) > stop - first + 1:
                                    raise ValueError("Unexpected range or total body length")
                            buf.extend(chunk)
                            if len(buf) == stop - first + 1 or monotonic() >= deadline:
                                break
                except requests.RequestException:
                    continue
                if len(buf) == stop - first + 1:
                    with guard:
                        stats["complete_ranges"] += 1
                    return bytes(buf)
        raise TimeoutError(f"exact declared span received {len(buf)}/{stop - first + 1} bytes")

    try:
        header = exact(loc, loc + 72)
        if header[:4] != b"PK\x03\x04" or struct.unpack_from("<H", header, 8)[0] != 8:
            raise ValueError("Unexpected archive member header")
        name_size, extra_size = struct.unpack_from("<2H", header, 26)
        data_start = loc + 30 + name_size + extra_size
        if header[30:30 + name_size].decode() != MEMBER or data_start != expected[0]:
            raise ValueError("Unexpected archive member identity or offset")
        spans = [(k, min(k + RANGE_BYTES - 1, expected[1]))
                 for k in range(data_start, expected[1] + 1, RANGE_BYTES)]
        with ThreadPoolExecutor(6) as pool:
            payload = b"".join(pool.map(lambda span: exact(*span), spans))
        blob = zlib.decompress(payload, -15)
        if len(blob) != plain or zlib.crc32(blob) != int(crc, 16):
            raise ValueError("Complete member failed its pre-existing size or CRC")
        fields = ("mmsi", "timestamp", "lon", "lat", "vessel_type", "sog", "source_file")
        frame = parquet.ParquetFile(BytesIO(blob)).read(columns=fields).to_pandas()
        if len(frame) != comparison["day_rows"] or set(frame["source_file"]) != {"ais-2024-08-26.csv.zst"}:
            raise ValueError("Parquet count or source does not reproduce")
        stats.update(status="complete_crc_verified", crc=crc, rows=len(frame),
                     range_requested=expected, decoded_bytes=len(blob))
        return frame, stats
    except (TimeoutError, ValueError, zlib.error) as error:
        stats.update(terminal=type(error).__name__, detail=str(error)[:140])
        return None, stats
    finally:
        stats["elapsed_seconds"] = round(monotonic() - start, 3)


def broad_scope(past, frame):
    with requests.Session() as session:
        session.trust_env = False
        def stac(url):
            with session.get(url, stream=True, timeout=(6, 15), allow_redirects=False,
                             headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                data = response.raw.read(28001)
            if len(data) > 28000:
                raise ValueError("Unexpected public STAC response size")
            return json.loads(data), len(data)
        (cphd, cp_bytes), (gec, gec_bytes) = stac(past["stac"]), stac(past["gec_stac"])
    if cphd["properties"]["capella:collect_id"] != gec["properties"]["capella:collect_id"]:
        raise ValueError("Mismatched published collect identities")
    footprint = shape(cphd["geometry"]).intersection(shape(gec["geometry"]))
    if footprint.is_empty or not footprint.is_valid:
        raise ValueError("Invalid common STAC geometry")
    west, south, east, north = footprint.bounds
    pad = .018
    center = pd.Timestamp(past["pvp_utc"][1])
    window = pd.Timedelta(seconds=180)
    stamps = pd.to_datetime(frame.timestamp, utc=True)
    use = (stamps.between(center - window, center + window)
           & frame.lon.between(west - pad, east + pad)
           & frame.lat.between(south - pad, north + pad))

    selected = frame.loc[use, ["mmsi", "vessel_type", "lon", "lat"]].assign(stamp=stamps[use])
    direct, nearest, tight_bracket, broad_bracket = set(), set(), set(), set()
    conflicts = stable = 0
    tx_start, _, tx_end = map(pd.Timestamp, past["pvp_utc"])
    for ship, pings in selected.dropna(subset=["mmsi", "vessel_type"]).groupby("mmsi"):
        types = pings.vessel_type.astype(int)
        if not types.between(70, 89).all() or (types // 10).nunique() != 1:
            conflicts += 1
            continue
        if pings.drop_duplicates(["stamp", "lon", "lat"]).stamp.duplicated().any():
            conflicts += 1
            continue
        stable += 1
        for stamp, lon, lat in pings[["stamp", "lon", "lat"]].itertuples(index=False, name=None):
            if footprint.covers(Point(lon, lat)):
                if tx_start <= stamp <= tx_end:
                    direct.add(ship)
                if abs((stamp - center).value) <= 30_000_000_000:
                    nearest.add(ship)
        before = pings.stamp[pings.stamp < center].max()
        after = pings.stamp[pings.stamp > center].min()
        if pd.notna(before) and pd.notna(after):
            distance_s = max((center - before).value, (after - center).value) / 1e9
            if distance_s <= 60:
                tight_bracket.add(ship)
            if distance_s <= 120:
                broad_bracket.add(ship)
    return dict(expanded_scope_rows=int(use.sum()), public_stac_bytes=cp_bytes + gec_bytes,
                window_seconds_before_and_after=180, footprint_bbox_padding_degrees=pad,
                stable_typed_broadcast_groups=stable, conflict_excluded=conflicts,
                direct_inside_common_stac=len(direct), nearest_30s_inside_common_stac=len(nearest),
                bracket_60s_temporal_ceiling=len(tight_bracket),
                bracket_120s_temporal_ceiling=len(broad_bracket),
                tight_common_water_ceiling_ignoring_bracket_geometry_and_motion=len(direct | nearest | tight_bracket))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(rebuild_common_water):
    parent_path = PREVIOUS / "admission.json"
    parent = json.loads(parent_path.read_bytes())
    cases = [r for r in parent["case_results"] if r["pvp_utc"][1].startswith(DAY)]
    if len(cases) != 2:
        raise ValueError("The declared four-scene admission did not retain both Aug26 cases")
    frame, ais_receipt = recover_day()
    records = [{key: case[key] for key in ("stem", "stac", "gec_stac", *MATCHED_KEYS)} for case in cases]
    if frame is not None:
        for past, record in zip(cases, records, strict=True):
            try:
                scope = broad_scope(past, frame)
            except (requests.RequestException, ValueError) as error:
                record["terminal"] = type(error).__name__
                continue
            record["broad_scope"] = scope
            if scope["expanded_scope_rows"] == 0:
                record["coverage"] = dict(distinct_tight_common_water=0,
                                         distinct_any_common_water=0, local_source_rows=0)
                record["meets_predeclared_signal_intake"] = False
                record["proof"] = "The crop upstream of all station categories has zero rows."
        if rebuild_common_water and any(r.get("broad_scope", {}).get("expanded_scope_rows", 0) for r in records):
            from admit import capella, intake_case, usgs_water
            capella.CENSUS["Charleston"] = 32617
            with ThreadPoolExecutor(4) as pool:
                ais = pool.submit(lambda: (frame, ais_receipt))
                shore = pool.submit(usgs_water)
                copied = [pool.submit(intake_case, r["port"], r["stem"], shore, ais) for r in cases]
                for past, task, record in zip(cases, copied, records, strict=True):
                    state, _, _, _, _ = task.result()
                    if "terminal" in state:
                        record["terminal"] = state["terminal"]
                        continue
                    if not all(state[key] == past[key] for key in MATCHED_KEYS):
                        raise ValueError("Public Capella model differs from prior admission")
                    record["prior_scene_and_geometry_exact"] = True
                    if "USGS_counts" in state:
                        coverage = state["USGS_counts"]
                        if coverage["local_source_rows"] != record["broad_scope"]["expanded_scope_rows"]:
                            raise ValueError("Projected and broad-scope source row counts disagree")
                        record["coverage"] = coverage
                        record["meets_predeclared_signal_intake"] = (
                            coverage["distinct_tight_common_water"] >= 4
                            and state["modeled_max_hann_fwhm_m"] <= 24
                        )
    out = dict(source_receipt_sha256=digest(ORIGINAL_RECEIPT),
               prior_charleston_receipt_sha256=digest(parent_path),
               ais=ais_receipt, case_results=records, waveform_bytes=0,
               formal_confirmation_scored=False, tracks_saved=False)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "result.json")
    parser.add_argument("--rebuild-common-water", action="store_true")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as output:
        json.dump(run(args.rebuild_common_water), output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")

