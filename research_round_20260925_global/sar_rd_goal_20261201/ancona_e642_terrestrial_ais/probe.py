"""Read an exact 7z member in the Ancona annual AIS TAR and tally E642 scope."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import tarfile
from io import BytesIO

import libarchive
import numpy as np
import requests
from shapely import covers, points
from shapely.geometry import MultiPolygon, Polygon

HERE = Path(__file__).resolve().parent
PRODUCT = "S1A_IW_RAW__0SDV_20221006T051943_20221006T052016_045317_056AF5_E642"
ZARR = "s1a-iw-raw-s-vh-20221006t051943-20221006t052016-045317-056af5.zarr"
ARCHIVE = "https://www.iz6cus.it/dataset_ais/data_2022.tar"
INDEX = "https://www.iz6cus.it/progetti/ais-decoder/"
DECODER = "https://raw.githubusercontent.com/codepuker/ais-decoder/b944c6e9302edf4f5ee3980f6a8344dfe2ce322d/decoder.php"
TAR_LEN = 41_799_680
MEMBER_LEN = 41_786_247
SQL_LEN = 293_500_158
STEP = 6_000_000
MID = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
INTAW = b"-?[0-9]+"
FLOAT = b"-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
FIELDS = re.compile(b"\\((" + INTAW + b"),(" + INTAW + b"),(" + INTAW + b"),(" + FLOAT
                    + b"),(" + FLOAT + b"),(" + INTAW + b"),(" + INTAW + b"),(" + INTAW + b")\\)")
POSITION_TYPES = (1, 2, 3, 18, 19, 27)


def get(url, cap, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        lo, hi = byte_range
        headers["Range"] = f"bytes={lo}-{hi}"
    with requests.get(url, headers=headers, timeout=(10, 65), stream=True, auth=lambda req: req) as r:
        r.raise_for_status()
        span = r.headers.get("Content-Range")
        if byte_range and (r.status_code != 206 or span != f"bytes {lo}-{hi}/{TAR_LEN}"):
            raise ValueError("Published source did not provide the exact requested bytes")
        raw = r.raw.read(cap + 1, decode_content=False)
        status = r.status_code
    if len(raw) > cap or (byte_range and len(raw) != hi - lo + 1):
        raise ValueError("Public response length mismatch")
    return raw, dict(bytes=len(raw), status=status, sha256=sha256(raw).hexdigest(), range=span)


def fetch_member():
    ranges = [(lo, min(MEMBER_LEN + 511, lo + STEP - 1)) for lo in range(0, MEMBER_LEN + 512, STEP)]
    with ThreadPoolExecutor(max_workers=7) as pool:
        fetched = list(pool.map(lambda pos: get(ARCHIVE, pos[1] - pos[0] + 1, pos), ranges))
    joined = b"".join(result[0] for result in fetched)
    if len(joined) != MEMBER_LEN + 512:
        raise ValueError("Incomplete 7z member")
    tar_member = tarfile.TarInfo.frombuf(joined[:512], "ascii", "strict")
    if tar_member.name != "ais_stat_data_2022.sql.7z" or tar_member.size != MEMBER_LEN:
        raise ValueError("Unexpected annual TAR layout")
    return joined[512:], [record for _, record in fetched]


def geo(data):
    registry = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
    parent = registry["registry"](data / "independent_pass_inventory/catalog_cache")[PRODUCT]
    old = data / "adriatic_reference_intake" / ZARR / "cmr_focused.json"
    rows = json.loads(old.read_bytes())["feed"]["entry"]
    times = {}
    for path in old.parent.glob("*_cdse.json"):
        for record in json.loads(path.read_bytes())["value"]:
            if record["PolarisationChannels"] == "VH":
                key = (record["ParentProductName"], record["SwathIdentifier"], record["BurstId"])
                times[key] = tuple(MID(record["ContentDate"][k]) for k in ("Start", "End"))
    scenes = {}
    for row in rows:
        if "_VH_" not in row["title"] or not any(
            "_045317_056AF5_" in link.get("href", "") and link.get("href", "").endswith(".xml")
            for link in row["links"]
        ):
            continue
        polygons = []
        for poly_group in row["polygons"]:
            for poly in poly_group:
                polygons.append(Polygon(np.fromstring(poly, sep=" ").reshape(-1, 2)[:, ::-1]))
        geom = polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)
        if not geom.is_valid:
            raise ValueError("Unexpected invalid SLC burst footprint")
        link = next(v["href"] for v in row["links"] if "sentinel1-burst.asf.alaska.edu/" in v.get("href", "") and v["href"].endswith(".xml"))
        label = row["title"].split("_")
        key = (link.split("/")[-4] + ".SAFE", label[2], int(label[1]))
        if key in times:
            scenes[row["title"]] = (*times[key], geom)
    packets = []
    for index in range(37):
        source = old.parent / f"prefix{index}.bin"
        header = source.read_bytes().decode("utf8")
        first_index = header.index("{", header.index("[", header.index('"metadata"')))
        first, _ = json.JSONDecoder().raw_decode(header, first_index)
        shape = json.loads((old.parent / f"shape{index}.json").read_bytes())["shape"]
        begin = MID("1980-01-06T00:00:00Z") + first["coarse_time"] + first["fine_time"] - 18
        end = begin + (shape[0] - 1) * first["pri"]
        swath = "IW" + str(first["swath_number"] - 9)
        candidates = [name for name, (s, e, _) in scenes.items()
                      if name.split("_")[2] == swath and min(end, e) > max(begin, s)]
        candidate, = candidates
        packets.append(candidate)
    scenes = {k: scenes[k] for k in packets}
    if len(scenes) != 37:
        raise ValueError(f"Published reference packet screen expects 37 bursts, observed {len(scenes)}")
    return parent, scenes


def selected_rows(payload, low, high):
    exact_b = 0
    remainder = b""
    dayrows = []
    full_by_message = Counter()
    with libarchive.memory_reader(payload, "7zip") as archive:
        for entry in archive:
            if entry.pathname != "ais_stat_data_2022.sql" or entry.size != SQL_LEN:
                raise ValueError(f"Unexpected inner AIS export {entry.pathname!r}, {entry.size!r}")
            sql_header = b""
            for block in entry.get_blocks(block_size=1_048_576):
                exact_b += len(block)
                if len(sql_header) < 2_048:
                    sql_header = (sql_header + block)[:2_048]
                joined = remainder + block
                lines = joined.split(b"\n")
                remainder = lines.pop()
                for line in lines:
                    if not line.startswith(b"INSERT INTO `ais_stat_data_2022` VALUES "):
                        continue
                    rows = FIELDS.finditer(line)
                    matches = 0
                    for row in rows:
                        matches += 1
                        kind = int(row[8])
                        full_by_message[kind] += 1
                        epoch = int(row[2])
                        if low <= epoch < high:
                            dayrows.append((epoch, int(row[3]), float(row[4]), float(row[5]), kind))
                    if matches != line.count(b"("):
                        raise ValueError("Unread numeric values in statistical AIS export")
    if exact_b != SQL_LEN or not dayrows or b"TIME_ZONE='+00:00'" not in sql_header:
        raise ValueError("Incomplete decompression or expected UTC dump metadata absent")
    return dayrows, full_by_message, exact_b


def metrics(rows, begin, end, geom):
    before, after = begin, end
    xy = points([row[3] for row in rows], [row[2] for row in rows])
    regional = [row for row, use in zip(rows, covers(geom, xy), strict=True) if use]
    position = [row for row in regional if row[4] in POSITION_TYPES and 200_000_000 <= row[1] < 800_000_000]
    valid = defaultdict(list)
    for row in position:
        valid[row[1]].append(row[0])
    exact = min([max(begin - r[0], r[0] - end, 0) for r in position], default=None)
    result = dict(day_all_message_count=len(regional), day_ship_position_messages=len(position),
                  day_ship_position_distinct_keys=len(valid), day_message_types=dict(Counter(row[4] for row in regional)),
                  nearest_position_seconds_to_window=round(exact, 3) if exact is not None else None)
    for padding in (0, 30, 180):
        found = [row for row in position if before - padding <= row[0] <= after + padding]
        result[f"plus_minus_{padding}_seconds"] = dict(direct_positions=len(found), direct_keys=len({row[1] for row in found}))
    center = (begin+end)/2
    result["bilateral_near_center_keys"] = {
        str(radius): sum(any(center-radius <= t <= center for t in v) and
                         any(center <= t <= center+radius for t in v) for v in valid.values())
        for radius in (30, 60, 180)
    }
    deltas = [b - a for v in valid.values() for a, b in zip(sorted(v), sorted(v)[1:]) if b > a]
    result["within_key_observed_intervals_sec"] = (None if not deltas else {
        "min": min(deltas), "p10_p50_p90": np.quantile(deltas, [.1, .5, .9]).tolist(),
        "pairs": len(deltas), "fewer_than_300_s": sum(d < 300 for d in deltas)
    })
    return result


def run(data):
    parent, bursts = geo(data)
    source, source_records = fetch_member()
    print(f"Archive zip {sha256(source).hexdigest()}, packet aligned burst count {len(bursts)}", flush=True)
    code, provenance = get(DECODER, 350_000)
    has_host_clock = b"$timestamp=time();" in code
    insertion = b"INSERT INTO $tablename    (id,timestamp,MMSI,Latitude,Longitude,Distance,Bearing,Type)" in code
    has_gate = b"($deltatime > 300)" in code
    if not (has_host_clock and insertion and has_gate):
        raise ValueError("Expected published decoder clock or sampling definition absent")
    begin, end = MID("2022-10-06T05:19:43.812248+00:00"), MID("2022-10-06T05:20:16.212228+00:00")
    low, high = MID("2022-10-06T00:00:00Z"), MID("2022-10-07T00:00:00Z")
    rows, frequencies, size = selected_rows(source, low, high)
    # Geometry is fixed before fetching reference rows; the two-hour shift is only a clock sensitivity.
    checks = {k: metrics(rows, *v) for k, v in sorted(bursts.items())}
    return dict(
        radar_product=PRODUCT, archive=ARCHIVE, publisher=INDEX, archive_7z_sha256=sha256(source).hexdigest(),
        archive_ranges=source_records, decompressed_sql_bytes=size, annual_message_types=frequencies,
        day_all_message_count=len(rows), day_all_message_types=Counter(row[4] for row in rows),
        burst_scope=checks, parent_utc=metrics(rows, begin, end, parent),
        parent_local_utc_plus2_sensitivity=metrics(rows, begin+7200, end+7200, parent),
        clock=dict(source=DECODER, receipt=provenance, uses_host_unix_time=has_host_clock,
                   source_declares_300_s_minimum=has_gate, station_ntp_or_device_times_verified=False),
        verified_independent_civilian_class=0, native_echo_read_bytes=0,
        verified_engineering_water_km2=0, independent_acceptance_scored=False
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = HERE / "result.json"
    if output.exists() != args.verify:
        raise ValueError("Use verify only once the ordinary receipt exists")
    result = run(args.data)
    raw = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    print(f"{len(raw)} receipt bytes, {sha256(raw).hexdigest()}", flush=True)
    if not args.verify:
        output.write_bytes(raw)
    elif raw != output.read_bytes():
        raise ValueError("Independent network/decompression replay changed output")
    else:
        (HERE / "verification.json").write_text(json.dumps({
            "result_sha256": sha256(raw).hexdigest(), "byte_exact": True,
            "independent_acceptance_scored": False}, indent=2) + "\n", encoding="utf-8")
    print(result["parent_utc"], flush=True)


if __name__ == "__main__":
    main()
