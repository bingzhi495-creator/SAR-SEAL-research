"""Audit independent NOAA AIS and Sentinel-1 IW for one documented inland acquisition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy

import pandas as pd
import requests
import shapely
from shapely.geometry import Polygon
import zstandard

HERE = Path(__file__).resolve().parent
NATIVE = runpy.run_path(str(HERE.parent / "manche_cab1_timestamp_reference" / "probe.py"))
RAW = "S1A_IW_RAW__0SDV_20250708T001344_20250708T001424_059985_0773A9_614D"
ZARR = "s1a-iw-raw-s-vv-20250708t001344-20250708t001424-059985-0773a9.zarr"
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-07-08.csv.zst"
ETAG = "0x8DE89A8EBD58598"
BYTE_CAP = 8_388_608
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ASF_BURSTS = {"IW2": "G3601860094-ASF", "IW3": "G3601860186-ASF"}
PARENT_WINDOW = ("2025-07-08T00:13:44.853Z", "2025-07-08T00:14:24.113Z")


def geometry(cmr):
    ring, = cmr["polygons"][0]
    values = [float(v) for v in ring.split()]
    polygon = Polygon(zip(values[1::2], values[::2]))
    assert polygon.is_valid
    return polygon


def catalogue():
    read = NATIVE["official_read"]
    prefix, raw_log = read(CMR, 35_000, {"provider": "ASF", "producer_granule_id": RAW})
    raw, = [r for r in json.loads(prefix)["feed"]["entry"] if r["title"] == RAW + "-RAW"]
    assert raw["id"] == "G3601939993-ASF"
    assert tuple(raw[key] for key in ("time_start", "time_end")) == PARENT_WINDOW
    query = {
        "collection_concept_id": "C2709161906-ASF",
        "temporal": "2025-07-08T00:13:44.8Z,2025-07-08T00:13:47Z",
        "bounding_box": "-96.43,40.37,-92.92,43.03",
        "page_size": 40,
    }
    focus, focus_log = read(CMR, 50_000, query)
    records = json.loads(focus)["feed"]["entry"]
    assert len(records) == focus_log["cmr_hits"]
    targets = {row["id"]: row for row in records if row["id"] in ASF_BURSTS.values()}
    assert set(targets) == set(ASF_BURSTS.values())
    return raw, targets, dict(raw=raw_log, asf=focus_log)


def radar(group):
    return NATIVE["measured_window"](group)


def ais_prefix():
    headers = {"Range": f"bytes=0-{BYTE_CAP-1}", "If-Match": ETAG}
    with requests.get(AIS, headers=headers, auth=lambda req: req, allow_redirects=False,
                      timeout=(10, 25), stream=True) as r:
        assert r.status_code == 206
        span = r.headers["Content-Range"]
        assert span == f"bytes 0-{BYTE_CAP-1}/243278500" and r.headers["ETag"] == ETAG
        payload = r.raw.read(BYTE_CAP + 1)
        assert len(payload) == BYTE_CAP
    dec = zstandard.ZstdDecompressor().decompressobj()
    data = dec.decompress(payload)
    complete_lines = data[:data.rfind(b"\n") + 1]
    fields = ["mmsi", "base_date_time", "longitude", "latitude", "vessel_type", "sog", "cog"]
    table = pd.read_csv(BytesIO(complete_lines), usecols=fields, low_memory=False)
    table["utc"] = pd.to_datetime(table["base_date_time"], utc=True, errors="coerce")
    return table, dict(
        source=AIS, bytes=len(payload), http=206, content_range=span, etag=ETAG,
        sha256=sha256(payload).hexdigest(), nationwide_complete_rows=len(table),
        nationwide_valid_utc_rows=int(table["utc"].notna().sum()),
        min_utc=table["utc"].min().isoformat(), max_utc=table["utc"].max().isoformat(),
        row_order_backward_utc_steps=int((table["utc"].diff() < pd.Timedelta(0)).sum()),
        decompressed_bytes=len(data), zstd_full_object_eof=dec.eof,
        dropped_terminal_row_bytes=len(data)-len(complete_lines),
    )


def reference_stats(table, support, start, end):
    points = shapely.points(table.longitude, table.latitude)
    inside = shapely.covers(support, points)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows = {}
    for seconds in (0, 30, 180, 3600):
        delta = pd.Timedelta(seconds=seconds)
        temporal = table.utc.between(start - delta, end + delta)
        picked = table.loc[temporal & inside]
        rows[str(seconds)] = dict(
            records_nationwide=int(temporal.sum()), nominal_footprint_records=len(picked),
            nominal_footprint_unique_broadcast_keys=int(picked.mmsi.nunique()),
            vessel_type_records={str(k): int(v) for k, v in picked.vessel_type.value_counts().items()},
        )
    near = table.loc[inside, "utc"].dropna()
    middle = start+(end-start) / 2
    return dict(
        expansion_seconds_from_window_edges=rows,
        all_prefix_records_in_nominal_polygon=int(inside.sum()),
        nearest_in_footprint_seconds_from_window_middle=(
            float((near-middle).abs().dt.total_seconds().min()) if not near.empty else None),
    )


def main(output):
    native_module = NATIVE["measured_window"].__globals__
    native_module["ZARR"] = ZARR
    native_module["SWATHS"] = {10: "IW1", 11: "IW2", 12: "IW3"}
    with ThreadPoolExecutor(max_workers=4) as pool:
        cat = pool.submit(catalogue)
        ais = pool.submit(ais_prefix)
        native_results = [pool.submit(radar, group) for group in (1, 2)]
        raw, focused, logs = cat.result()
        table, ais_log = ais.result()
        waves = [f.result() for f in native_results]

    nominal = geometry(raw)
    parent_counts = reference_stats(table, nominal, *PARENT_WINDOW)
    for row in waves:
        burst = focused[ASF_BURSTS[row["swath"]]]
        data_link, = [link["href"] for link in burst["links"] if
                      "_059985_0773A9_" in link["href"] and "/VV/" in link["href"]
                      and link["href"].endswith(".xml")]
        utc = [burst["time_start"], burst["time_end"]]
        delta = NATIVE["elapsed"](utc[0], row["first_last_packet_utc"][0])
        assert abs(delta) < .002
        row["asf_burst_id"] = burst["id"]
        row["simultaneous_slc_annotation_url"] = data_link
        row["nominal_slc_window_utc"] = utc
        row["first_packet_minus_catalogue_s"] = delta
        support = geometry(burst).intersection(nominal)
        assert not support.is_empty
        row["noaa_counts_nominal_slc_raw_intersection"] = reference_stats(table, support, *utc)
        row["noaa_counts_exact_sampled_packet_clock"] = reference_stats(
            table, support, *row["first_last_packet_utc"])
    info = dict(
        raw_parent=RAW, raw_parent_id=raw["id"], parent_time_utc=PARENT_WINDOW, polarisation="VV",
        scenario="Inland Iowa/Nebraska/Missouri region; not a maritime water-domain admission",
        official_catalogue_receipts=logs, official_ais_prefix=ais_log,
        raw_parent_ais_prefix_counts=parent_counts, measured_windows=waves,
        full_water_reference=False, georegistered_rd_area=False, detector_scoring=False,
        retained_individual_vessels=0, native_payload_retained_bytes=0,
    )
    with output.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")

    print("NOAA", ais_log, parent_counts, flush=True)
    for row in waves:
        print(row["group"], row["swath"], row["asf_burst_id"],
              row["first_packet_minus_catalogue_s"], row["rd_shape"], row["bounded_input_bytes"],
              row["noaa_counts_exact_sampled_packet_clock"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
