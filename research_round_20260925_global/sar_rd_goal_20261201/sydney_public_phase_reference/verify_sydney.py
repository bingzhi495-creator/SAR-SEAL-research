"""Verify a public Capella radar source and optional coarse AMSA AIS availability."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from scipy.interpolate import CubicHermiteSpline
from shapely.geometry import Polygon, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "physical_motion_data_access"))
from verify_port_fourchon import BODY_CAP, fit_ephemeris, parse_cphd, read_response


BASE = "https://capella-open-data.s3.us-west-2.amazonaws.com"
DAY = (
    BASE + "/stac/capella-open-data-by-datetime/capella-open-data-2023/"
    "capella-open-data-2023-08/capella-open-data-2023-08-01/"
)
COLLECT_ID = "7568ed3e-d323-41c8-8b8f-1817a6f73211"
NAME = "CAPELLA_C10_SP_{kind}_HH_20230801113907_20230801113927"
AIS_URL = (
    "https://data-uplift-public.s3.ap-southeast-2.amazonaws.com/stored/"
    "datauplift/amsa/dataset/year=2023/source=cts_srr_08_2023_pt.shp/0.parquet"
)
AIS_LENGTH = 30_891_450
AIS_COLUMNS = ["eventDate", "h3Index", "craftID"]
MAX_AIS_BYTES = 8 * 1024**2
MAX_AIS_FOOTER_BYTES = 128 * 1024


class BoundedParquet(RawIOBase):
    def __init__(self, cap):
        self.cap = cap
        self.position = 0
        self.transferred = 0
        self.requests = 0

    def seek(self, offset, whence=SEEK_SET):
        position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: AIS_LENGTH}[whence] + offset
        if not 0 <= position <= AIS_LENGTH:
            raise ValueError("Invalid Parquet offset")
        self.position = position
        return position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, size=-1):
        end = AIS_LENGTH if size < 0 else min(self.position + size, AIS_LENGTH)
        length = end - self.position
        if not length:
            return b""
        if length + self.transferred > self.cap:
            raise ValueError("AMSA transfer exceeds the body budget")
        range_key = f"{self.position}-{end - 1}"
        headers = {"Range": f"bytes={range_key}", "Accept-Encoding": "identity"}
        request = Request(f"{AIS_URL}?probe={range_key}", headers=headers)
        with urlopen(request, timeout=20) as response:
            content_range = f"bytes {range_key}/{AIS_LENGTH}"
            if response.status != 206 or response.headers.get("Content-Range") != content_range:
                raise ValueError("AMSA object failed its anonymous byte-range check")
            payload = response.read(length)
        if len(payload) != length:
            raise ValueError("Truncated AMSA read")
        self.position = end
        self.transferred += length
        self.requests += 1
        return payload


def radar_source(session):
    ledger = {"requests": 0, "body_bytes_read": 0, "body_read_budget_bytes": BODY_CAP}

    def read(url, span=None):
        return read_response(session, url, ledger, span=span)

    assets = {}
    geometries = {}
    for kind, signature in {"CPHD": b"CPHD/", "GEC": b"II", "SLC": b"II", "SICD": b"NITF"}.items():
        name = NAME.format(kind=kind)
        stac = f"{DAY}{name}/{name}.json"
        item = json.loads(read(stac)[0])
        assert item["properties"]["capella:collect_id"] == COLLECT_ID
        geometries[kind] = item["geometry"]
        url = item["assets"]["HH"]["href"].replace(
            "capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com")
        prefix, content_range = read(url, (0, 15))
        assert prefix.startswith(signature)
        assets[kind] = {"stac": stac, "science": url, "content_range": content_range,
                        "total_bytes": int(content_range.split("/")[-1])}
        if kind == "GEC":
            assets[kind]["extended"] = item["assets"]["metadata"]["href"].replace(
                "capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com")
    common = shape(geometries["CPHD"]).intersection(shape(geometries["GEC"]))
    assert common.geom_type == "Polygon" and common.is_valid and common.area > 0

    def read_phase(offset, length):
        return read(assets["CPHD"]["science"], (offset, offset + length - 1))[0]

    cphd, epoch, samples = parse_cphd(read_phase)
    product = json.loads(read(assets["GEC"]["extended"])[0])["collect"]
    state = product["state"]
    assert state["coordinate_system"]["type"] == "ecef"
    vectors = state["state_vectors"]
    seconds = (pd.to_datetime([sample["time"] for sample in vectors], utc=True) - epoch).total_seconds()
    orbit = CubicHermiteSpline(seconds, [sample["position"] for sample in vectors],
                               [sample["velocity"] for sample in vectors], axis=0, extrapolate=False)
    tx = fit_ephemeris(orbit, seconds, epoch, samples, "TxTime", "TxPos")
    rx = fit_ephemeris(orbit, seconds, epoch, samples, "RcvTime", "RcvPos")
    end_delta = (pd.Timestamp(rx["orbit_aligned_first_middle_last_utc"][2])
                 - pd.Timestamp(product["stop_timestamp"])).value * 1e-9
    assert max(tx["four_held_out_position_residual_max_m"], rx["four_held_out_position_residual_max_m"]) < 0.02
    assert abs(tx["offset_fitted_only_at_center_seconds"] - rx["offset_fitted_only_at_center_seconds"]) < 1e-5
    assert abs(end_delta) < 0.001
    return {
        "collect_id": COLLECT_ID, "assets": assets, "cphd": cphd,
        "public_stac_footprints": {kind: geometries[kind] for kind in ("CPHD", "GEC")},
        "overlap_wsen": list(common.bounds), "Tx": tx, "Rx": rx, "gec_orbit_vectors": len(vectors),
        "gec_product_utc": [product["start_timestamp"], product["image"]["center_pixel"]["center_time"],
                            product["stop_timestamp"]],
        "aligned_Rx_end_minus_GEC_stop_s": end_delta,
        "transfer": ledger,
    }


def ais_archive(cap=MAX_AIS_FOOTER_BYTES):
    reader = BoundedParquet(cap)
    parquet = pq.ParquetFile(reader, pre_buffer=False)
    projection_bytes = 0
    observations = []
    for i in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(i)
        columns = {group.column(j).path_in_schema: group.column(j) for j in range(group.num_columns)}
        extent = columns["eventDate"].statistics
        projection_bytes += sum(columns[name].total_compressed_size for name in AIS_COLUMNS)
        observations.append({"positions": group.num_rows, "first_utc": extent.min.isoformat(),
                             "last_utc": extent.max.isoformat()})
    metadata = {"url": AIS_URL, "total_bytes": AIS_LENGTH, "positions": parquet.metadata.num_rows,
                "row_groups": observations, "projected_fields": AIS_COLUMNS,
                "projected_column_body_bytes": projection_bytes, "footer_probe_bytes": reader.transferred}
    return reader, parquet, metadata


def lock(session):
    radar = radar_source(session)
    reader, parquet, ais = ais_archive()
    parquet.close()
    reader.close()
    return {"checked_utc": datetime.now(timezone.utc).isoformat(), "radar": radar, "ais_archive": ais,
            "ais_projection_rows_read": 0, "exact_positions_read": False, "model_scored": False}


def published_receipt(source_bytes):
    source = json.loads(source_bytes)
    radar = source["radar"]
    geometries = radar.pop("public_stac_footprints")
    radar.pop("overlap_wsen")
    canonical = json.dumps(geometries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    radar["footprint_method"] = "Intersection of the CPHD and GEC official STAC geometries"
    radar["official_stac_geometries_canonical_json_sha256"] = sha256(canonical).hexdigest()
    source["ordinary_source_lock_sha256"] = sha256(source_bytes).hexdigest()
    return source


def coarse_counts(source, lock_hash):
    import h3

    radar = source["radar"]
    assert radar["collect_id"] == COLLECT_ID and source["ais_archive"]["url"] == AIS_URL
    assert not source["exact_positions_read"] and not source["model_scored"]
    footprints = radar["public_stac_footprints"]
    common = shape(footprints["CPHD"]).intersection(shape(footprints["GEC"]))
    start, center, end = map(pd.Timestamp, radar["Tx"]["orbit_aligned_first_middle_last_utc"])
    windows = {"aperture": (start, end)}
    for seconds in (60, 120, 300):
        delta = pd.Timedelta(seconds, unit="s")
        windows[f"center_plus_minus_{seconds}s"] = (center - delta, center + delta)
    reader, parquet, metadata = ais_archive(MAX_AIS_BYTES)
    assert metadata == source["ais_archive"]
    assert metadata["projected_column_body_bytes"] + reader.transferred <= MAX_AIS_BYTES
    table = parquet.read(columns=AIS_COLUMNS, use_threads=False)
    parquet.close()
    reader.close()
    assert table.schema.names == AIS_COLUMNS
    times = table["eventDate"]
    assert times.type.tz == "UTC"
    lon_lat = {}
    resolutions = set()
    counts = {}
    for name, (lower, upper) in windows.items():
        selected = pc.and_(pc.greater_equal(times, pa.scalar(lower.to_pydatetime(warn=False))),
                           pc.less_equal(times, pa.scalar(upper.to_pydatetime(warn=False))))
        small = table.filter(selected)
        precise_cells, overlapping_cells, before, after = set(), set(), set(), set()
        precise_rows = overlapping_rows = 0
        for time, cell, craft in zip(small["eventDate"].to_pylist(), small["h3Index"].to_pylist(),
                                     small["craftID"].to_pylist()):
            if not cell or craft is None:
                continue
            if cell not in lon_lat:
                if not h3.is_valid_cell(cell):
                    raise ValueError("Invalid H3 source value")
                resolutions.add(h3.get_resolution(cell))
                cell_shape = Polygon([(longitude, latitude) for latitude, longitude in h3.cell_to_boundary(cell)])
                lon_lat[cell] = common.covers(cell_shape), common.intersects(cell_shape)
            contained, intersects = lon_lat[cell]
            if not intersects:
                continue
            overlapping_rows += 1
            overlapping_cells.add(craft)
            if contained:
                precise_rows += 1
                precise_cells.add(craft)
                (before if time <= center else after).add(craft)
        counts[name] = {"start_utc": lower.isoformat(), "end_utc": upper.isoformat(),
                        "intersecting_cell_rows": overlapping_rows, "intersecting_cell_crafts": len(overlapping_cells),
                        "contained_cell_rows": precise_rows, "contained_cell_crafts": len(precise_cells),
                        "contained_cell_crafts_on_both_sides_of_center": len(before & after)}
    return {"radar_lock_sha256": lock_hash, "projected_fields": AIS_COLUMNS,
            "archive_body_bytes_read": reader.transferred, "archive_http_range_requests": reader.requests,
            "archive_body_budget_bytes": MAX_AIS_BYTES, "h3_resolutions": sorted(resolutions), "coverage": counts,
            "exact_positions_read": False, "craft_identifiers_retained_or_printed": False, "model_scored": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock", type=Path, help="Use local metadata lock for a coarse AIS check")
    mode.add_argument("--release-receipt", type=Path, help="Publish metadata without copied footprint vertices")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("Run without Python optimization so source checks remain active")
    if args.release_receipt:
        result = published_receipt(args.release_receipt.read_bytes())
    elif args.lock:
        source_bytes = args.lock.read_bytes()
        result = coarse_counts(json.loads(source_bytes), sha256(source_bytes).hexdigest())
    else:
        with requests.Session() as session:
            session.trust_env = False
            result = lock(session)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

