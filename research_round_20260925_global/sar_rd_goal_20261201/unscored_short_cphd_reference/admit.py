"""Metadata-only candidate admission with aggregate civil AIS counts and no signal or candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
import zlib
from zipfile import BadZipFile

import numpy as np
import pyarrow.parquet as pq
import requests
import shapely
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in (
    "independent_cphd_band_preflight", "charleston_civil_ais_reference")]
from preflight import (GRID, HALF_POWER_WIDTH, MetadataReader, PULSES,
                       effective_subband, footprint, geometry, metadata,
                       physical_delays, pvp_array, water_mask)
from lock import domain_geometry, nominal_band, ring_sum, Transformer
from ais_reference import extract_reference
from shapely.ops import transform

ARCHIVE = "https://zenodo.org/records/22169952/files/national_port_ais_2025.zip"
ARCHIVE_SIZE = 490136859
EQUIVALENT_ARCHIVE = "https://zenodo.org/records/23943768/files/national_port_ais_2025.zip"
# Verified on the fixed ZIP directory and the replacement release local header.
FEB02_MEMBER_DATA = (414019904, 1515957, 1964740, 0x7B70608F)
BINS = 2048
DATES = ("2025-02-02", "2025-05-06", "2025-09-21")
PORTS = {
    "Long Beach": (32611, "long_beach_first_blind", ("06037", "06059")),
    "Newark": (32618, "newark_phase_history", ("34013", "34017", "34039", "36085")),
}


class BoundedZip:
    """Use the public ZIP index and only the selected complete day; validate CRC."""
    def __init__(self, route=ARCHIVE):
        self.route = route
        self.deadline = time.monotonic() + 55
        self.body_bytes = self.requests = 0

    def fetch(self, span):
        lo, hi = span
        length = hi - lo + 1
        token = f"{lo}-{hi}"
        if time.monotonic() >= self.deadline:
            raise TimeoutError("AIS range deadline exceeded")
        with requests.Session() as session:
            session.trust_env = False
            headers = {"Range": f"bytes={token}", "Accept-Encoding": "identity"}
            with session.get(self.route, params={"range_key": token}, headers=headers, stream=True,
                             timeout=(4, 11), allow_redirects=False) as response:
                if (response.status_code != 206 or response.headers.get("Content-Range") !=
                        f"bytes {token}/{ARCHIVE_SIZE}"):
                    raise ValueError("Unexpected reference archive range response")
                data = response.raw.read(length)
        if len(data) != length:
            raise ValueError("Incomplete reference archive range")
        return data

    def read(self, lo, size):
        if size <= 0 or self.body_bytes + size > 2 * 1024**2:
            raise ValueError("AIS read exceeded one-day cap")
        spans = [(x, min(lo + size, x + 131072) - 1) for x in range(lo, lo + size, 131072)]
        self.requests += len(spans)
        if len(spans) == 1:
            data = self.fetch(spans[0])
        else:
            with ThreadPoolExecutor(max_workers=3) as pool:
                data = b"".join(pool.map(self.fetch, spans))
        self.body_bytes += size
        return data

    def member(self, source):
        if self.route == EQUIVALENT_ARCHIVE:
            data_at, packed, plain, crc = FEB02_MEMBER_DATA
            if source["archive_member"] != "year=2025/month=02/pings_2025-02-02.parquet":
                raise BadZipFile("The pinned archive range is verified only for the Long Beach day")
            raw = self.read(data_at, packed)
            result = zlib.decompress(raw, wbits=-15)
            if len(result) != plain or zlib.crc32(result) != crc:
                raise BadZipFile("Reference member failed CRC on byte-identical release")
            return result
        tail = self.read(ARCHIVE_SIZE - 22, 22)
        marker, disk, first_disk, n, total_n, width, start, comment = struct.unpack("<4s4H2IH", tail)
        if (marker, disk, first_disk, comment) != (b"PK\x05\x06", 0, 0, 0) or n != total_n:
            raise BadZipFile("Expected nonsegmented public ZIP index")
        directory = self.read(start, width)
        i = 0
        for _ in range(n):
            if directory[i:i + 4] != b"PK\x01\x02":
                raise BadZipFile("Unexpected central directory entry")
            a, b, c = struct.unpack_from("<3H", directory, i + 28)
            name = directory[i + 46:i + 46 + a].decode("utf-8")
            if name == source["archive_member"]:
                crc, packed, plain = struct.unpack_from("<3I", directory, i + 16)
                local = struct.unpack_from("<I", directory, i + 42)[0]
                method = struct.unpack_from("<H", directory, i + 10)[0]
                break
            i += 46 + a + b + c
        else:
            raise BadZipFile("Expected reference member is missing")
        if crc != int(source["crc32"], 16) or packed != source["member_compressed_bytes"] or plain > 8 * 1024**2:
            raise BadZipFile("Unexpected public reference CRC or size")
        local_header = self.read(local, 30)
        if local_header[:4] != b"PK\x03\x04":
            raise BadZipFile("Unexpected local ZIP header")
        a, b = struct.unpack_from("<2H", local_header, 26)
        raw = self.read(local + 30 + a + b, packed)
        if method not in (0, 8):
            raise BadZipFile("Unsupported compression for public reference")
        result = raw if method == 0 else zlib.decompress(raw, wbits=-15)
        if len(result) != plain or zlib.crc32(result) != crc:
            raise BadZipFile("Reference member failed CRC")
        return result


def official_support(case):
    epsg, cache, counties = PORTS[case["port"]]
    ecef = Transformer.from_crs(4978, epsg, always_xy=True)
    wgs = Transformer.from_crs(4326, epsg, always_xy=True)
    nad83 = Transformer.from_crs(4269, epsg, always_xy=True)
    for c in counties:
        if not (PUBLIC.parent / cache / f"tl_2024_{c}_areawater.zip").is_file():
            raise FileNotFoundError("Missing already cached ordinary Census water polygon")
    water, census = water_mask(PUBLIC.parent / cache, counties)
    stac, stac_bytes = footprint({"stac": case["provider_public_stac"]})
    wet_domain = transform(nad83.transform, water).buffer(-20).intersection(transform(wgs.transform, stac))
    radar = MetadataReader(case["public_cphd"])
    try:
        m = metadata(radar)
        _, xml, blocks, _, format_name = m
        if format_name != "CF8":
            raise ValueError("Expected CF8 approved storage type")
        num = int(xml.findtext("Data/Channel/NumVectors"))
        first = num // 2 - PULSES // 2
        channel, pvp = pvp_array(radar, m, first, PULSES)
        if not ((pvp["SIGNAL"] == 1).all() and (np.diff(pvp["TxTime"]) > 0).all()):
            raise ValueError("Invalid signal flags or nonmonotone metadata times")
        samples = int(channel.findtext("NumSamples"))
        if samples * PULSES * 8 != case["waveform_bytes_64_expected"]:
            raise ValueError("Prior CPHD row budget changed")
        first_bin, common_bins = effective_subband(pvp, samples, BINS)
        if common_bins != BINS:
            raise ValueError("Requested 1-MiB signal window lacks shared samples")
        subset = dict(pvp, SC0=pvp["SC0"] + first_bin * pvp["SCSS"])
        delay, _, _ = nominal_band(subset, BINS)
        full_delay, _, _ = nominal_band(pvp, samples)
        base, block_n = blocks["SIGNAL"]
        offsets = base + int(channel.findtext("SignalArrayByteOffset")) + (
            (first + np.arange(PULSES, dtype=np.int64)) * samples + first_bin) * 8
        assert np.all(offsets >= base) and np.all(offsets + BINS * 8 <= base + block_n)
        xyz, basis, active = geometry(xml)
        wet = active.copy()
        for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            vertex = xyz + (dx * basis[0] + dy * basis[1]) * (GRID / 4)
            x, y, _ = ecef.transform(*np.moveaxis(vertex, -1, 0))
            wet &= shapely.contains_xy(wet_domain, x, y)
        tau, gmin = physical_delays(xyz[wet], pvp, basis)
        selected = (tau >= delay[0]) & (tau < delay[-1])
        full_selected = (tau >= full_delay[0]) & (tau < full_delay[-1])
        meas = wet.copy()
        meas[wet] &= selected
        core = meas & (ring_sum(meas.astype("i4")) >= 36) & binary_erosion(active)
        if not core.any():
            raise ValueError("No modeled water cell supports the inherited operator")
        x, y, _ = ecef.transform(*np.moveaxis(xyz, -1, 0))
        eligible, area = domain_geometry(np.stack((x, y), axis=-1), core)
        width = HALF_POWER_WIDTH / (BINS * np.median(pvp["SCSS"]) * gmin[selected])
        t = np.datetime64(xml.findtext("Global/Timeline/CollectionStart").rstrip("Z"), "ns")
        offsets_ns = [pvp["TxTime"][0], pvp["TxTime"].mean(), pvp["TxTime"][-1]]
        clock = [str(t + np.timedelta64(round(v * 1e9), "ns")) + "Z" for v in offsets_ns]
        result = dict(port=case["port"], date=case["date"], cphd=case["public_cphd"],
                      stac=case["provider_public_stac"], etag=radar.etag,
                      cphd_bytes=radar.size, radar_metadata_bytes=radar.count,
                      stac_metadata_bytes=stac_bytes, cphd_row_first_index=first,
                      projected_band_samples=BINS, planned_signal_bytes=PULSES * BINS * 8,
                      signal_requests_planned=PULSES, bytes_per_signal_request=BINS * 8,
                      signal_requests_issued=0, signal_bytes_read=0, pvp_clock=clock,
                      count_wet=int(wet.sum()), count_narrow_support=int(meas.sum()),
                      count_full_support=int(full_selected.sum()), count_common_modeled_core=int(core.sum()),
                      area_common_modeled_core_km2=area / 1e6, area_eroded_water_km2=wet_domain.area / 1e6,
                      worst_modeled_hann_ground_fwhm_m=float(width.max()), census=census,
                      candidate_data_read=False, epsg=epsg, signal_offsets_sha256=sha256(offsets.astype("<i8").tobytes()).hexdigest())
        return result, stac, eligible, wgs
    finally:
        radar.session.close()


def read_ais(source, radar, stac, support, wgs, route):
    z = BoundedZip(route)
    parquet = pq.ParquetFile(BytesIO(z.member(source)))
    speed = "sog" if "sog" in parquet.schema_arrow.names else None
    columns = ["mmsi", "timestamp", "lon", "lat", "vessel_type", "source_file"]
    frame = parquet.read(columns=columns + ([speed] if speed else [])).to_pandas()
    if len(frame) != source["member_rows"] or set(frame.source_file) != {f"ais-{radar['date']}.csv.zst"}:
        raise ValueError("Published rows or source file do not match")
    start, _, end = source["utc_start_center_stop"]
    clock = radar["pvp_clock"]
    groups, _ = extract_reference(frame, speed, stac, clock)
    nominal, _ = extract_reference(frame, speed, stac, [start, clock[1], end])
    groups["nominal_aperture_direct"] = nominal["direct_interval"]
    output = {}
    supported_ids = {}
    for role, points in groups.items():
        x, y = wgs.transform([p.lon for p in points], [p.lat for p in points])
        keep = shapely.covers(support, shapely.points(x, y))
        kept = [p for p, k in zip(points, keep, strict=True) if k]
        speeds = [p.speed_kn for p in kept if p.speed_kn is not None]
        output[role] = dict(nominal=len(points), common_supported=len(kept),
                            common_supported_speed_available=len(speeds),
                            common_supported_speed_ge1=sum(speed >= 1 for speed in speeds))
        supported_ids[role] = {p.reference_index for p in kept}
    tight = (supported_ids["direct_interval"] | supported_ids["nearest_30s"] |
             supported_ids["bracket_60s"])
    return dict(archive=route, archive_range_bytes=z.body_bytes, range_requests=z.requests,
                member_crc32=source["crc32"], member_rows=len(frame), counts=output,
                supported_direct_or_near30_or_bracket60=len(tight),
                supported_total_distinct=len(set().union(*supported_ids.values())),
                positions_retained=False)


def examine(c, source, route):
    radar, stac, common, wgs = official_support(c)
    print(c["date"], "metadata support", radar["count_common_modeled_core"], flush=True)
    try:
        radar["reference"] = read_ais(source, radar, stac, common, wgs, route)
    except (requests.RequestException, TimeoutError, OSError, ValueError, BadZipFile) as exc:
        radar["reference_terminal"] = type(exc).__name__
        radar["reference_failed_archive"] = route
    return radar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", nargs="+", choices=DATES, default=DATES)
    parser.add_argument("--retry-reference", action="store_true", help="Replace only a prior reference receipt that timed out")
    parser.add_argument("--equivalent-release", action="store_true", help="Pinned v1.3.0 range for Long Beach only")
    args = parser.parse_args()
    if args.equivalent_release and args.date != ["2025-02-02"]:
        parser.error("Byte-identical release has only a verified February 02 range")
    route = EQUIVALENT_ARCHIVE if args.equivalent_release else ARCHIVE
    rows = json.loads((PUBLIC / "newark_march19_bounded_rd/intake.json").read_bytes())["items"]
    prior = json.loads((PUBLIC / "us_port_cphd_reference_screen/intake.json").read_bytes())["cases_2025"]
    target = {r["date"]: r for r in rows if r["date"] in args.date}
    sources = {a["utc_start_center_stop"][0][:10]: a for a in prior}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {d: pool.submit(examine, target[d], sources[d], route) for d in args.date}
        for d, job in jobs.items():
            try:
                receipt = job.result()
            except (requests.RequestException, TimeoutError, OSError, ValueError, BadZipFile) as exc:
                receipt = dict(date=d, metadata_terminal=type(exc).__name__, signal_requests_issued=0,
                               signal_bytes_read=0, candidate_data_read=False)
            path = HERE / f"admission_{d}.json"
            if args.retry_reference and path.exists():
                prior_status = json.loads(path.read_bytes())
                if "reference_terminal" not in prior_status:
                    raise ValueError("Refusing to replace a completed reference receipt")
                receipt["earlier_reference_terminal"] = prior_status["reference_terminal"]
                receipt["earlier_archive_route"] = "record API or standard ZIP range reader"
            with path.open("w" if args.retry_reference else "x", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2, sort_keys=True, allow_nan=False)
                f.write("\n")
            print(d, receipt.get("reference", receipt.get("reference_terminal", receipt.get("metadata_terminal"))), flush=True)


if __name__ == "__main__":
    main()
