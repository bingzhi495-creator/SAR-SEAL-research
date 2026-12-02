"""Verify the Port Fourchon CPHD clock using the public paired GEC orbit only."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import minimize_scalar
from shapely.geometry import shape


BUCKET = "https://capella-open-data.s3.us-west-2.amazonaws.com/"
STAC_DAY = BUCKET + (
    "stac/capella-open-data-by-datetime/capella-open-data-2021/"
    "capella-open-data-2021-11/capella-open-data-2021-11-16/"
)
TAIL = "VV_20211116053705_20211116053733"
AIS = (
    "https://noaaocm.blob.core.windows.net/ais/csv2/csv2021/ais-2021-11-16.csv.zst",
    "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2021/AIS_2021_11_16.zip",
)
BODY_CAP = 1_048_576


def read_response(session, url, ledger, span=None, consume=True):
    headers = {"Accept-Encoding": "identity"}
    params = {}
    if span is not None:
        start, end = span
        length = end - start + 1
        key = f"{start}-{end}"
        headers["Range"] = f"bytes={key}"
        params["verify_bytes"] = key
        assert 0 < length <= BODY_CAP - ledger["body_bytes_read"]

    with session.get(url, params=params, headers=headers, stream=True, timeout=(7, 12)) as response:
        response.raise_for_status()
        ledger["requests"] += 1
        content_range = response.headers.get("Content-Range")
        if span is not None:
            assert response.status_code == 206 and content_range.startswith(f"bytes {key}/")
        else:
            assert response.status_code == 200
            length = int(response.headers["Content-Length"])
            assert 0 < length <= BODY_CAP - ledger["body_bytes_read"]
        body = response.raw.read(length) if consume else b""
        assert len(body) == (length if consume else 0)
        ledger["body_bytes_read"] += len(body)
        return body, content_range


def parse_cphd(read_range):
    header_data = read_range(0, 1024)
    lines = header_data.partition(b"\x0c\n")[0].decode().splitlines()
    assert lines[0].startswith("CPHD/")
    fields = dict(row.split(" := ", 1) for row in lines[1:] if " := " in row)
    xml = ET.fromstring(read_range(int(fields["XML_BLOCK_BYTE_OFFSET"]), int(fields["XML_BLOCK_SIZE"])))
    for element in xml.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    channels = xml.findall("Data/Channel")
    assert len(channels) == 1
    channel, = channels
    vectors = int(channel.findtext("NumVectors"))
    frequency_samples = int(channel.findtext("NumSamples"))
    epoch = pd.Timestamp(next(xml.iter("CollectionStart")).text)
    fmt = xml.findtext("Data/SignalArrayFormat")
    sample_dtype = {"CI2": np.dtype("i1"), "CI4": np.dtype(">i2"), "CF8": np.dtype(">f4")}[fmt]
    bytes_per_complex = 2 * sample_dtype.itemsize
    stride = int(xml.findtext("Data/NumBytesPVP"))
    pvp_start = int(fields["PVP_BLOCK_BYTE_OFFSET"]) + int(channel.findtext("PVPArrayByteOffset"))
    indexes = [0, vectors // 4, vectors // 2, 3 * vectors // 4, vectors - 1]
    positions = []
    offsets = {key: int(xml.findtext(f"PVP/{key}/Offset")) * 8
               for key in ("TxTime", "TxPos", "RcvTime", "RcvPos")}
    for index in indexes:
        block = read_range(pvp_start + index * stride, stride)
        point = {
            key: struct.unpack_from(">3d" if key.endswith("Pos") else ">d", block, offset)
            for key, offset in offsets.items()
        }
        positions.append(point)
    signal_start = int(fields["SIGNAL_BLOCK_BYTE_OFFSET"]) + int(channel.findtext("SignalArrayByteOffset"))
    sample = indexes[2] * frequency_samples + frequency_samples // 2
    values = np.frombuffer(read_range(signal_start + sample * bytes_per_complex, 128), sample_dtype)
    assert np.isfinite(values).all() and np.any(values != 0)
    metadata = {
        "version": lines[0],
        "utc_collection_start": epoch.isoformat().replace("+00:00", "Z"),
        "vectors": vectors,
        "frequency_samples": frequency_samples,
        "signal_format": fmt,
        "sample_probe_bytes": 128,
        "sample_finite_nonzero": True,
        "pvp_vector_indices": indexes,
    }
    return metadata, epoch, positions


def fit_ephemeris(orbit, orbit_seconds, epoch, positions, time_field, position_field):
    def utc(seconds):
        return (epoch + pd.to_timedelta(seconds, unit="s")).isoformat().replace("+00:00", "Z")

    def residual(point, offset):
        return float(np.linalg.norm(orbit(point[time_field][0] + offset) - point[position_field]))

    def fit(point):
        native = point[time_field][0]
        bounds = (max(-40.0, orbit_seconds[0] - native + 1e-8),
                  min(15.0, orbit_seconds[-1] - native - 1e-8))
        result = minimize_scalar(lambda offset: residual(point, offset), bounds=bounds,
                                 method="bounded", options={"xatol": 1e-10})
        assert result.success
        return float(result.x)

    middle = len(positions) // 2
    center_offset = fit(positions[middle])
    checked = [residual(point, center_offset) for index, point in enumerate(positions) if index != middle]
    diagnostics = [fit(point) for point in positions]
    return {
        "offset_fitted_only_at_center_seconds": center_offset,
        "native_clock_position_residual_min_m": min(residual(point, 0) for point in positions),
        "four_held_out_position_residual_max_m": max(checked),
        "separate_fits_offset_spread_seconds": max(diagnostics) - min(diagnostics),
        "native_first_middle_last_utc": [utc(positions[index][time_field][0]) for index in (0, middle, -1)],
        "orbit_aligned_first_middle_last_utc":
            [utc(positions[index][time_field][0] + center_offset) for index in (0, middle, -1)],
    }


def check():
    ledger = {"requests": 0, "body_bytes_read": 0, "body_read_budget_bytes": BODY_CAP}
    receipt = {"checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with requests.Session() as session:
        session.trust_env = False

        def read(url, span=None, consume=True):
            return read_response(session, url, ledger, span=span, consume=consume)

        day_url = STAC_DAY + "catalog.json"
        day = json.loads(read(day_url)[0])
        expected = {
            link["href"].split("/")[1].split("_")[3]: urljoin(day_url, link["href"])
            for link in day["links"] if link["rel"] == "item" and TAIL in link["href"]
        }
        assert set(expected) == {"CPHD", "GEC", "GEO", "SIDD"}
        phase = json.loads(read(expected["CPHD"])[0])
        image = json.loads(read(expected["GEC"])[0])
        collect = phase["properties"]["capella:collect_id"]
        assert collect == image["properties"]["capella:collect_id"]
        common = shape(phase["geometry"]).intersection(shape(image["geometry"]))
        assert common.area > 0

        cphd_url = phase["assets"]["VV"]["href"].replace(
            "capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com")
        gec_url = image["assets"]["VV"]["href"].replace(
            "capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com")
        gec_extended_url = image["assets"]["metadata"]["href"].replace(
            "capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com")
        cphd_ranges = []

        def read_cphd(offset, length):
            body, content_range = read(cphd_url, (offset, offset + length - 1))
            cphd_ranges.append(content_range)
            return body

        cphd_summary, epoch, points = parse_cphd(read_cphd)
        gec_prefix, gec_range = read(gec_url, (0, 15))
        assert gec_prefix[:2] in (b"II", b"MM")
        downstream = json.loads(read(gec_extended_url)[0])["collect"]
        state = downstream["state"]
        assert state["coordinate_system"]["type"] == "ecef"
        orbit_points = state["state_vectors"]
        orbit_seconds = (pd.to_datetime([row["time"] for row in orbit_points], utc=True) - epoch).total_seconds()
        orbit = CubicHermiteSpline(orbit_seconds, [row["position"] for row in orbit_points],
                                   [row["velocity"] for row in orbit_points], axis=0, extrapolate=False)
        tx = fit_ephemeris(orbit, orbit_seconds, epoch, points, "TxTime", "TxPos")
        rx = fit_ephemeris(orbit, orbit_seconds, epoch, points, "RcvTime", "RcvPos")
        assert max(tx["four_held_out_position_residual_max_m"], rx["four_held_out_position_residual_max_m"]) < 0.02
        assert abs(tx["offset_fitted_only_at_center_seconds"] - rx["offset_fitted_only_at_center_seconds"]) < 1e-5
        corrected_rx_end = pd.Timestamp(rx["orbit_aligned_first_middle_last_utc"][-1])
        end_difference_s = (corrected_rx_end - pd.Timestamp(downstream["stop_timestamp"])).value * 1e-9
        assert abs(end_difference_s) < 0.001
        references = []
        for link in AIS:
            _, content_range = read(link, (0, 15), consume=False)
            references.append({"url": link, "http_status": 206, "content_range": content_range,
                               "archive_body_bytes_read": 0})
        receipt.update(
            publisher_collect_id=collect, civil_port="Port Fourchon, Louisiana", utc_date="2021-11-16",
            stac_collection_day=day_url, same_collect_items=expected,
            public_footprint_bounds_wsen={"CPHD": phase["bbox"], "GEC": image["bbox"],
                                          "intersection_polygon_bounds": list(common.bounds)},
            cphd={"url": cphd_url, "http_status": 206, "content_ranges": cphd_ranges, **cphd_summary},
            gec={"url": gec_url, "http_status": 206, "content_range": gec_range,
                 "extended_metadata": gec_extended_url,
                 "collect_start_utc": downstream["start_timestamp"],
                 "collect_stop_utc": downstream["stop_timestamp"],
                 "center_pixel_utc": downstream["image"]["center_pixel"]["center_time"]},
            ephemeris={"coordinate_system": "ECEF", "public_gec_state_vectors": len(orbit_seconds),
                        "interpolator": "cubic Hermite from timestamped positions and velocities",
                        "clock_reference": "GEC provider orbit", "Tx": tx, "Rx": rx,
                        "last_aligned_rx_minus_documented_gec_stop_seconds": end_difference_s},
            public_ais=references, reference_rows_read=0, model_scored=False, traffic_coverage_confirmed=False,
            transfer=ledger,
        )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = json.dumps(check(), indent=2)
    if arguments.output is None:
        print(result)
    else:
        with arguments.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(result + "\n")
