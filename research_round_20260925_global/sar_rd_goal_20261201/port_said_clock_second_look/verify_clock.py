"""Fit a Capella collect clock with source metadata and no radar signal reads."""
import argparse
import json
from pathlib import Path
import re
import sys

import pandas as pd
import requests
from scipy.interpolate import CubicHermiteSpline
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_history_rd"))
sys.path.insert(0, str(HERE.parent / "physical_motion_data_access"))
from sample import metadata, pvp_array
from verify_port_fourchon import fit_ephemeris

DAY = (
    "https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/"
    "capella-open-data-2021/capella-open-data-2021-03/capella-open-data-2021-03-29/"
)
COLLECT_ASSET = "HH_20210329185145_20210329185152"
METADATA_CAP_BYTES = 1 << 20
HOST = "capella-open-data.s3.us-west-2.amazonaws.com"


class MetadataDownload:
    def __init__(self):
        self.session = requests.Session()
        self.session.trust_env = False
        self.received = 0
        self.ranges = []
        self.objects = []
        self.size = None
        self.etag = None
        self.range_url = None
        self.signal_start = None

    def fetch(self, url, span=None):
        address = urlsplit(url)
        assert address.scheme == "https" and address.hostname == HOST
        assert not address.query and not address.username
        budget = METADATA_CAP_BYTES - self.received
        headers = {"Accept-Encoding": "identity"}
        query = None
        if span is not None:
            begin, end = span
            length = end - begin + 1
            assert 0 < length <= budget
            key = f"{begin}-{end}"
            headers["Range"] = "bytes=" + key
            query = {"check_bytes": key}
            if self.etag:
                headers["If-Match"] = self.etag
        with self.session.get(url, headers=headers, params=query, stream=True,
                              timeout=(8, 12), allow_redirects=False) as response:
            assert response.status_code == (200 if span is None else 206)
            if span is None:
                length = int(response.headers["Content-Length"])
                assert 0 < length <= budget
                self.objects.append(dict(url=url, bytes=length))
            else:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers["Content-Range"])
                assert match and tuple(map(int, match.groups()[:2])) == span
                size = int(match[3])
                etag = response.headers["ETag"]
                if self.size is not None:
                    assert (size, etag) == (self.size, self.etag)
                self.size, self.etag = size, etag
                self.ranges.append(dict(start_byte=span[0], end_byte=span[1]))
            body = response.raw.read(length)
            assert len(body) == length
        self.received += len(body)
        return body

    def part(self, start, amount):
        if self.signal_start is None:
            assert start == 0 and amount <= 8192
        else:
            assert start + amount <= self.signal_start
        body = self.fetch(self.range_url, (start, start + amount - 1))
        if self.signal_start is None:
            header = body.split(b"\x0c\n", 1)[0]
            result = re.search(rb"SIGNAL_BLOCK_BYTE_OFFSET\s*:=\s*(\d+)", header)
            assert result
            self.signal_start = int(result[1])
        return body


def scene(kind, reader):
    label = f"CAPELLA_C03_SM_{kind}_{COLLECT_ASSET}"
    return json.loads(reader.fetch(f"{DAY}{label}/{label}.json"))


def regional_url(value):
    return value.replace("capella-open-data.s3.amazonaws.com", HOST)


def diagnose():
    reader = MetadataDownload()
    try:
        cphd = scene("CPHD", reader)
        gec = scene("GEC", reader)
        collect_id = cphd["properties"]["capella:collect_id"]
        assert collect_id == gec["properties"]["capella:collect_id"]
        reader.range_url = regional_url(cphd["assets"]["HH"]["href"])
        meta = metadata(reader)
        assert meta[2]["SIGNAL"][0] == reader.signal_start
        xml = meta[1]
        c = xml.find("Data/Channel")
        n = int(c.findtext("NumVectors"))
        epochs = pd.Timestamp(xml.findtext("Global/Timeline/CollectionStart"))
        vectors = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        points = []
        for index in vectors:
            _, data = pvp_array(reader, meta, index, 1)
            points.append({"TxTime": data["TxTime"], "RcvTime": data["RcvTime"],
                           "TxPos": data["TxPos"][0], "RcvPos": data["RcvPos"][0]})
        extended = regional_url(gec["assets"]["metadata"]["href"])
        downstream = json.loads(reader.fetch(extended))["collect"]
        state = downstream["state"]
        assert state["coordinate_system"]["type"] == "ecef"
        orbit = state["state_vectors"]
        offsets = (pd.to_datetime([t["time"] for t in orbit], utc=True) - epochs).total_seconds()
        curve = CubicHermiteSpline(offsets, [t["position"] for t in orbit], [t["velocity"] for t in orbit],
                                  axis=0, extrapolate=False)
        tx = fit_ephemeris(curve, offsets, epochs, points, "TxTime", "TxPos")
        rx = fit_ephemeris(curve, offsets, epochs, points, "RcvTime", "RcvPos")
        assert max(row["four_held_out_position_residual_max_m"] for row in (tx, rx)) < .002
        assert abs(tx["offset_fitted_only_at_center_seconds"] - rx["offset_fitted_only_at_center_seconds"]) < 1e-6
        stop_diff = (pd.Timestamp(rx["orbit_aligned_first_middle_last_utc"][-1]) -
                     pd.Timestamp(downstream["stop_timestamp"])).value * 1e-9
        assert abs(stop_diff) < .0002
        return dict(publisher="Capella Space", collect_id=collect_id,
                    cphd=reader.range_url, cphd_object_bytes=reader.size, cphd_version=meta[0],
                    cphd_vectors=n, cphd_frequency_samples=int(c.findtext("NumSamples")), cphd_format=meta[4],
                    public_stac_start_utc=cphd["properties"].get("start_datetime"),
                    public_stac_center_utc=cphd["properties"].get("datetime"),
                    public_stac_stop_utc=cphd["properties"].get("end_datetime"),
                    provider_look_direction=cphd["properties"].get("sar:observation_direction"),
                    provider_orbit_state=cphd["properties"].get("sat:orbit_state"),
                    companion_metadata=extended, companion_collect_start_utc=downstream["start_timestamp"],
                    companion_collect_stop_utc=downstream["stop_timestamp"],
                    orbit_state_vector_count=len(orbit), measured_pvp_vector_indices=vectors,
                    fitted_against_provider_related_product=True, external_clock_calibration=False,
                    tx=tx, rx=rx, last_aligned_rx_minus_gec_stop_seconds=stop_diff,
                    source_metadata_bytes=reader.received, cphd_metadata_ranges=reader.ranges,
                    non_range_metadata_objects=reader.objects, signal_bytes_read=0, ais_rows_read=0)
    finally:
        reader.session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(diagnose(), allow_nan=False, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(result)
    else:
        print(result, end="")
