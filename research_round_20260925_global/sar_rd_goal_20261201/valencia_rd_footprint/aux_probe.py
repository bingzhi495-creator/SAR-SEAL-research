"""Reproduce the official Valencia S1C ICID-5 AUX_INS field extraction."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests

MPC = "https://sar-mpc.eu/download/1cefbdc9-46d9-4c7c-9d99-556a112ccf31/"
FILE = "S1C_AUX_INS_V20250224T000000_G20250324T091341"
STORE = "obs.eu-nl.otc.t-systems.com"
SIZE = 205529


def read():
    for mode in (False, True, False):
        try:
            with requests.Session() as public:
                public.trust_env = mode
                with public.get(MPC, auth=lambda r: r, allow_redirects=False, stream=True, timeout=(5, 8)) as response:
                    url = response.headers.get("Location", "")
            route = urlparse(url)
            if route.scheme != "https" or route.hostname != STORE or not route.path.endswith(f"/{FILE}.SAFE.zip"):
                continue
            with requests.Session() as archive:
                archive.trust_env = False
                with archive.get(url, auth=lambda r: r, stream=True, allow_redirects=False, timeout=(5, 10),
                                 headers={"Range": f"bytes=0-{SIZE-1}", "Accept-Encoding": "identity"}) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes 0-{SIZE-1}/{SIZE}":
                        continue
                    blob = response.raw.read(SIZE)
            if len(blob) == SIZE:
                return blob
        except requests.RequestException:
            continue
    raise OSError("Official anonymous instrument archive unavailable within the exact bounded request")


def summarize(blob):
    name = f"{FILE}.SAFE/data/s1c-aux-ins.xml"
    with ZipFile(BytesIO(blob)) as package:
        if package.getinfo(name).file_size > 3_000_000:
            raise ValueError("Instrument XML exceeds the previously tested time and memory scope")
        root = ET.fromstring(package.read(name))
    for x in root.iter():
        x.tag = x.tag.split("}")[-1]
    iw3, = [x for x in root.findall(".//swathParams") if x.findtext("swath") == "IW3"]
    return dict(validity_archive=FILE, instrument_configuration_id=5, url=MPC, exact_content_range=f"bytes 0-{SIZE-1}/{SIZE}",
                completed_body_bytes=len(blob), archive_sha256=sha256(blob).hexdigest(),
                azimuth_steering_rate_degrees_per_second=float(iw3.findtext("radarParams/azimuthSteeringRate")),
                radar_frequency_hz=float(root.findtext(".//radarFrequency")), delta_t_x_latch_s=float(root.findtext(".//deltaTXLatch")),
                delta_t_suppr_s=float(root.findtext(".//deltaTSuppr")), actual_per_pulse_attitude_in_archive=False)


if __name__ == "__main__":
    data = summarize(read())
    replay = Path(__file__).with_name("aux_probe_replay.json")
    with replay.open("x", encoding="utf8") as output:
        json.dump(data, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
