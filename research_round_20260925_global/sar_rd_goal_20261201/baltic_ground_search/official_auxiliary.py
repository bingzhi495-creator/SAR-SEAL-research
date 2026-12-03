"""Retrieve the dated official S1A instrument ancillary archive as anonymous metadata."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests

HERE = Path(__file__).resolve().parent
MPC = "https://sar-mpc.eu/download/8f7fe447-d66d-4095-88a7-7185083258d2/"
NAME = "S1A_AUX_INS_V20250601T000000_G20251015T084917"
ARCHIVE_PATH = f"/s1ece-archive/s1website/S1A/AUX_INS/2025/06/01/{NAME}.SAFE.zip"
STORE = "obs.eu-nl.otc.t-systems.com"
ARCHIVE_BYTES = 614995


def get_archive():
    for proxy in (False, True, False, True):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                session.auth = lambda r: r
                with session.get(MPC, allow_redirects=False, timeout=(5, 9), stream=True) as response:
                    url = urljoin(MPC, response.headers.get("Location", ""))
            parsed = urlparse(url)
            if (parsed.scheme, parsed.hostname, parsed.path) != ("https", STORE, ARCHIVE_PATH):
                continue
            request = {"Range": f"bytes=0-{ARCHIVE_BYTES - 1}", "Accept-Encoding": "identity"}
            with requests.Session() as archive:
                archive.trust_env = False
                archive.auth = lambda r: r
                with archive.get(url, headers=request, allow_redirects=False, timeout=(5, 10), stream=True) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes 0-{ARCHIVE_BYTES - 1}/{ARCHIVE_BYTES}":
                        continue
                    blob = response.raw.read(ARCHIVE_BYTES)
            if len(blob) == ARCHIVE_BYTES:
                return blob
        except requests.RequestException:
            continue
    raise OSError("Official anonymous provider did not return the complete bounded auxiliary archive")


def summarize(blob):
    with ZipFile(BytesIO(blob)) as archive:
        item = archive.getinfo(f"{NAME}.SAFE/data/s1a-aux-ins.xml")
        if item.file_size > 3_000_000:
            raise ValueError("Selected official XML exceeds the in-memory bound")
        xml = ET.fromstring(archive.read(item))
    for node in xml.iter():
        node.tag = node.tag.split("}")[-1]
    iw3 = [x for x in xml.findall(".//swathParams") if x.findtext("swath") == "IW3"]
    if len(iw3) != 1:
        raise ValueError("AUX_INS has no unique IW3 instrument description")
    params = ["deltaTGuard1", "deltaTSuppr", "deltaTXLatch", "radarFrequency"]
    stable = {k: float(xml.findtext(".//" + k)) for k in params if xml.findtext(".//" + k) is not None}
    node = iw3[0]
    angle = float(node.findtext("radarParams/azimuthSteeringRate"))
    swst = [{"tag": q.tag, "value": q.text.strip()} for q in node.iter() if not list(q) and q.text is not None
            and any(term in q.tag.lower() for term in ("delay", "deltat", "timebias", "steeringrate"))]
    return {"public_mpc_endpoint": MPC, "archive_name": NAME, "archive_bytes": len(blob),
            "archive_sha256": sha256(blob).hexdigest(), "fully_read_exact_public_status": 206,
            "iw3_azimuth_steering_rate_deg_per_second": angle, "common_instrument_values": stable,
            "iw3_instrument_delay_and_steering_fields": swst,
            "absolute_per_pulse_beam_angle_found": False, "attitude_reassembled_from_transmitted_words": False}


if __name__ == "__main__":
    out = summarize(get_archive())
    (HERE / "official_auxiliary.json").write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    print(out, flush=True)
