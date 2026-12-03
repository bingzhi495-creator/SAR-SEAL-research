"""Check exact same-take S1C GRD product geolocation against the public S1C POEORB."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep
from xml.etree import ElementTree as ET

import numpy as np
import requests
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "valencia_rd_footprint"))
from footprint import A, C, E2, PORT_DIAGNOSTIC_RECTANGLE, TARGET, precise_states, stamp

GRD = "S1C_IW_GRDH_1SDV_20250505T180149_20250505T180214_002199_004AB4_741D"
URL = f"https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2025/5/5/IW/DV/{GRD}/annotation/iw-vh.xml"
COG = f"https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2025/5/5/IW/DV/{GRD}/measurement/iw-vh.tiff"
LIMIT = 1747499


def fetch():
    wanted = f"bytes 0-{LIMIT - 1}/{LIMIT}"
    for proxy in (False, True, False):
        try:
            with requests.Session() as client:
                client.trust_env = proxy
                with client.get(URL, headers={"Range": f"bytes=0-{LIMIT - 1}", "Accept-Encoding": "identity"},
                                auth=lambda r: r, stream=True, allow_redirects=False, timeout=(5, 10)) as body:
                    if body.status_code != 206 or body.headers.get("Content-Range") != wanted:
                        continue
                    data = body.raw.read(LIMIT)
            if len(data) == LIMIT:
                return data
        except (requests.RequestException, HTTPError):
            sleep(.3)
    raise OSError("No complete bounded public response for the exact GRD product annotation")


def timestamp(s):
    return stamp(s if s.endswith("Z") or "+" in s[10:] else s + "Z")


def summarize(data, orbit):
    root = ET.fromstring(data)
    for n in root.iter():
        n.tag = n.tag.split("}")[-1]
    meta = root.find("adsHeader")
    fields = {k: meta.findtext(k) for k in ("missionId", "productType", "mode", "polarisation", "swath", "absoluteOrbitNumber", "startTime", "stopTime")}
    if (fields["missionId"], fields["productType"], fields["polarisation"], int(fields["absoluteOrbitNumber"])) != ("S1C", "GRD", "VH", 2199):
        raise ValueError("Wild-card official GRD annotation does not match the intended source")
    banks = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    rows = [tuple(float(b.findtext(n)) for n in ("latitude", "longitude", "height", "slantRangeTime")) +
            ((timestamp(b.findtext("azimuthTime")) - TARGET).total_seconds(),) for b in banks]
    col = np.asarray(rows)
    port = PORT_DIAGNOSTIC_RECTANGLE
    center_lon = (port[0] + port[2]) / 2
    center_lat = (port[1] + port[3]) / 2
    distance = (A * np.pi / 180) * np.hypot((col[:, 1] - center_lon) * np.cos(np.deg2rad(center_lat)), col[:, 0] - center_lat)
    near = col[distance <= 20000]
    if not len(near):
        raise ValueError("No official GRD geo-grid witnesses within 20 km of the diagnostic rectangle center")
    phi, lam = np.deg2rad(near[:, :2]).T
    h = near[:, 2]
    radius = A / np.sqrt(1. - E2 * np.sin(phi)**2)
    p = np.column_stack(((radius + h) * np.cos(phi) * np.cos(lam), (radius + h) * np.cos(phi) * np.sin(lam),
                         (radius * (1 - E2) + h) * np.sin(phi)))
    times = near[:, 4]
    los = p - orbit(times)
    estimated_slant = np.linalg.norm(los, axis=1)
    published_slant = near[:, 3] * C / 2
    diff = estimated_slant - published_slant
    rate = np.sum(los * orbit(times, 1), axis=1) / estimated_slant
    if not np.isfinite(diff).all() or not np.isfinite(rate).all():
        raise ValueError("A local GRD tiepoint was not covered by the public precise orbit")
    q = [.1, .5, .9]
    return {"official_ads_header": fields, "geolocation_annotation_url": URL, "same_take_vh_cog_url": COG,
            "released_grd_cmr_id": "G3522277760-ASF", "exact_annotation_bytes": len(data), "annotation_sha256": sha256(data).hexdigest(),
            "all_published_geolocation_grid_points": len(rows), "witness_count_within_20km_port_center": len(near),
            "witness_count_inside_diagnostic_rect": int(np.count_nonzero((col[:,1] >= port[0]) & (col[:,1] <= port[2]) &
                                                                          (col[:,0] >= port[1]) & (col[:,0] <= port[3]))),
            "nearest_witness_port_center_distance_m": float(min(distance)),
            "orbit_minus_published_reference_slant_m_p10_p50_p90": np.quantile(diff, q).tolist(),
            "orbit_minus_published_reference_slant_max_abs_m": float(max(abs(diff))),
            "ground_to_satellite_radial_speed_at_official_zero_doppler_times_m_s_p10_p50_p90": np.quantile(rate, q).tolist(),
            "official_tiepoint_calibration_scope": "consistency of the L1 output reference geometry, not registration of native RD or independent ship positions",
            "grd_pixel_values_used": False, "actual_calibrated_search_area_km2": None}


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as workers:
        datum = workers.submit(fetch)
        trajectory, orbital_receipt = precise_states()
        summary = summarize(datum.result(), trajectory)
    summary["public_orbit"] = orbital_receipt
    (HERE / "grd_annotation.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    print(summary, flush=True)
