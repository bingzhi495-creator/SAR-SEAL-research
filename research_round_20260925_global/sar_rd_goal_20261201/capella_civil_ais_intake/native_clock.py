"""Reconcile Capella CPHD clock against same-collect public GEC orbit metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import pandas as pd
from pyproj import Geod
import requests
from scipy.interpolate import CubicHermiteSpline

from probe import item_url, shape


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "physical_motion_data_access"))
from verify_port_fourchon import BODY_CAP, fit_ephemeris, parse_cphd, read_response


PRODUCTS = (
    "CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519",
    "CAPELLA_C14_SS_CPHD_HH_20240914132449_20240914132505",
    "CAPELLA_C09_SS_CPHD_HH_20241004005327_20241004005341",
)


def asset_url(url):
    return url.replace("capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com")


def native_pair(stem, *, return_geometry=False):
    session = requests.Session()
    session.trust_env = False
    ledger = {"requests": 0, "body_bytes_read": 0, "body_read_budget_bytes": BODY_CAP}

    def read(url, span=None):
        return read_response(session, url, ledger, span=span)[0]

    cp_stac = item_url(stem)
    gec_stac = item_url(stem.replace("_CPHD_", "_GEC_"))
    cp = json.loads(read(cp_stac))
    gec = json.loads(read(gec_stac))
    if cp["properties"]["capella:collect_id"] != gec["properties"]["capella:collect_id"]:
        raise ValueError("CPHD and GEC did not come from the same Capella collection")
    geo = shape(cp["geometry"]).intersection(shape(gec["geometry"]))
    area = abs(Geod(ellps="WGS84").geometry_area_perimeter(geo)[0]) / 1e6
    raw = asset_url(cp["assets"]["HH"]["href"])
    gec_metadata = asset_url(gec["assets"]["metadata"]["href"])
    stats, epoch, samples = parse_cphd(lambda offset, length: read(raw, (offset, offset + length - 1)))
    collect = json.loads(read(gec_metadata))["collect"]
    state = collect["state"]
    if state["coordinate_system"]["type"] != "ecef" or not geo.is_valid or not area:
        raise ValueError("invalid GEC orbit or common footprint")
    vectors = state["state_vectors"]
    seconds = (pd.to_datetime([sample["time"] for sample in vectors], utc=True) - epoch).total_seconds()
    orbit = CubicHermiteSpline(seconds, [sample["position"] for sample in vectors],
                               [sample["velocity"] for sample in vectors], axis=0, extrapolate=False)
    tx = fit_ephemeris(orbit, seconds, epoch, samples, "TxTime", "TxPos")
    rx = fit_ephemeris(orbit, seconds, epoch, samples, "RcvTime", "RcvPos")
    rx_end = pd.Timestamp(rx["orbit_aligned_first_middle_last_utc"][-1])
    dt = (rx_end - pd.Timestamp(collect["stop_timestamp"])).value * 1e-9
    if max(tx["four_held_out_position_residual_max_m"], rx["four_held_out_position_residual_max_m"]) >= 0.02:
        raise ValueError("held-out PVP orbit mismatch larger than 2 cm")
    if abs(dt) >= 0.001:
        raise ValueError("aligned receive end differs from GEC by 1 ms or more")
    output = {"product_id": stem, "cphd_stac": cp_stac, "gec_stac": gec_stac,
              "cphd": raw, "gec_metadata": gec_metadata, "common_area_km2": area,
              "cphd_dimensions": stats, "tx": tx, "rx": rx,
              "gec_stop_diff_s": dt, "transfer": ledger}
    return (output, geo) if return_geometry else output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(native_pair, PRODUCTS))
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
