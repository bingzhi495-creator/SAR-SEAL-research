"""Metadata-only physical budget for a shared central FX sub-band. Never read SIGNAL."""
import argparse
import json
from pathlib import Path
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "phase_history_rd"), str(PUBLIC / "public_motion_rd_transfer"),
                str(PUBLIC / "newark_march19_bounded_rd")]
from sample import C, metadata, pvp_array
from measure import geometry, water_mask
from lock import footprint
from pyproj import Transformer
import shapely
from shapely.ops import transform

DAYS = {"2025-03-19", "2025-09-21", "2025-08-03"}
PULSES = 64
GRID = 24.0
HALF_POWER_WIDTH = 1.44
GRID_BAND_LIMIT = GRID
REPORT_BAND = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)


class MetadataReader:
    """Fail before SIGNAL and enforce the small 256 KiB metadata budget."""
    def __init__(self, url):
        u = urlparse(url)
        if (u.scheme, u.hostname, u.query) != ("https", "s3.us-west-2.amazonaws.com", "") or (
                not u.path.startswith("/umbra-open-data-catalog/") or not u.path.endswith("_CPHD.cphd")):
            raise ValueError("Use an anonymous official Umbra CPHD")
        self.url = url
        self.session = requests.Session()
        self.session.trust_env = False
        self.size = self.etag = None
        self.count = 0

    def part(self, start, amount):
        if amount <= 0 or start < 0 or self.count + amount > 256 << 10:
            raise ValueError("Metadata-only input budget exceeded")
        end = start + amount - 1
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"}
        if self.etag is not None:
            headers["If-Match"] = self.etag
        with self.session.get(self.url, headers=headers, stream=True, timeout=(8, 12),
                              allow_redirects=False) as response:
            response.raise_for_status()
            cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers["Content-Range"])
            tag = response.headers.get("ETag")
            if (response.status_code != 206 or cr is None or not tag or
                    tuple(map(int, cr.groups()[:2])) != (start, end)):
                raise ValueError("Server did not return the exact metadata range")
            size = int(cr.group(3))
            if (self.etag is not None and (tag, size) != (self.etag, self.size)):
                raise ValueError("Asset changed during metadata preflight")
            payload = response.raw.read(amount + 1)
        if len(payload) != amount:
            raise ValueError("Incomplete metadata interval")
        self.etag, self.size = tag, size
        self.count += amount
        return payload


def common_indices(pvp, row_samples):
    fx0, df = pvp["SC0"], pvp["SCSS"]
    lo = np.max(np.maximum(fx0, pvp["FX1"]))
    hi = np.min(np.minimum(fx0 + (row_samples - 1) * df, pvp["FX2"]))
    left = np.maximum(np.ceil((lo - fx0) / df - 1e-10).astype(int), 0)
    right = np.minimum(np.floor((hi - fx0) / df + 1e-10).astype(int), row_samples - 1)
    return left, int(np.min(right - left + 1))


def effective_subband(pvp, row_samples, bins):
    left, full_count = common_indices(pvp, row_samples)
    if bins > full_count:
        raise ValueError("Requested band exceeds physically shared samples")
    start = left + (full_count - bins) // 2
    adjusted = dict(pvp, SC0=pvp["SC0"] + start * pvp["SCSS"])
    extra, n = common_indices(adjusted, bins)
    assert (extra + n <= bins).all() and (start + bins <= row_samples).all()
    return start, n


def scene_positions(xyz, basis, live, cfg):
    ecef = Transformer.from_crs(4978, 32618, always_xy=True)
    wgs = Transformer.from_crs(4326, 32618, always_xy=True)
    nad83 = Transformer.from_crs(4269, 32618, always_xy=True)
    aerial, listing = footprint({"stac":cfg["provider_public_stac"]})
    outline = transform(wgs.transform, aerial)
    if cfg["port"] == "Newark":
        root = PUBLIC.parent / "newark_phase_history"
        archive = ("34013", "34017", "34039", "36085")
        water, _ = water_mask(root, archive)
        outline = outline.intersection(transform(nad83.transform, water).buffer(-20))
        scope = "Newark published footprint intersected with four-corner Census wet cells after 20 m erosion"
    else:
        # The zone is chosen from the declared civil port before examining CPHD.
        ecef = Transformer.from_crs(4978, 32617, always_xy=True)
        wgs = Transformer.from_crs(4326, 32617, always_xy=True)
        outline = transform(wgs.transform, aerial)
        scope = "Provider footprint only; no mapped-water filter for Savannah"
    selected = live.copy()
    for dx, dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
        q = xyz + (dx*basis[0]+dy*basis[1]) * (GRID/4)
        x, y, _ = ecef.transform(*np.moveaxis(q, -1, 0))
        selected &= shapely.contains_xy(outline, x, y)
    return xyz[selected], scope, listing


def physical_delays(points, pvp, basis):
    tx, rx, srp = [pvp[k] for k in ("TxPos", "RcvPos", "SRPPos")]
    rs = np.linalg.norm(tx - srp, axis=-1) + np.linalg.norm(rx - srp, axis=-1)
    tau = np.empty(len(points))
    min_gradient = np.empty(len(points))
    for i in range(0, len(points), 256):
        s = slice(i, i+256)
        to_tx = points[s,None] - tx
        to_rx = points[s,None] - rx
        at, ar = np.linalg.norm(to_tx,axis=-1),np.linalg.norm(to_rx,axis=-1)
        tau[s] = ((at + ar - rs)/C).mean(1)
        g = ((to_tx / at[:,:,None] + to_rx / ar[:,:,None]) @ basis.T) / C
        min_gradient[s] = np.linalg.norm(g, axis=-1).min(1)
    return tau, min_gradient


def assess(cfg):
    reader = MetadataReader(cfg["public_cphd"])
    try:
        m = metadata(reader)
        _, xml, blocks, _, fmt = m
        assert fmt == "CF8"
        size = int(xml.findtext("Data/Channel/NumVectors"))
        first = size//2 - PULSES//2
        channel, pvp = pvp_array(reader, m, first, PULSES)
        assert (pvp["SIGNAL"] == 1).all() and (np.diff(pvp["TxTime"])>0).all()
        row_samples = int(channel.findtext("NumSamples"))
        expected = cfg["waveform_bytes_64_expected"]
        if row_samples * PULSES * 8 != expected:
            raise ValueError("Prior official data sizes disagree")
        xyz, basis, live = geometry(xml)
        points, scope, stac_bytes = scene_positions(xyz,basis,live,cfg)
        tau, gmin = physical_delays(points,pvp,basis)
        lower, upper = pvp["TOA1"].max(), pvp["TOA2"].min()
        df = float(np.median(pvp["SCSS"]))
        fixed_spacing = np.max(abs(pvp["SCSS"]-df))/df
        if fixed_spacing > 2e-5:
            raise ValueError("Unstable per-vector sample frequency intervals")
        _, full = common_indices(pvp,row_samples)
        layout = []
        for m in (*REPORT_BAND, full):
            start, n = effective_subband(pvp,row_samples,m)
            delay = np.fft.fftshift(np.fft.fftfreq(n, df))
            crop = delay[(delay>=lower)&(delay<=upper)]
            rt = (tau>=crop[0])&(tau<crop[-1]) if len(crop)>1 else np.zeros(len(tau),bool)
            exact_start = (blocks["SIGNAL"][0] + int(channel.findtext("SignalArrayByteOffset"))
                           + ((first+np.arange(PULSES,dtype=np.int64))*row_samples+start)*8)
            last = exact_start + m*8
            assert (exact_start>=blocks["SIGNAL"][0]).all() and (last<=sum(blocks["SIGNAL"])).all()
            width = HALF_POWER_WIDTH / ((n*df)*gmin[rt])
            layout.append({"requested_per_vector":m, "projected_common_band_samples":n,
                           "vendor_signal_bytes":m*PULSES*8, "proposed_requests":PULSES,
                           "each_signal_range_bytes":m*8, "delay_axis_retained_samples":int(len(crop)),
                           "predicted_water_or_plane_cells_in_range":int(rt.sum()),
                           "model_worst_local_ground_hann_power_fwhm_m":float(width.max()) if len(width) else None,
                           "model_median_local_ground_hann_power_fwhm_m":float(np.median(width)) if len(width) else None,
                           "observation_ranges_planned_not_requested":True})
        baseline = layout[-1]
        admissible=[q for q in layout[:-1] if q["delay_axis_retained_samples"]>=64 and
                    q["predicted_water_or_plane_cells_in_range"]==baseline["predicted_water_or_plane_cells_in_range"] and
                    q["model_worst_local_ground_hann_power_fwhm_m"]<=GRID_BAND_LIMIT]
        t0=np.datetime64(xml.findtext("Global/Timeline/CollectionStart").rstrip("Z"),"ns")
        return {"date":cfg["date"],"port":cfg["port"],"provider_public_stac":cfg["provider_public_stac"],
                "public_cphd":cfg["public_cphd"],"http_exact_bound_metadata":True,"asset_etag":reader.etag,
                "metadata_bytes_read":reader.count+stac_bytes,"waveform_bytes_read":0,
                "survey_domain":scope,"latency_or_throughput_verification":False,
                "reference_counts_nominal_not_validated_for_short_window":cfg["approximate_reference_counts_from_prior_nominal_screen"],
                "tx_start_mid_stop_utc":[str(t0+np.timedelta64(round(x*1e9),"ns"))+"Z"
                                          for x in (pvp["TxTime"][0],pvp["TxTime"].mean(),pvp["TxTime"][-1])],
                "original_full_frequency_waveform_bytes":expected,"cphd_row_first_index":first,"full_row_frequency_samples":row_samples,
                "df_hz":df,"unaliased_delay_period_microseconds":1e6/df,
                "max_relative_frequency_spacing_spread":float(fixed_spacing),
                "toa_shared_width_microseconds":float(1e6*(upper-lower)),
                "minimum_plan_under_model_only":admissible[0] if admissible else None,"plans":layout}
    finally:
        reader.session.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=HERE/"results.json")
    args=ap.parse_args()
    source=PUBLIC/"newark_march19_bounded_rd/intake.json"
    items = [x for x in json.loads(source.read_bytes())["items"] if x["date"] in DAYS]
    assert len(items)==3
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row,job in zip(items,[pool.submit(assess,q) for q in items]):
            try:
                a=job.result()
                rows.append(a)
                print(a["port"],a["date"],a["minimum_plan_under_model_only"],flush=True)
            except (ValueError, requests.RequestException, TimeoutError) as exc:
                rows.append({"port":row["port"],"date":row["date"],"metadata_check_failed":type(exc).__name__,
                             "waveform_bytes_read":0})
                print(row["port"],row["date"],type(exc).__name__,str(exc),flush=True)
    args.output.write_text(json.dumps({"grid_m":GRID,"power_fwhm_max_m":GRID_BAND_LIMIT,
        "scope":"metadata-only band design, no detection, ranks, AIS reread or negative-label inference",
        "results":rows,"total_waveform_bytes_read":0,"formal_confirmation_scored":False},
                                      indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

