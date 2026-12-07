"""Reconstruct local native IW1 sampling support for the four public Klaipeda berth points."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import runpy
import sys
from zipfile import ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from shapely.geometry import Point, Polygon
from zstandard import ZstdDecompressor

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / "baltic_5996_whole_water_steering"
sys.path.insert(0, str(BASE))
BALTIC = runpy.run_path(str(BASE / "measure.py"))
SRC = BALTIC["SOURCE"]
GEO = BALTIC["GEO"]
OLD = BALTIC["OLD"]
OLD["frames"].__globals__["earth"] = BALTIC["earth"]
BASE_SOURCE = BALTIC["collect"].__globals__
PORT = runpy.run_path(str(PUBLIC / "baltic_klaipeda_actual_port_clock" / "probe.py"))
AUX = runpy.run_path(str(PUBLIC / "baltic_production_antenna_support" / "study.py"))
INS = runpy.run_path(str(PUBLIC / "baltic_ground_search" / "official_auxiliary.py"))
GROUP = 14
ROOT = BASE_SOURCE["ROOT"] + f"burst_{GROUP}/"
BERTHS = ("3", "80a", "100", "143")
PULSES = 64
C = 299_792_458
RANGE_GUARD_M = 50
POINTING_DEG = .05
MAX_ECHO_BYTES = 4_800_000
TIMING_CONCEPT = "G3621647611-ASF"


def geometry_inputs():
    bounds, berth_receipt = PORT["read"](PORT["BERTHS"], 90_000)
    features = json.loads(bounds)["features"]
    anchors = {str(item["properties"]["number"]).strip().lower(): item["geometry"]["coordinates"]
               for item in features if str(item["properties"]["number"]).strip().lower() in BERTHS}
    assert set(anchors) == set(BERTHS) and len(features) == 131
    catalog, catalog_receipt = PORT["read"](PORT["CMR"] + "granules.umm_json", 30_000, query={"concept_id": TIMING_CONCEPT, "page_size": 1})
    metadata = json.loads(catalog)["items"][0]["umm"]
    foot = metadata["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]["Boundary"]["Points"]
    shape = Polygon([(row["Longitude"], row["Latitude"]) for row in foot])
    assert all(shape.covers(Point(*point)) for point in anchors.values())
    attributes = {row["Name"]: row["Values"][0] for row in metadata["AdditionalAttributes"]}
    assert attributes["BURST_ID_FULL"].endswith("264937_IW1") and attributes["POLARIZATION"] == "VV"
    window = metadata["TemporalExtent"]["RangeDateTime"]
    start = SRC.sec(attributes["AZIMUTH_TIME"])
    mid = start + (int(attributes["LINES_PER_BURST"]) - 1) * float(attributes["AZIMUTH_TIME_INTERVAL"]) / 2
    return anchors, (SRC.sec(window["BeginningDateTime"]), SRC.sec(window["EndingDateTime"]), mid), [berth_receipt, catalog_receipt]


def native_headers():
    a, a_receipt = SRC.read(ROOT + "echo/zarr.json", 4_000)
    meta = json.loads(a)
    assert meta["shape"] == [1409, 23802] and meta["chunk_grid"]["configuration"]["chunk_shape"] == [89, 1488]
    raw, raw_receipt = SRC.read(ROOT + "zarr.json?kl_iw1_head_bytes=2900000", 2_900_000,
                                prefix=2_900_000, class_="packet_metadata")
    items = SRC.packets(raw, meta["shape"][0])
    time = np.asarray([packet["coarse_time"] - BASE_SOURCE["GPS"] + packet["fine_time"] for packet in items])
    header = items[0]
    columns = ("rank", "pri", "swst", "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate", "swath_number",
               "samples_per_line", "range_decimation")
    assert (header["swath_number"], header["range_decimation"]) == (10, 8)
    for idx, p in enumerate(items):
        assert p["pri_count"] == header["pri_count"] + idx and p["sync_marker_valid"] and not p["error_flag"]
        assert p["signal_type_name"] == "echo" and all(p[k] == header[k] for k in columns)
    assert max(abs(np.diff(time) - header["pri"])) < 1/65536
    addresses = np.asarray([p["azimuth_beam_address"] for p in items])
    assert set(np.diff(addresses)) <= {0, 1}
    return header, time, addresses, meta, [a_receipt, raw_receipt]


def gain():
    from urllib.parse import urljoin, urlsplit
    import requests
    mpc = AUX["MPC_PUBLIC"]
    with requests.Session() as session:
        session.trust_env = False
        session.auth = lambda r: r
        with session.get(mpc, allow_redirects=False, stream=True, timeout=(7, 15)) as r:
            assert r.status_code in (302, 303, 307)
            url = urljoin(mpc, r.headers.get("Location", ""))
    parsed = urlsplit(url)
    assert parsed.scheme == "https" and parsed.hostname == "obs.eu-nl.otc.t-systems.com"
    assert parsed.path.endswith(f"/{AUX['CAL']}.SAFE.zip")
    size = AUX["ARCHIVE_BYTES"]
    b, h = AUX["download"](url, size, 206, {"Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"})
    assert len(b) == size and h["Content-Range"] == f"bytes 0-{size-1}/{size}" and md5(b).hexdigest() == AUX["ARCHIVE_MD5"]
    with ZipFile(BytesIO(b)) as archive:
        item = archive.getinfo(f"{AUX['CAL']}.SAFE/data/s1a-aux-cal.xml")
        assert item.file_size < 6_000_000
        xml = AUX["parse_xml"](archive.read(item))
    row, = [v for v in xml.findall(".//calibrationParams")
            if (v.findtext("swath"), v.findtext("polarisation")) == ("IW1", "VV")]
    pattern = row.find("azimuthAntennaPattern")
    values = np.fromstring(pattern.findtext("values"), sep=" ")
    step = float(pattern.findtext("azimuthAngleIncrement"))
    angles = (np.arange(len(values)) - len(values)//2) * step
    bands = {k: AUX["crossings"](angles, values, k) for k in (3, 6)}
    return bands, dict(url=mpc, http=206, bytes=len(b), sha256=sha256(b).hexdigest())


def instrument(grd):
    b = INS["get_archive"]()
    summary = INS["summarize"](b)
    with ZipFile(BytesIO(b)) as archive:
        xml = SRC.xml_bytes(archive.read(f"{INS['NAME']}.SAFE/data/s1a-aux-ins.xml"))
    swath, = [e for e in xml.findall(".//swathParams") if e.findtext("swath") == "IW1"]
    rate = float(swath.findtext("radarParams/azimuthSteeringRate"))
    assert abs(rate - float(grd.findtext(".//azimuthSteeringRate"))) < 1e-9
    ins, = [e for e in xml.iter("internalCalibrationParams")
            if (e.findtext("swath"), e.findtext("polarisation")) == ("IW1", "VV")]
    replica, = [e.find("referenceReplica") for e in grd.findall(".//replicaInformation") if e.findtext("swath") == "IW1"]
    assert replica.findtext("chirpSource") == "Nominal"
    delay = float(xml.findtext(".//deltaTSuppr")) - float(replica.findtext("timeDelay")) - float(ins.findtext("swstBias"))
    return rate, delay, dict(url=summary["public_mpc_endpoint"], http=206, bytes=len(b), sha256=sha256(b).hexdigest())


def calculate(anchors, coverage, native, orbit, attitudes, eo, tile, wave, beam):
    h, times, codes, array, _ = native
    rate, bias, _ = wave
    assert abs(times[0] - coverage[0]) < 20e-6
    fs = 4 * 37.53472224e6 * 3/7
    step = C/(2*fs)
    chirp = round(h["tx_pulse_length"]*fs)
    t_hold = h["rank"]*h["pri"]
    r0 = (t_hold + h["swst"] + bias)*C/2
    header_fit = float(np.polyfit(times, codes, 1)[0])
    steer = {"focused_midpoint": rate * (times - coverage[2]),
             "beam_address": rate * (codes - 511.5)/header_fit}
    tx = (times-t_hold, times-t_hold-h["swst"])
    axis, attitude_checks = OLD["frames"](orbit, times, attitudes, eo)
    axes = [OLD["bracketed_axes"](axis, cont) for cont in tx]
    lon = np.asarray([anchors[k][0] for k in BERTHS])
    lat = np.asarray([anchors[k][1] for k in BERTHS])
    geoid = BALTIC["altitude"](tile, lon, lat)
    site_results, windows = {}, {}
    for k, lo, la, z in zip(BERTHS, lon, lat, geoid, strict=True):
        distance, low, high = [], [], []
        for offset in (-10, 0, 10):
            point = GEO.xyz(np.array([[lo]]), np.array([[la]]), np.array([[z+offset]]))
            for clock, (ax, early, late, _) in zip(tx, axes, strict=True):
                r, a, b = BALTIC["geometry"](orbit, point, clock[None, None, :], ax, early, late)
                distance.append((r[0, 0] - r0)/step)
                low.append(a[0, 0])
                high.append(b[0, 0])
        paths = np.asarray(distance)
        bounds = np.asarray(low).min(axis=0), np.asarray(high).max(axis=0)
        rlo = np.floor(paths.min(axis=0) - RANGE_GUARD_M/step)
        rhi = np.ceil(paths.max(axis=0) + RANGE_GUARD_M/step)
        valid_range = (rlo >= 0) & (rhi + chirp <= array["shape"][1])
        pending, totals = {}, {}
        for decibels, (left, right) in beam.items():
            margins = {label: np.minimum(bounds[0]-v-left, right-bounds[1]+v) - POINTING_DEG
                       for label, v in steer.items()}
            margins["both"] = np.minimum(margins["focused_midpoint"], margins["beam_address"])
            for key, margin in margins.items():
                margin = np.where(valid_range, margin, -np.inf)
                w = sliding_window_view(margin, PULSES).min(axis=1)
                n = int(np.argmax(w))
                totals[f"{decibels}dB_{key}"] = int(np.count_nonzero(w >= 0))
                if w[n] >= 0:
                    which = slice(n,n+PULSES)
                    pending[f"{decibels}dB_{key}"] = dict(start=n, last=n+PULSES-1,
                        time_utc=[SRC.iso(times[n]), SRC.iso(times[n+PULSES-1])],
                        range_bins=[int(rlo[which].min()), int(rhi[which].max())], minimum_margin_deg=float(w[n]))
        selected = next((key for key in ("3dB_both", "6dB_both", "3dB_focused_midpoint", "6dB_focused_midpoint",
                                         "3dB_beam_address", "6dB_beam_address") if key in pending), None)
        if selected:
            windows[k] = pending[selected]
        site_results[k] = dict(valid_range_pulses=int(valid_range.sum()), eligible_64_pulse_starts=totals,
                               best_window_by_model=pending, wave_read_choice=selected)
    return site_results, windows, chirp, fs, attitude_checks, header_fit


def echo(native, windows, chirp_n, rate):
    h, _, _, meta, _ = native
    height, width = meta["chunk_grid"]["configuration"]["chunk_shape"]
    nrows, ncols = meta["shape"]
    required = {
        k: {(i, j) for i in range(w["start"]//height, w["last"]//height+1)
            for j in range(w["range_bins"][0]//width, (w["range_bins"][1] + chirp_n - 1)//width+1)}
        for k, w in windows.items()
    }
    keys = set().union(*required.values())
    assert len(keys) * 240_000 <= MAX_ECHO_BYTES
    def fetch(key):
        i,j = key
        b, rec = SRC.read(ROOT + f"echo/c/{i}/{j}", 240_000, class_="echo")
        data = ZstdDecompressor().decompress(b, max_output_size=8*height*width)
        count = len(data)//8
        shape = (height,width) if count == height*width else (min(nrows-i*height,height), min(ncols-j*width,width))
        assert shape[0]*shape[1] == count
        return key, np.frombuffer(data,dtype="<c8").reshape(shape), rec
    with ThreadPoolExecutor(8) as pool:
        pairs = list(pool.map(fetch, sorted(keys)))
    blocks = {key: v for key,v,_ in pairs}
    receipts = [r for _,_,r in pairs]
    t = np.arange(chirp_n)/rate
    chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(chirp_n)
    result = {}
    for name, w in windows.items():
        row, col = w["start"], w["range_bins"][0]
        selected = sorted(required[name])
        rows = sorted({i for i,_ in selected})
        first_col = min(j for _,j in selected)
        iq = np.vstack([np.hstack([blocks[i,j][:min(height,nrows-i*height)] for a,j in selected if a==i]) for i in rows])
        i = row-rows[0]*height
        j = col-first_col*width
        n = w["range_bins"][1]-col+1
        cut = iq[i:i+PULSES,j:j+n+chirp_n-1]
        assert cut.shape == (PULSES,n+chirp_n-1) and np.isfinite(cut).all() and cut.imag.any()
        rc, out, proof = BALTIC["API"]["SWANSEA"]["compress"](cut,chirp)
        probes = [(0, 0), (32, n//2), (63, n-1)]
        taper = np.hanning(PULSES)
        error = max(abs(out[i, j] - np.dot(np.exp(-2j*np.pi*(i-PULSES//2)*np.arange(PULSES)/PULSES),
                                           rc[:, j]*taper)/np.sqrt(PULSES)) for i,j in probes) / np.abs(out).max()
        assert error < 2e-12
        result[name] = dict(rd_shape=list(out.shape), native_complex_nonzero=int(np.count_nonzero(cut)),
                            computed_checks=proof | {"direct_dft_max_relative_error": float(error)},
                            chunk_count=len(selected))
    pairwise = []
    for a, b in combinations(windows, 2):
        x,y = windows[a],windows[b]
        common_pulses = max(0, min(x["last"],y["last"]) - max(x["start"],y["start"]) + 1)
        shared_bins = max(0, min(x["range_bins"][1],y["range_bins"][1]) -
                          max(x["range_bins"][0],y["range_bins"][0]) + 1)
        pairwise.append(dict(berths=[a,b], pulse_rows_shared=common_pulses, rd_range_bins_shared=shared_bins,
                             native_cells_shared=common_pulses*shared_bins, storage_chunks_shared=len(required[a]&required[b])))
    return result, receipts, pairwise


def audit():
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(f) for f in (geometry_inputs, native_headers, BASE_SOURCE["orbit"],
                BASE_SOURCE["earth_orientation"], BASE_SOURCE["geoid"], gain)]
        grd_job = pool.submit(BASE_SOURCE["one_grd"], BASE_SOURCE["GRDS"][0])
        (anchors, coverage, geo_proofs), native, (orbit, orbit_receipt), (eo, eo_receipt), (tile, tile_receipts), (beam, cal_receipt) = [f.result() for f in jobs]
        grd, binding, grd_receipts = grd_job.result()
    assert binding["Level-0 Product"] == BASE_SOURCE["RAW"]
    wave = instrument(grd)
    attitude = grd.findall(".//attitudeList/attitude")
    at = np.array([SRC.sec(x.findtext("time")) for x in attitude])
    q = np.array([[float(x.findtext(k)) for k in ("q0","q1","q2","q3")] for x in attitude])
    assert set(x.findtext("frame") for x in attitude) == {"GM2000"}
    results, windows, chirp, fs, checks, address_fit = calculate(anchors, coverage, native, orbit, (at,q), eo, tile, wave, beam)
    print("GEOMETRY", {k: (v["wave_read_choice"], v["eligible_64_pulse_starts"]) for k,v in results.items()}, flush=True)
    diagnostics, echoes, overlaps = echo(native, windows, chirp, fs)
    stats = dict(group=GROUP, official_burst=TIMING_CONCEPT, nominal_geometry_clock=[SRC.iso(t) for t in coverage],
                 native_utc=[SRC.iso(native[1][0]), SRC.iso(native[1][-1])], native_packets=len(native[1]),
                 first_pulse_minus_nominal_microseconds=round(1e6*(native[1][0]-coverage[0]), 3),
                 native_array_shape=native[3]["shape"], beam_intervals_deg=beam, inward_guard_deg=POINTING_DEG,
                 range_uncertainty_m=RANGE_GUARD_M, fs_hz=fs, chirp_samples=chirp, steering_rate_deg_s=wave[0],
                 timing_bias_seconds=wave[1], measured_address_rate_per_s=address_fit,
                 technical_attitude_control=checks, binding=binding, exact_production_instrument_document_read=False,
                 sites=results, waveforms=diagnostics, source_object_count=len(echoes), pulse_and_range_window_overlaps=overlaps,
                 echo_bytes=sum(r["bytes"] for r in echoes),
                 absolute_electrical_pointing_verified=False, new_independent_vessel_centres=0,
                 new_formal_scored_water_km2=0, local_georeferenced_water_area_km2=None,
                 public_inputs=geo_proofs+native[-1]+[orbit_receipt, eo_receipt, cal_receipt, wave[2]]+
                     tile_receipts+grd_receipts+echoes)
    return stats


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    opts = cli.parse_args()
    result = audit()
    opts.receipt.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")




