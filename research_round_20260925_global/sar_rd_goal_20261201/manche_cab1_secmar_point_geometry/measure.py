"""Project bounded public SECMAR record locations into the already-read CAB1 VH windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
JOIN_DIR = HERE.parent / "manche_cab1_secmar_operational_raw_join"
JOIN = runpy.run_path(str(JOIN_DIR / "probe.py"))
RAW = JOIN["RAW"]
SOURCE = runpy.run_path(str(HERE.parent / "celtic_82c1_georeferenced_rd" / "public_inputs.py"))
EPOCH = datetime(2020, 12, 27, 6, 6, tzinfo=timezone.utc)
C = 299_792_458
ORBIT = ("https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1B/2020/12/"
         "S1B_OPER_AUX_POEORB_OPOD_20210318T184654_V20201226T225942_20201228T005942.EOF.zip")
GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/12/27/IW/DV/"
       "S1B_IW_GRDH_1SDV_20201227T060644_20201227T060709_024884_02F5F6_CB2C")
INS_NAME = "S1B_AUX_INS_V20160422T000000_G20190130T102942"
INS_URL = "https://sar-mpc.eu/download/7d98c325-39cc-4950-b237-1c3a08071a9f/"


def timestamp(value):
    time = datetime.fromisoformat(value.removeprefix("UTC=").replace("Z", "+00:00"))
    if time.tzinfo is None:
        time = time.replace(tzinfo=timezone.utc)
    return (time - EPOCH).total_seconds()


def transform(lon, lat, height):
    lon, lat = np.deg2rad([lon, lat])
    e2 = 0.0066943799901413165
    radius = 6378137 / np.sqrt(1 - e2 * np.sin(lat)**2)
    return np.array([(radius + height) * np.cos(lat) * np.cos(lon),
                     (radius + height) * np.cos(lat) * np.sin(lon),
                     (radius * (1 - e2) + height) * np.sin(lat)])


def member(data, name, cap):
    with ZipFile(BytesIO(data)) as archive:
        item = archive.getinfo(name)
        assert item.file_size <= cap
        return SOURCE["xml_bytes"](archive.read(item))


def calibration(name):
    urls = ((ORBIT, 1_200_000), (GRD + "/manifest.safe", 30_000),
            (GRD + "/annotation/iw-vh.xml", 1_900_000), (INS_URL, 48_084))
    with ThreadPoolExecutor(4) as pool:
        orbit, manifest, annotation, ins = pool.map(lambda x: SOURCE["read"](*x), urls)
    sources = {v.get("role"): v.get("name").rsplit("/", 1)[-1].removesuffix(".SAFE")
               for v in SOURCE["xml_bytes"](manifest[0]).findall(".//resource")}
    assert sources["Level-0 Product"] == name and sources["AUX_INS"] == INS_NAME
    assert md5(ins[0]).hexdigest() == "c785626b64f12583fe3264addb18deb3"
    timing = member(ins[0], f"{INS_NAME}.SAFE/data/s1b-aux-ins.xml", 6_000_000)
    bias, = [x for x in timing.iter("internalCalibrationParams")
             if (x.findtext("swath"), x.findtext("polarisation")) == ("IW3", "VH")]
    hdr = SOURCE["xml_bytes"](annotation[0])
    assert tuple(hdr.findtext("adsHeader/" + k) for k in
                 ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")) == ("S1B", "24884", "194038", "VH")
    replica, = [x.find("referenceReplica") for x in hdr.findall(".//replicaInformation") if x.findtext("swath") == "IW3"]
    assert replica.findtext("chirpSource") == "Nominal"
    delay = float(timing.findtext(".//deltaTSuppr")) - float(replica.findtext("timeDelay")) - float(bias.findtext("swstBias"))
    states = member(orbit[0], ORBIT.rsplit("/", 1)[-1].removesuffix(".zip"), 8_000_000).findall(".//OSV")
    states = [(t, [float(v.findtext(key)) for key in ("X", "Y", "Z", "VX", "VY", "VZ")])
              for v in states if abs(t := timestamp(v.findtext("UTC"))) < 160]
    time, arrays = map(np.asarray, zip(*states))
    assert len(time) >= 30 and all(np.diff(time) == 10) and time[0] < -130 and time[-1] > 130
    return CubicHermiteSpline(time, arrays[:, :3], arrays[:, 3:], extrapolate=False), delay, [r for _, r in (orbit, manifest, annotation, ins)]


def pulse_window(prev):
    group = prev["group"]
    prefix = f"{RAW['PUBLIC']}{RAW['ZARR']}/burst_{group}/"
    reader = RAW["BoundedReader"]()
    data, http = reader.read(prefix + "zarr.json", size=210_000)
    assert sha256(data).hexdigest() == prev["header"]["sha256"]
    config, ch = reader.read(prefix + "echo/zarr.json", max_bytes=4096)
    desc = json.loads(config)
    packets = RAW["headers_from_prefix"](data)
    times = np.array([(RAW["time_utc"](p) - EPOCH).total_seconds() for p in packets])
    assert len(times) == 32 and list(desc["shape"]) == prev["native_shape"]
    cols = desc["chunk_grid"]["configuration"]["chunk_shape"][1]
    left = max(0, (desc["shape"][1] // cols) // 2 - 1) * cols
    return prev, packets[0], times, left, {"packet_source": prefix + "zarr.json", "bytes": reader.total,
                                          "statuses": [http, ch], "header_sha256": sha256(data).hexdigest(),
                                          "array_sha256": sha256(config).hexdigest()}


def range_samples(orbit, ground, transmit, origin, sample_step):
    tx = np.linalg.norm(orbit(transmit) - ground, axis=1)
    received = transmit + 2 * tx / C
    for _ in range(4):
        path = (tx + np.linalg.norm(orbit(received) - ground, axis=1)) / 2
        received = transmit + 2 * path / C
    assert np.isfinite(path).all()
    return (path - origin) / sample_step


def record_geometry(row, pulse, orbit, delay):
    prev, header, times, left, _ = pulse
    sample_step = C / (2 * prev["range_sample_rate_hz"])
    offset = header["rank"] * header["pri"]
    origin = offset + header["swst"]
    height = [0, -30, 30]
    halfpaths = [range_samples(orbit, transform(float(row["longitude"]), float(row["latitude"]), h),
                               times - shift, (origin + delay) * C / 2, sample_step)
                 for h in height for shift in (offset, origin)]
    point = transform(float(row["longitude"]), float(row["latitude"]), 0)
    nominal = halfpaths[0]
    def radial(t):
        return (orbit(t) - point) @ orbit(t, 1)

    start_search, end_search = times[0] - 75, times[-1] + 75
    zero = brentq(radial, start_search, end_search) if radial(start_search) * radial(end_search) < 0 else None
    stop = left + prev["range_cells"] - 1
    lower = float(np.min(halfpaths) - 50 / sample_step)
    upper = float(np.max(halfpaths) + 50 / sample_step)
    return {"group": prev["group"], "first_and_last_packet_utc": [JOIN["clock"](v).isoformat() for v in prev["first_last_packet_utc"]],
            "static_zero_doppler_utc": datetime.fromtimestamp(EPOCH.timestamp() + zero, timezone.utc).isoformat() if zero is not None else None,
            "first_group_receive_minus_static_zero_doppler_ms": round(1000 * (times[0] - zero), 2) if zero is not None else None,
            "native_source_samples": prev["native_shape"][1], "already_read_rc_column_bounds_zero_based_inclusive": [left, stop],
            "nominal_event_column_at_middle_of_measured_pulses_rounded": int(round(float(np.mean(nominal)))),
            "point_range_sensitivity_column_bounds": [int(np.floor(lower)), int(np.ceil(upper))],
            "entire_sensitivity_inside_native_fast_time": bool(0 <= lower and upper < prev["native_shape"][1]),
            "any_sensitivity_intersects_already_read_rc_columns": bool(lower <= stop and upper >= left)}


def audit(cache):
    previous = json.loads((JOIN_DIR / "receipt.json").read_text(encoding="utf-8"))
    registry = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))["registry"]
    name, geometry = next((n, g) for n, g in registry(cache).items() if n.endswith("CAB1"))
    assert name == previous["same_take_raw_parent"]
    ops, _ = JOIN["active_operations"](*JOIN["product_clock"](name), geometry)
    assert len(ops) == 3
    known = {tuple(v["alert_close_utc"]): JOIN["GROUPS"][v["same_datatake_focused_burst"]["VH"]["physical_burst"]]
             for v in previous["nominal_event_footprint_and_active_interval_match"]}
    with ThreadPoolExecutor(4) as pool:
        conf = pool.submit(calibration, name)
        windows = {row["group"]: pool.submit(pulse_window, row) for row in previous["native_VH_signal_diagnostics"]}
        orbit, delay, proofs = conf.result()
        pulses = {key: future.result() for key, future in windows.items()}
    rows = []
    for row in ops:
        key = tuple(JOIN["clock"](row[v]).isoformat() for v in ("date_heure_reception_alerte", "date_heure_fin_operation"))
        rows.append(record_geometry(row, pulses[known[key]], orbit, delay))
    return {"native_parent": name, "calibration_sources": proofs, "pulse_header_sources": [p[-1] for p in pulses.values()],
            "projected_record_locations": sorted(rows, key=lambda r: (r["group"], r["nominal_event_column_at_middle_of_measured_pulses_rounded"])),
            "sensitivity_height_m": [-30, 0, 30], "range_origin_sensitivity_m": [-50, 50],
            "independent_ship_positions_at_exposure": 0, "unambiguously_illuminated_event_points": None,
            "additional_echo_sample_bytes": 0, "local_georeferenced_measured_area_km2": None,
            "additional_formal_scored_area_km2": 0, "independent_whole_scene_score": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    result = audit(args.cache)
    args.receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


