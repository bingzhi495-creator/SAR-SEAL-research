"""Measure Baltic plan sensitivity using the production azimuth antenna calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "baltic_azimuth_support"))
import azimuth_support as geo

STOCK = "S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996"
SLICES = {
    25: "S1A_IW_GRDH_1SDV_20250724T045959_20250724T050024_060221_077BCD_6B29",
    31: "S1A_IW_GRDH_1SDV_20250724T050024_20250724T050049_060221_077BCD_2A91",
}
GRD = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/"
CAL = "S1A_AUX_CAL_V20190228T092500_G20240327T102320"
INS = "S1A_AUX_INS_V20231201T000000_G20250116T092837"
MPC_PUBLIC = "https://sar-mpc.eu/download/aba4c7b4-72bc-4680-b82e-6735182c2527/"
ARCHIVE_BYTES = 626_089
ARCHIVE_MD5 = "e52f432c4d801879aad0a68cf29fdfb1"
WIDTH = 0.23
SPAN = 0.60
TIME_SLACK_S = 30e-6
AXIS_BIASES = (-0.05, 0.0, 0.05)
SIZES = (32, 64, 96, 128)


def load(folder, name):
    return json.loads((PUBLIC / folder / name).read_bytes())


def download(url, cap, expected_status=200, headers=None):
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, stream=True, allow_redirects=False, timeout=(7, 18), headers=headers) as response:
            if response.status_code != expected_status:
                raise ValueError(f"Unexpected HTTP {response.status_code} from {urlsplit(url).hostname}")
            body = response.raw.read(cap + 1)
            if len(body) > cap or (response.headers.get("Content-Length") and
                                   int(response.headers["Content-Length"]) != len(body)):
                raise ValueError("Public data length did not verify")
            return body, response.headers


def parse_xml(content):
    root = ET.fromstring(content)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def manifests():
    answers = {}
    for group, scene in SLICES.items():
        source = GRD + scene + "/manifest.safe"
        data, headers = download(source, 40_000)
        root = parse_xml(data)
        roles = ("AUX_CAL", "AUX_INS", "AUX_PP1", "Level-0 Product")
        resources = {node.get("role"): node.get("name").rsplit("/", 1)[-1].removesuffix(".SAFE")
                     for node in root.findall(".//resource") if node.get("role") in roles}
        assert set(resources) == set(roles)
        assert resources["AUX_CAL"] == CAL and resources["AUX_INS"] == INS
        assert resources["Level-0 Product"].split("_")[-3:-1] == STOCK.split("_")[-3:-1]
        answers[str(group)] = {"url": source, "bytes": len(data), "etag": headers.get("ETag"),
                               "sha256": sha256(data).hexdigest(), "production_inputs": resources,
                               "exact_raw_parent": resources["Level-0 Product"] == STOCK}
    assert answers["25"]["exact_raw_parent"] and not answers["31"]["exact_raw_parent"]
    return answers


def crossings(angle, gain, attenuation):
    peak = int(np.argmax(gain))
    level = gain[peak] - attenuation
    left = np.flatnonzero(gain[:peak] < level)[-1]
    right = peak + np.flatnonzero(gain[peak:] < level)[0]
    lo = np.interp(level, gain[left:left + 2], angle[left:left + 2])
    hi = np.interp(level, gain[right - 1:right + 1][::-1], angle[right - 1:right + 1][::-1])
    return [float(lo), float(hi)]


def calibrated_table():
    with requests.Session() as session:
        session.trust_env = False
        with session.get(MPC_PUBLIC, allow_redirects=False, stream=True, timeout=(7, 15)) as response:
            if response.status_code not in (302, 303, 307):
                raise ValueError("MPC did not redirect to its archive delivery service")
            location = urljoin(MPC_PUBLIC, response.headers.get("Location", ""))
    parsed = urlsplit(location)
    expected = f"/s1ece-archive/s1website/S1A/AUX_CAL/2019/02/28/{CAL}.SAFE.zip"
    if (parsed.scheme, parsed.hostname, parsed.path) != ("https", "obs.eu-nl.otc.t-systems.com", expected):
        raise ValueError("MPC archive path did not match the public production name")
    byte_range = f"0-{ARCHIVE_BYTES - 1}"
    data, headers = download(location, ARCHIVE_BYTES, 206,
                             {"Range": f"bytes={byte_range}", "Accept-Encoding": "identity"})
    assert headers["Content-Range"] == f"bytes {byte_range}/{ARCHIVE_BYTES}"
    assert len(data) == ARCHIVE_BYTES and md5(data).hexdigest() == ARCHIVE_MD5
    with ZipFile(BytesIO(data)) as archive:
        entry = archive.getinfo(f"{CAL}.SAFE/data/s1a-aux-cal.xml")
        assert entry.file_size <= 6_000_000
        xml = parse_xml(archive.read(entry))
    row, = [x for x in xml.findall(".//calibrationParams")
            if x.findtext("swath") == "IW3" and x.findtext("polarisation") == "VV"]
    table = row.find("azimuthAntennaPattern")
    gain = np.fromstring(table.findtext("values"), sep=" ")
    increment = float(table.findtext("azimuthAngleIncrement"))
    assert len(gain) == int(table.find("values").get("count")) and len(gain) % 2 == 1
    assert increment > 0 and np.isfinite(gain).all()
    angle = (np.arange(len(gain)) - len(gain)//2) * increment
    intervals = {str(db): crossings(angle, gain, db) for db in (3, 6)}
    assert intervals["6"][0] <= intervals["3"][0] < intervals["3"][1] <= intervals["6"][1]
    return {"url": MPC_PUBLIC, "name": CAL, "compressed_bytes": len(data),
            "md5": ARCHIVE_MD5, "sha256": sha256(data).hexdigest(), "points": len(gain),
            "increment_deg": increment, "peak_angle_deg": float(angle[np.argmax(gain)]),
            "intervals_deg": intervals}


def samples_for_geometry(ocean):
    plan = load("baltic_sea_chunk_support", "chunk_support.json")
    data = ocean.read_bytes()
    assert sha256(data).hexdigest() == plan["ocean_source_sha256"]
    sea = geo.marine_polygon(json.loads(data), geo.DOMAIN)
    reader = geo.Reader()
    region = geo.make_valid(geo.shape(reader.json(geo.POLAND, 800_000, params=geo.WFS_OPTIONS)["features"][0]["geometry"]))
    inventory = {x["group"]: x for x in load("baltic_rf_free_coverage", "coverage.json")["groups"]}
    focused = {entry["id"]: entry for entry in geo.focused(reader)}
    polygons = {g: geo.transform(geo.segmentize(focused[inventory[g]["slc_burst"]]["polygon"]
                                               .intersection(sea).intersection(region), .01),
                                 geo.plot_project) for g in SLICES}
    left, bottom, right, top = geo.unary_union(list(polygons.values())).bounds
    grid = geo.GRID_M
    x, y = np.meshgrid(np.arange(np.floor(left / grid), np.ceil(right / grid)) * grid + grid / 2,
                       np.arange(np.floor(bottom / grid), np.ceil(top / grid)) * grid + grid / 2)
    xy = np.column_stack((x.ravel(), y.ravel()))
    half = grid / 2
    tiles = geo.box(xy[:, 0] - half, xy[:, 1] - half, xy[:, 0] + half, xy[:, 1] + half)
    wet = geo.covers(geo.transform(geo.segmentize(sea, .01), geo.plot_project)
                     .buffer(-geo.NEIGHBOR_M * geo.MAP_STRETCH), tiles)
    orbit, receipt = geo.official_orbit()
    geo.SOURCE_TIME_SLACK_S = TIME_SLACK_S
    geo_choices = plan["options"]["2000"]["3000"]["group_details"]
    groups = {}
    for g in SLICES:
        source = inventory[g]
        idx = np.flatnonzero(wet & geo.covers(polygons[g], tiles))
        p, v, _ = geo.states(source, orbit)
        xyz = geo.ecef(xy[idx])
        lo, hi = geo.migration(xyz, p)
        _, _, left, right, valid = geo.needed_chunks(source, lo, hi, geo.NEIGHBOR_BOUND_M + .2 + geo.DELAY_MARGIN_M)
        cols = geo_choices[str(g)]["storage_columns"]
        assert cols == list(range(8))
        kept = valid & (left >= cols[0]) & (right <= cols[-1])
        groups[g] = (idx[kept], xyz[kept], p, v, source["pri_seconds"])
    return groups, len(xy), reader.used + receipt["orbit_transport_received_bytes"]


def geometry_counts(xyz, positions, velocity, pri, antenna, rate):
    duration = (len(positions) - 1) * pri
    centred = np.arange(len(positions)) * pri - duration / 2
    old = 2 * SPAN / duration
    bounds = antenna["intervals_deg"]
    conditions = {"nominal_original": (old, -WIDTH / 2, WIDTH / 2),
                  "official_3dB_same_sweep": (old, *bounds["3"]),
                  "official_6dB_centred": (rate, *bounds["6"])}
    conditions.update({f"official_3dB_axis_{bias:+.2f}": (rate, bounds["3"][0] + bias, bounds["3"][1] + bias)
                       for bias in AXIS_BIASES})
    conditions["official_3dB_same_window_all_axes"] = (
        rate, bounds["3"][0] + max(AXIS_BIASES), bounds["3"][1] + min(AXIS_BIASES))
    conditions["official_6dB_same_window_all_axes"] = (
        rate, bounds["6"][0] + max(AXIS_BIASES), bounds["6"][1] + min(AXIS_BIASES))
    radii = {name: geo.NEIGHBOR_M for name in conditions}
    for m in (0, 400):
        center = f"official_3dB_centred_azimuth_radius_{m}m"
        common = f"official_3dB_same_window_all_axes_azimuth_radius_{m}m"
        conditions[center] = conditions["official_3dB_axis_+0.00"]
        conditions[common] = conditions["official_3dB_same_window_all_axes"]
        radii[center] = radii[common] = m
    counts = {name: np.zeros(len(xyz), dtype=int) for name in conditions}
    unit = velocity / np.linalg.norm(velocity, axis=1)[:, None]
    for start in range(0, len(xyz), 128):
        block = slice(start, start + 128)
        displacement = xyz[block, None, :] - positions[None, :, :]
        distance = np.linalg.norm(displacement, axis=2)
        squint = np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij", displacement, unit) / distance))
        allowances = {}
        for m in set(radii.values()):
            extent = geo.CELL_SLACK_M + m
            allowances[m] = np.rad2deg(np.arcsin(extent / (distance - extent))).max(axis=1)
        for name, (sweep, lo, hi) in conditions.items():
            delta = squint - sweep * centred
            assert np.max(np.diff(delta, axis=1)) < 0
            safe = allowances[radii[name]][:, None] + TIME_SLACK_S * (sweep + .60)
            inside = (delta >= lo + safe) & (delta <= hi - safe)
            counts[name][block] = np.maximum(0, inside.sum(axis=1) - 2 * geo.GUARD_PULSES)
    common = counts["official_3dB_same_window_all_axes"]
    assert all(np.all(common <= counts[f"official_3dB_axis_{a:+.2f}"]) for a in AXIS_BIASES)
    assert np.all(counts["official_3dB_axis_+0.00"] <= counts["official_6dB_centred"])
    assert np.all(common <= counts["official_6dB_same_window_all_axes"])
    for prefix, full in (("official_3dB_centred", counts["official_3dB_axis_+0.00"]),
                         ("official_3dB_same_window_all_axes", common)):
        assert np.all(full <= counts[prefix + "_azimuth_radius_400m"])
        assert np.all(counts[prefix + "_azimuth_radius_400m"] <= counts[prefix + "_azimuth_radius_0m"])
    return counts


def run(ocean):
    with ThreadPoolExecutor(3) as pool:
        sources = pool.submit(manifests)
        cal = pool.submit(calibrated_table)
        physical = pool.submit(samples_for_geometry, ocean)
        manifest_records = sources.result()
        antenna = cal.result()
        groups, n, metadata = physical.result()
    signal = load("baltic_full64_signal_validation", "clock_geometry.json")
    assert signal["both_bursts_all_science_support"] and signal["total_numerically_valid_64_pulse_range_windows"] == 46_385_292
    instrument = load("baltic_ground_search", "official_auxiliary.json")
    rate = instrument["iw3_azimuth_steering_rate_deg_per_second"]
    layers = {}
    per_group = {}
    for g, (indices, xyz, p, v, pri) in groups.items():
        counts = geometry_counts(xyz, p, v, pri, antenna, rate)
        per_group[str(g)] = {name: [int(np.count_nonzero(pulses >= size)) for size in SIZES]
                             for name, pulses in counts.items()}
        for name, pulses in counts.items():
            for size in SIZES:
                mask = layers.setdefault((name, size), np.zeros(n, dtype=bool))
                mask[indices[pulses >= size]] = True
    area = {name: [np.count_nonzero(layers[(name, size)]) * geo.TILE_KM2 for size in SIZES]
            for name in counts}
    assert area["nominal_original"][1] == signal["after_nominal_km2"]["range_wet_nominal_tops_64_pulses"]
    return {"area_km2": area, "pulses": SIZES, "group_counts": per_group, "manifests": manifest_records,
            "production_calibration": antenna, "centred_proxy_rate_deg_s": rate,
            "proxy_rate_source": instrument["archive_name"], "production_ins_access_verified": False,
            "geometry_metadata_bytes": metadata, "new_waveform_bytes": 0,
            "absolute_beam_boresight_measured": False, "engineering_area_km2": None,
            "formal_confirmation_scored": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.ocean)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    print(json.dumps(result["area_km2"]), flush=True)
