"""Anonymous metadata-only admission for the fixed Wettzell site."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "valencia_rd_footprint"))
import footprint as geo
from coverage import BUCKET, LISTING, Reader, packet_json, stamp, utc

SITE = (12.8783, 49.1447)
HEIGHTS = np.array([600., 660., 750.])
TAKE = int("06A51D", 16)
TARGET = stamp("2024-07-03T05:18:36Z")
ORBIT = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
         "S1A_OPER_AUX_POEORB_OPOD_20240723T070843_V20240702T225942_20240704T005942.EOF")
PRODUCT = "s1a-iw-raw-s-vv-20240703t051829-20240703t051901-054592-06a51d.zarr"
GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/7/3/IW/DV/"
       "S1A_IW_GRDH_1SDV_20240703T051832_20240703T051857_054592_06A51D_1DFA")
AUX = "https://sar-mpc.eu/download/2828035c-792f-4ded-be74-a4caecb63169/"
AUX_NAME = "S1A_AUX_INS_V20190228T092500_G20211103T111906"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
WIDTH = 32
GUARD_M = 1250.
C = 299792458.
SCIENCE_CAP = 2 * 1024**2


def read(url, cap, *, exact=None, params=None):
    headers = {"Accept-Encoding": "identity"}
    if exact:
        headers["Range"] = f"bytes={exact[0]}-{exact[1]}"
    for proxy in (False, True):
        try:
            with requests.Session() as s:
                s.auth = lambda req: req
                s.trust_env = proxy
                with s.get(url, headers=headers, params=params, stream=True, timeout=(5, 10)) as response:
                    response.raise_for_status()
                    length = int(response.headers.get("Content-Length", "0"))
                    lohi = response.headers.get("Content-Range", "")
                    if (exact and (response.status_code != 206 or not lohi.startswith(f"bytes {exact[0]}-{exact[1]}/"))
                            or length > cap):
                        raise ValueError("Unexpected public range")
                    body = response.raw.read(cap + 1, decode_content=True)
                    receipt = dict(url=url, resolved_url=urlsplit(response.url)._replace(query="", fragment="").geturl(), bytes=len(body),
                                   status=response.status_code, content_range=lohi, sha256=sha256(body).hexdigest())
                if not body or len(body) > cap or (exact and len(body) != exact[1] - exact[0] + 1):
                    raise ValueError("Invalid payload size")
                return body, receipt
        except (requests.RequestException, TimeoutError, ValueError):
            if proxy:
                raise


def clean_xml(body):
    xml = ET.fromstring(body)
    for node in xml.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return xml


def catalogue():
    query = (
        f"DatatakeID eq {TAKE} and PlatformSerialIdentifier eq 'A' and PolarisationChannels eq 'VV' "
        "and ContentDate/Start ge 2024-07-03T05:18:25Z and ContentDate/Start lt 2024-07-03T05:19:04Z "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;POINT({SITE[0]} {SITE[1]})')"
    )
    body, receipt = read(CDSE, 12_288, params={"$filter": query, "$top": 20})
    rows = [r for r in json.loads(body)["value"] if r["SwathIdentifier"] == "IW2"]
    if len(rows) != 2 or not all(shape(r["GeoFootprint"]).covers(Point(SITE)) for r in rows):
        raise ValueError("Official burst geometry missing")
    fields = ("Id", "RelativeBurstID", "BeginningDateTime", "AzimuthTime", "ParentProductName",
              "OrbitDirection", "RelativeOrbitNumber")
    selected = [{k: r[k] for k in fields if k in r} for r in rows]
    return sorted(selected, key=lambda r: r["BeginningDateTime"]), receipt


def reference():
    manifest, manifest_read = read(GRD + "/manifest.safe", 40_000)
    annotation, ann_read = read(GRD + "/annotation/iw-vv.xml", 262144, exact=(0, 262143))
    if AUX_NAME.encode() not in manifest or b"06A51D" not in manifest:
        raise ValueError("Production AUX linkage is missing")
    header = re.search(rb"<adsHeader>.*?</adsHeader>", annotation, re.S)
    if header is None:
        raise ValueError("GRD annotation header missing")
    h = clean_xml(header.group())
    if tuple(h.findtext(k) for k in ("missionId", "missionDataTakeId", "absoluteOrbitNumber", "polarisation")) != (
            "S1A", str(TAKE), "54592", "VV"):
        raise ValueError("GRD annotation fails exact parent-identity check")
    replica_list = re.search(rb"<replicaInformationList\b.*?</replicaInformationList>", annotation, re.S)
    if replica_list is None:
        raise ValueError("GRD replica list unavailable")
    r, = [p.find("referenceReplica") for p in clean_xml(replica_list.group()) if p.findtext("swath") == "IW2"]
    if r.findtext("chirpSource") != "Nominal":
        raise ValueError("Non-nominal production reference replica")
    ann_read.update(replica_delay_s=float(r.findtext("timeDelay")), replica_source=r.findtext("chirpSource"))
    return dict(manifest=manifest_read, annotation=ann_read)


def production():
    # The official redirect contains a complete bounded ZIP with a content-range receipt.
    archive, receipt = read(AUX, 222773, exact=(0, 222772))
    with ZipFile(BytesIO(archive)) as z:
        xml, = [n for n in z.namelist() if n.endswith(".xml") and "/data/" in n]
        node = clean_xml(z.read(xml))
    swath, = [r for r in node.iter("swathParams") if r.findtext("swath") == "IW2"]
    internal, = [r for r in node.iter("internalCalibrationParams")
                 if r.findtext("swath") == "IW2" and r.findtext("polarisation") == "VV"]
    result = {k: float(internal.findtext(k)) for k in ("timeDelay", "swstBias", "azimuthTimeBias")}
    result.update({k: float(node.findtext(k)) for k in ("deltaTXLatch", "deltaTSuppr", "radarFrequency")})
    result["steering_deg_per_s"] = float(swath.findtext("radarParams/azimuthSteeringRate"))
    receipt["name_bound_to_grd_manifest"] = AUX_NAME
    return result, receipt


def orbit():
    geo.ORBIT = ORBIT
    body, total, received_range, etag = geo.exact_orbit_bytes(1020000, 240000)
    rows = []
    for m in re.finditer(rb"<OSV>.*?</OSV>", body, flags=re.S):
        x = ET.fromstring(m.group())
        delta = (stamp(x.findtext("UTC").removeprefix("UTC=") + "+00:00") - TARGET).total_seconds()
        if abs(delta) > 38:
            continue
        if x.findtext("Quality") != "NOMINAL" or int(x.findtext("Absolute_Orbit")) != 54592:
            raise ValueError("Precise orbit identity mismatch")
        rows.append((delta, [float(x.findtext(k)) for k in ("X", "Y", "Z")],
                     [float(x.findtext(k)) for k in ("VX", "VY", "VZ")]))
    time, xyz, vel = zip(*rows, strict=True)
    if not np.all(np.diff(time) == 10.) or not time[0] < -20 < 20 < time[-1]:
        raise ValueError("Insufficient bracketing state vectors")
    return CubicHermiteSpline(time, xyz, vel, extrapolate=False), dict(
        url=ORBIT, bytes=len(body), total_object_bytes=total, content_range=received_range, etag=etag,
        sha256=sha256(body).hexdigest(), nominal_vectors=len(rows), absolute_orbit=54592)


def raw_plan(group, selected_burst, orb, rate):
    reader = Reader()
    root = f"{BUCKET}{PRODUCT}/burst_{group}/"
    meta = reader.json(root + "echo/zarr.json", 4096)
    if meta["shape"] != [1548, 24098] or meta["data_type"] != "complex64":
        raise ValueError("Unexpected public nominal echo geometry")
    prefix, _ = reader.read(root + "zarr.json", 98304, span=(0, 98304))
    start_packet = next(packet_json(prefix.decode("ascii")))[2]
    first = utc(start_packet)
    time_delta = abs((first - stamp(selected_burst["BeginningDateTime"])).total_seconds())
    if not time_delta <= 20.e-6 or start_packet["swath_number"] != 11:
        raise ValueError("Actual acquisition packet fails official SLC binding")
    length = meta["shape"][0]
    a, b = meta["chunk_grid"]["configuration"]["chunk_shape"]
    n = np.arange(length)
    pri = start_packet["pri"]
    time = (first - TARGET).total_seconds() + pri * n
    pos = orb(time)
    vel = orb(time, 1)
    unit = vel / np.linalg.norm(vel, axis=1)[:, None]
    lon, lat = np.deg2rad(SITE)
    normal = np.array([np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)])
    points = geo.ground_xyz(np.array([SITE])) + HEIGHTS[:, None] * normal
    offset = points[:, None, :] - pos
    slant = np.linalg.norm(offset, axis=2)
    look = np.rad2deg(np.arcsin(np.einsum("hnd,nd->hn", offset, unit) / slant))
    error = np.max(np.abs(look - rate*(time - np.mean(time))), axis=0)
    starts = n[10:length-WIDTH+1]
    starts = starts[starts//a == (starts + WIDTH-1)//a]
    worst = np.max(np.lib.stride_tricks.sliding_window_view(error, WIDTH), axis=1)[starts]
    window_start = int(starts[np.argmin(worst)])
    row = window_start // a
    center = 1736 * (window_start + WIDTH // 2)
    first_byte = max(0, center-150000)
    last_byte = min(center+150000, 2800000)
    packet_region, _ = reader.read(root + "zarr.json", last_byte-first_byte, span=(first_byte,last_byte))
    records = [p for _, _, p in packet_json(packet_region.decode("ascii"))
               if window_start <= (p["pri_count"] - start_packet["pri_count"]) < window_start+WIDTH]
    if [p["pri_count"] - start_packet["pri_count"] for p in records] != list(range(window_start, window_start+WIDTH)):
        raise ValueError("Planned window is not fully validated from source packets")
    if not all(p["sync_marker_valid"] and p["signal_type_name"] == "echo" and not p["error_flag"] and
               p["rank"] == start_packet["rank"] and p["swst"] == start_packet["swst"] and p["pri"] == pri
               for p in records):
        raise ValueError("Invalid or variable actual planned packet settings")
    sampling = 4. * 37.53472224e6 * (4. / 11.)
    step = C / (2. * sampling)
    chirp = round(sampling * start_packet["tx_pulse_length"])
    origin = C / 2. * (start_packet["rank"] * pri + start_packet["swst"])
    theory = slant[:, window_start:window_start+WIDTH]
    lags = (theory - origin) / step
    lo, hi = (float(np.min(lags)), float(np.max(lags)))
    columns = range(int((lo-GUARD_M/step)//b), int((hi+GUARD_M/step+chirp)//b)+1)
    listing = reader.json(f"{LISTING}{PRODUCT}/burst_{group}/echo/c?recursive=true&limit=500", 96000)
    found = {r["path"]: r["size"] for r in listing if r["type"] == "file"}
    sizes = {str(x): found[f"{PRODUCT}/burst_{group}/echo/c/{row}/{x}"] for x in columns}
    return dict(rf_group=group, first_packet_utc=first.isoformat(), first_packet_minus_cdse_abs_s=time_delta,
                official_burst=selected_burst, shape=meta["shape"], storage_chunk=[a,b], packet_rank=start_packet["rank"],
                packet_configuration=start_packet["instrument_configuration_id"], pri_s=pri, swst_s=start_packet["swst"],
                range_chirp_samples=chirp, slant_sample_spacing_m=step, estimated_lag_bounds= [lo, hi],
                worst_nominal_residual_deg=float(np.min(worst)), selected_zero_based_pulse_indices=[window_start,window_start+WIDTH-1],
                selected_pulse_utc=[utc(records[i]).isoformat() for i in (0,-1)],
                selected_actual_beam_commands=[records[i]["azimuth_beam_address"] for i in (0,-1)],
                storage_row=row, storage_columns_objects_and_compressed_bytes=sizes,
                prospective_raw_bytes=sum(sizes.values()), actual_waveform_bytes=0, metadata_bytes=reader.used)


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fn) for fn in (catalogue, reference, production, orbit)]
        (cdse, cdse_receipt), ref, (aux, aux_receipt), (orb, orbit_receipt) = [j.result() for j in jobs]
        selected = [pool.submit(raw_plan, group, burst, orb, aux["steering_deg_per_s"])
                    for group, burst in zip((8, 11), cdse, strict=True)]
        plans = [j.result() for j in selected]
    delta = aux["deltaTSuppr"] - ref["annotation"]["replica_delay_s"] - aux["swstBias"]
    receipt = dict(state="independent_public_site_metadata_admission_no_signal_or_absolute_reference",
                   reflector_apex_coordinates_verified=False, actual_waveform_bytes=0,
                   actual_ground_or_maritime_area_km2=None, physical_transfer_outcome=None,
                   coarse_geometry_height_hypotheses_m=HEIGHTS.tolist(), slant_guard_m=GUARD_M,
                   locked_production_correction={"delta_tau_s": delta, "one_way_shift_to_subtract_m": C/2.*delta},
                   cdse=cdse_receipt, reference=ref, production_aux_source=aux_receipt, production_values=aux,
                   precise_orbit=orbit_receipt, plans=plans, raw_total_cap_bytes=SCIENCE_CAP,
                   both_window_raw_bytes=sum(plan["prospective_raw_bytes"] for plan in plans))
    (HERE / "admission.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                         encoding="utf8")
    print(json.dumps({"id": "Wettzell", "delta_m": C/2.*delta, "windows": [
        (p["rf_group"], p["selected_zero_based_pulse_indices"], p["storage_row"],
         p["storage_columns_objects_and_compressed_bytes"], p["worst_nominal_residual_deg"]) for p in plans]}))


if __name__ == "__main__":
    main()
