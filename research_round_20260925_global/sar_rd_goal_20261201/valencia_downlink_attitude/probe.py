"""Verify exact same-take VH GRD attitude metadata without opening radar arrays."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"valencia_port_target_window"))

import target_window as target

GRD_NAME = "S1C_IW_GRDH_1SDV_20250505T180149_20250505T180214_002199_004AB4_741D"
GRD_URL = f"https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2025/5/5/IW/DV/{GRD_NAME}/annotation/iw-vh.xml"
GRD_PREFIX = 262144
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_CONDITION = ("startswith(Name,'S1C_OPER_AUX_PROQUA') and "
                  "ContentDate/Start le 2025-05-05T18:01:53.277000Z and "
                  "ContentDate/End ge 2025-05-05T18:01:53.356000Z")
TARGET_UTC = datetime.fromisoformat("2025-05-05T18:01:52+00:00")


def utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).replace(tzinfo=timezone.utc)


def seconds(value):
    return (utc(value)-TARGET_UTC).total_seconds()


def exact_prefix():
    end = GRD_PREFIX-1
    headers = {"Range": f"bytes=0-{end}", "Accept-Encoding": "identity"}
    with requests.Session() as s:
        s.trust_env = False
        with s.get(GRD_URL, headers=headers, auth=lambda r:r, allow_redirects=False,
                   stream=True, timeout=(6, 15)) as r:
            if (r.status_code != 206 or r.headers.get("Content-Range") != f"bytes 0-{end}/1747499"
                    or r.headers.get("Content-Length") != str(GRD_PREFIX)):
                raise ValueError("Did not receive the expected official annotation interval")
            body = r.raw.read(GRD_PREFIX)
            etag = r.headers.get("ETag")
    if len(body) != GRD_PREFIX or not etag:
        raise ValueError("Truncated or unidentified annotation prefix")
    return body, etag


def element(blob, tag):
    pattern = rb"<"+tag+rb"(?: |>)"
    start = re.search(pattern, blob)
    closing = b"</" + tag + b">"
    stop = blob.find(closing, start.start()) + len(closing)
    return ET.fromstring(blob[start.start():stop])


def read_attitude(blob, etag):
    header = element(blob, b"adsHeader")
    binding = {k: header.findtext(k) for k in ("missionId", "productType", "polarisation",
               "absoluteOrbitNumber", "missionDataTakeId", "mode")}
    if list(binding.values()) != ['S1C', 'GRD', 'VH', '2199', '19124', 'IW']:
        raise ValueError("Official attitude is from the wrong product")
    attitude = element(blob, b"attitudeList")
    labels = [q.findtext("time")+"Z" for q in attitude]
    ts = np.array([seconds(x) for x in labels])
    frames = {q.findtext("frame") for q in attitude}
    quats = np.array([[float(q.findtext(k)) for k in ('q0', 'q1', 'q2', 'q3')] for q in attitude])
    angles = np.array([[float(q.findtext(k)) for k in ('roll', 'pitch', 'yaw')] for q in attitude])
    angular_rates = np.array([[float(q.findtext(k)) for k in ('wx', 'wy', 'wz')] for q in attitude])
    processing = element(blob, b"processingInformation")
    sources = {k: processing.findtext(k) for k in ("attitudeDataFileUsed", "attitudeSource",
               "orbitDataFileUsed", "orbitSource", "bistaticDelayCorrectionApplied")}
    if (len(labels) != int(attitude.get('count')) or frames != {'GM2000'} or not np.all(np.diff(ts) > 0)
            or not np.isfinite(quats).all() or not np.isfinite(angles).all() or not np.isfinite(angular_rates).all()
            or sources['attitudeDataFileUsed'] != 'false' or sources['attitudeSource'] != 'Downlink'):
        raise ValueError("Published downlink attitude source or ordering did not verify")
    norm_error = abs(np.linalg.norm(quats, axis=1)-1.)
    if max(norm_error) > 1e-6:
        raise ValueError("Published attitude quaternions are not near unit length")
    out = dict(product=binding, url=GRD_URL, exact_grd_http_206_bytes=len(blob), etag=etag,
               grd_prefix_sha256=sha256(blob).hexdigest(), processing_fields=sources,
               attitude_rows=len(quats), attitude_frame=next(iter(frames)),
               first_last_attitude_utc=[labels[0], labels[-1]], attitude_interval_min_max_seconds=[min(np.diff(ts)), max(np.diff(ts))],
               max_published_quaternion_norm_error=float(max(norm_error)))
    return out, ts, labels, quats, angles


def windows_and_check(ts, labels, quats, eular, orbit):
    later = json.loads((ROOT/"valencia_port_target_window"/"target_window.json").read_bytes())
    earlier = json.loads((ROOT/"valencia_grd_second_locality"/"geometry_lock.json").read_bytes())
    cfg = json.loads((ROOT/"valencia_rd_footprint"/"footprint.json").read_bytes())["groups"]["8"]
    rank_pri = cfg["rank"]*cfg["pri_s"]
    offset_tx = rank_pri+cfg["swst_s"]
    norm = quats/np.linalg.norm(quats, axis=1)[:,None]
    # Adjacent orientation dots and relative rotation magnitudes do not depend on
    # a global component permutation or inversion. Absolute axes do.
    flips = np.sum(norm[1:]*norm[:-1], axis=1) < 0
    norm *= np.r_[1, np.cumprod(np.where(flips, -1, 1))][:, None]
    stage = Slerp(ts, Rotation.from_quat(norm))
    results = {}
    for row, source in (("y3", earlier["selected_utc"]), ("y4", later["selected_source_utc"])):
        tt = np.array([seconds(t) for t in source])
        lhs = int(np.searchsorted(ts, tt[0] - offset_tx)) - 1
        rhs = int(np.searchsorted(ts, tt[-1]))
        rec_t = stage(tt)
        tx_t = stage(tt-offset_tx)
        results[row] = dict(receive_utc=source, approximate_transmit_before_receive_s=offset_tx,
                            bracketing_attitude_records_utc=[labels[lhs], labels[rhs]],
                            measured_surrounding_quaternions={
                                labels[lhs]: quats[lhs].tolist(), labels[rhs]: quats[rhs].tolist()},
                            nearest_published_attitude_seconds_from_receive=float(np.min(abs(tt[:, None]-ts[None, :]))),
                            slerp_rx_orientation_change_deg=float(np.rad2deg((rec_t[0].inv()*rec_t[1]).magnitude())),
                            slerp_rx_tx_orientation_separation_deg_at_endpoints=np.rad2deg((tx_t.inv()*rec_t).magnitude()).tolist())
    return results, rotation_sanity(orbit, ts, norm, eular)


def rotation_sanity(orbit, ts, quat, angles):
    """Falsify unqualified frame/axes combinations, with a coarse Earth rotation."""
    test_i = int(np.searchsorted(ts, 1.0))
    t = ts[test_i]
    p = orbit(t)
    v = orbit(t, 1)
    julian_day_minus_j2000 = (TARGET_UTC.timestamp()+t)/86400+2440587.5-2451545.
    theta = (280.46061837+360.98564736629*julian_day_minus_j2000) % 360
    eci = Rotation.from_euler('z', theta, degrees=True)
    nadir = -eci.apply(p)/np.linalg.norm(p)
    vel = eci.apply(v+np.cross([0., 0., 7.292115e-5], p))
    vel -= (nadir@vel)*nadir
    vel /= np.linalg.norm(vel)
    right = np.cross(nadir, vel)
    def angle(a, b):
        return float(np.rad2deg(np.arccos(np.clip(a@b, -1., 1.))))
    signatures = {}
    for tag, q in (('q3_scalar', quat[test_i]), ('q0_scalar', np.roll(quat[test_i], -1))):
        for name, rot in (('active', Rotation.from_quat(q)), ('inverse', Rotation.from_quat(q).inv())):
            x, _, z = rot.as_matrix().T
            rpy_diff = (rot.as_euler('xyz', degrees=True)-angles[test_i]+180.)%360.-180.
            signatures[f'{tag}_{name}'] = dict(positive_x_angle_to_orbit_velocity_deg=angle(x, vel),
                     positive_z_angle_from_nadir_deg=angle(z, nadir), positive_z_dot_right=float(z@right),
                     xyz_Euler_difference_to_grd_roll_pitch_yaw_deg=rpy_diff.tolist())
    return dict(method="coarse GMST only, UTC substituted for UT1, no precession nutation or polar motion",
                x_z_mount_assumption_source="S1A CPOD 2017, no authenticated S1C mounting convention inferred",
                adopted_as_absolute_s1c_antenna_transform=False,
                orientation_cases=signatures)


def catalogue():
    query = {"$filter": CDSE_CONDITION, "$select": "Id,Name,ContentDate,S3Path,ContentLength,Online", "$top": 10}
    with requests.Session() as s:
        s.trust_env = False
        with s.get(CATALOGUE, params=query, auth=lambda r:r, timeout=(6, 15), stream=True) as r:
            r.raise_for_status()
            data = r.raw.read(50000, decode_content=True)
    results = json.loads(data)["value"]
    return dict(url=CATALOGUE, filter=CDSE_CONDITION, bounded_anonymous_response_bytes=len(data),
                covering_catalog_product_count=len(results), matching_records=results)


def raw_header():
    reader = target.Reader()
    url = f"{target.BUCKET}{target.model.PRODUCT}/burst_8/zarr.json"
    head, total = reader.read(url, 32768, span=(0,32768))
    records = [q for _,_,q in target.packet_json(head.decode('ascii'))]
    if not records or not all("data_word_index" in q for q in records):
        raise ValueError("Could not verify the same-group published word-index field")
    fields = sorted(set().union(*(q.keys() for q in records)))
    return dict(url=url, exact_anonymous_prefix_bytes=len(head), object_bytes=total, parsed_records=len(records),
                retained_fields_with_word_in_name=[k for k in fields if 'word' in k.lower()],
                attitude_word_values_available_in_sampled_packet_headers=False,
                sha256=sha256(head).hexdigest())


def run():
    with ThreadPoolExecutor(4) as work:
        grd = work.submit(exact_prefix)
        cdse = work.submit(catalogue)
        header = work.submit(raw_header)
        orbit = work.submit(target.orbit_with_body_retry)
        summary, ts, labels, quats, angles = read_attitude(*grd.result())
        trajectory, orbit_receipt = orbit.result()
        windows, sanity = windows_and_check(ts, labels, quats, angles, trajectory)
        result = dict(state="actual_same_take_downlink_attitude_metadata_verified",
                      product_grd_attitude=summary, cdse_aux_proqua=cdse.result(),
                      rfinject_exported_group_8_headers=header.result(), pulses=windows,
                      frame_convention_diagnostic=sanity, public_orbit=orbit_receipt, waveform_bytes=0,
                      ais_read=False, absolute_beam_axis_verified=False, actual_scoring_area_km2=None)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    (HERE/"attitude.json").write_text(payload, encoding='utf8')
    print(payload, flush=True)


if __name__ == "__main__":
    run()
