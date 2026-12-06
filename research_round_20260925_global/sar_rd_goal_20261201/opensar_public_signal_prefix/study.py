"""Decode bounded public OpenSAR Insight train/validation archive prefixes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import requests
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local_rd_input"))
from frames import HOP, TAPER, WINDOW_LENGTH, analyze, synthesize


BASE = ("https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/"
        "resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/")
SIZES = {
    "train": {"labels": 466628, "raw": 18249079426, "range_compressed_rescaled": 10395354466},
    "val": {"labels": 54390, "raw": 2317216722, "range_compressed_rescaled": 1393837268},
}
PREFIX = 8 * 1024**2
VALIDATION_RC_PREFIX = 48 * 1024**2
MEMBER = re.compile(
    r"(s1[ab])-iw-raw-s-(vv|vh)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})-IW([123])-VD_(\d+)(\.dat|_rescaled\.npy)"
)


def prefix_members(stream, ended):
    """Return only complete regular files from a possibly truncated tar stream."""
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        last = None
        try:
            for member in archive:
                if not member.isfile():
                    continue
                if member.size > 64 * 1024**2:
                    raise ValueError("Unexpected archive member size")
                last = member.name
                with archive.extractfile(member) as body:
                    payload = body.read()
                if len(payload) != member.size:
                    raise ValueError("Invalid member length")
                yield member, payload
                last = None
        except tarfile.ReadError as error:
            if "unexpected end" not in str(error).lower():
                raise
            ended.append(last)


def fetch_archive(fold, kind):
    size = SIZES[fold][kind]
    limit = size if kind == "labels" else PREFIX
    if (fold,kind) == ("val","range_compressed_rescaled"):
        limit = VALIDATION_RC_PREFIX
    url = f"{BASE}{fold}/{fold}_{kind}.tar.zst"
    headers = {"Range": f"bytes=0-{limit-1}", "Accept-Encoding": "identity"}
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, stream=True, auth=lambda r:r, timeout=(9, 36)) as reply:
                reply.raise_for_status()
                if reply.status_code != 206 or reply.headers.get("Content-Range") != f"bytes 0-{limit-1}/{size}":
                    raise ValueError("Unexpected HTTP response extent")
                body = reply.raw.read(limit + 1)
                status, extent = reply.status_code, reply.headers["Content-Range"]
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    if len(body) != limit:
        raise ValueError("Unexpected actual byte count")
    return body, dict(url=url, status=status, content_range=extent, bytes=len(body), sha256=sha256(body).hexdigest())


def compressed_members(body, ended):
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(body)) as stream:
        yield from prefix_members(stream, ended)


def label_map(body, fold):
    ended = []
    result = {}
    for member, payload in compressed_members(body, ended):
        name = re.fullmatch(r"labels/DB_OPENSAR_VD_(\d+)\.xml", member.name)
        if name is None or name[1] in result:
            raise ValueError("Unexpected or duplicate label basename")
        result[name[1]] = ET.fromstring(payload)
    if ended or len(result) != {"train":2671,"val":311}[fold]:
        raise ValueError("Incomplete public label archive")
    return result


def samples(payload, kind):
    if kind == "raw":
        rows, columns = struct.unpack_from("<II", payload)
        if not (64 <= rows <= 2048 and 512 <= columns <= 8192) or len(payload) != 8 + rows * columns * 8:
            raise ValueError("Invalid published raw crop dimensions")
        array = np.frombuffer(payload, dtype="<c8", offset=8).reshape(rows, columns)
    else:
        array = np.load(BytesIO(payload), allow_pickle=False)
        if array.ndim != 2 or array.dtype != np.dtype("<c8") or array.shape[1] != 512 or len(array) < 64:
            raise ValueError("Unexpected published distance-compressed array type or shape")
    if not np.isfinite(array).all() or not np.any(array):
        raise ValueError("Waveform must have finite nonzero energy")
    return array


def verify_rd(array):
    spectrum, centers = analyze(array)
    restored = synthesize(spectrum, centers, len(array))
    sample_energy = np.sum(abs(array.astype(np.complex128))**2)
    reconstruction = np.sqrt(np.sum(abs(restored.astype(np.complex128)-array)**2) / sample_energy)
    pad = np.pad(array.astype(np.complex128), ((32,31),(0,0)))
    index = [0, len(centers)//2, len(centers)-1]
    spans = np.stack([pad[i*HOP:i*HOP+WINDOW_LENGTH, :] for i in index])
    expected = np.fft.fftshift(np.fft.fft(spans * TAPER[None,:,None], axis=1, norm="ortho"), axes=1)
    fft_error = np.linalg.norm(expected-spectrum[index]) / np.linalg.norm(expected)
    time_energy = np.sum(abs(spans * TAPER[None,:,None])**2, axis=1)
    doppler_energy = np.sum(abs(spectrum[index].astype(np.complex128))**2, axis=1)
    energy_error = np.linalg.norm(time_energy-doppler_energy) / np.linalg.norm(time_energy)
    if max(reconstruction,fft_error,energy_error) > 1e-6:
        raise ValueError("Independent RD verification exceeded relative tolerance")
    return dict(windows=len(centers), input_reconstruction_relative_rms=float(reconstruction),
                independent_fft_relative_rms=float(fft_error), range_energy_relative_rms=float(energy_error))


def label_keys(label, raw_fields):
    sensor, _, raw_start, raw_stop, orbit, take, swath, _, _ = raw_fields
    product = label.findtext("SARData/SARProduct")
    slc = product.split("_")
    if ((sensor.upper(), orbit, take.upper(),swath)
            != (slc[0],slc[7],slc[8],label.findtext("SARData/SLCSwath"))):
        raise ValueError("Public sample name disagrees with its labeled platform/orbit/data take/swath")
    l0 = label.findtext("SARData/L0_burst_id", default="")
    l1 = label.findtext("SARData/L1_burst_id", default="")
    geom = label.find("ProcessingData/Corner_Coord")
    origin = [int(geom.findtext(name).split()[0]) for name in ("SARData_Line","SARData_Sample")]
    roles = Counter()
    centers_match, nominal_range_box_matches, explicit_centers = 0, 0, 0
    for obj in label.findall(".//List_of_ships/Ship"):
        role = obj.findtext("Is_Vessel")
        role = {"True":"ship","False":"explicit_nonship"}.get(role,"unknown")
        roles[role] += 1
        center = obj.find("Centroid_Position")
        if center is None:
            continue
        local = [float(center.findtext(name)) for name in ("Scene_Line","Scene_Sample")]
        global_ = [float(center.findtext(name)) for name in ("SARData_Line","SARData_Sample")]
        agrees = all(np.isclose(o + p - 1, q, rtol=0, atol=1e-5) for o,p,q in zip(origin,local,global_))
        in_focused = all(1 <= p <= 512 for p in local)
        centers_match += agrees and in_focused
        explicit_centers += role != "unknown"
        rc = obj.find("BoundingBox_RC_Local")
        slc_box = obj.find("BoundingBox")
        if rc is not None and slc_box is not None:
            bounds = [rc.findtext(side) for side in ("Left","Right")]
            if all(b and b.lstrip("-").isdigit() for b in bounds):
                nominal_range_box_matches += all(int(b)==int(slc_box.findtext(side))-1
                                                 for side,b in zip(("Left","Right"),bounds))
    overlap = max(raw_start.upper(),slc[5]) < min(raw_stop.upper(),slc[6])
    return product, dict(published_l0_group_present=l0.isdigit(), published_l1_group_present=l1.isdigit(),
                         product_rounded_time_intersection=overlap, xml_identity_roles=dict(roles),
                         explicit_centers=explicit_centers, local_global_centers_match=int(centers_match),
                         nominal_slant_range_box_edges_match=int(nominal_range_box_matches))


def read_signals(fold, kind, labels, anchors=None):
    body, proof = fetch_archive(fold, kind)
    ended, rows = [], {}
    for member, payload in compressed_members(body, ended):
        match = MEMBER.fullmatch(Path(member.name).name)
        if not match or match[8] not in labels or match[9] != (".dat" if kind == "raw" else "_rescaled.npy"):
            raise ValueError("Unknown signal archive member")
        sensor, pol, start, end, orbit, take, swath, chip, extension = match.groups()
        key = (chip,pol)
        if key in rows:
            raise ValueError("Nonunique chip/polarization within prefix")
        product, label_info = label_keys(labels[chip], match.groups())
        array = samples(payload, kind)
        row = dict(chip=chip, polarization=pol, sub_swath=f"IW{swath}", shape=list(array.shape),
                   raw_parent_key=[sensor,start,end,orbit,take,swath], slc=product, label=label_info,
                   waveform_bytes=len(payload), waveform_sha256=sha256(payload).hexdigest())
        if kind != "raw":
            row["rd_verification"] = verify_rd(array)
            if anchors is not None:
                row["geometry"] = anchors(array, labels[chip], pol)
        rows[key] = row
    return dict(prefix=proof, complete_signal_members=len(rows), last_member_partial=bool(ended)), rows


def study_fold(fold):
    label_bytes, label_proof = fetch_archive(fold, "labels")
    labels = label_map(label_bytes, fold)
    with ThreadPoolExecutor(max_workers=2) as pool:
        raw_job = pool.submit(read_signals, fold, "raw", labels)
        rc_job = pool.submit(read_signals, fold, "range_compressed_rescaled", labels)
        raw_proof, raw = raw_job.result()
        rc_proof, rc = rc_job.result()
    matched = [a for a in raw.keys() & rc.keys() if raw[a]["raw_parent_key"] == rc[a]["raw_parent_key"]]
    paired_pol = sorted(chip for chip, pol in rc if pol == "vh" and (chip,"vv") in rc
                        and rc[chip,"vh"]["raw_parent_key"] == rc[chip,"vv"]["raw_parent_key"]
                        and rc[chip,"vh"]["shape"] == rc[chip,"vv"]["shape"])
    return dict(labels=label_proof, labels_count=len(labels), raw_archive=raw_proof,
                range_compressed_archive=rc_proof, raw=list(raw.values()), range_compressed=list(rc.values()),
                raw_rc_exact_member_pairs=len(matched),
                same_row_count_in_exact_pairs=sum(raw[k]["shape"][0]==rc[k]["shape"][0] for k in matched),
                paired_rc_polarizations=paired_pol)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(SIZES,pool.map(study_fold,SIZES)))
    payload = dict(protocol="public train and val only", standard_signal_prefix_limit_bytes=PREFIX,
                   validation_rc_prefix_limit_bytes=VALIDATION_RC_PREFIX,
                   nominal_labels_are_independent_Doppler_truth=False, training_updates=0,
                   added_scored_area_km2=0, folds=results)
    args.output.write_bytes((json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))
