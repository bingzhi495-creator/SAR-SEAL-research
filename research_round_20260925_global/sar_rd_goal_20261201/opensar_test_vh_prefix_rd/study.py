
"""Read a bounded, fixed public author TEST prefix and validate its complex RD support."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import requests
import zstandard


BASE = ("https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/"
        "resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/test/")
LABEL_BYTES = 222_414
PREFIX_BYTES = 48 * 1024**2
TOTAL_SIGNAL_BYTES = 4_226_758_338
PREVIOUS_SHA = "fcdf9748397bf1b578f8537be2b598064f0e82f9381af208f9a53d130341a2f4"
PRODUCT = "S1A_IW_SLC__1SDV_20200126T052956_20200126T053026_030967_038E50_4681"
FILE = re.compile(r"(s1a)-iw-raw-s-(vh)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})-IW([123])-VD_(\d+)_rescaled\.npy")
TAPER = np.hanning(64)


def fetch(suffix, size, total=None):
    url = BASE + suffix
    headers = {"Accept-Encoding": "identity"}
    if total is not None:
        headers["Range"] = f"bytes=0-{size - 1}"
    with requests.get(url, headers=headers, stream=True, auth=lambda req: req, timeout=(8, 38)) as response:
        response.raise_for_status()
        body = response.raw.read(size + 1)
        expected_range = f"bytes 0-{size - 1}/{total}" if total else None
        if (response.status_code != (206 if total else 200)
                or response.headers.get("Content-Range") != expected_range or len(body) != size):
            raise ValueError("Unexpected published response range or size")
    return body, dict(url=url, sha256=sha256(body).hexdigest(), bytes=size,
                      http=response.status_code, content_range=expected_range)


def members(raw, partial):
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(raw)) as reader, \
            tarfile.open(fileobj=reader, mode="r|") as archive:
        current = None
        try:
            for item in archive:
                if not item.isfile():
                    continue
                current = item.name
                if item.size > 8 * 1024**2:
                    raise ValueError("Unexpected member size")
                with archive.extractfile(item) as member:
                    data = member.read()
                if len(data) != item.size:
                    raise ValueError("Unexpected extracted member size")
                yield item.name, data
                current = None
        except tarfile.ReadError as error:
            if "unexpected end" not in str(error).lower() or current is None:
                raise
            partial.append(current)


def read_labels(payload):
    partial = []
    labels = {}
    for member, body in members(payload, partial):
        chip, = re.fullmatch(r"labels/DB_OPENSAR_VD_(\d+)\.xml", member).groups()
        if chip in labels:
            raise ValueError("Duplicate test label")
        labels[chip] = ET.fromstring(body)
    if len(labels) != 1065 or partial:
        raise ValueError("Incomplete author test label archive")
    return labels


def read_rd(array):
    pulses = np.lib.stride_tricks.sliding_window_view(array, 64, axis=0)[::16]
    time = pulses.astype(np.complex128) * TAPER
    spectrum = np.fft.fftshift(np.fft.fft(time, axis=2, norm="ortho"), axes=2)
    t = np.sum(np.abs(time)**2, axis=2)
    f = np.sum(np.abs(spectrum)**2, axis=2)
    error = float(np.linalg.norm(f - t) / np.linalg.norm(t))
    if error >= 1e-12:
        raise ValueError("Parseval check of actual RD changed")
    return len(pulses), error


def bounds(node):
    return [int(node.findtext(k)) for k in ("Top", "Bottom", "Left", "Right")]


def observed_window(waveform, t, r):
    if not (32 <= t <= waveform.shape[0] - 32 and 16 <= r < waveform.shape[1] - 16):
        return False
    window = waveform[t - 32:t + 32, r - 16:r + 17]
    nonzero = np.abs(window) > 0
    return bool(nonzero.any(axis=0).all() and nonzero.any(axis=1).all())


def match_labels(label, waveform, state):
    for obj in label.findall(".//List_of_ships/Ship"):
        confidence = obj.findtext("Confidence", "").upper()
        role = {"True": "ship", "False": "explicit_nonship"}.get(obj.findtext("Is_Vessel"))
        if role is None or confidence not in ("HIGH", "MEDIUM"):
            continue
        state["raw_counts"][f"{role}_{confidence.lower()}"] += 1
        center = obj.find("Centroid_Position")
        position = tuple(float(center.findtext(k)) for k in ("SARData_Line", "SARData_Sample"))
        state["roles"].setdefault(position, set()).add(role)
        box = obj.find("BoundingBox_RC_Local")
        if box is None:
            continue
        a, b, l, r = bounds(box)
        _, _, slc_l, slc_r = bounds(obj.find("BoundingBox"))
        if not (a <= b and l <= r and l == slc_l - 1 and r == slc_r - 1):
            raise ValueError("Released range axes fail consistency check")
        pulse, rng = (a + b) // 2 - 1, (l + r) // 2
        if (observed_window(waveform, pulse, rng) and observed_window(waveform, pulse + 1, rng)
                and a <= pulse - 31 <= pulse + 32 <= b):
            state["supported"].add(position)
            if all(label.findtext("SARData/" + k, "").isdigit()
                   for k in ("L0_burst_id", "L1_burst_id")):
                state["indexed"].add(position)


def run():
    with ThreadPoolExecutor(2) as pool:
        signal = pool.submit(fetch, "test_range_compressed_rescaled.tar.zst", PREFIX_BYTES, TOTAL_SIGNAL_BYTES)
        label = pool.submit(fetch, "test_labels.tar.zst", LABEL_BYTES)
        lab, lab_proof = label.result()
        metadata = read_labels(lab)
        data, proof = signal.result()
    if sha256(data[:262144]).hexdigest() != PREVIOUS_SHA:
        raise ValueError("Prior independently verified 256-KiB hash mismatch")
    partial, rows, widths, chips, errors = [], [], [], set(), []
    total_windows = 0
    state = {"raw_counts": Counter(), "roles": {}, "supported": set(), "indexed": set()}
    for name, body in members(data, partial):
        sensor, pol, start, stop, orbit, acquisition, swath, chip = FILE.fullmatch(Path(name).name).groups()
        if chip in chips:
            raise ValueError("Duplicate waveform")
        chips.add(chip)
        label = metadata[chip]
        expect = label.findtext("SARData/SARProduct")
        source = expect.split("_")
        if not (expect == PRODUCT and label.findtext("SARData/SLCSwath").upper().removeprefix("IW") == swath == "1"
                and source[0] == sensor.upper() and source[7:9] == [orbit, acquisition.upper()]
                and max(source[5], start.upper()) < min(source[6], stop.upper())):
            raise ValueError("A waveform does not match the declared same-polarization source stratum")
        array = np.load(BytesIO(body), allow_pickle=False)
        if (array.dtype != np.dtype("<c8") or array.ndim != 2 or array.shape[1] != 512
                or array.shape[0] < 64 or not np.isfinite(array).all() or not np.any(array)):
            raise ValueError("Invalid measured complex array")
        rows.append(array.shape[0])
        widths.append(array.shape[1])
        window_count, error = read_rd(array)
        total_windows += window_count
        errors.append(error)
        match_labels(label, array, state)
    roles = state["roles"]
    if any(len(v) != 1 for v in roles.values()) or len(partial) != 1:
        raise ValueError("Label class disagreement or unexpected prefix closure")
    def count(keys):
        return dict(Counter(next(iter(roles[key])) for key in keys))
    return dict(source=proof, labels=lab_proof, author_test_xml=len(metadata), entirely_read_vh_crops=len(chips),
                mother_product=PRODUCT, sub_swath="IW1", polarization="VH", archive_prefix_piloting_only=True,
                pulse_rows_min_max=[min(rows), max(rows)], range_columns=sorted(set(widths)),
                waveform_rd_64_hann_complete_hop_16_windows=total_windows,
                independent_per_column_energy_max_relative_rms=max(errors),
                complete_member_count=len(chips), trailing_member_partial=True, old_prefix_sha256=PREVIOUS_SHA,
                raw_label_records_by_role_and_confidence=dict(state["raw_counts"]),
                unique_label_centers_by_role=count(roles),
                unique_labels_full_nonzero_64_by_33_support=count(state["supported"]),
                unique_supported_labels_with_published_l0_l1_burst_ids=count(state["indexed"]),
                independent_doppler_labels=False, added_formally_scored_water_km2=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = run()
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt))

