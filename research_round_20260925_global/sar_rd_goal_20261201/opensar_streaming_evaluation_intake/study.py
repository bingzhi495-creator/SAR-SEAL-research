"""Read and verify a small number of geographically held-out OpenSAR complex crops."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import runpy
import tarfile
import time

import numpy as np
import requests
import zstandard

HERE = Path(__file__).resolve().parent
COMMON = runpy.run_path(str(HERE.parent / "opensar_test_vh_prefix_rd" / "study.py"))
TARGETS = {"1D44", "2228"}
MAX_BYTES = 1024**3
MAX_SELECTED = 8
MAX_SECONDS = 120
BLOCK = 262_144
MIB = 1024**2


class PrefixReader:
    def __init__(self, raw, limit):
        self.raw = raw
        self.remaining = limit
        self.bytes = 0
        self.digest = sha256()
        self.first_digest = sha256()
        self.deadline = time.monotonic() + MAX_SECONDS

    def read(self, size):
        if time.monotonic() > self.deadline:
            raise TimeoutError("Public stream time limit")
        data = self.raw.read(min(size, self.remaining))
        if not data and self.remaining:
            raise ConnectionError("Public stream ended before the advertised prefix")
        self.digest.update(data)
        if self.bytes < BLOCK:
            self.first_digest.update(data[:BLOCK - self.bytes])
        self.bytes += len(data)
        self.remaining -= len(data)
        return data


def inspect(prefix, labels):
    catalog = Counter()
    checked = {key: [] for key in sorted(TARGETS)}
    seen = set()
    reason = "archived_tar_end"
    before = time.monotonic()
    decoder = zstandard.ZstdDecompressor(max_window_size=8 * MIB)
    try:
        with decoder.stream_reader(prefix, read_size=BLOCK, closefd=False) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for item in archive:
                    if not item.isfile():
                        continue
                    if not 0 < item.size <= 8 * MIB:
                        raise ValueError("Unexpected waveform member size")
                    name = PurePosixPath(item.name).name
                    match = COMMON["FILE"].fullmatch(name)
                    if match is None:
                        if "-vv-" in name:
                            continue
                        raise ValueError("Unknown waveform member")
                    sensor, _, start, stop, orbit, acquisition, swath, chip = match.groups()
                    label = labels[chip]
                    product = label.findtext("SARData/SARProduct").split("_")
                    if not (product[0] == sensor.upper() and product[7:9] == [orbit, acquisition.upper()]
                            and max(product[5], start.upper()) < min(product[6], stop.upper())
                            and label.findtext("SARData/SLCSwath").upper().removeprefix("IW") == swath):
                        raise ValueError("Waveform does not match the published product and swath")
                    scene = product[-1]
                    catalog[scene] += 1
                    if scene not in TARGETS or len(checked[scene]) >= MAX_SELECTED:
                        continue
                    if chip in seen:
                        raise ValueError("Duplicated selected waveform")
                    with archive.extractfile(item) as member:
                        payload = member.read()
                    if len(payload) != item.size:
                        raise ValueError("Truncated selected waveform")
                    array = np.load(BytesIO(payload), allow_pickle=False)
                    if (array.dtype != np.dtype("<c8") or array.ndim != 2 or array.shape[1] != 512
                            or array.shape[0] < 64 or not np.isfinite(array).all() or not np.any(array)):
                        raise ValueError("Invalid complex waveform")
                    # A selected chip may contain multiple labelled and unlabelled scatterers.
                    windows, energy_error = COMMON["read_rd"](array)
                    state = {"raw_counts": Counter(), "roles": {}, "supported": set(), "indexed": set()}
                    COMMON["match_labels"](label, array, state)
                    counted = Counter(next(iter(state["roles"][center])) for center in state["indexed"])
                    if any(len(roles) != 1 for roles in state["roles"].values()):
                        raise ValueError("Conflicting roles at a released object center")
                    checked[scene].append({"swath": int(swath), "shape": list(array.shape),
                                           "windows": windows, "rd_energy_relative_rms": energy_error,
                                           "indexed_nonzero_label_counts": dict(sorted(counted.items()))})
                    seen.add(chip)
                    if all(len(values) >= MAX_SELECTED for values in checked.values()):
                        reason = "selected_crop_limit"
                        break
    except tarfile.ReadError as error:
        if prefix.remaining or "unexpected end" not in str(error).lower():
            raise
        reason = "prefix_limit"
    except TimeoutError:
        reason = "time_limit"
    return {
        "vh_member_headers_by_scene": dict(sorted(catalog.items())),
        "decoded_selected_crops_by_scene": checked,
        "stop_reason": reason, "parse_seconds": round(time.monotonic() - before, 2),
        "decoded_samples_saved": 0, "formal_scored_water_km2": 0,
    }


def run(limit):
    label_payload, label_receipt = COMMON["fetch"]("test_labels.tar.zst", COMMON["LABEL_BYTES"])
    labels = COMMON["read_labels"](label_payload)
    url = COMMON["BASE"] + "test_range_compressed_rescaled.tar.zst"
    expected = f"bytes 0-{limit - 1}/{COMMON['TOTAL_SIGNAL_BYTES']}"
    with requests.get(url, headers={"Range": expected.split("/")[0].replace("bytes ", "bytes="),
                                   "Accept-Encoding": "identity"},
                      stream=True, auth=lambda query: query, timeout=(8, 15)) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Public server did not honor fixed-prefix range")
        reader = PrefixReader(response.raw, limit)
        result = inspect(reader, labels)
        if reader.bytes < BLOCK or reader.first_digest.hexdigest() != COMMON["PREVIOUS_SHA"]:
            raise ValueError("Original public prefix did not match")
        result.update(url=url, requested_content_range=expected, actual_compressed_bytes=reader.bytes,
                      payload_sha256=reader.digest.hexdigest(), label_receipt=label_receipt)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mib", type=int, default=1024)
    args = parser.parse_args()
    if not 1 <= args.mib <= MAX_BYTES // MIB:
        parser.error("--mib must be between 1 and 1024")
    result = run(args.mib * MIB)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True), flush=True)
