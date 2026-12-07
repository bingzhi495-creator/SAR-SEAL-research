"""Evaluate the unchanged spectral classifiers with a resumable HTTP byte-range stream."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tarfile
import time

import numpy as np
import requests
import urllib3
import zstandard

import study
from geojoin import load_join


HERE = Path(__file__).resolve().parent
PROTOCOL_SHA = "ba0cd7ebe23a327debf4463252359e2f09b046c9028b28ccd0de392b5b40586f"
MODES = ("brightness", "zero", "average")
BLOCK = 128 * study.MIB
OLD_PREFIX = 1024 * study.MIB
MAX_SECONDS = 480
NETWORK_ERRORS = (urllib3.exceptions.ReadTimeoutError, urllib3.exceptions.ProtocolError,
                  requests.exceptions.Timeout, requests.exceptions.ConnectionError)


class RangedDownload:
    def __init__(self, url, limit):
        self.url = url
        self.limit = limit
        self.offset = 0
        self.end = 0
        self.session = requests.Session()
        self.response = None
        self.ranges_opened = 0
        self.retries = 0
        self.deadline = time.monotonic() + MAX_SECONDS

    def close(self):
        if self.response:
            self.response.close()
        self.session.close()

    def reopen(self):
        if self.response:
            self.response.close()
        boundary = OLD_PREFIX if self.offset == 0 else self.offset + BLOCK
        self.end = min(self.limit, boundary)
        end = self.end - 1
        self.response = self.session.get(self.url, timeout=(8, 12), stream=True, auth=lambda req: req,
                                         headers={"Range": f"bytes={self.offset}-{end}",
                                                  "Accept-Encoding": "identity"})
        self.ranges_opened += 1
        expected = f"bytes {self.offset}-{end}/{study.COMMON['TOTAL_SIGNAL_BYTES']}"
        if self.response.status_code != 206 or self.response.headers.get("Content-Range") != expected:
            self.response.raise_for_status()
            raise ValueError("Public sequential range failed validation")

    def read(self, count):
        if self.offset == self.limit:
            return b""
        for try_index in range(4):
            if time.monotonic() > self.deadline:
                raise TimeoutError("Public range deadline")
            try:
                if self.response is None or self.offset == self.end:
                    self.reopen()
                data = self.response.raw.read(min(count, self.end - self.offset))
                if not data:
                    raise urllib3.exceptions.ProtocolError("EOF before validated end")
            except NETWORK_ERRORS:
                if self.response:
                    self.response.close()
                self.response = None
                if try_index == 3:
                    raise
                self.retries += 1
            else:
                self.offset += len(data)
                return data
        raise RuntimeError("Unreachable retry state")


def fit(project, data):
    ref = runpy.run_path(str(HERE.parent / "rd_disjoint_spectral_rank" / "study.py"))
    frozen = runpy.run_path(str(HERE.parent / "opensar_test_frozen_spectral_readout" / "study.py"))
    lock = json.loads((HERE.parent / "rd_disjoint_spectral_rank" / "lock.json").read_bytes())
    rows, _ = ref["training"](project, data)
    products = sorted({row[0] for row in rows})
    if (Counter(row[2] for row in rows) != {0: 86, 1: 265} or len(products) != 10
            or any(product[-4:] in study.SCENES for product in products)):
        raise ValueError("Original public training split did not reproduce")
    models = {}
    proof = {}
    for mode in MODES:
        oof_roles, oof_scores = [], []
        for held in products:
            split = [r for r in rows if r[0] != held]
            fold = [r for r in rows if r[0] == held]
            _, predict = ref["fit"](split, mode)
            oof_roles.extend(r[2] for r in fold)
            oof_scores.extend(ref["score"](fold, mode, predict))
        label, score = np.asarray(oof_roles), np.asarray(oof_scores)
        cut = ref["recall80"](label, score)
        weights, predict = ref["fit"](rows, mode)
        digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
        original = lock["model"][mode]
        if cut != original["threshold"] or digest != original["model_parameters_sha256"]:
            raise ValueError("Model or threshold changed since the initial lock")
        proof[mode] = {"sha256": digest, "threshold": cut,
                       "training_oof": frozen["threshold_counts"](label, score, cut)}
        models[mode] = (predict, cut, digest)
    return ref, frozen, models, proof


def collect(program, stream, labels, join):
    chosen = {scene: {"all": {}, "1": {}, "2": {}, "3": {}} for scene in study.SCENES}
    decoded = {scene: Counter() for scene in study.SCENES}
    headers = {scene: Counter() for scene in (*study.SCENES, "4681")}
    entry_ids = {chip for chip, entry in join.crops.items() if entry.ship or entry.nonship}
    matched = set()
    seen = set()
    stop = "archive_end"
    try:
        with zstandard.ZstdDecompressor(max_window_size=8 * study.MIB).stream_reader(
                stream, read_size=study.BLOCK, closefd=False) as signal:
            with tarfile.open(fileobj=signal, mode="r|") as archive:
                for item in archive:
                    if not item.isfile():
                        continue
                    identity = study.identity_from_member(item, labels)
                    if identity is None:
                        continue
                    scene, swath, chip = identity
                    if chip in seen:
                        raise ValueError("Duplicate VH array")
                    seen.add(chip)
                    headers[scene][swath] += 1
                    if chip not in entry_ids:
                        continue
                    entry = join.crops[chip]
                    if (entry.scene, entry.swath) != (scene, swath) or entry.distance_m <= 25_000:
                        raise ValueError("Published waveform and geographic entry disagree")
                    wave = study.pull_array(archive, item)
                    x = labels[chip]
                    burst = f"{swath}/{x.findtext('SARData/L0_burst_id')}/{x.findtext('SARData/L1_burst_id')}"
                    for role, targets in enumerate((entry.nonship, entry.ship)):
                        for target in targets:
                            pulse, col = target.pulse, target.column
                            if not program["eligible_window"](wave, pulse, col, target.box[0], target.box[1]):
                                continue
                            margin = min(pulse - 64, wave.shape[0] - pulse - 65, col - 16, 495 - col)
                            priority = margin, -int(chip)
                            sample = priority, role, burst, wave[pulse - 64:pulse + 65, col - 16:col + 17].copy()
                            for key in ("all", str(swath)):
                                pool = chosen[scene][key]
                                previous = pool.get(target.source_id)
                                if previous and previous[1] != role:
                                    raise ValueError("Conflicting roles for same source")
                                if previous is None or priority > previous[0]:
                                    pool[target.source_id] = sample
                    decoded[scene][swath] += 1
                    matched.add(chip)
                    if matched == entry_ids:
                        stop = "all_eligible_vh_crops_decoded"
                        break
    except tarfile.ReadError as error:
        if stream.remaining or "unexpected end" not in str(error).lower():
            raise
        stop = "fixed_prefix_end"
    except TimeoutError:
        stop = "read_deadline"
    except NETWORK_ERRORS as error:
        stop = "interrupted_" + type(error).__name__
    return chosen, headers, decoded, len(matched), len(entry_ids), stop


def run(project, data):
    if sha256((HERE / "FROZEN_PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Frozen evaluation protocol changed")
    ref, frozen, models, assurance = fit(project, data)
    payload, label_receipt = study.COMMON["fetch"]("test_labels.tar.zst", study.COMMON["LABEL_BYTES"])
    if label_receipt["sha256"] != "649af181e149733f6ddbdea457a50c6ea7fbce6a979797e2557276a68045e4dc":
        raise ValueError("Public test XML unexpectedly changed")
    labels = study.COMMON["read_labels"](payload)
    join = load_join(study.input_csv(), test_labels=labels)
    print("Verified all three original parameter and threshold locks, beginning range stream", flush=True)
    url = study.COMMON["BASE"] + "test_range_compressed_rescaled.tar.zst"
    start = time.monotonic()
    source = RangedDownload(url, study.LIMIT)
    stream = study.CheckedPrefix(source, study.LIMIT)
    stream.deadline = source.deadline
    try:
        choices, headers, decoded, count, target, stop = collect(frozen, stream, labels, join)
    finally:
        source.close()
    proof = stream.proof()
    print(f"Decoded {count} out of {target} eligible crops, stop {stop}", flush=True)
    result = {}
    for scene, groups in choices.items():
        scene_results = {}
        for group, records in groups.items():
            values = list(records.values())
            scene_results[group] = {str(shift): frozen["metrics"](ref, values, models, shift) for shift in (0,1)}
            for row in scene_results[group].values():
                for value in row.values():
                    value.pop("known_group_rank", None)
        result[scene] = scene_results
    return proof | {"locked_models": assurance, "decoded": decoded, "vh_headers": headers,
                    "expected_crops": target, "range_requests": source.ranges_opened, "range_retries": source.retries,
                    "source_labels": label_receipt, "source_url": url, "geometry": join.summary,
                    "local_scores": result, "stop": stop, "elapsed_s": round(time.monotonic() - start, 2),
                    "protocol_sha256": PROTOCOL_SHA, "formal_scored_water_km2": 0, "test_training_updates": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("project", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = run(args.project, args.data)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("decoded", "stop", "range_requests", "range_retries")}), flush=True)
