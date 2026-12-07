"""Recheck fixed local RD scores on two geographically held-out author test acquisitions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import runpy
import tarfile
import time

import numpy as np
import requests
import urllib3
import zstandard

from geojoin import load_join


HERE = Path(__file__).resolve().parent
COMMON = runpy.run_path(str(HERE.parent / "opensar_test_vh_prefix_rd" / "study.py"))
CONTRAST = runpy.run_path(str(HERE.parent / "opensar_test_vh_prefix_local_contrast" / "study.py"))
PROTOCOL_SHA = "99253c8a8bca8accfb2d132516056ae43208d402e5befb34c65ee388380c6695"
SOURCE_CSV = ("https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/"
              "192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/"
              "DVD_dataset_generation/SLCvalidation.csv")
SOURCE_CSV_SIZE = 5_637_279
SOURCE_CSV_SHA = "ad4b99a7a08a6d09e9dff3a7b0be26e2f315975ccaadfcc11607ea502ab0cf08"
SCENES = ("1D44", "2228")
BLOCK = 256 * 1024
MIB = 1024**2
LIMIT = 2304 * MIB
DEADLINE = 360
HASHES = {BLOCK: COMMON["PREVIOUS_SHA"],
          1024 * MIB: "ed818c4e91b75e528f4bb0ff65e629818962c86561b3aba4d98c76e81d92de11"}
ROLES = ("ship", "explicit_nonship")


class CheckedPrefix:
    def __init__(self, stream, limit):
        self.stream = stream
        self.remaining = limit
        self.count = 0
        self.full_digest = sha256()
        self.boundary_digests = {n: sha256() for n in HASHES}
        self.next_log = 256 * MIB
        self.deadline = time.monotonic() + DEADLINE

    def read(self, n):
        if time.monotonic() > self.deadline:
            raise TimeoutError("fixed read budget")
        data = self.stream.read(min(n, self.remaining))
        if not data and self.remaining:
            raise ConnectionError("unexpected EOF before fixed range")
        for end, digest in self.boundary_digests.items():
            if self.count < end:
                digest.update(data[:end - self.count])
        self.full_digest.update(data)
        self.count += len(data)
        self.remaining -= len(data)
        if self.count >= self.next_log:
            print(f"Streamed {self.next_log // MIB} MiB", flush=True)
            self.next_log += 256 * MIB
        return data

    def proof(self):
        covered = {str(n): d.hexdigest() for n, d in self.boundary_digests.items()
                   if self.count >= n}
        if str(BLOCK) not in covered or any(d != HASHES[int(n)] for n, d in covered.items()):
            raise ValueError("Public archive prefix failed existing provenance")
        return {"actual_compressed_bytes": self.count, "prefix_sha256": self.full_digest.hexdigest(),
                "verified_previous_prefixes": covered}


def identity_from_member(item, labels):
    name = PurePosixPath(item.name).name
    found = COMMON["FILE"].fullmatch(name)
    if found is None:
        if "-vv-" in name:
            return None
        raise ValueError("Unknown measurement member format")
    sensor, _, start, stop, orbit, acquisition, swath, chip = found.groups()
    label = labels[chip]
    parts = label.findtext("SARData/SARProduct").split("_")
    if not (parts[0] == sensor.upper() and parts[7:9] == [orbit, acquisition.upper()]
            and max(parts[5], start.upper()) < min(parts[6], stop.upper())
            and label.findtext("SARData/SLCSwath").upper().removeprefix("IW") == swath):
        raise ValueError("Inconsistent published scene correspondence")
    return parts[-1], int(swath), chip


def pull_array(archive, item):
    if not 0 < item.size <= 8 * MIB:
        raise ValueError("Unexpected waveform member size")
    with archive.extractfile(item) as member:
        body = member.read()
    if len(body) != item.size:
        raise ValueError("Truncated selected waveform")
    array = np.load(BytesIO(body), allow_pickle=False)
    if (array.dtype != np.dtype("<c8") or array.ndim != 2 or array.shape[1] != 512
            or array.shape[0] < 64 or not np.isfinite(array).all() or not np.any(array)):
        raise ValueError("Invalid complex waveform")
    return array


def values_at(wave, pulse, column):
    support = COMMON["observed_window"]
    if not (support(wave, pulse, column) and support(wave, pulse + 1, column)):
        return None
    try:
        return [CONTRAST["contrast"](wave[t - 32:t + 32, column - 16:column + 17])
                for t in (pulse, pulse + 1)]
    except ValueError as error:
        if str(error) != "Unusable observed power ratio":
            raise
        return None


def read_targets(wave, targets, group, chip, counters, chosen):
    for role, objects in zip(ROLES, (targets.ship, targets.nonship), strict=True):
        for obj in objects:
            counters[f"{role}_records"] += 1
            pulse, column = obj.pulse, obj.column
            if not obj.box[0] <= pulse - 31 <= pulse + 32 <= obj.box[1]:
                continue
            nominal = values_at(wave, pulse, column)
            if nominal is None:
                continue
            controls = {}
            for key, (dt, dr) in CONTRAST["OFFSETS"].items():
                values = values_at(wave, pulse + dt, column + dr)
                if values is not None:
                    controls[key] = values
            counters[f"{role}_records_supported"] += 1
            priority = len(controls), -int(chip)
            record = {"role": role, "group": group, "nominal": nominal,
                      "controls": controls, "priority": priority}
            for bucket in ("all", str(targets.swath)):
                old = chosen[bucket].get(obj.source_id)
                if old is not None and old["role"] != role:
                    raise ValueError("Source ID has conflicting label roles")
                if old is None or priority > old["priority"]:
                    chosen[bucket][obj.source_id] = record


def per_subset(objects):
    output = {}
    for offset in (0, 1):
        entries = [{"role": obj["role"], "group": obj["group"], "nominal": obj["nominal"][offset],
                    "controls": {k: values[offset] for k, values in obj["controls"].items()}}
                   for obj in objects]
        complete = [x for x in entries if len(x["controls"]) == len(CONTRAST["OFFSETS"])]
        pair_score = CONTRAST["exact_concordance"]
        groups = defaultdict(list)
        for entry in entries:
            groups[entry["group"]].append(entry)
        group_stats = [pair_score(g) for g in groups.values()]
        mixed = [p for p in group_stats if p["pairs"]]
        pairs = sum(g["pairs"] for g in mixed)
        wins = sum(g["ship_higher"] for g in mixed)
        ties = sum(g["ties"] for g in mixed)
        quantiles = {}
        for role in ROLES:
            x = [o["nominal"] for o in entries if o["role"] == role]
            quantiles[role] = np.quantile(x, [.1, .5, .9]).tolist() if x else None
        output[str(offset)] = {"nominal": pair_score(entries), "complete_nominal": pair_score(complete),
                               "complete_adjusted": pair_score(complete, adjusted=True),
                               "nominal_db_q10_q50_q90": quantiles,
                               "identical_burst_pairs": {"groups": len(mixed), "pairs": pairs, "wins": wins,
                                                         "ties": ties, "auc": (wins + .5 * ties) / pairs if pairs else None}}
    return output


def scan(stream, labels, join):
    headers = {scene: Counter() for scene in SCENES + ("4681",)}
    decoded = {scene: Counter() for scene in SCENES}
    support = {scene: Counter() for scene in SCENES}
    chosen = {scene: {bucket: {} for bucket in ("all", "1", "2", "3")} for scene in SCENES}
    matched = set()
    expected = {chip for chip, crop in join.crops.items() if crop.ship or crop.nonship}
    seen = set()
    stop = "tar_end"
    try:
        decoder = zstandard.ZstdDecompressor(max_window_size=8 * MIB)
        with decoder.stream_reader(stream, read_size=BLOCK, closefd=False) as data:
            with tarfile.open(fileobj=data, mode="r|") as archive:
                for item in archive:
                    if not item.isfile():
                        continue
                    identity = identity_from_member(item, labels)
                    if identity is None:
                        continue
                    scene, swath, chip = identity
                    if chip in seen:
                        raise ValueError("Duplicated VH archive member")
                    seen.add(chip)
                    headers[scene][swath] += 1
                    if chip not in expected:
                        continue
                    crop = join.crops[chip]
                    if crop.scene != scene or int(crop.swath) != swath or crop.distance_m <= 25_000:
                        raise ValueError("Inconsistent crop eligibility")
                    wave = pull_array(archive, item)
                    label = labels[chip]
                    group = swath, label.findtext("SARData/L0_burst_id"), label.findtext("SARData/L1_burst_id")
                    read_targets(wave, crop, group, chip, support[scene], chosen[scene])
                    decoded[scene][swath] += 1
                    matched.add(chip)
                    if matched == expected:
                        stop = "all_eligible_vh_crops_decoded"
                        break
    except tarfile.ReadError as error:
        if stream.remaining or "unexpected end" not in str(error).lower():
            raise
        stop = "fixed_prefix_end"
    except TimeoutError:
        stop = "read_deadline"
    except (urllib3.exceptions.ReadTimeoutError, urllib3.exceptions.ProtocolError, ConnectionError) as error:
        stop = "interrupted_" + type(error).__name__
    return {"stop_reason": stop, "vh_member_headers_by_scene_and_swath": headers,
            "decoded_eligible_crops_by_scene_and_swath": decoded,
            "expected_eligible_crops": len(expected), "decoded_eligible_crops": len(matched),
            "label_record_counts": support,
            "distinct_object_concordance": {scene: {b: per_subset(o.values()) for b, o in blocks.items()}
                                            for scene, blocks in chosen.items()},
            "formal_scored_water_km2": 0, "training_updates": 0, "raw_or_per_object_files_written": 0}


def input_csv():
    with requests.get(SOURCE_CSV, headers={"Accept-Encoding": "identity"},
                      stream=True, auth=lambda req: req, timeout=(8, 30)) as response:
        response.raise_for_status()
        body = response.raw.read(SOURCE_CSV_SIZE + 1)
    if len(body) != SOURCE_CSV_SIZE or sha256(body).hexdigest() != SOURCE_CSV_SHA:
        raise ValueError("Published identity reference differs from its fixed hash")
    return body


def run():
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Study protocol has changed")
    payload, labels_proof = COMMON["fetch"]("test_labels.tar.zst", COMMON["LABEL_BYTES"])
    if labels_proof["sha256"] != "649af181e149733f6ddbdea457a50c6ea7fbce6a979797e2557276a68045e4dc":
        raise ValueError("Published test XML archive changed")
    labels = COMMON["read_labels"](payload)
    join = load_join(input_csv(), test_labels=labels)
    print("Verified public labels and geographic separation, beginning waveform stream", flush=True)
    start = time.monotonic()
    target = COMMON["BASE"] + "test_range_compressed_rescaled.tar.zst"
    with requests.get(target, headers={"Range": f"bytes=0-{LIMIT - 1}", "Accept-Encoding": "identity"},
                      stream=True, auth=lambda req: req, timeout=(10, 25)) as response:
        response.raise_for_status()
        expected = f"bytes 0-{LIMIT - 1}/{COMMON['TOTAL_SIGNAL_BYTES']}"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Fixed public archive range could not be authenticated")
        stream = CheckedPrefix(response.raw, LIMIT)
        result = scan(stream, labels, join) | stream.proof()
    return result | {"source_csv_sha256": SOURCE_CSV_SHA, "protocol_sha256": PROTOCOL_SHA,
                     "archive_url": target, "requested_range": expected, "labels": labels_proof,
                     "intake_geometry": join.summary, "elapsed_s": round(time.monotonic() - start, 2)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = run()
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({k: receipt[k] for k in ("stop_reason", "actual_compressed_bytes",
                     "decoded_eligible_crops_by_scene_and_swath", "label_record_counts")}), flush=True)
