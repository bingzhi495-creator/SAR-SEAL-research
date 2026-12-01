"""Read original LS-SSDD-v1.0 author archive members by verified HTTP ranges."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import time
from xml.etree import ElementTree as ET
import zipfile
import zlib

from PIL import Image
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acquire_positive import PublicSession, write_atomic


ARCHIVE = "https://drive.usercontent.google.com/download"
PARAMS = dict(id="1-fSKYsKr5wuYuXJE2CDX_Yfr4Ylwjfqm", export="download", confirm="t")
SIZE = 8_330_179_676
SCENES = {
    "01": ("Tokyo Port", "2020-06-20"), "02": ("Adriatic Sea", "2020-06-20"),
    "03": ("Skagerrak", "2020-06-20"), "04": ("Qushm Islands", "2020-06-11"),
    "05": ("Campeche", "2020-06-21"), "06": ("Alboran Sea", "2020-06-17"),
    "07": ("Plymouth", "2020-06-21"), "08": ("Basilan Islands", "2020-06-21"),
    "09": ("Gulf of Cadiz", "2020-06-21"), "10": ("English Channel", "2020-06-19"),
    "11": ("Taiwan Strait", "2020-06-16"), "12": ("Singapore Strait", "2020-06-06"),
    "13": ("Malacca Strait", "2020-04-12"), "14": ("Gulf of Cadiz", "2020-06-18"),
    "15": ("Gibraltarian Strait", "2020-06-16"),
}


def fetch(start, end):
    for attempt in range(4):
        try:
            with PublicSession() as session, session.get(ARCHIVE, params={**PARAMS, "slice": f"{start}-{end}"},
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, stream=True,
                    timeout=(12, 42)) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError(f"Archive Range status/length mismatch, HTTP {response.status_code}")
                data = response.content
                if len(data) != end - start + 1:
                    raise ValueError("Incomplete range")
                return data
        except (requests.RequestException, OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Archive range could not be verified: {type(error).__name__}") from None
            time.sleep(1 + attempt)


def tail_index(cache):
    length = 4 * 1024 * 1024
    path = cache / "central_directory_local.bin"
    if not path.is_file():
        write_atomic(path, fetch(SIZE - length, SIZE - 1))
    tail = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        members = archive.infolist()
    for m in members:
        m.header_offset += SIZE - len(tail)
    return members


def from_blob(member, blob, at):
    pos = member.header_offset - at
    if blob[pos:pos+4] != b"PK\x03\x04":
        raise ValueError("Missing original local ZIP header")
    filename_size, extra_size = struct.unpack_from("<HH", blob, pos+26)
    begin = pos + 30 + filename_size + extra_size
    comp = blob[begin:begin + member.compress_size]
    if member.compress_type == zipfile.ZIP_STORED:
        data = comp
    elif member.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(comp, -15)
    else:
        raise ValueError("Unexpected original archive compression")
    if len(data) != member.file_size or (zlib.crc32(data) & 0xffffffff) != member.CRC:
        raise ValueError("Archive member CRC or length differs")
    return data


def read_member(member):
    start = member.header_offset
    end = min(start + 512 + member.compress_size, SIZE - 1)
    return from_blob(member, fetch(start, end), start)


def targets(data):
    xml = ET.fromstring(data)
    if [int(xml.findtext("size/" + k)) for k in ("width", "height")] != [800, 800]:
        raise ValueError("Unexpected chip size in XML")
    boxes = []
    for obj in xml.findall("object"):
        if obj.findtext("name").lower().strip() != "ship":
            raise ValueError("Unknown source class")
        x1, y1, x2, y2 = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if not (1 <= x1 <= x2 <= 800 and 1 <= y1 <= y2 <= 800):
            raise ValueError("Value outside the native Pascal VOC convention")
        boxes.append([x1-1, y1-1, x2, y2])
    return boxes


def choose(ids, count):
    """Round robin over a 4x4 geographic index grid, with repeatable ordering within each cell."""
    cells = defaultdict(list)
    for key in ids:
        _, row, column = map(int, key.split("_"))
        cells[((row-1)//5, (column-1)*4//30)].append(key)
    def rank(key):
        return hashlib.sha256(("LS-SSDD-scene-training-20261201|" + key).encode()).digest()
    for values in cells.values():
        values.sort(key=rank)
    chosen = []
    for index in range(max(map(len, cells.values()))):
        for cell in sorted(cells, key=lambda c:rank(str(c))):
            if index < len(cells[cell]):
                chosen.append(cells[cell][index])
        if len(chosen) >= count:
            return chosen[:count]
    raise ValueError("Insufficient candidates for the agreed per-scene budget")


def run(args):
    args.private.mkdir(parents=True, exist_ok=True)
    members = tail_index(args.private)
    split_files = {PurePosixPath(v.filename).name:v for v in members if "/ImageSets/Main/" in v.filename and v.filename.endswith(".txt")}
    annotations = {PurePosixPath(v.filename).stem:v for v in members if "/Annotations_sub/" in v.filename and v.filename.endswith(".xml")}
    images = {PurePosixPath(v.filename).stem:v for v in members if "/JPEGImages_sub/" in v.filename and v.filename.endswith(".jpg")}
    if len(images) != 9000 or annotations.keys() != images.keys():
        raise ValueError("Original central directory has unexpected membership")
    prefix = args.private / "labels_and_splits_local.bin"
    cutoff = max(v.header_offset + v.compress_size + 512 for v in split_files.values())
    if not prefix.is_file():
        write_atomic(prefix, fetch(0, cutoff))
    blob = prefix.read_bytes()
    training = set(from_blob(split_files["train.txt"], blob, 0).decode().split())
    testing = set(from_blob(split_files["test.txt"], blob, 0).decode().split())
    if len(training) != 6000 or len(testing) != 3000 or training & testing or training | testing != images.keys():
        raise ValueError("Released splits are incomplete or overlap")
    train_scenes = {k.split("_")[0] for k in training}
    if train_scenes != set(sorted(SCENES)[:10]) or train_scenes & {k.split("_")[0] for k in testing}:
        raise ValueError("Publisher training/test image groups overlap")
    native = json.loads(args.native.read_text())
    native_scenes = {g["acquisition"] for r in native["roles"].values() for g in r["positive"]["groups"]}
    native_dates = {s.split("_")[5][:8] for s in native_scenes}
    if len(native_scenes) != 15 or native_dates & {date.replace("-", "") for _, date in SCENES.values()}:
        raise ValueError("Acquisition date independence unresolved")
    old_dates = {datetime.strptime(d, "%Y%m%d").date() for d in native_dates}
    nearest_train = min(abs((d-date.fromisoformat(SCENES[s][1])).days) for d in old_dates for s in train_scenes)
    nearest_any = min(abs((d-date.fromisoformat(v[1])).days) for d in old_dates for v in SCENES.values())
    by_scene = defaultdict(lambda: defaultdict(list))
    for key in sorted(training):
        boxes = targets(from_blob(annotations[key], blob, 0))
        by_scene[key[:2]]["ship" if boxes else "empty"].append(key)
    dest = args.private / "admitted"
    for name in ("images", "annotations"):
        (dest / name).mkdir(parents=True, exist_ok=True)
    subset, report = [], {}
    for scene in sorted(train_scenes):
        parts = by_scene[scene]
        selected = {role:choose(parts[role], 16) for role in ("ship", "empty")}
        report[scene] = dict(place=SCENES[scene][0], date=SCENES[scene][1],
                             pool={role:len(ids) for role,ids in parts.items()},
                             selected_chip_ids=selected)
        for role, keys in selected.items():
            subset.extend((key, scene, role) for key in keys)
    def materialize(item):
        key, scene, role = item
        xml = from_blob(annotations[key], blob, 0)
        boxes = targets(xml)
        filename = dest / "images" / (key + ".jpg")
        if filename.is_file():
            jpeg = filename.read_bytes()
        else:
            jpeg = read_member(images[key])
            write_atomic(filename, jpeg)
        if (zlib.crc32(jpeg) & 0xffffffff) != images[key].CRC:
            raise ValueError("Saved JPEG checksum differs from original directory")
        with Image.open(io.BytesIO(jpeg)) as img:
            if img.format != "JPEG" or img.size != (800, 800):
                raise ValueError("Original chip size or encoding mismatch")
            img.load()
        write_atomic(dest / "annotations" / (key + ".xml"), xml)
        return dict(path="images/" + filename.name, boxes=boxes, original_scene_id=scene,
                    chip_id=key, role=role)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(materialize, subset))
    write_atomic(dest / "train_manifest.json", (json.dumps(dict(records=rows), indent=2)+"\n").encode())
    for scene, stats in report.items():
        stats["selected_objects"] = sum(len(r["boxes"]) for r in rows if r["original_scene_id"] == scene)
    summary = dict(source_file_id=PARAMS["id"], source_zip_bytes=SIZE, central_directory_entries=len(members),
                   source="author's original Google Drive LS-SSDD-v1.0 release, JPEGImages_sub and Annotations_sub",
                   image_domain="VV, focused ground-range detected intensity, 800 x 800",
                   membership="author train.txt only, entire source scenes 01-10; disjoint from test scenes 11-15",
                   independence=dict(compared_opensar_products=len(native_scenes), common_acquisition_dates=0,
                                     min_date_gap_days_selected_training=nearest_train, min_date_gap_days_all_external=nearest_any,
                                     scope="publication Table 2 date for each external scene; repeat geography possible"),
                   original_train_tiles=len(training), selected_tiles=len(rows), selected_objects=sum(len(r["boxes"]) for r in rows),
                   roles=dict(Counter(r["role"] for r in rows)),
                   sampling="16 positive/16 annotated empty per scene, 4x4 spatial bins, deterministic round robin",
                   native_box_convention="Pascal VOC 1-based inclusive converted to 0-based exclusive xyxy",
                   scenes=report, license="owner usage instructions: free noncommercial teaching/scientific research with citation")
    write_atomic(args.summary, (json.dumps(summary, indent=2)+"\n").encode())
    print(summary["selected_tiles"], summary["roles"], summary["selected_objects"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    run(cli.parse_args())
