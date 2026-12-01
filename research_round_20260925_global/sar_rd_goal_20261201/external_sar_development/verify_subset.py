"""Audit source scene membership, full-image JPEG headers and admitted LS-SSDD tiles."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path, PurePosixPath
import struct
from xml.etree import ElementTree as ET
import zipfile
import zlib

from PIL import Image

from sample_ls_ssdd import SCENES, fetch, from_blob, tail_index, targets, write_atomic


def large_image_header(member):
    """Read a small member prefix and inspect JPEG SOF without allocating the full image."""
    buf = fetch(member.header_offset, member.header_offset + 65535)
    filename, extra = struct.unpack_from("<HH", buf, 26)
    data = buf[30+filename+extra:]
    if member.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(data, 1024*1024)
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Expected an original JPEG file")
    offset = 2
    while offset < len(data)-7:
        if data[offset] != 255:
            raise ValueError("Unexpected JPEG marker")
        code = data[offset+1]
        offset += 2
        if code in (0xc0, 0xc1, 0xc2):
            height, width = struct.unpack_from(">HH", data, offset+3)
            return {"image": PurePosixPath(member.filename).name, "width": width, "height": height,
                    "archive_prefix_read_bytes": len(buf)}
        offset += int.from_bytes(data[offset:offset+2], "big")
    raise ValueError("Frame dimensions absent from bounded prefix")


def main(args):
    members = tail_index(args.private)
    blob = (args.private / "labels_and_splits_local.bin").read_bytes()
    names = {m.filename.partition("/")[2]: m for m in members}
    full_vv = [m for path, m in names.items() if path.startswith("JPEGImages/") and path.endswith(".jpg")]
    full_vh = [m for path, m in names.items() if path.startswith("JPEGImages_VH/") and path.endswith(".jpg")]
    if len(full_vv) != 15 or len(full_vh) != 15:
        raise ValueError("Unexpected full-scene VV or VH count")
    with ThreadPoolExecutor(2) as pool:
        headers = list(pool.map(large_image_header, [names["JPEGImages/01.jpg"], names["JPEGImages_VH/01-VH.jpg"]]))
    if any((v["width"],v["height"]) != (24000,16000) for v in headers):
        raise ValueError("Full-scene dimensions differ from publication")
    checks = {}
    for scene in sorted(SCENES)[:10]:
        full = ET.fromstring(from_blob(names["Annotations/" + scene + ".xml"], blob, 0))
        if (full.findtext("size/width"), full.findtext("size/height")) != ("24000", "16000"):
            raise ValueError("Unexpected source annotation extent")
        grouped = defaultdict(list)
        for obj in full.findall("object"):
            x1,y1,x2,y2 = [int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
            row, col = (y1+y2-2)//1600 + 1, (x1+x2-2)//1600 + 1
            grouped[row,col].append([x1-1 - 800*(col-1), y1-1 - 800*(row-1),
                                     x2 - 800*(col-1), y2 - 800*(row-1)])
        counts = Counter()
        for row in range(1,21):
            for col in range(1,31):
                key = f"{scene}_{row}_{col}"
                original = targets(from_blob(names[f"Annotations_sub/{key}.xml"], blob, 0))
                if sorted(original) != sorted(grouped[row,col]):
                    raise ValueError("Source crop and translated full-scene objects differ")
                counts["tiles"] += 1
                counts["ships"] += len(original)
                counts["empty_tiles"] += int(not original)
        checks[scene] = dict(counts)
    admitted = args.private / "admitted"
    rows = json.loads((admitted / "train_manifest.json").read_text())["records"]
    if len(rows) != 320 or len({r["chip_id"] for r in rows}) != 320:
        raise ValueError("Unexpected sample count")
    roles = Counter()
    for r in rows:
        key = r["chip_id"]
        xml = (admitted/"annotations"/(key+".xml")).read_bytes()
        if xml != from_blob(names[f"Annotations_sub/{key}.xml"], blob, 0) or targets(xml) != r["boxes"]:
            raise ValueError("Local training label differs from source")
        image = (admitted/r["path"]).read_bytes()
        if (zlib.crc32(image)&0xffffffff) != names[f"JPEGImages_sub/{key}.jpg"].CRC:
            raise ValueError("Local image member CRC disagrees")
        with Image.open(io.BytesIO(image)) as chip:
            chip.verify()
        roles[r["original_scene_id"],r["role"]] += 1
    if set(roles.values()) != {16} or len(roles) != 20:
        raise ValueError("Role or scene allocation differs")
    result = dict(full_scene_vv=15, full_scene_vh=15, decoded_full_scene_headers=headers,
                  exact_ground_truth_agreement="Every official training crop agrees exactly with translated full-scene boxes, including all empty crops.",
                  official_training_scenes=checks, audited_selected_image_and_xml_pairs=len(rows))
    write_atomic(args.out, (json.dumps(result, indent=2)+"\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
