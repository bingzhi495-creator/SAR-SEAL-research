"""Audit OpenSAR Insight author-validation label geometry without retaining label rows."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from xml.etree import ElementTree as ET

import requests
import zstandard


SOURCE = (
    "https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/"
    "resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/val/val_labels.tar.zst"
)
SOURCE_BYTES = 54_390
EXPECTED_CHIPS = 311
BOXES = ("BoundingBox", "BoundingBox_RC_Local", "BoundingBox_RC_Global")
SIDES = ("Top", "Left", "Bottom", "Right")
INTEGER = re.compile(r"[+-]?[0-9]+")


def range_box(node, kind):
    values = [node.findtext(f"{kind}/{edge}") for edge in SIDES]
    if not all(x is not None and INTEGER.fullmatch(x.strip()) for x in values):
        return None
    return tuple(map(int, values))


def read_public_labels():
    with requests.get(
        SOURCE,
        stream=True,
        timeout=(9, 20),
        headers={"Accept-Encoding": "identity"},
        auth=lambda request: request,
    ) as response:
        response.raise_for_status()
        payload = response.raw.read(SOURCE_BYTES + 1)
    if len(payload) != SOURCE_BYTES:
        raise ValueError("Author-validation label archive length differs from the pinned revision")
    return payload


def inspect_labels(payload):
    objects = Counter()
    centers = {"SLC_row_residual": Counter(), "SLC_column_residual": Counter()}
    conventions = Counter()
    by_group = defaultdict(Counter)
    burst_offsets = defaultdict(Counter)
    seen = set()
    with (
        zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload)) as stream,
        tarfile.open(fileobj=stream, mode="r|") as archive,
    ):
        for member in archive:
            if not member.isfile():
                continue
            label = re.fullmatch(r"labels/DB_OPENSAR_VD_([0-9]+)\.xml", member.name)
            if label is None or label[1] in seen or member.size > 70_000:
                raise ValueError("Unexpected or repeated author-validation archive member")
            seen.add(label[1])
            xml = ET.parse(archive.extractfile(member)).getroot()
            sar = xml.find("SARData")
            group = f"{sar.findtext('SARProduct').split('_')[-1]}/IW{sar.findtext('SLCSwath')}"
            counts = by_group[group]
            counts["crops"] += 1
            l0, l1 = (sar.findtext(f"L{level}_burst_id") for level in (0, 1))
            if l0 is not None and l0.isdigit() and l1 is not None and l1.isdigit():
                counts["crops_with_both_burst_indices"] += 1
                burst_offsets[group][int(l1) - int(l0)] += 1
            else:
                if l0 is not None or l1 is not None:
                    raise ValueError("Published burst indices are only partly populated")
                counts["crops_without_either_burst_index"] += 1
            corners = xml.find("ProcessingData/Corner_Coord")
            crop_left = min(map(int, corners.findtext("SARData_Sample").split()))
            crop_top = min(map(int, corners.findtext("SARData_Line").split()))
            members = xml.findall("ProcessingData/List_of_ships/Ship")
            if not members:
                counts["empty_object_list_crops"] += 1

            for obj in members:
                label = obj.findtext("Is_Vessel")
                role = {"True": "vessel", "False": "explicit_nonship"}[label]
                objects[f"{role}/{obj.findtext('Confidence')}"] += 1
                counts["object_rows"] += 1
                center = obj.find("Centroid_Position")
                local_line = float(center.findtext("Scene_Line"))
                local_col = float(center.findtext("Scene_Sample"))
                global_line = float(center.findtext("SARData_Line"))
                global_col = float(center.findtext("SARData_Sample"))
                centers["SLC_row_residual"][global_line - crop_top - local_line] += 1
                centers["SLC_column_residual"][global_col - crop_left - local_col] += 1
                focused, local_rc, global_rc = (range_box(obj, kind) for kind in BOXES)
                if focused is None or local_rc is None or global_rc is None:
                    counts["objects_without_three_complete_integer_boxes"] += 1
                    continue
                counts["objects_with_three_complete_integer_boxes"] += 1
                conventions["RC_local_range_bounds_equal_SLC_bounds_minus_one"] += int(
                    local_rc[1] == focused[1] - 1 and local_rc[3] == focused[3] - 1
                )
                conventions["RC_global_range_bounds_equal_crop_left_plus_RC_local"] += int(
                    global_rc[1] == crop_left + local_rc[1] and global_rc[3] == crop_left + local_rc[3]
                )
                conventions["RC_local_azimuth_top_nonpositive"] += int(local_rc[0] <= 0)
                conventions["RC_global_azimuth_top_nonpositive"] += int(global_rc[0] <= 0)
    if len(seen) != EXPECTED_CHIPS:
        raise ValueError("Label count differs from the pinned author-validation release")
    return {
        "source": SOURCE,
        "compressed_bytes": len(payload),
        "compressed_sha256": hashlib.sha256(payload).hexdigest(),
        "crops": len(seen),
        "counts_by_SLC_suffix_and_subswath": by_group,
        "L1_minus_L0_burst_index_counts": burst_offsets,
        "object_role_confidence_counts": objects,
        "centroid_global_minus_crop_origin_minus_local_coordinate": centers,
        "range_conventions": conventions,
        "opened_signal_arrays": 0,
        "formal_scoring_performed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = inspect_labels(read_public_labels())
    args.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
