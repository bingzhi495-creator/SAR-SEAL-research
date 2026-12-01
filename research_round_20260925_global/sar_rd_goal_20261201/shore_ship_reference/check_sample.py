"""Audit only single-frame returns and paired camera polygons in the authors' sample.

Download the WaterScenes sample from its authors' July 2023 link, then run
python check_sample.py path/to/sample.zip --output path/to/summary.json
Requires Python 3, numpy and opencv-python. No raw records leave this script.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np


SAMPLE_HASH = "47d58bee113ff7b3534ebdd37b8f643e1cf19885880f2c9589661b12f0d7015d"
SOURCE = "https://drive.google.com/uc?export=download&id=1j6BxP6tpaenYl8ADa9v-kC0I_jWob4Ji"
VESSEL = {3: "ship", 4: "boat", 5: "vessel", 6: "kayak"}


def audit(archive):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SAMPLE_HASH:
        raise ValueError("This audit is pinned to the authors' July 2023 sample")
    totals, classes, object_classes = Counter(), Counter(), Counter()
    points_per_frame, time_diffs, spectral_values, dates = [], [], [], set()
    with ZipFile(archive) as members:
        files = sorted(PurePosixPath(p) for p in members.namelist()
                       if PurePosixPath(p).parent.name == "radar" and p.endswith(".csv"))[:100]
        for path in files:
            with members.open(str(path)) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")))
            paired_path = path.parent.parent / "instance" / "labelme" / (path.stem + ".json")
            shapes = json.loads(members.read(str(paired_path)))
            if Path(shapes["imagePath"].replace("\\", "/")).stem != path.stem:
                raise ValueError("Camera annotation names a different frame")
            timestamps = {float(row["timestamp"]) for row in rows}
            if len(timestamps) != 1:
                raise ValueError("Expected one radar timestamp in the single-frame file")
            cam_time = float(path.stem)
            time_diffs.append(1000 * (next(iter(timestamps)) - cam_time))
            dates.add(datetime.fromtimestamp(cam_time, timezone.utc).date())
            polygons = [(s["label"], np.asarray(s["points"], dtype=np.float32))
                        for s in shapes["shapes"] if s["label"] in VESSEL.values()]
            assert all(s["shape_type"] == "polygon" for s in shapes["shapes"])
            image_object_hits, instances = set(), set()
            points_per_frame.append(len(rows))
            totals["frames"] += 1
            totals["all_returns"] += len(rows)
            totals["camera_ship_family_polygons"] += len(polygons)
            totals["frames_with_camera_ship_family_polygon"] += int(bool(polygons))
            for row in rows:
                r, v, p = (float(row[k]) for k in ("range", "doppler", "power"))
                label, instance = int(row["label"]), int(row["instance"])
                classes[label] += 1
                if not np.isfinite([r, v, p]).all() or r < 0:
                    continue
                spectral_values.append((r, v, p))
                totals["valid_range_doppler_power"] += 1
                if label not in VESSEL:
                    continue
                totals["valid_ship_family_returns"] += 1
                if instance <= 0:
                    totals["ship_family_returns_without_instance"] += 1
                else:
                    instances.add((label, instance))
                uv = (float(row["u"]), float(row["v"]))
                if not (0 <= uv[0] < shapes["imageWidth"] and 0 <= uv[1] < shapes["imageHeight"]):
                    totals["ship_family_returns_outside_image"] += 1
                hits = [j for j, (name, contour) in enumerate(polygons)
                        if name == VESSEL[label] and cv2.pointPolygonTest(contour, uv, False) >= 0]
                totals["ship_family_returns_in_same_class_polygon"] += int(bool(hits))
                totals["ship_family_returns_in_multiple_same_class_polygons"] += int(len(hits) > 1)
                image_object_hits.update(hits)
            object_classes.update(label for label, _ in instances)
            totals["radar_ship_family_frame_instances"] += len(instances)
            totals["frames_with_radar_ship_family_instance"] += int(bool(instances))
            totals["camera_ship_family_polygons_touched_by_same_class_return"] += len(image_object_hits)
    values = np.array(spectral_values)
    return {
        "source_sample": SOURCE, "archive_sha256": digest, "archive_bytes": archive.stat().st_size,
        "counts": {key: totals[key] for key in sorted(set(totals) | {
            "ship_family_returns_without_instance", "ship_family_returns_outside_image"})},
        "points_by_label_id": dict(sorted(classes.items())),
        "frame_instances_by_ship_label": {VESSEL[k]: v for k, v in sorted(object_classes.items())},
        "sample_utc_calendar_days_from_file_stems": len(dates),
        "returns_per_frame_min_median_max": np.percentile(points_per_frame, [0, 50, 100]).tolist(),
        "radar_timestamp_minus_image_file_stem_ms_min_median_max":
            np.percentile(time_diffs, [0, 50, 100]).round(5).tolist(),
        "descriptive_observed_extrema_only": {
            k: [float(c.min()), float(c.max())] for k, c in
            zip(("return_range_m", "return_radial_velocity_mps", "return_power_db"), values.T)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.archive), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
