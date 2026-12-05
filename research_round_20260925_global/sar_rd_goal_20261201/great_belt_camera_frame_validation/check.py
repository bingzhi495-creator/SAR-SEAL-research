"""Fetch only the three public DTU JPEG/TXT pairs in the fixed orbit 061993 burst envelope."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath

from PIL import Image
import numpy as np
from scipy.ndimage import label as connected_labels


START = datetime.fromisoformat("2025-11-22T16:53:23.005+00:00")
STOP = datetime.fromisoformat("2025-11-22T16:53:39.883+00:00")
EXPECTED = {"Sprogoe": 1, "Storebaelt_East": 2}
ARCHIVE_MD5 = "b61cf307ff5207d8295d3b318a12407e"


def select_images(members):
    unique = {row.filename: row for row in members}
    result = []
    for item in members:
        parts = PurePosixPath(item.filename).parts
        if len(parts) != 3 or parts[1] != "images" or not parts[-1].endswith(".jpg"):
            continue
        stamp = datetime.fromtimestamp(int(Path(parts[-1]).stem), timezone.utc)
        if not START <= stamp <= STOP:
            continue
        label = unique[parts[0] + "/labels/" + Path(parts[-1]).stem + ".txt"]
        result.append((stamp, parts[0], item, label))
    view_counts = {}
    for _, view, _, _ in result:
        view_counts[view] = view_counts.get(view, 0) + 1
    if view_counts != EXPECTED:
        raise ValueError(f"Expected 1 Sprogø and 2 Storebælt East frames, got {view_counts}")
    return sorted(result)


def summarize_member(info, raw, proofs):
    return {"archive_member": info.filename, "uncompressed_bytes": len(raw),
            "compressed_bytes": info.compress_size, "crc32": f"{info.CRC:08x}",
            "sha256": sha256(raw).hexdigest(), "exact_ranges": list(proofs)}


def red_light_center(rgb):
    patch = rgb[450:660, 1080:1275].astype(float)
    red = patch[:, :, 0] - np.maximum(patch[:, :, 1], patch[:, :, 2])
    mask = (red >= 30) & (patch[:, :, 0] >= 85)
    components, count = connected_labels(mask)
    groups = [np.argwhere(components == i) for i in range(1, count + 1)]
    strongest = max(groups, key=lambda a: red[a[:, 0], a[:, 1]].sum())
    w = red[strongest[:, 0], strongest[:, 1]]
    return np.average(strongest, axis=0, weights=w), len(strongest)


def east_light_motion(first, last):
    with Image.open(io.BytesIO(first)) as image:
        a = np.array(image.convert("RGB"))
    with Image.open(io.BytesIO(last)) as image:
        b = np.array(image.convert("RGB"))
    x, n = red_light_center(a)
    y, m = red_light_center(b)
    ag, bg = a.astype(float).mean(axis=2), b.astype(float).mean(axis=2)
    fixed = [(245, 300, 495, 625), (493, 611, 710, 810), (415, 532, 15, 110)]
    maxima = []
    for y0, y1, x0, x1 in fixed:
        template = ag[y0:y1, x0:x1].ravel()
        trials = (
            (float(np.corrcoef(template, bg[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel())[0, 1]), dy, dx)
            for dy in range(-4, 5) for dx in range(-4, 5)
        )
        correlation, dy, dx = max(trials)
        maxima.append({"best_offset_pixels": round(float(np.hypot(dy, dx)), 3),
                       "best_correlation": round(correlation, 4)})
    return {"method": "descriptive red component after visual review, with static landmark translation controls",
            "red_component_pixels": [n, m], "image_plane_shift_pixels": round(float(np.linalg.norm(y - x)), 3),
            "fixed_landmark_controls": maxima}


def review_summary(frames, images):
    readout = [
        ("2025-11-22T18:53:05", "moving navigation-like light cluster, hull not established",
         "dc16466d9b26e30a9f76d19cfaee07ad282e5d419f84e3eb53dcba4907d810c6"),
        ("2025-11-22T18:52:39", "small dim lights at distant horizon, hull not established",
         "53d4e2a3ac4134b0d8385d495b921335c4d18f128b70f55f3227f90271793fe1"),
        ("2025-11-22T18:53:15", "moving navigation-like light cluster, hull not established",
         "28723a9246e59d2e81eaf1080dd5732adb010b5d47259866a3b1a289621e6257"),
    ]
    rows = []
    for item, (clock, interpretation, digest) in zip(frames, readout, strict=True):
        if item["jpeg"]["sha256"] != digest:
            raise ValueError("Original manual transcription is bound to different public JPEG bytes")
        visible_clock = datetime.fromisoformat(clock).replace(tzinfo=timezone.utc)
        named_clock = datetime.fromisoformat(item["timestamp_utc_from_member_name"])
        offset = (visible_clock - named_clock).total_seconds()
        rows.append({"frame_number": item["frame_number"], "screen_clock_as_printed": clock,
                     "visible_clock_explicit_timezone": False, "screen_numeric_minus_utc_filename_seconds": offset,
                     "residual_if_screen_utc_plus_one_seconds": offset - 3600,
                     "residual_if_screen_utc_plus_two_seconds": offset - 7200,
                     "optical_readout": interpretation})
    return {"manual_observation_of_original_dark_frames": rows,
            "east_pair_separation_seconds": 10,
            "east_pair_descriptive_motion": east_light_motion(images[0], images[2]),
            "hull_identified_from_label_crop": 0, "physical_exposure_clock_verified": False,
            "new_independent_vessel_ground_truth": 0, "new_certified_water_area_km2": 0.0}


def fetch(indexer, temporary):
    members, archive_proof = indexer.camera_index()
    frames = []
    images = []
    for number, (instant, view, item, label) in enumerate(select_images(members), 1):
        pixels, reads = indexer.camera_member(item, 500_000)
        boxes, label_reads = indexer.camera_member(label, 8_000)
        images.append(pixels)
        if not (pixels.startswith(b"\xff\xd8\xff") and pixels.endswith(b"\xff\xd9")):
            raise ValueError("The three expected members must be complete native JPEGs")
        with Image.open(io.BytesIO(pixels)) as img:
            width, height = img.size
            has_exif_datetime_original = img.getexif().get_ifd(34665).get(36867) is not None
            img.verify()
        label_values = [line.split() for line in boxes.decode("utf-8-sig").splitlines() if line.strip()]
        if len(label_values) != 1 or len(label_values[0]) != 5:
            raise ValueError("Expected one author box per image")
        x, y, bw, bh = map(float, label_values[0][1:])
        margins = (x - bw / 2, y - bh / 2, 1 - x - bw / 2, 1 - y - bh / 2)
        if not (bw > 0 and bh > 0 and min(margins) >= 0):
            raise ValueError("The author box is not fully in the native frame")
        if temporary is not None:
            target = temporary / f"frame_{number:02d}.jpg"
            target.write_bytes(pixels)
            # Optional evidence review crop samples source pixels only.
            with Image.open(io.BytesIO(pixels)) as img:
                bounds = (int(max(0, x - .8 * bw) * width), int(max(0, y - .8 * bh) * height),
                          int(min(1, x + .8 * bw) * width), int(min(1, y + .8 * bh) * height))
                img.crop(bounds).save(temporary / f"box_{number:02d}.png")
        frames.append({"frame_number": number, "timestamp_utc_from_member_name": instant.isoformat(),
                       "camera": view, "dimensions_pixels": [width, height],
                       "has_exif_datetime_original": has_exif_datetime_original,
                       "strict_nominal_burst_association_previously_verified": view == "Sprogoe",
                       "label_rows": 1, "label_box_within_frame": True,
                       "jpeg": summarize_member(item, pixels, reads),
                       "label": summarize_member(label, boxes, label_reads)})
    all_proofs = [proof for row in frames for name in ("jpeg", "label") for proof in row[name]["exact_ranges"]]
    return {"archive_url": indexer.CAMERA, "archive_size_bytes": indexer.CAMERA_SIZE,
            "publisher_archive_md5": ARCHIVE_MD5, "fixed_burst_window_utc": [START.isoformat(), STOP.isoformat()],
            "index_exact_ranges": list(archive_proof), "frames": frames, "visual_review": review_summary(frames, images),
            "accepted_camera_member_response_bytes": sum(p["read"] for p in all_proofs),
            "accepted_total_response_bytes": sum(p["read"] for p in all_proofs + list(archive_proof))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_audit", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--temporary-review-dir", type=Path)
    opt = parser.parse_args()
    spec = importlib.util.spec_from_file_location("great_belt_public_source_audit", opt.source_audit)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = fetch(module, opt.temporary_review_dir)
    opt.receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
