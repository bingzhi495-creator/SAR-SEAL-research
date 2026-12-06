"""Verify both original image sources and build exact masks for an offline reviewer kit."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "baltic_44a7_focused_blind_corpus"
SLICES = {
    "103D": ("", "baltic_44a7_focused_grd_local_only"),
    "E717": ("e717_", "baltic_44a7_focused_e717_grd_local_only"),
}


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


study = load_file("baltic_image", PRIOR / "study.py")


def sha(raw):
    return sha256(raw).hexdigest()


def verify_source(root, geometry, source, prefix, folder):
    coverage = json.loads((PRIOR / (prefix + "coverage.json")).read_bytes())
    lock = json.loads((PRIOR / (prefix + "lock.json")).read_bytes())
    if coverage["lock_sha256"] != sha((PRIOR / (prefix + "lock.json")).read_bytes()):
        raise ValueError("Coverage input lock differs")
    if sha((root / "baltic_44a7_focused_blind_geometry_ordinary.json").read_bytes()) != lock["geometry_sha256"]:
        raise ValueError("Ordinary geometry input differs from source lock")
    study.PRODUCT = lock["product"]
    study.GRD = study.BASE + study.PRODUCT + "/"
    native_manifest, parent = study.check_manifest()
    if native_manifest != lock["manifest"] or parent != lock["native_product"]:
        raise ValueError("Public focused product lineage differs")
    with ThreadPoolExecutor(max_workers=2) as pool:
        loc = dict(zip(study.POLS, pool.map(study.Geolocation, study.POLS), strict=True))
        images = dict(zip(study.POLS, pool.map(lambda p: study.Raster(p, loc[p].dimensions), study.POLS),
                          strict=True))
    pols = {p: (loc[p], images[p]) for p in study.POLS}
    plans, objects = study.scan(geometry, pols)
    for p in study.POLS:
        old = lock["by_pol"][p]
        if (loc[p].proof != old["annotation"] or images[p].metadata != old["tiff_metadata"]
                or len(objects[p]) != old["planned_source_tiles"]):
            raise ValueError("Original image metadata or planned range count differs")
    planned = sum(images[p].sizes[i] for p in study.POLS for i in objects[p])
    if planned != lock["planned_byte_count"] or planned > lock["max_measurement_bytes"]:
        raise ValueError("Original TIFF byte plan differs or exceeds cap")
    received = study.measure(lock, objects, pols)
    for pol in study.POLS:
        if sha("".join(item["sha256"] for item in received[pol]).encode()) != coverage[
                "source_measurement_sha256"][pol]:
            raise ValueError("Original TIFF bytes differ")
    print(f"{source} verified source compressed bytes {planned}", flush=True)
    result = {}
    samples = {p: [] for p in study.POLS}
    for tile, (wet, positions), previous in zip(geometry["lattice_tiles"], plans,
                                                coverage["preview_panel_metadata"], strict=True):
        valid = wet.copy()
        raw = {p: images[p].values(positions[p]) for p in study.POLS}
        both = (raw["vv"] > 0) & (raw["vh"] > 0)
        valid[wet] = both
        if (tile["key"] != previous["key"] or int(valid.sum()) != previous["joint_valid_pixels"]
                or int(wet.sum()) != previous["declared_water_pixels"]):
            raise ValueError("Exact mask cannot reproduce original tile coverage")
        image = root / folder / (tile["key"] + ".png")
        if sha(image.read_bytes()) != previous["display_sha256"]:
            raise ValueError("Original blind preview hash differs")
        for p in study.POLS:
            samples[p].append((positions[p][both], raw[p][both]))
        result[tile["key"]] = dict(
            image=source + "/" + image.name, image_sha256=previous["display_sha256"],
            mask=base64.b64encode(np.packbits(valid.ravel(), bitorder="little")).decode("ascii"),
            valid_pixels=int(valid.sum()), 
        )
    return result, samples, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("new_local_kit", type=Path)
    args = parser.parse_args()
    root = args.root
    destination = args.new_local_kit
    destination.mkdir(exist_ok=False)
    geometry = json.loads((root / "baltic_44a7_focused_blind_geometry_ordinary.json").read_bytes())
    public = {"format": "44a7-review-v1", "width": 320, "height": 320, "sources": {}}
    radiometry = {}
    calibration = load_file("baltic_calibration", HERE / "calibration.py")
    for source, (prefix, folder) in SLICES.items():
        panels, samples, lock = verify_source(root, geometry, source, prefix, folder)
        radiometry[source] = calibration.report(study, samples, lock)
        public["sources"][source] = panels
        target = destination / source
        target.mkdir()
        for tile in panels:
            name = tile + ".png"
            shutil.copyfile(root / folder / name, target / name)
    canonical = json.dumps(public, sort_keys=True, separators=(",", ":")).encode()
    public["corpus_sha256"] = sha(canonical)
    data = json.dumps(public, sort_keys=True, separators=(",", ":"))
    (destination / "corpus.js").write_text("const CORPUS = " + data + ";\n", encoding="utf8")
    counts = {s: sum(t["valid_pixels"] for t in tiles.values()) for s, tiles in public["sources"].items()}
    study.save(HERE / "preparation.json", dict(corpus_sha256=public["corpus_sha256"],
               reviewable_by_source_pixels=counts, total_reviewable_water_pixels=sum(counts.values()),
               total_reviewable_water_km2=sum(counts.values()) * 12.5**2 / 1e6,
               no_marks=True, actual_readers=0, formal_confirmation_scored=False, calibration=radiometry))
    print(dict(corpus_sha256=public["corpus_sha256"], by_source=counts), flush=True)
    copy_reader_files(destination)


def copy_reader_files(destination):
    for source in ("review.html", "review.js", "validate.py", "READER_ZH.md"):
        shutil.copyfile(HERE / source, destination / source)


if __name__ == "__main__":
    main()
