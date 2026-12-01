"""Geometric ceiling on search exposure from published patch corners. No ship labels read for scoring."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET

import requests
import zstandard as zstd
from pyproj import Transformer
from shapely.geometry import Polygon
from shapely.ops import unary_union

REV = "e90a0c0465cfb8484b4f356ef968d976054f453a"
BASE = "https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/resolve/" + REV


def load_archive(split, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (split + "_labels.tar.zst")
    if not path.is_file():
        response = requests.get(f"{BASE}/{split}/{split}_labels.tar.zst", timeout=(10, 60))
        response.raise_for_status()
        packed = response.content
        if not packed.startswith(bytes.fromhex("28b52ffd")):
            raise ValueError("Expected Zstandard header from public repository.")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(packed)
        tmp.replace(path)
    return path.read_bytes()


def measure(split, cache, land=None):
    packed = load_archive(split, cache)
    by_scene = defaultdict(list)
    rejected = defaultdict(int)
    lonlat = Transformer.from_crs(4326, 6933, always_xy=True)
    with zstd.ZstdDecompressor().stream_reader(io.BytesIO(packed)) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for item in archive:
                if not item.isfile() or not item.name.lower().endswith(".xml"):
                    continue
                xml = ET.fromstring(archive.extractfile(item).read())
                scene = xml.findtext("SARData/SARProduct")
                coords = xml.find("ProcessingData/Corner_Coord")
                if not scene or coords is None:
                    rejected["missing_geometry"] += 1
                    continue
                lats = list(map(float, coords.findtext("Latitude", "").split()))
                lons = list(map(float, coords.findtext("Longitude", "").split()))
                if len(lats) != 4 or len(lons) != 4 or max(lons)-min(lons) >= 180 or min(lats)<-86 or max(lats)>86:
                    rejected["unsupported_corners"] += 1
                    continue
                polygon = Polygon(zip(*lonlat.transform(lons, lats)))
                if not polygon.is_valid or polygon.area <= 0:
                    rejected["invalid_polygon"] += 1
                    continue
                by_scene[scene].append(polygon)
    scenes = []
    for scene, patches in sorted(by_scene.items()):
        footprint = unary_union(patches)
        record = {"scene": scene, "patches": len(patches), "union_km2": footprint.area / 1e6,
                  "summed_patch_km2": sum(p.area for p in patches) / 1e6}
        if land is not None:
            overlap = unary_union([g for g in land if g.intersects(footprint)])
            record["cartographic_water_km2"] = footprint.difference(overlap).area / 1e6
        scenes.append(record)
    return {"archive_sha256": hashlib.sha256(packed).hexdigest(), "scenes": scenes,
            "rejected": dict(rejected), "union_km2_summed_over_acquisitions": sum(s["union_km2"] for s in scenes)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--land-zip", type=Path, help="Natural Earth 1:10m land, v5.1.1, optional cartographic estimate")
    args = cli.parse_args()
    land = None
    if args.land_zip:
        import shapefile
        from shapely.geometry import shape
        from shapely.ops import transform
        projected = Transformer.from_crs(4326,6933,always_xy=True).transform
        with shapefile.Reader(str(args.land_zip)) as reader:
            land = [transform(projected, shape(row.__geo_interface__)).buffer(0) for row in reader.iterShapes()]
    result = {"revision": REV, "units": "km2", "projection": "EPSG:6933",
              "scope": "All published L1 patch footprints before sea masking or independent truth audit; no RD accuracy evaluation.",
              "splits": {s: measure(s, args.cache, land) for s in ("train", "val", "test")}}
    if args.land_zip:
        result["cartographic_land_source"] = {"source": "Natural Earth 1:10m land v5.1.1", "sha256": hashlib.sha256(args.land_zip.read_bytes()).hexdigest()}
        for info in result["splits"].values():
            info["cartographic_water_sum_km2"] = sum(s["cartographic_water_km2"] for s in info["scenes"])
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for split, info in result["splits"].items():
        print(split, len(info["scenes"]), sum(g["patches"] for g in info["scenes"]), info["rejected"],
              round(info["union_km2_summed_over_acquisitions"], 2))
