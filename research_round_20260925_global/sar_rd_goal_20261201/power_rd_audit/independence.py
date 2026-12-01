"""Audit repeated events, acquisition chronology, and spatial overlap of archived development crops."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from score_ground import geocode, mark_scene, metrics, reference_by_product


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def polygon(root):
    c = root.find("ProcessingData/Corner_Coord")
    lat = np.fromstring(c.findtext("Latitude"), sep=" ")
    lon = np.fromstring(c.findtext("Longitude"), sep=" ")
    return Polygon(zip(lon, lat))


def acquisition_time(scene):
    return datetime.strptime(scene.split("_")[5], "%Y%m%dT%H%M%S")


def run(a):
    study = a.study
    records = read(study / "phase_adapt/train_private/records_private.json")
    baseline = read(study / "focused_adapt/train_status.json")
    all_ids = set(map(str, baseline["included_train_patch_ids"]))
    ids = {r["id"] for r in records}
    if len(ids) != 240 or len(all_ids) != 647 or not ids <= all_ids:
        raise ValueError("Unexpected training membership")
    exposed = set(read(a.exposed))
    supervised_ids = exposed | ids
    if len(exposed) != 608 or not supervised_ids <= all_ids:
        raise ValueError("Unexpected realized training exposures")
    polygons = defaultdict(dict)
    with tarfile.open(study / "focused_adapt/private/train_labels.tar") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".xml"):
                continue
            root = ET.fromstring(tar.extractfile(member).read())
            key = root.findtext("Scene_Info/Scene_ID").split("_")[-1]
            if key in all_ids:
                polygons[root.findtext("SARData/SARProduct")][key] = polygon(root)
    if len(polygons) != 10 or sum(map(len, polygons.values())) != 647:
        raise ValueError("Missing focused adaptation footprints")
    fold_areas = {s: unary_union([p for k,p in rows.items() if k in ids]) for s, rows in polygons.items()}
    train_region = unary_union(list(fold_areas.values()))
    all_region = unary_union([p for rows in polygons.values() for p in rows.values()])
    exposed_region = unary_union([p for rows in polygons.values() for k,p in rows.items() if k in supervised_ids])
    geo = study / "engineering_local"
    pieces = {str(f["properties"]["id"]): prep(shape(f["geometry"]))
              for f in read(geo / "val_searchable.geojson")["features"]}
    events = [(r["scene"], o["event"]) for r in records for o in r["objects"]]
    event_ids = [e for _, e in events]
    src = Transformer.from_crs(4326, 6933, always_xy=True).transform
    def area(g):
        return transform(src, g).area / 1.e6
    overlaps = {}
    for s, foot in fold_areas.items():
        others = unary_union([p for other, p in fold_areas.items() if s != other])
        overlaps[s] = area(foot.intersection(others)) / area(foot)
    output = dict(train_charts=len(ids), train_base_pool=len(all_ids), base_actually_exposed=len(exposed),
                  reranker_charts_also_exposed_to_base=len(ids & exposed),
                  supervised_unique_charts=len(supervised_ids), validation_charts=len(pieces),
                  intersecting_train_val_chip_ids=len(set(pieces) & all_ids), train_objects=len(events),
                  duplicate_scene_event_pairs=len(events)-len(set(events)),
                  repeated_bare_upstream_ids=len(event_ids)-len(set(event_ids)), training_folds=len(overlaps),
                  heldout_train_crop_overlap_fraction_by_fold=overlaps, scopes={})
    for mask, water in (("ne", "val_searchable_water"), ("gshhg", "val_water_gshhg_full")):
        features = read(geo / (water + ".geojson"))["features"]
        domains = {f["properties"]["product"]: shape(f["geometry"]) for f in features}
        if set(polygons) & set(domains):
            raise ValueError("Training and validation share an acquisition")
        scene_info = {}
        for scene, domain in domains.items():
            prior = {s for s in polygons if acquisition_time(s) < acquisition_time(scene)}
            scene_info[scene] = dict(prior_train_products=len(prior), later_train_products=len(polygons)-len(prior),
                    prior_rerank_charts=sum(r["scene"] in prior for r in records), search_km2=area(domain),
                    overlap_240_km2=area(domain.intersection(train_region)),
                    overlap_actual_supervised_km2=area(domain.intersection(exposed_region)),
                    overlap_647_km2=area(domain.intersection(all_region)))
        # This is a post-hoc benchmark by spatial exposure, using the prior locked score cutoff.
        threshold = read(study / "power_rd_dual" / ("ground_dual_" + mask + ".json"))["first80"]["threshold"]
        groups = {}
        for tag in ("inside", "outside"):
            water_parts = {s: (p.intersection(exposed_region) if tag=="inside" else p.difference(exposed_region))
                           for s,p in domains.items()}
            regs = {k:prep(v) for k,v in water_parts.items()}
            truth = reference_by_product(geo / "SLCvalidation.csv", regs)
            size = sum(area(p) for p in water_parts.values())
            ships = sum(r[0]=="ship" for ev in truth.values() for r in ev)
            row = {"area_km2":size, "ship_references":ships}
            for name in ("dual", "dual_history"):
                opts = SimpleNamespace(predictions=study / "power_rd_dual/private" / (name+".json"),
                       format="projected", validation=study / "weak_ranking/val_private", safe=geo/"safe_annotations")
                calls = geocode(opts, regs, pieces)
                counts = Counter()
                for s in domains:
                    marks, _ = mark_scene(truth[s], [c for c in calls[s] if c[0] >= threshold])
                    counts.update(z[1] for z in marks)
                row[name] = metrics(counts, ships, size, threshold) if size else None
            groups[tag] = row
        output["scopes"][mask] = dict(acquisitions=scene_info, validation_partition_by_actual_supervised_footprints=groups)
    a.out.write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--exposed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
