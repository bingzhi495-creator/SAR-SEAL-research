"""At each score's original first-80 threshold, audit removed alerts and changed reference identities."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "explicit_nonship_training"))
from audit_effect import agreement, geocode, matched, reference_by_product


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main(args):
    root = args.study
    work = root / "power_rd_dual"
    geo = root / "engineering_local"
    chips = {str(f["properties"]["id"]): prep(shape(f["geometry"]))
             for f in read(geo / "val_searchable.geojson")["features"]}
    result = {}
    for mask, name in (("ne", "val_searchable_water"), ("gshhg", "val_water_gshhg_full")):
        sea = read(geo / (name + ".geojson"))["features"]
        regions = {f["properties"]["product"]: prep(shape(f["geometry"])) for f in sea}
        area = sum(f["properties"]["area_km2"] for f in sea)
        truth = reference_by_product(geo / "SLCvalidation.csv", regions)
        by_mode = {}
        for mode in ("original", "vh", "dual"):
            root_power = root / "power_rd_projection"
            before = root_power / "private/ridge.json" if mode == "original" else work / "private" / (mode + ".json")
            before_eval = (root_power / ("ground_ridge_" + mask + ".json") if mode == "original"
                           else work / ("ground_" + mode + "_" + mask + ".json"))
            after = work / "private" / (mode + "_history.json")
            target = read(before_eval)["first80"]
            threshold = target["threshold"]
            hits, output = [], []
            for p in (before, after):
                params = SimpleNamespace(predictions=p, format="projected", validation=root / "weak_ranking/val_private",
                                         safe=geo / "safe_annotations")
                calls = geocode(params, regions, chips)
                metrics, identities = matched(truth, calls, threshold, area)
                hits.append(identities)
                output.append(metrics)
            if output[0] != target:
                raise ValueError("Reference score does not reproduce")
            by_mode[mode] = {"threshold": threshold, "before": output[0], "after": output[1],
                             **agreement(hits[0], hits[1])}
        result[mask] = by_mode
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args())
