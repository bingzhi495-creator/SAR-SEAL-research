"""Offline history ablation with the established training-only archive and identical blind power detections."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "historical_context"))
from suppress import History, project_box


def main(args):
    catalog = json.loads(args.catalog.read_text())
    if len(catalog) != 10:
        raise ValueError("Expected catalog built from the ten training acquisitions")
    proposals = {mode: json.loads(path.read_text())
                 for mode, path in (("original", args.original), ("vh", args.vh), ("dual", args.dual))}
    if len(proposals["original"]) != 311 or any(set(v) != set(proposals["original"]) for v in proposals.values()):
        raise ValueError("Incomplete comparison")
    filtered = {mode: {} for mode in proposals}
    policies = {}
    counts = defaultdict(Counter)
    for key, initial in proposals["original"].items():
        with np.load(args.power / (key + ".npz"), allow_pickle=False) as bundle:
            if set(bundle.files) != {"power", "centers", "sample_count", "header"}:
                raise ValueError("Unexpected header fixture")
            header = ET.fromstring(str(bundle["header"].item()))
        scene = header.findtext("SARData/SARProduct")
        if scene not in policies:
            policies[scene] = History(catalog, scene)
        corner = header.find("ProcessingData/Corner_Coord")
        lat = np.fromstring(corner.findtext("Latitude"), sep=" ")
        lon = np.fromstring(corner.findtext("Longitude"), sep=" ")
        positions = np.array([project_box(box, lat, lon) for box in initial["boxes"]]).reshape(-1, 3)
        keep = [j for j, n in enumerate(policies[scene].counts(positions)) if n == 0]
        counts[scene].update(charts=1, retained=len(keep), suppressed=len(positions)-len(keep))
        for mode, rows in proposals.items():
            if rows[key]["boxes"] != initial["boxes"] or len(rows[key]["scores"]) != len(positions):
                raise ValueError("A scoring variant moved input boxes")
            filtered[mode][key] = {field: [rows[key][field][i] for i in keep] for field in ("scores", "boxes")}
    if len(policies) != 2:
        raise ValueError("Expected two development acquisitions")
    for mode, rows in filtered.items():
        (args.out / (mode + "_history.json")).write_text(json.dumps(rows, separators=(",", ":")), encoding="utf8")
    args.summary.write_text(json.dumps(dict(radius_m=100, minimum_prior_passes=1, counts=counts), indent=2)
                            + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "power", "original", "vh", "dual", "out", "summary"):
        p.add_argument("--" + name, required=True, type=Path)
    main(p.parse_args())
