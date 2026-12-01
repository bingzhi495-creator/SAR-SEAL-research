"""Evaluate local contrast around public, known object centres on exactly paired images."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import rankdata, spearmanr
from shapely.geometry import Point, shape
from shapely.prepared import prep
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weak_ranking"))
from source_roles import read_roles, source_object


def contrast(amp, row, col):
    around = amp[row-24:row+25, col-24:col+25]
    if around.shape != (49, 49) or not np.isfinite(around).all():
        return None
    y, x = np.ogrid[-24:25, -24:25]
    radius2 = x*x + y*y
    power = np.abs(around).astype(np.float64)**2
    signal = np.percentile(power[radius2 <= 49], 95)
    background = np.median(power[(radius2 >= 144) & (radius2 <= 576)])
    if min(signal, background) <= 0:
        return None
    return float(10*np.log10(signal/background))


def describe(rows):
    labels = np.array([r[0] for r in rows], dtype=bool)
    columns = {k: np.array([r[1][k] for r in rows]) for k in rows[0][1]} if rows else {}
    ships = int(labels.sum())
    nonships = len(rows)-ships
    out = {}
    for name, x in columns.items():
        rank = rankdata(x)
        # Scores rank brighter centres as more ship-like. Reversing the direction after evaluation
        # would change the scientific question.
        auc = float((rank[labels].sum()-ships*(ships+1)/2)/(ships*nonships)) if ships and nonships else None
        values = {}
        for role, idx in [("ship",labels), ("nonship",~labels)]:
            ref = columns["focused"][idx]
            v = x[idx]
            corr = float(spearmanr(v, ref).statistic) if (len(np.unique(v))>1 and len(np.unique(ref))>1) else None
            values[role] = {"median_contrast_db": float(np.median(v)) if len(v) else None,
                            "contrast_rank_correlation_to_focused": corr}
        out[name] = {"auc_ship_brighter": auc, "by_role": values}
    return {"ships": ships, "nonships": nonships, "representations": out}


def run(root):
    roles = read_roles(root / "engineering_local/train_val_event_map.json")
    water = json.loads((root / "engineering_local/val_searchable_water.geojson").read_text(encoding="utf8"))
    regions = {f["properties"]["product"]: prep(shape(f["geometry"])) for f in water["features"]}
    images = {"coherent": root/"local_rd_input/private/view", "trajectory_power": root/"power_rd_projection/private/ridge",
              "broadband_power": root/"power_rd_projection/private/broad"}
    xmls = list((root/"intake_local/full_labels/val").glob("DB_OPENSAR_VD_*.xml"))
    if len(xmls)!=311 or len(regions)!=2:
        raise ValueError("Incomplete validation roster")
    candidates = {}
    for xml in xmls:
        idx = int(xml.stem.split("_")[-1])
        patch = ET.parse(xml)
        scene = patch.findtext("SARData/SARProduct")
        for ship in patch.findall(".//List_of_ships/Ship"):
            obj = source_object(ship, scene, patch.findtext("SARData/SLCSwath"), roles)
            if obj is None:
                raise ValueError("Unknown source reference")
            center = ship.find("Centroid_Position")
            location = Point(float(center.findtext("Longitude")), float(center.findtext("Latitude")))
            if obj["confidence"] not in {"HIGH","MEDIUM"} or obj["is_vessel"] is None or not regions[scene].covers(location):
                continue
            row, col = [int(center.findtext(k))-1 for k in ("Scene_Line","Scene_Sample")]
            margin = min(row, col, 511-row, 511-col)
            event = (scene, obj["detect_id"])
            record = (margin, -idx, row, col, obj["is_vessel"])
            if event not in candidates or record[:2] > candidates[event][:2]:
                candidates[event] = record
    by_chart = defaultdict(list)
    counts = Counter()
    for (scene, _), (margin, neg_idx, row, col, ship) in candidates.items():
        counts["source_centres_in_chart_xml_and_sea"] += 1
        if margin < 24:
            counts["insufficient_margin"] += 1
        else:
            by_chart[-neg_idx].append((scene, row, col, ship))
    rows = defaultdict(list)
    for idx, targets in by_chart.items():
        views = {key: np.load(d/f"{idx}.npy", allow_pickle=False) for key,d in images.items()}
        views["focused"] = tifffile.imread(root/f"slc_local/val/DB_OPENSAR_VD_{idx}_SLC_VH.tiff")
        if any(v.shape != (512,512) for v in views.values()):
            raise ValueError("Registered validation image size mismatch")
        for scene, row, col, ship in targets:
            vals = {key: contrast(v, row, col) for key,v in views.items()}
            if any(v is None for v in vals.values()):
                counts["invalid_neighborhood"] += 1
                continue
            rows[scene].append((ship, vals))
    return dict(split="validation", selection=dict(counts), per_acquisition={s:describe(rows[s]) for s in regions},
                pooled=describe([r for s in regions for r in rows[s]]), final_test="unscored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.root), indent=2, allow_nan=False)+"\n", encoding="utf8")
