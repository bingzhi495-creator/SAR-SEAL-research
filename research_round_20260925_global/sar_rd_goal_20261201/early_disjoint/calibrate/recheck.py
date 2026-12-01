"""Re-evaluate the original ten power projections on earlier, disjoint calibration pairs."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from shapely.ops import unary_union
from shapely.prepared import prep
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "early_disjoint", ROOT / "local_rd_input", ROOT / "power_rd_projection"):
    sys.path.insert(0, str(folder))
from bridge import headers
from frames import analyze
from phase_projection import agreement
from project_power import project as project_power
from train_subset import footprint


def main():
    original = json.loads((ROOT / "power_rd_projection/train_selection.json").read_text(encoding="utf-8"))
    ids = original["training_chart_ids"]
    labels = ROOT / "intake_local/full_labels"
    held = [footprint(path) for path in (labels / "val").glob("*.xml")]
    if len(held) != 311 or len({s for s, _ in held}) != 2 or len(set(ids)) != 28 or len(ids) != 28:
        raise ValueError("Unexpected original geometry or calibration roster")
    cutoff = min(s.split("_")[5][:8] for s, _ in held)
    water_and_land = prep(unary_union([geom for _, geom in held]))
    admission = Counter()
    inputs = []
    for k in ids:
        path = labels / "train" / f"DB_OPENSAR_VD_{k}.xml"
        scene, geom = footprint(path)
        if scene.split("_")[6][:8] >= cutoff:
            admission["on_or_after_cutoff"] += 1
        elif water_and_land.intersects(geom):
            admission["earlier_intersecting"] += 1
        else:
            admission["eligible"] += 1
            inputs.append((k, scene, path))
    if not inputs:
        raise ValueError("No eligible pair")

    recipes = list(product((1, -1), (True, False), ("single", "three")))
    controls = [(1, True, "all"), (1, False, "all")]
    options = recipes + controls
    def settings(key):
        return dict(zip(("sign", "migrate", "bandwidth"), key))

    expected = [tuple(d[k] for k in ("sign", "migrate", "bandwidth")) for d in original["tried"] + original["broadband_controls"]]
    if options != expected:
        raise ValueError("The check must use exactly the original candidate/control order")
    rc_dir = ROOT / "intake_local/full_training/train"
    safe = ROOT / "engineering_local/safe_annotations"
    results = []
    details = []
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for k, scene, xml in inputs:
        rc_path, = rc_dir.glob(f"*-vh-*-VD_{k}_rescaled.npy")
        raw = np.load(rc_path, allow_pickle=False)
        frames, centers = analyze(raw)
        power = np.square(np.abs(frames)).astype("float32")
        count = len(raw)
        del raw, frames
        header = ET.fromstring(headers(ET.parse(xml).getroot()))
        amplitude = abs(tifffile.imread(ROOT / f"slc_local/train/DB_OPENSAR_VD_{k}_SLC_VH.tiff"))
        values = []
        for key in options:
            projected = project_power(power, centers, count, header, safe, *key, device=device)
            r = agreement(projected, amplitude)
            if r is None or not np.isfinite(r):
                raise ValueError("Undefined log-power correlation")
            values.append(r)
        results.append(values)
        details.append(dict(train_chart_id=k, train_product=scene, swath=header.findtext("SARData/SLCSwath")))
    values = np.asarray(results, dtype=float)
    def selection(rows):
        med = np.median(values[rows], axis=0)
        best = int(np.argmax(med[:len(recipes)]))
        return dict(**settings(recipes[best]), median=float(med[best]))

    overall = selection(np.arange(len(inputs)))
    best = int(np.argmax(np.median(values[:, :len(recipes)], axis=0)))
    broad = options.index((1, recipes[best][1], "all"))
    key_names = list(settings(options[0]))
    by_scene = {}
    for s in sorted({p for _, p, _ in inputs}):
        mask = np.array([p == s for _, p, _ in inputs])
        by_scene[s] = {"n":int(mask.sum()), "selected":selection(mask),
                       "chosen_better_than_matching_broad":int(np.sum(values[mask,best] > values[mask,broad])),
                       "option_medians":[float(m) for m in np.median(values[mask], axis=0)]}
    leave_one_out = [selection(np.arange(len(inputs)) != i) for i in range(len(inputs))] if len(inputs) > 1 else []
    original_recipe = {k:original["selected"][k] for k in key_names}
    out = dict(metric=original["metric"], scope="predeclared 28 VH pairs filtered by earliest UTC date and all 311 chip polygons",
               cutoff_utc_date=cutoff, original_pairs=len(ids), validation_geometry_count=len(held),
               validation_product_count=len({s for s, _ in held}), admission=dict(admission),
               device=device, pytorch_version=torch.__version__, source_recipe=original_recipe,
               selected=overall, repeats_original=all(overall[k] == original_recipe[k] for k in key_names),
               option_order=[dict(**settings(k),median=float(np.median(values[:,i]))) for i,k in enumerate(options)],
               train_pairs=details, per_train_pair_logpower_correlations=values.tolist(),
               matching_broad_median=float(np.median(values[:,broad])),
               median_within_pair_chosen_minus_broad=float(np.median(values[:,best]-values[:,broad])),
               pairs_chosen_greater_than_broad=int(np.sum(values[:,best] > values[:,broad])),
               by_acquisition=by_scene, omit_one_pair_winners=leave_one_out)
    Path(__file__).with_name("result.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
