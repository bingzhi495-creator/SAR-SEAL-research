"""Select the power-accumulation convention on train acquisitions paired with archived SLC."""

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import torch

from project_power import project
from phase_projection import agreement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local_rd_input"))
from frames import analyze
from bridge import headers


def main(args):
    ids = json.loads(args.cohort.read_text())["training_chart_ids"]
    files = {re.search(r"VD_(\d+)_rescaled", p.name)[1]: p for p in args.train.glob("*-vh-*-VD_*_rescaled.npy")}
    if len(set(ids)) != 28 or not set(ids).issubset(files):
        raise ValueError("Need all 28 train calibration pairs")
    trials = list(itertools.product((1, -1), (True, False), ("single", "three")))
    controls = [(1, True, "all"), (1, False, "all")]
    summary = defaultdict(list)
    scenes = set()
    for k in ids:
        raw = np.load(files[k], allow_pickle=False)
        spectrum, centers = analyze(raw)
        power = np.square(np.abs(spectrum)).astype("float32")
        count = len(raw)
        del spectrum, raw
        header = ET.fromstring(headers(ET.parse(args.train / ("DB_OPENSAR_VD_" + k + ".xml")).getroot()))
        scenes.add(header.findtext("SARData/SARProduct"))
        paired = np.abs(tifffile.imread(args.slc / ("DB_OPENSAR_VD_" + k + "_SLC_VH.tiff")))
        for option in trials + controls:
            projected = project(power, centers, count, header, args.safe, *option)
            value = agreement(projected, paired)
            if value is None or not np.isfinite(value):
                raise ValueError("Training agreement undefined")
            summary[option].append(value)
    def record(key):
        sign, migrate, bandwidth = key
        return dict(sign=sign, migrate=migrate, bandwidth=bandwidth, median=float(np.median(summary[key])))
    chosen = max(trials, key=lambda key: np.median(summary[key]))
    broad = (1, chosen[1], "all")
    compared = np.asarray(summary[chosen]) - np.asarray(summary[broad])
    result = dict(split="train", n_charts=len(ids), n_acquisitions=len(scenes), training_chart_ids=ids,
                  metric="9-pixel averaged, 8-pixel stride, log-power Pearson spatial correlation",
                  tried=[record(key) for key in trials], broadband_controls=[record(key) for key in controls],
                  selected=record(chosen), ridge_greater_than_broad=int((compared > 0).sum()),
                  paired_median_gain=float(np.median(compared)))
    if len(scenes) != 10:
        raise ValueError("Missing training acquisitions")
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "cohort", "slc", "safe", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    torch.set_num_threads(2)
    main(parser.parse_args())
