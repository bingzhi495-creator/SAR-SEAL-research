"""Check whether geographic corner values can alter the pure image channels on these archives."""

import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "power_rd_projection"))
from project_power import project


def verify(study, out):
    config = json.loads((study / "power_rd_projection/train_selection.json").read_text())["selected"]
    populations = (("vh", "local_rd_input/private/power", "engineering_local/safe_annotations", "power_rd_projection/private/ridge"),
                   ("vv", "power_rd_dual/private/packs_vv_val", "engineering_local/vv_safe", "power_rd_dual/private/images_vv_val"))
    result = {}
    for channel, packs, safe, references in populations:
        mismatches = []
        sets = set()
        for p in sorted((study / packs).glob("*.npz")):
            with np.load(p, allow_pickle=False) as bundle:
                if set(bundle.files) != {"power", "centers", "sample_count", "header"}:
                    raise ValueError("Unexpected public archive fixture field")
                power, centers = bundle["power"], bundle["centers"]
                count = int(bundle["sample_count"].item())
                header = ET.fromstring(str(bundle["header"].item()))
            sets.add(tuple(sorted(x.tag for x in header.iter())))
            corner = header.find("ProcessingData/Corner_Coord")
            for field, text in (("Latitude", "0 0 1 1"), ("Longitude", "0 1 1 0")):
                corner.find(field).text = text
            new = project(power, centers, count, header, study / safe,
                          config["sign"], config["migrate"], config["bandwidth"])
            reference = np.load(study / references / (p.stem + ".npy"), allow_pickle=False)
            mismatches.append(float(np.max(np.abs(new - reference))))
        if len(mismatches) != 311 or len(sets) != 1:
            raise ValueError("Unexpected validation data/header coverage")
        result[channel] = dict(validated=len(mismatches), bit_equal=sum(m == 0 for m in mismatches),
                               max_pixel_absolute_error=max(mismatches), header_tags=list(next(iter(sets))))
    out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify(args.study, args.out)
