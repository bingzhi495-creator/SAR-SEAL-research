"""Classify one archived public VH chip using its geographical footprint and a focused-SAR model."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from footprints import HERE, footprint_flags_from_paths
sys.path.insert(0, str(HERE.parent / "native_rd_predict"))
from predict import load_model, prepare_input, scores


def predict_one(input_file, kind, footprint_xml, weights):
    views = prepare_input(np.load(input_file, allow_pickle=False), kind)
    models, _ = load_model(weights, "expanded")
    score = float(scores(models, views[None])[0])
    locks = json.loads((HERE / "crop_calibration.json").read_bytes())
    cut = locks["models"]["focused_expanded_uniform"]["with_footprint"]["locks"]["recall80"]
    flags, _ = footprint_flags_from_paths([footprint_xml])
    flagged = bool(flags["two_dates"][0])
    return dict(known_object_class="ship" if score >= cut and not flagged else "nonship",
                ship_score=score, focused_calibration_cut=cut, historical_nonship_in_chip=flagged)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--kind", choices=("rc-complex","rd-power"), required=True)
    p.add_argument("--xml", type=Path, required=True, help="same public chip product metadata and geographical corners")
    p.add_argument("--weights",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(predict_one(args.input,args.kind,args.xml,args.weights),indent=2))
