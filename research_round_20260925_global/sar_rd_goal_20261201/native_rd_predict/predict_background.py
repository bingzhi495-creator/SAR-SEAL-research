"""Run a fixed, focused-SAR-trained image classifier on one archived public native RD observation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from predict import HERE, load_weights, prepare_input, scores

MODELS = {"sea-background": ("native_rd_empty_training", "empty"),
          "high-coverage": ("native_rd_empty_support", "high_support")}


def load_background(weights, model):
    folder, name = MODELS[model]
    calibration = json.loads((HERE.parent/folder/"calibration.json").read_bytes())
    cut = calibration["models"][name]["image_only"]["cutoff_known_only"]
    return load_weights(weights, name), cut


def prediction(models, cut, raw, kind):
    view = prepare_input(raw,kind)
    value = float(scores(models,view[None])[0])
    return dict(registered_ship_presence_call=bool(value>=cut),ship_score=value,focused_calibration_threshold=cut)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="single measured native observation stored as a NumPy array")
    p.add_argument("--kind",choices=("rc-complex","rd-power"),required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--weights",type=Path,required=True,help="directory of the three corresponding local weights")
    args=p.parse_args()
    torch.set_num_threads(2)
    models,cut=load_background(args.weights,args.model)
    result=prediction(models,cut,np.load(args.input,allow_pickle=False),args.kind)
    print(json.dumps(dict(model=args.model,**result),indent=2))


if __name__=="__main__":
    main()
