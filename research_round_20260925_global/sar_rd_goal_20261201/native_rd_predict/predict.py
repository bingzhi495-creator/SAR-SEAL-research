"""Classify an OpenSAR Insight VH native radar chip with frozen focused-SAR-trained models."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_rd_crop_classification"))
from fit import Net, SEEDS
from prepare import pool_rd_power, rd_view


def prepare_input(raw, kind):
    if kind == "rd-power":
        return pool_rd_power(raw)[0]
    if raw.ndim != 2 or raw.shape[0] < 64 or raw.shape[1] != 512 or raw.dtype != np.complex64:
        raise ValueError("Expected complex64 VH range-compressed pulses by 512 slant-range columns.")
    record = rd_view(raw)
    if record is None:
        raise ValueError("Expected a finite range-compressed chip with nonzero energy.")
    return record[0]


def load_weights(weights, arm):
    models = []
    for seed in SEEDS:
        model = Net()
        state = torch.load(weights/f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        models.append(model.eval())
    return models


def load_model(weights, arm):
    models = load_weights(weights, arm)
    cut_file = HERE.parent / "native_rd_bag_sar_transfer/thresholds.json"
    threshold = json.loads(cut_file.read_bytes())["cuts"][arm]
    return models, threshold


@torch.inference_mode()
def scores(models, windows):
    x = torch.from_numpy(np.ascontiguousarray(windows, dtype="f4")).unsqueeze(1)
    group = [torch.cat([model(batch).sigmoid() for batch in x.split(64)]).numpy().astype("f8")
             for model in models]
    return np.mean(group, axis=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="one measured VH chip in an unpickled NumPy array (.npy)")
    p.add_argument("--kind", choices=("rc-complex","rd-power"), required=True)
    p.add_argument("--weights", required=True, type=Path, help="trained focused-SAR state dictionaries")
    p.add_argument("--model", choices=("single","expanded"), default="single")
    a=p.parse_args()
    torch.set_num_threads(2)
    view=prepare_input(np.load(a.input,allow_pickle=False),a.kind)
    models,t=load_model(a.weights,a.model)
    score=float(scores(models,view[None])[0])
    print(json.dumps(dict(known_object_class="ship" if score>=t else "nonship",model=a.model,
                          ship_score=score,frozen_focused_sar_threshold=t),indent=2))


if __name__=="__main__":
    main()
