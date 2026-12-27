"""CPU runtime. Copy this file and your own export directory to the target."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ACTIONS = ("N", "NE", "NS", "NW")


def controller_features(n):
    # n is [B,H,W]. No ID, mask or second exposure is accepted.
    gx = n[:, 1:, 1:] - n[:, 1:, :-1]
    gy = n[:, 1:, 1:] - n[:, :-1, 1:]
    maps = (n, gx.abs(), gy.abs(), (gx + gy).abs(), (gx - gy).abs())
    return torch.stack([f(z.flatten(1), 1) for z in maps
                        for f in (torch.mean, torch.std, torch.amax)], 1).double().numpy()


def choose(first, params):
    mu, sd, w = (np.asarray(params[k], dtype=np.float64) for k in ("mu", "sd", "w"))
    return (((controller_features(first) - mu) / sd) @ w[:-1] + w[-1]).argmax(1) + 1


def pair_inputs(n, other, a):
    lamp = F.one_hot(a, 4).float()[:, :, None, None].expand(-1, -1, *n.shape[1:])
    return torch.cat([n[:, None], other[:, None], (other - n)[:, None], lamp], 1)


def network():
    return nn.Sequential(nn.Conv2d(7, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(),
                         nn.Conv2d(12, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(),
                         nn.Conv2d(12, 8, 3, padding=2, dilation=2), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 1, 1))


def read_frame(path, name, hw):
    if path.name != name + ".png":
        raise ValueError(f"Expected {name}.png, got {path.name}")
    with Image.open(path) as im:
        if im.mode != "L" or im.format != "PNG" or im.size != tuple(reversed(hw)):
            raise ValueError(f"Expected grayscale uint8 PNG with H,W={hw}")
        return torch.from_numpy(np.array(im)).float()[None] / 255.0


def select(model, north):
    config = json.loads((model / "controller.json").read_text(encoding="utf-8"))
    if config["format"] != "light-v1" or config["actions"] != list(ACTIONS):
        raise ValueError("Unexpected model format or lighting order")
    first = read_frame(north, "N", config["hw"])
    a = int(choose(first, config)[0])
    return config, first, a


def load_net(model):
    net = network()
    net.load_state_dict(torch.load(model / "network.pt", weights_only=True, map_location="cpu"))
    return net.eval()


@torch.inference_mode()
def predict(net, first, action, second):
    pair = pair_inputs(first, second, torch.tensor([action]))
    return net(pair)[0, 0] >= 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--north", type=Path, required=True)
    p.add_argument("--second", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (args.second is None) != (args.output is None):
        p.error("Pass --second and --output together")
    torch.set_num_threads(2)
    start = perf_counter()
    cfg, first, a = select(args.model, args.north)
    selected = perf_counter()
    lamp = ACTIONS[a][-1]
    result = {"synthetic_model": cfg["synthetic"], "next_lamp": lamp,
              "decision_including_io_ms": round((selected - start) * 1000, 3)}
    if args.second:
        if args.north.resolve().parent != args.second.resolve().parent:
            p.error("N and the second exposure must be in the same specimen directory")
        if args.output.suffix.lower() != ".png":
            p.error("Write a new .png output file")
        second = read_frame(args.second, lamp, cfg["hw"])
        net = load_net(args.model)
        ready = perf_counter()
        mask = predict(net, first, a, second)
        end = perf_counter()
        count = int(mask.sum())
        with args.output.open("xb") as f:
            Image.fromarray(mask.numpy().astype(np.uint8) * 255).save(f, format="PNG")
        result.update(output=str(args.output), positive_pixels=count,
                      alarm=count >= cfg["min_pixels"],
                      segmentation_ms=round((end - ready) * 1000, 3),
                      pipeline_ms=round((perf_counter() - start) * 1000, 3))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
