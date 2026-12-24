"""逐图比较已保存的 COCO 结果与在线输出。仅做一致性核对，不使用真值。"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import read_gray
from sarship import TGShipNet
from sarship.config import VARIANTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True, help="图像目录")
    p.add_argument("--reference", type=Path, required=True, help="含 images.json 和 图号.json 的目录")
    p.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights")
    p.add_argument("--variant", choices=VARIANTS, default="half_trim")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--graphs", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = TGShipNet.from_pretrained(a.weights, a.device, graphs=a.graphs)
    names = json.loads((a.reference / "images.json").read_text(encoding="utf8"))
    if not names:
        raise ValueError("没有可比较的样本")
    exact = total = same_mask = 0
    for key, name in names.items():
        i = int(key)
        ref = json.loads((a.reference / f"{i}.json").read_text(encoding="utf8"))
        pred = net(read_gray(a.images / name), i, a.variant)
        exact += int(pred == ref)
        total += len(pred)
        same_mask += sum(x["segmentation"] == y["segmentation"] for x, y in zip(pred, ref))
        if pred != ref:
            print(f"图号 {i} 存在差异，参考数 {len(ref)}，当前数 {len(pred)}")
    print(f"完全一致 {exact}/{len(names)} 张，按序相同掩膜 {same_mask}，当前输出 {total} 项")
    if exact != len(names):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
