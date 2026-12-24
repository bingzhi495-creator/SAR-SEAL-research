"""单幅/目录推理。JSON 保存全部候选，预览图单独应用显示阈值。"""
import argparse
import sys

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as coco_mask

# Windows 嵌入式 Python 有时省略脚本目录，只加入当前包的根目录。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sarship import TGShipNet
from sarship.config import VARIANTS


def read_gray(path):
    # 直接解码灰度，与 HRSID 实验一致。np.fromfile 同时支持含中文的 Windows 路径。
    gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (800, 800):
        raise ValueError(f"{path} 无法解码为 800×800 灰度图。请先按数据集协议切片。")
    return gray


def overlay(gray, rows, threshold):
    """按实例着色，并标出分数。图像没有真值，颜色仅用于区分预测实例。"""
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for j, row in enumerate(rows):
        if row["score"] < threshold:
            continue
        binary = coco_mask.decode(row["segmentation"]).astype("uint8")
        hit = binary.astype(bool)
        color = ((107 * j + 34) % 215 + 40, (53 * j + 180) % 215 + 40, (91 * j) % 215 + 40)
        canvas[hit] = np.round(.48 * canvas[hit] + .52 * np.array(color)).astype("uint8")
        contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(canvas, contours, -1, color, 1)
        x, y, _, _ = cv2.boundingRect(binary)
        cv2.putText(canvas, f"{row['score']:.2f}", (min(757, x), max(13, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
    return canvas


def main():
    p = argparse.ArgumentParser(description="TG-ShipNet 舰船实例分割")
    p.add_argument("image", type=Path, help="单个图像或图像目录，按文件名排序")
    p.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights")
    p.add_argument("--out", type=Path, default=Path("predictions"), help="新建的输出目录")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--variant", choices=VARIANTS, default="half_trim")
    p.add_argument("--graphs", action="store_true", help="使用 CUDA 图缓存，适合多图串行推理")
    p.add_argument("--main-only", action="store_true", help="仅加载 TG-ShipNet-G")
    p.add_argument("--custom-weights", action="store_true", help="使用自己的可信权重，只检查网络结构")
    p.add_argument("--threshold", type=float, default=.30, help="只影响 PNG 预览及终端计数")
    p.add_argument("--image-id", type=int, default=0, help="第一幅图的编号，后续递增")
    a = p.parse_args()
    if not 0 <= a.threshold <= 1:
        p.error("显示阈值须在 [0,1] 内")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    files = ([a.image] if a.image.is_file() else
             sorted(t for t in a.image.glob("*") if t.is_file() and t.suffix.lower() in exts))
    if not files:
        p.error("输入路径中没有可读的图像文件")
    torch.set_num_threads(1 if a.device == "cuda" else min(4, torch.get_num_threads()))
    cv2.setNumThreads(1)
    model = TGShipNet.from_pretrained(a.weights, a.device, graphs=a.graphs,
                                      main_only=a.main_only, verify=not a.custom_weights)
    print(f"总参数量 {sum(model.counts().values()):,}，设备 {a.device}，配置 {a.variant}")
    a.out.mkdir(parents=True, exist_ok=False)
    mapping = {}
    for image_id, path in enumerate(files, start=a.image_id):
        gray = read_gray(path)
        rows = model(gray, image_id, a.variant)
        mapping[image_id] = path.name
        (a.out / f"{image_id}.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
        cv2.imencode(".png", overlay(gray, rows, a.threshold))[1].tofile(a.out / f"{image_id}.png")
        print(path.name, f"超过或达到阈值的预测数 {sum(x['score'] >= a.threshold for x in rows)}")
    (a.out / "images.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
