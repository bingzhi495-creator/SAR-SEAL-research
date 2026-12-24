"""六类模块的真实前向、目标函数与单步更新。可独立运行的合成输入用于检查梯度。

本文件不包含数据集下载、划分、离线候选生成和完整训练调度。使用真实样本时，
按下方各分支的数据约定调用 loss_for，把同一阶段的优化器留在循环外复用。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

# Windows 嵌入式 Python 有时省略脚本目录，只加入当前包的根目录。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sarship.detector import ScaleNet
from sarship.det_loss import encode_targets, objective
from sarship.segmentation import Support, Boundary
from sarship.mask_loss import mask_loss, boundary_loss
from sarship.masks import features as box_features
from sarship.query import CandidateQuery, features as query_features, KEYS, soft_targets


# 名义峰值学习率。两项表示 ResNet 编码器与其余部分分组训练。
RATES = {
    "detector": (.00019, .0015), "mask": (.00016, .00135),
    "edge": (.00125,), "query": (.0016,),
    "wide": (.00003, .00025), "longmask": (.00002, .00012),
}


def optimizer_for(name, net):
    rates = RATES[name]
    if len(rates) == 2:
        groups = [{"params": net.enc.parameters(), "lr": rates[0]},
                  {"params": [p for k, p in net.named_parameters() if not k.startswith("enc.")],
                   "lr": rates[1]}]
    else:
        groups = [{"params": net.parameters(), "lr": rates[0]}]
    decay = .012 if name in ("mask", "longmask") else .01
    return torch.optim.AdamW(groups, weight_decay=decay)


def loss_for(name, net, batch, step=0):
    """只更新一个子网。分类和轮廓损失均在浮点域计算，标签不经过反向传播。"""
    if name in ("detector", "wide"):
        # 与 DetectorSampler.batch 一致，图像和前景尚未归一化。
        image, fg, ix, targets = batch
        gain = torch.rand((len(image), 1, 1, 1), device=image.device) * .36 + .82
        x = (image.float() * gain / 255.).clamp_max(1)
        return objective(net(x), fg, ix, targets)
    if name in ("mask", "longmask"):
        # x 为五通道框提示，t 为双栅格真值。长船分支额外惩罚漏分和轴向长度不足。
        x, t, occ = batch
        logits, quality = net(x)
        return mask_loss(logits, quality, t, occ, hull=(name == "longmask"))[0]
    if name == "edge":
        # 三张先验来自冻结的分割器，两个真值通道与 128×128 原图窗口对齐。
        gray, planes, truth = batch
        return boundary_loss(net(gray, planes.detach()), truth)
    if name == "query":
        # 评分器接收离线生成的候选。索引在合并多幅图的数据时要加累计候选数。
        d, index = batch
        net.turn = step % 4
        return F.binary_cross_entropy_with_logits(net(d, index), d["target"][index])
    raise ValueError(name)


def example(name, device):
    # 合成样本只用于接口测试。矩形在这里充当掩膜，不是论文训练标签。
    if name in ("detector", "wide"):
        im = torch.randint(0, 256, (2, 1, 384, 384), dtype=torch.uint8, device=device)
        fg = torch.zeros(2, 1, 192, 192, dtype=torch.uint8, device=device)
        fg[:, :, 60:80, 36:124] = 255
        boxes = [np.array([[72, 120, 248, 160]], dtype="f")] * 2
        return ScaleNet(), (im, fg, *encode_targets(boxes, device=device))
    if name in ("mask", "longmask"):
        gray = torch.rand(2, 1, 160, 160, device=device)
        wh = torch.tensor([[120., 32.], [36., 24.]], device=device)
        x = box_features(gray, torch.zeros_like(wh), wh, torch.tensor([220., 80.], device=device))
        target = torch.zeros(2, 2, 160, 160, device=device)
        target[0, :, 68:92, 36:124] = 1
        return Support("iso"), (x, target, torch.tensor([1., 0.], device=device))
    if name == "edge":
        gray = torch.rand(2, 1, 128, 128, device=device)
        prior = torch.rand(2, 3, 128, 128, device=device)
        truth = torch.zeros(2, 2, 128, 128, device=device)
        truth[:, :, 56:72, 21:108] = 1
        return Boundary("edge"), (gray, prior, truth)
    gray = np.random.default_rng(42).integers(0, 256, (800, 800), dtype="u1")
    boxes = np.array([[80, 90, 110, 150, .8], [105, 83, 140, 160, .35]], dtype="f")
    data = {k: torch.from_numpy(v).to(device) for k, v in zip(KEYS, query_features(gray, boxes))}
    data["target"] = torch.from_numpy(soft_targets(boxes, boxes[:1, :4])).to(device)
    return CandidateQuery(), (data, torch.arange(len(boxes), device=device))


def check(name, device):
    net, batch = example(name, device)
    net.train().to(device, memory_format=torch.channels_last)
    optim = optimizer_for(name, net)
    optim.zero_grad(set_to_none=True)
    loss = loss_for(name, net, batch)
    loss.backward()
    clip = 5 if name in ("detector", "wide") else (3 if name == "query" else 2)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    if not torch.isfinite(loss) or norm <= 0:
        raise FloatingPointError(name)
    optim.step()
    print(f"{name:10} 损失 {loss.item():.6f}  裁剪前梯度范数 {norm.item():.6f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="各阶段单步训练自检，不读写权重")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--stage", choices=(*RATES, "all"), default="all")
    args = p.parse_args()
    torch.manual_seed(123)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for stage in (RATES if args.stage == "all" else [args.stage]):
        check(stage, args.device)
