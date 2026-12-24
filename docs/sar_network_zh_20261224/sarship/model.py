"""TG-ShipNet 完整部署模型。阅读顺序建议从 forward 开始，再分别查看两个分支。

输入是 HRSID 原尺度灰度切片。整图检测、离散筛框、局部裁窗以及 RLE 合并
均包含在此入口内。训练请分别调用各子网，避免把离散后处理放进反向传播。
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import decode, large, masks
from .config import CALIBRATION, DETECTION, LARGE_SIDES, QUIET_THRESHOLD, ROUTES
from .detector import ScaleNet, boxes_for
from .graph import GraphCache, MaskRunner
from .query import CandidateQuery, SEEDS, score_boxes
from .segmentation import Boundary, Support


def dispatch(gray):
    """自适应版本在检测前只读原图。主配置 half_trim 始终走固定路径。"""
    blocks = gray.reshape(50, 16, 50, 16).transpose(0, 2, 1, 3).reshape(2500, 256)
    z = blocks.astype("f")
    avg = z.mean(axis=1)
    std = np.sqrt(np.maximum(0., np.square(z).mean(axis=1) - avg * avg))
    return "quick" if float(np.quantile(std, .90)) <= QUIET_THRESHOLD else "half_trim"


def select_boxes(boxes, q, cutoff):
    """使用分割前已有的两项分数筛框，至少保留分数最高的两个已有候选。"""
    if not cutoff or len(boxes) <= 2:
        return boxes, q
    scores = np.asarray([b[4] ** .288 * max(.001, float(p)) ** .432 for b, p in zip(boxes, q)])
    keep = scores >= cutoff
    keep[np.argsort(-scores, kind="stable")[:2]] = True
    # 保持原候选的相对顺序。尤其在分数并列时，改动顺序会影响后续竞争。
    return [b for b, flag in zip(boxes, keep) if flag], q[keep]


class TGShipNet(nn.Module):
    """主配置有八个有参数的子网。两组检测器、分割器同构，各自持有独立权重。"""

    def __init__(self, *, main_only=False):
        super().__init__()
        self.detector = ScaleNet()                       # TGD 通用检测
        self.mask = Support("iso")                       # DGS 双栅格分割，含 ILS
        self.edge = Boundary("edge")                     # NBR 原图边界校正
        self.rank = nn.ModuleList(CandidateQuery("11") for _ in SEEDS)  # NCR
        self.wide = None if main_only else ScaleNet()    # LSB 大船检测
        self.longmask = None if main_only else Support("iso")
        self._graphs = None

    def components(self):
        """稳定的权重名称和对应子模型。每个评分器只计一次。"""
        modules = {"detector": self.detector, "mask": self.mask, "edge": self.edge}
        modules.update({f"query{s}": m for s, m in zip(SEEDS, self.rank)})
        if self.wide is not None:
            modules.update(wide=self.wide, longmask=self.longmask)
        return modules

    def counts(self):
        return {k: sum(p.numel() for p in m.parameters()) for k, m in self.components().items()}

    @classmethod
    def from_pretrained(cls, folder, device="cuda", *, main_only=False, graphs=False, verify=True):
        """加载八份原始 state_dict。自训权重可关闭指纹核验，键名和形状仍严格检查。"""
        device = torch.device(device)
        if device.type not in ("cuda", "cpu"):
            raise ValueError("仅支持 CUDA 或 CPU")
        if device.type == "cuda":
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("当前 GPU 环境不支持所需 BF16，请使用 CPU 或具备 BF16 的 GPU")
        if graphs and device.type != "cuda":
            raise ValueError("启用图缓存需要 CUDA")
        model = cls(main_only=main_only)
        manifest = json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))
        for name, net in model.components().items():
            item = manifest[name]
            path = Path(folder) / item["file"]
            if not path.is_file():
                raise FileNotFoundError(f"缺少 {name} 权重文件 {path}")
            if verify and hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"权重文件与论文版本不符 {path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict(state, strict=True)
        if any(manifest[k]["parameters"] != n for k, n in model.counts().items()):
            raise ValueError("网络参数量与清单不符")
        model.eval().to(device, memory_format=torch.channels_last)
        if graphs:
            model._graphs = GraphCache()
        return model

    def _apply(self, fn, recurse=True):
        # 移动设备或更改精度后，捕获的显存地址不再有效。
        self._graphs = None
        return super()._apply(fn, recurse=recurse)

    def general(self, gray, image_id, route):
        """通用路径。定位 → 候选重评分 → 筛选 → 双栅格分割 → 边界校正 → 校准。"""
        sides, turns = DETECTION[route.detector]
        boxes = boxes_for(self.detector, gray, sides, turns, self._graphs)
        if not boxes:
            return []
        q = score_boxes(self.rank, gray, boxes)
        boxes, q = select_boxes(boxes, q, route.cutoff)
        head = MaskRunner(self.mask, self._graphs)
        fields = masks.fields_for(
            [head], self.edge, gray, boxes, rotations=tuple(range(route.mask_turns)),
        )
        cfg = CALIBRATION[route.detector]
        rows = decode.assemble(image_id, boxes, q, cfg["geometry"], fields)
        return decode.calibrated(rows, cfg)

    def large_ships(self, gray, image_id, sides):
        """LSB 内部的一组尺度。检测时缩小整图，恢复船体时回到 800×800 原图。"""
        boxes = boxes_for(self.wide, gray, sides, 4, self._graphs)
        keep = []
        for box in boxes:
            w, h = box[2] - box[0], box[3] - box[1]
            # 此处是预测框的长边与面积条件，区别于评估时的真值掩膜面积分组。
            if max(w, h) >= 110 and w * h >= 5500:
                keep.append(box)
        keep = keep[:16]
        if not keep:
            return []
        geo, p, q = masks.large_fields(self.longmask, gray, keep)
        rows = [large.decode(image_id, b, geo[j], p[j], q[j]) for j, b in enumerate(keep)]
        return [row for row in rows if row is not None]

    @torch.inference_mode()
    def forward(self, gray, image_id=0, variant="half_trim"):
        """返回 COCO 实例列表。每项含图号、类别、得分及压缩 RLE 掩膜。"""
        if self.training:
            raise RuntimeError("请先调用 eval()，训练入口见 train_step.py")
        if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.shape != (800, 800):
            raise ValueError("请传入 800×800 的 numpy.uint8 单通道图像")
        if variant == "adaptive":
            variant = dispatch(gray)
        if variant not in ROUTES:
            raise ValueError(f"未知配置 {variant}")
        base = self.general(gray, int(image_id), ROUTES[variant])
        if self.wide is None:
            return base
        # 即使通用检测为空仍运行 LSB，避免丢掉只有专用分支发现的船。
        old, low = (self.large_ships(gray, int(image_id), sides) for sides in LARGE_SIDES)
        return large.merge(int(image_id), base, old, low, "extra")
