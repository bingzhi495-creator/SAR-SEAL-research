"""NORA 核心算法的独立教学实现。Python 3.10+，CPU 即可。
运行 python nora_core.py 或 python nora_core.py --test
依赖 numpy scipy torch shapely。正常执行只用合成数据。无网络、文件写入或权重下载。

对应项目版本 2482b3eb0c1d4679b573a79e00e40e4c8a452ce3，代码映射见同目录详解。
边界点、占据率学习、F、I_fix、I_nat 按公开算法重写。L 采用带虚节点的线性指派，
与正式最小费用流具有相同主目标，不保证多解时挑选同一组点。
输入为某个检测器候选，省略检测器训练、COCO 匹配、批量缓存和全库评价。
"""
import sys
from itertools import combinations, permutations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, uniform_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F


def resize_labels(masks, hw, centered=True):
    """训练阶段。N×H×W 的离散实例标签。图像、框和裁剪应另走原增强过程。"""
    mode = "nearest-exact" if centered else "nearest"
    x = masks[:, None].float()
    return F.interpolate(x, size=hw, mode=mode)[:, 0].to(masks.dtype)


def decode(logits, hw):
    """RF-DETR 候选的二维原始 logits。先插值，再取符号和 sigmoid。"""
    x = logits.detach().float().cpu()[None, None]
    field = F.interpolate(x, size=hw, mode="bilinear", align_corners=False)[0, 0]
    return (field > 0).numpy(), field.sigmoid().numpy()


def candidates(mask, prob, rgb, box, score):
    """单实例。box=(x1,y1,x2,y2)，右下端点不包含。rgb 为原图 H×W×3，0..255。
    返回 sites[n,2,2] 的坐标格式为 [点对, 增/删, x/y]，features[n,2,14]。
    不可编辑时返回 None。这里整幅求距离，便于阅读。"""
    mask = np.asarray(mask, bool)
    prob = np.asarray(prob, np.float32)
    h, w = mask.shape
    area = int(mask.sum())
    x1, y1, x2, y2 = np.asarray(box, np.float32)
    if not 32 <= area < 1024 or x2 <= x1 or y2 <= y1:
        return None
    if prob.shape != mask.shape or rgb.shape != (h, w, 3):
        raise ValueError("输入网格不一致")
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("请提供原网格概率")
    y, x = np.ogrid[:h, :w]
    inside = (x >= x1) & (x < x2) & (y >= y1) & (y < y2)
    footprint = np.ones((3, 3), bool)

    def band(r):
        outer = binary_dilation(mask, footprint, iterations=r)
        inner = binary_erosion(mask, footprint, iterations=r)
        return outer & ~inner

    near, both = band(1), band(2) & inside
    pools = [np.flatnonzero(both & side) for side in (~mask, mask)]
    n = min(32, len(pools[0]), len(pools[1]))
    if not n:
        return None

    def take(ids):
        order = np.lexsort((ids, np.abs(prob.flat[ids] - 0.5)))
        ids = np.sort(ids[order[:n]])
        return np.column_stack((ids % w, ids // w))

    a, d = map(take, pools)
    ai, di = linear_sum_assignment(cdist(a, d, "sqeuclidean"))
    sites = np.stack((a[ai], d[di]), axis=1)
    lum = rgb.astype(np.float32) @ np.float32([.299, .587, .114]) / 255
    pad = np.pad(lum, 1, mode="edge")
    appearance = [lum, uniform_filter(lum, 3, mode="nearest"),
                  uniform_filter(lum, 5, mode="nearest"),
                  (pad[1:-1, 2:] - pad[1:-1, :-2]) * .5,
                  (pad[2:, 1:-1] - pad[:-2, 1:-1]) * .5]
    features = []
    for side in (0, 1):
        xx, yy = sites[:, side].T
        same = np.pad(mask, 1) == bool(side)
        distance = distance_transform_edt(same)[1:-1, 1:-1]
        cols = [prob[yy, xx], mask[yy, xx], np.where(near[yy, xx], 1, 2),
                distance[yy, xx], (xx - x1) / (x2 - x1), (yy - y1) / (y2 - y1),
                np.full(n, np.log2(area)), np.full(n, area / max(1, int(inside.sum()))),
                np.full(n, score)] + [m[yy, xx] for m in appearance]
        features.append(np.column_stack(cols))
    return sites, np.stack(features, axis=1).astype(np.float32)


def targets(sites, polygon):
    """只用于 FIT 监督。polygon 为已完成有效性核对、合并及匹配的标注几何。"""
    from shapely.geometry import box
    return np.array([[polygon.intersection(box(x, y, x+1, y+1)).area
                      for x, y in pair] for pair in sites], dtype=np.float32)


class ROH(nn.Module):
    """标量残差占据率头。输出 logit，推理时才转成占据率。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(28, 24), nn.ReLU(),
                                 nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, p):
        base = torch.logit(p.clamp(1e-4, 1-1e-4))
        delta = self.net(torch.cat([z, z], dim=-1)).squeeze(-1)
        return base + delta


def fit(features, truth, group_ids, seed=5217, steps=200):
    """features[N,2,14], truth[N,2], group_ids[N]。每行是一对端点。
    输入只能来自训练组。五折交叉拟合时须对每个训练折重新调用，本函数不自行分折。"""
    x = np.asarray(features, dtype=np.float32)
    q = np.asarray(truth, dtype=np.float32)
    labels = np.asarray(group_ids)
    if x.shape != (len(q), 2, 14) or q.shape != x.shape[:2] or labels.shape != (len(x),):
        raise ValueError("每个点对须对应两个标签和一个来源组")
    if not len(x) or not np.isfinite(x).all() or not np.all((q >= 0) & (q <= 1)):
        raise ValueError("数据为空或标签/特征无效")
    groups = [np.flatnonzero(labels == v) for v in np.unique(labels)]
    mean = np.mean([x[g].mean((0, 1), dtype=np.float64) for g in groups], axis=0)
    m2 = np.mean([np.square(x[g], dtype=np.float64).mean((0, 1)) for g in groups], axis=0)
    sd = np.sqrt(np.maximum(m2 - mean**2, 0))
    sd[sd < 1e-12] = 1.
    mean, sd = mean.astype(np.float32), sd.astype(np.float32)
    z = torch.from_numpy((x - mean) / sd)
    p, t = torch.from_numpy(x[..., 0]), torch.from_numpy(q)
    rng = np.random.default_rng(20261112 + seed - 5217)
    draws = rng.integers(len(groups), size=(steps, 64))
    torch.manual_seed(seed)
    model = ROH()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for row in draws:
        ix = [groups[g][rng.integers(len(groups[g]))] for g in row]
        logits = model(z[ix], p[ix])
        loss = F.binary_cross_entropy_with_logits(logits, t[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), mean, sd


def bounded(sites, q, fixed):
    """限距 L。n-k 个虚拟行和列强制恰选 k 条真实边，禁止虚对虚。"""
    k, n = len(fixed), len(sites)
    if not k:
        return fixed, fixed
    dist2 = cdist(sites[:, 0], sites[:, 1], "sqeuclidean")
    cap2 = dist2[fixed, fixed].max()
    cost = np.zeros((2*n-k, 2*n-k))
    gain = q[:, 0, None].astype(float) - q[None, :, 1].astype(float)
    cost[:n, :n] = np.where(dist2 <= cap2, -gain, np.inf)
    cost[n:, n:] = np.inf
    i, j = linear_sum_assignment(cost)
    ok = (i < n) & (j < n)
    assert ok.sum() == k
    return i[ok], j[ok]


def plans(sites, q, area):
    """sites 按最小总平方距离配好对，q[n,2] 为预测占据率。返回两侧的行索引。
    F 为距离优先，L 为限距重配，I_fix 与 F 同数，I_nat 独立决定交换数。"""
    q = np.asarray(q, np.float32)
    n = len(sites)
    if q.shape != (n, 2) or not np.all((q >= 0) & (q <= 1)):
        raise ValueError("占据率数组应为 n×2，数值在 [0,1] 内")
    K = min(8, area // 10, n) if 32 <= area < 1024 else 0
    gain = q[:, 0] - q[:, 1]
    order = np.argsort(-gain, kind="stable")
    fixed = order[gain[order] > 0][:K]
    k = len(fixed)
    a = np.argsort(-q[:, 0], kind="stable")
    d = np.argsort( q[:, 1], kind="stable")
    k_nat = min(K, np.count_nonzero(q[a, 0] > q[d, 1]))
    return {"F": (fixed, fixed), "L": bounded(sites, q, fixed),
            "I_fix": (a[:k], d[:k]), "I_nat": (a[:k_nat], d[:k_nat])}


def write(mask, sites, plan):
    a, d = plan
    add, drop = sites[a, 0], sites[d, 1]
    out = np.array(mask, dtype=bool, copy=True)
    out[add[:, 1], add[:, 0]] = True
    out[drop[:, 1], drop[:, 0]] = False
    assert len(a) == len(d) and out.sum() == mask.sum()
    assert np.count_nonzero(out != mask) == 2 * len(a)
    return out


@torch.inference_mode()
def refine(mask, prob, rgb, box, score, fitted, policy="I_nat"):
    """一次只处理一个实例。返回修正掩膜，不覆盖原框、分数或顺序。无须真值。"""
    item = candidates(mask, prob, rgb, box, score)
    if item is None:
        return mask.copy()
    sites, x = item
    model, mean, sd = fitted
    z = torch.from_numpy((x - mean) / sd)
    q = model(z, torch.from_numpy(x[..., 0])).sigmoid().numpy()
    choice = plans(sites, q, int(mask.sum()))[policy]
    return write(mask, sites, choice)


def example():
    # 10×4 矩形，手选 3 对合法位置演示策略。分数为教学设定，不来自模型。
    mask = np.zeros((8, 14), bool)
    mask[2:6, 2:12] = True
    sites = np.array([[[3, 1], [2, 2]], [[5, 1], [4, 2]], [[10, 1], [10, 2]]])
    q = np.float32([[.80, .50], [.25, .35], [.05, .10]])
    return mask, sites, q


def gain(q, pair):
    a, d = pair
    return float(q[a, 0].sum(dtype=float) - q[d, 1].sum(dtype=float))


def demo():
    strip = torch.tensor([[[0, 0, 1, 1, 0, 0, 0, 0]]], dtype=torch.uint8)
    for center in (False, True):
        print("centered =", center, "8 -> 5:", resize_labels(strip, (1, 5), center).flatten().tolist())
    mask, sites, q = example()
    for name, pair in plans(sites, q, int(mask.sum())).items():
        a, d = pair
        out = write(mask, sites, pair)
        print(name, "add", (a+1).tolist(), "drop", (d+1).tolist(),
              "gain %.3f" % gain(q, pair), "area", out.sum())
    print("ROH parameters", sum(p.numel() for p in ROH().parameters()))


def test():
    """独立穷举和端到端合成检查，不使用任何真实影像或实验权重。"""
    from shapely.geometry import box
    torch.set_num_threads(1)
    m, s, q = example()
    sols = plans(s, q, 40)
    assert np.allclose([gain(q, p) for p in sols.values()], [.30, .45, .70, .70])
    assert not any(len(p[0]) for p in plans(s, q, 31).values())
    assert not any(len(p[0]) for p in plans(s, q, 1024).values())
    assert not any(len(p[0]) for p in plans(s, np.zeros_like(q), 40).values())
    assert np.array_equal(write(m, s, (np.array([],int),)*2), m)
    assert sum(p.numel() for p in ROH().parameters()) == 1321
    rng = np.random.default_rng(710)
    for n in range(1, 6):
        for _ in range(20):
            a, d = rng.integers(0, 8, (2, n, 2))
            dist = cdist(a, d, "sqeuclidean")
            d = d[linear_sum_assignment(dist)[1]]
            dist = cdist(a, d, "sqeuclidean")
            pred = rng.random((n, 2), dtype=np.float32)
            rules = plans(np.stack([a, d], 1), pred, 40)
            ix = rules["F"][0]
            k = len(ix)
            assert len(rules["L"][0]) == len(rules["I_fix"][0]) == k
            if k == 0:
                continue
            r2 = dist[ix, ix].max()
            best, free = -np.inf, -np.inf
            for aa in combinations(range(n), k):
                for dd in permutations(range(n), k):
                    value = gain(pred, (list(aa), list(dd)))
                    free = max(free, value)
                    if np.max(dist[list(aa), list(dd)]) <= r2:
                        best = max(best, value)
            assert np.isclose(gain(pred, rules["L"]), best)
            assert np.isclose(gain(pred, rules["I_fix"]), free)
    rgb = rng.integers(0, 256, (*m.shape, 3), dtype=np.uint8)
    hard, prob = decode(torch.tensor(np.where(m, .8, -.8)), m.shape)
    assert np.array_equal(hard, m)
    args = (hard, prob, rgb, (0, 0, 14, 8), .91)
    sites, x = candidates(*args)
    labels = targets(sites, box(2, 1.6, 12, 5.6))
    assert x.shape == (len(sites), 2, 14)
    assert ((labels > 0) & (labels < 1)).any()
    p = torch.tensor(x[..., 0])
    assert torch.allclose(ROH()(torch.tensor(x), p).sigmoid(), p, atol=1e-6)
    fitted = fit(x, labels, np.arange(len(x)) % 3, steps=200)
    for rule in sols:
        out = refine(*args, fitted, policy=rule)
        assert out.sum() == hard.sum() and (out != hard).sum() <= 8
    print("PASS: quota, no-op, 100 random cases (brute force if k>0), "
          "14 features, 1321 parameters, 200 synthetic updates, four write policies.")


if __name__ == "__main__":
    test() if "--test" in sys.argv else demo()
