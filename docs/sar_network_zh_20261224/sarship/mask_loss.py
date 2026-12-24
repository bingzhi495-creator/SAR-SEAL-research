"""训练时使用的双栅格损失、长船补全损失和原图边界损失。

通用分割与大船分割分别训练，前者用 mask_loss，后者以通用权重为初值
并指定 hull=True。边界网络单独使用 boundary_loss。这些损失都接收
未经 sigmoid 的预测，建议在混合精度前向完成之后用 FP32 计算。
"""

import torch
from torch.nn import functional as F


def auxiliary(logits, target, occ):
    """长船补全约束。两个栅格分别计算，最后只对正样本取均值。"""
    p = logits.float().sigmoid()
    t = target.float()
    dims = (-2, -1)
    inter = (p * t).sum(dims)
    miss = ((1 - p) * t).sum(dims)
    spill = (p * (1 - t)).sum(dims)
    # Tversky 对漏分配以较高权重，对向外多分仍保留惩罚。
    asym = 1 - (inter + 1) / (inter + .72 * miss + .28 * spill + 1)

    # 分别沿行、列取最大值得到投影。沿两个方向比较预测与标注的覆盖，
    # 即使船体斜置也保留对两端缺失的约束，不需要单独标注艏艉位置。
    axes = 0.
    for dim in dims:
        u, v = p.amax(dim), t.amax(dim)
        axes = axes + ((v - u).relu() + .42 * (u - v).relu()).sum(-1) / (v.sum(-1) + 2)
    loss = (.64 * asym + .075 * axes).mean(1)
    return (loss * occ).sum() / occ.sum().clamp_min(1.)


def mask_loss(logit, q, t, occ, *, hull=False):
    """返回标量训练损失和不参与反传的平均面积 IoU。

    logit 和 t 均为 [B,2,160,160]，分别表示双栅格输出与 [0,1] 浮点标签，
    第 0 通道是 COCO 面积掩膜，第 1 通道是多边形顶点取整后的填充图。
    q 为 [B,11] 质量输出。occ 为 [B] 的浮点标志，前景 1、背景 0。
    训练采样应确保每批至少一个正例。hull=True 时启用长船附加损失。
    """
    dims = (-1, -2)
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction="none")
    p = logit.sigmoid()
    dice = 1 - (2 * (p * t).sum(dims) + 1) / (p.sum(dims) + t.sum(dims) + 1)
    # 最大池化加上负值的最大池化等价于局部最大值减去最小值。
    # 边缘带为空时分母至少为 1，纯背景样本仍有逐像素 BCE 约束。
    band = F.max_pool2d(t, 5, 1, 2) + F.max_pool2d(-t, 5, 1, 2)
    contour = (bce * band).sum(dims) / band.sum(dims).clamp_min(1)
    spatial = 4 * bce.mean(dims) + dice * occ[:, None] + .42 * contour

    with torch.no_grad():
        # 质量标签来自当前预测的面积 IoU。在十个阈值附近以 0.038 的
        # 尺度平滑阶跃，质量目标本身不参与反向传播。
        hit = p[:, 0] > .5
        truth = t[:, 0] > .5
        iou = (hit & truth).sum(dims) / (hit | truth).sum(dims).clamp_min(1)
        cuts = torch.linspace(.5, .95, 10, device=t.device)
        quality = ((iou[:, None] - cuts) / .038).sigmoid() * occ[:, None]
    qloss = F.binary_cross_entropy_with_logits(q[:, 1:], quality)
    presence = F.binary_cross_entropy_with_logits(q[:, 0], occ)
    value = (.58 * spatial[:, 0] + .42 * spatial[:, 1]).mean() + .12 * qloss + .12 * presence
    if hull:
        value = value + auxiliary(logit, t, occ)
    return value, iou.sum() / occ.sum().clamp_min(1)


def boundary_loss(logits, truth):
    """原图边界监督。输入均为 [B,2,128,128]，truth 为两张浮点二值标签。"""
    prob = logits.sigmoid()
    dims = (-2, -1)
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    band = F.max_pool2d(truth, 5, 1, 2) + F.max_pool2d(-truth, 5, 1, 2)
    region = 1 - (2 * (prob * truth).sum(dims) + 1) / ((prob + truth).sum(dims) + 1)
    focused = (bce * band).sum(dims) / band.sum(dims).clamp_min(1)

    def mass(t):
        # 仅在窗口内部做相邻差分，避免在裁剪边界凭空产生轮廓。
        dx = (t[..., 1:] - t[..., :-1]).abs().flatten(2)
        dy = (t[..., 1:, :] - t[..., :-1, :]).abs().flatten(2)
        return torch.cat((dx, dy), -1)

    # 二值标签差分的绝对值为 0 或 1，开方后保持不变。归一化后的
    # 水平与垂直边缘质量用带数值稳定项的 Hellinger 平方距离比较。
    wanted, given = mass(truth), mass(prob)
    total = wanted.sum(-1)
    norm = ((given.sum(-1) + 1e-4) * total.clamp_min(1)).sqrt()
    overlap = (wanted * (given + 1e-7).sqrt()).sum(-1) / norm
    distance = torch.where(total > 0, 1 - overlap.clamp(max=1), 0.)
    return (region + 5 * bce.mean(dims) + .60 * focused + .32 * distance).mean()
