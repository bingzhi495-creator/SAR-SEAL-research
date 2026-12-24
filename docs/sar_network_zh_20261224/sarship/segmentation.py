"""框提示双栅格分割和原图边界修正。

通用支路和大船支路各自实例化 Support("iso")，网络拓扑相同，权重独立。
只有通用支路继续用 Boundary("edge") 在原分辨率上修正双栅格。
张量维度一律按 [批量, 通道, 高, 宽] 书写。channels_last 只改变底层存储。
模块名和子层顺序沿用训练代码，保证能严格加载原有 state_dict。
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


def unit(n, m, k=3, stride=1):
    """分割支路基本单元。卷积后紧接 BN，卷积无需偏置。"""
    return nn.Sequential(
        nn.Conv2d(n, m, k, stride, k // 2, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


def resize(x, reference):
    """按跳连特征的实际高宽对齐，避免输入边长取整导致拼接差一格。"""
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class Axial(nn.Module):
    """逐位置、逐通道选择横向和纵向上下文，保留输入残差。"""

    def __init__(self, c):
        super().__init__()
        h = c // 2
        self.squeeze = unit(c, h, 1)
        self.a = nn.Conv2d(h, h, (1, 7), padding=(0, 3), groups=2, bias=False)
        self.b = nn.Conv2d(h, h, (7, 1), padding=(3, 0), groups=2, bias=False)
        self.select = nn.Conv2d(h, h, 1)
        self.out = nn.Sequential(
            nn.BatchNorm2d(h), nn.SiLU(), nn.Conv2d(h, c, 1, bias=False), nn.ChannelShuffle(2)
        )

    def forward(self, x):
        y = self.squeeze(x)
        # 插值权重越接近 1，越偏向 7×1 的纵向响应。此处无显式角度标注。
        z = torch.lerp(self.a(y), self.b(y), self.select(y).sigmoid())
        return x + self.out(z)


class Merge(nn.Module):
    """将深层语义与浅层细节分别投影到 m 通道，拼接后再融合。"""

    def __init__(self, n, skip, m, axis=False):
        super().__init__()
        self.side = unit(skip, m, 1)
        self.main = unit(n, m, 1)
        self.up = nn.Sequential(unit(m * 2, m), Axial(m) if axis else nn.Identity(), unit(m, m))

    def forward(self, x, skip):
        return self.up(torch.cat([resize(self.main(x), skip), self.side(skip)], 1))


class DualGrid(nn.Module):
    """用同一解码器预测面积栅格与整数顶点填充栅格。

    输入是 masks.features 生成的 5 通道 160×160 图块。输出 logits 的通道
    顺序固定为面积、顶点填充。质量向量首位预测存在性，随后 10 位对应
    掩膜 IoU 从 0.50 到 0.95 的 10 个阈值，输出均未经过 sigmoid。
    """

    def __init__(self, pretrained=None):
        super().__init__()
        # 从头训练时可传本地 torchvision ResNet-50 分类权重，先载入再删除分类层。
        # 加载完整的分割权重时留空即可，默认不联网下载。
        enc = resnet50(weights=None)
        if pretrained is not None:
            enc.load_state_dict(torch.load(pretrained, weights_only=True, map_location="cpu"))
        del enc.fc, enc.avgpool
        self.enc = enc
        self.raw = nn.Sequential(unit(8, 24), unit(24, 24))
        self.context = nn.Sequential(unit(24, 32, 3, 2), unit(32, 64, 1))
        self.seed = unit(2048, 256, 1)
        self.pre = unit(64, 64, 1)

        # 依次到达 10、20、40、80、160 各级空间分辨率。
        self.up = nn.ModuleList([
            Merge(256, 1024, 160),
            Merge(160, 512, 112, axis=True),
            Merge(112, 256, 80, axis=True),
            Merge(80, 64, 48),
            Merge(48, 24, 32),
        ])
        self.vertex = nn.Conv2d(32, 1, 1)
        self.cell = nn.Sequential(unit(36, 24), nn.Conv2d(24, 1, 1))
        self.quality = nn.Sequential(nn.Linear(256 + 80 + 32, 128), nn.SiLU(), nn.Linear(128, 11))

    def forward(self, x):
        # 灰度、软框隶属度、到水平与垂直方向框边的带符号距离、中心先验。
        g, p, dx, dy, center = x.split(1, 1)
        log_g = torch.log1p(7 * g) * .5
        high = log_g - F.avg_pool2d(log_g, 5, 1, 2, count_include_pad=False)
        inp = torch.cat((g, log_g, high, p, dx, dy, center, p * g), 1)
        raw = self.raw(inp.contiguous(memory_format=torch.channels_last))

        # 灰度复制到三个通道，再分别做 ImageNet 标准化。框提示经另一条
        # 路径参与编码，在 ResNet 首次降采样后与灰度响应相加。
        grey = torch.cat(((g - .485) / .229, (g - .456) / .224, (g - .406) / .225), 1)
        e = self.enc
        stem = e.relu(e.bn1(e.conv1(grey.contiguous(memory_format=torch.channels_last))))
        stem = stem + self.context(raw)
        a = e.layer1(e.maxpool(stem))  # 256 × 40 × 40
        b = e.layer2(a)                 # 512 × 20 × 20
        c = e.layer3(b)                 # 1024 × 10 × 10
        d = self.seed(e.layer4(c))      # 256 × 5 × 5

        y = self.up[0](d, c)
        y = self.up[1](y, b)
        mid = self.up[2](y, a)
        y = self.up[3](mid, self.pre(stem))
        y = self.up[4](y, raw)

        # 顶点场描述取整顶点填充后的内部区域。其 3×3 邻域均值、最小值、
        # 最大值与原概率一起，作为面积分支的附加 4 个输入通道。
        v = self.vertex(y)
        prob = v.sigmoid()
        smooth = F.avg_pool2d(prob, 3, 1, 1)
        lo = -F.max_pool2d(-prob, 3, 1, 1)
        hi = F.max_pool2d(prob, 3, 1, 1)
        area = self.cell(torch.cat((y, prob, smooth, lo, hi), 1))

        # 质量读出结合深层全局特征、中间层特征和加权细节。4p(1-p) 在
        # 0.5 取最大值，强调模糊区域。detach 仅阻断通过权重的反向路径。
        weight = (.1 + p + 4 * prob * (1 - prob)).detach()
        fine = (y.float() * weight).mean((2, 3)) / weight.mean((2, 3))
        q = self.quality(torch.cat((d.float().mean((2, 3)), mid.float().mean((2, 3)), fine), 1))
        return torch.cat((area, v), 1).float(), q.float()


class Support(DualGrid):
    """在双栅格输出上叠加多尺度线邻域修正，保留原有质量读出。

    当前模型使用 iso，先对四个方向求平均再广播。axis 是保留方向差异的
    对照结构。两者的可训练层形状相同，复现实验时必须匹配各自权重。
    """

    def __init__(self, variant="iso", init=None):
        super().__init__(init)
        if variant not in ("iso", "axis"):
            raise ValueError("支持的分支为 iso 和 axis")
        self.variant = variant

        # 步长 1、2 分别对应 5×5、9×9 卷积核。每条直线等权采样 5 点。
        # 按组排列后，3 个输入通道各拥有相同的 4 个固定核。
        directions = []
        for step in (1, 2):
            kernel = torch.zeros(4, 1, 4 * step + 1, 4 * step + 1)
            for j, (x, y) in enumerate(((1, 0), (0, 1), (1, 1), (1, -1))):
                for d in (-2, -1, 0, 1, 2):
                    kernel[j, 0, 2 * step + y * d * step, 2 * step + x * d * step] = .2
            directions.append(kernel.repeat(3, 1, 1, 1))
        self.register_buffer("near", directions[0])
        self.register_buffer("far", directions[1])
        self.project = nn.Sequential(unit(30, 40, 1), unit(40, 32), nn.ChannelShuffle(2), unit(32, 32))
        self.mask = nn.Sequential(unit(38, 24), nn.Conv2d(24, 2, 1))
        # 让初始残差为 0，此时两张图与底层双栅格输出完全一致。
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.zeros_(self.mask[-1].bias)

    def forward(self, x):
        y, q = super().forward(x)
        g = x[:, :1]
        log_g = torch.log1p(8 * g) * .5
        p = y.sigmoid()
        z = F.avg_pool2d(torch.cat((log_g, p), 1), 2)

        def lines(kernel):
            out = F.conv2d(z, kernel, padding=kernel.size(-1) // 2, groups=3)
            a = out.reshape(len(x), 3, 4, *z.shape[-2:]).float()
            if self.variant == "iso":
                a = a.mean(2, keepdim=True).expand_as(a)
            return (a - z[:, :, None]).flatten(1, 2)

        # 3 个基础通道 + 两组各 12 个线响应残差 + 3 个框提示通道。
        structural = torch.cat([z, lines(self.near), lines(self.far), F.avg_pool2d(x[:, 1:4], 2)], 1)
        f = self.project(structural.contiguous(memory_format=torch.channels_last))
        high = log_g - F.avg_pool2d(log_g, 5, 1, 2, count_include_pad=False)
        full = F.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)
        residual = self.mask(torch.cat((full, g, high, p, 4 * p * (1 - p)), 1))
        return y + residual.float(), q


# 原图边界分支始终使用 128×128 窗口，坐标以原图整像素为单位。
SIZE = 128


def differences():
    """水平、垂直、两条对角线，分别取半径 1 和 2 的对称差分。"""
    kernels = torch.zeros(8, 1, 5, 5)
    for i, (dx, dy) in enumerate(((1, 0), (0, 1), (1, 1), (1, -1))):
        for j, radius in enumerate((1, 2)):
            w = 1 / math.hypot(dx, dy)  # 对角线采样间距更长
            kernel = kernels[4 * j + i, 0]
            kernel[2 + radius * dy, 2 + radius * dx] = w
            kernel[2 - radius * dy, 2 - radius * dx] = -w
    return kernels


def conv(cin, cout, kernel=1, groups=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=dilation * (kernel // 2),
                  groups=groups, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


class CrossScale(nn.Module):
    """一半通道走普通卷积，另一半走膨胀卷积，交错通道后做残差融合。"""

    def __init__(self, width):
        super().__init__()
        h = width // 2
        self.near = conv(h, h, 3, 4)
        self.far = conv(h, h, 3, 4, 2)
        self.exchange = nn.Sequential(nn.ChannelShuffle(2), conv(width, width))

    def forward(self, x):
        a, b = x.chunk(2, 1)
        return x + self.exchange(torch.cat((self.near(a), self.far(b)), 1))


class Boundary(nn.Module):
    """用灰度与粗掩膜的差分对应关系，在原像素网格上估计位移和残差。

    输入 image 为 [B,1,128,128]、planes 为 [B,3,128,128]，取值均在 [0,1]。
    输出 [B,2,128,128] 是修正后的面积、顶点填充 logits。
    """

    def __init__(self, variant="edge"):
        super().__init__()
        if variant not in ("base", "edge"):
            raise ValueError("支持的边界分支为 base 和 edge")
        self.variant = variant
        self.register_buffer("filters", differences())
        axis = (torch.arange(SIZE, dtype=torch.float32) + .5) * 2 / SIZE - 1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        # 坐标由窗口大小确定，可在构造时重建，无需写入 state_dict。
        self.register_buffer("grid", torch.stack((x, y), -1)[None], persistent=False)
        self.entry = nn.Sequential(conv(24, 32, 3), CrossScale(32))
        self.context = nn.Sequential(
            nn.PixelUnshuffle(2), conv(128, 64), CrossScale(64), CrossScale(64),
            conv(64, 128), nn.PixelShuffle(2),
        )
        self.decode = nn.Sequential(conv(64, 32, 3), CrossScale(32), nn.Conv2d(32, 4, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def features(self, image, planes):
        # a 是半像素校正的面积场。m 是零偏移面积场，v 是零偏移顶点填充场。
        a, m, v = planes.split(1, 1)
        z = torch.log1p(8 * image) / math.log(9.)
        local = F.avg_pool2d(z, 7, 1, 3, count_include_pad=False)
        # 临时按批次维拼接，使灰度和平均掩膜共用同一组固定差分核。
        intensity = torch.cat([z, .5 * (m + v)], 0)
        response = F.conv2d(F.pad(intensity, (2, 2, 2, 2), mode="replicate"), self.filters)
        img, mask = response.float().abs().chunk(2, 0)

        def axes(t):
            return t.reshape(len(t), 2, 4, SIZE, SIZE)

        i, q = axes(img), axes(mask)
        i0, q0 = i.mean(2), q.mean(2)
        # edge 逐方向相乘。base 仅把灰度差分换成方向均值，保持通道数一致。
        energy = i if self.variant == "edge" else i0.unsqueeze(2).expand_as(i)
        aligned = (energy * q).flatten(1, 2)
        return torch.cat([
            image, z, local, z - local, a, m, v, m - a, v - m, (v - m).abs(),
            4 * a * (1 - a), 4 * v * (1 - v), i0, q0, aligned,
        ], 1)

    def resample(self, anchor, shifts):
        # 两张概率图分别估算法向。分母中的 0.04 抑制平坦区域的位移。
        flat = anchor.reshape(-1, 1, SIZE, SIZE)
        pad = F.pad(flat, (1, 1, 1, 1), mode="replicate")
        dx = pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]
        dy = pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]
        length = torch.rsqrt(dx.square() + dy.square() + .04)
        # tanh 将法向移动限制在 1.35 像素以内，2/SIZE 换算为归一化坐标。
        scale = (1.35 * 2 / SIZE) * shifts.reshape_as(flat).tanh() * length
        offsets = torch.cat([dx * scale, dy * scale], 1).permute(0, 2, 3, 1)
        logits = torch.logit(flat.clamp(.002, .998))
        shifted = F.grid_sample(logits, self.grid + offsets, mode="bilinear",
                                padding_mode="border", align_corners=False)
        return shifted.reshape_as(anchor)

    def forward(self, image, planes):
        x = self.features(image, planes).contiguous(memory_format=torch.channels_last)
        here = self.entry(x)
        coarse = self.context(here)
        raw = self.decode(torch.cat((here, coarse), 1)).float()
        displacement, residual = raw.chunk(2, 1)
        # 位移和双线性重采样固定用 FP32，避免 BF16 的坐标量化损失。
        with torch.autocast(device_type=image.device.type, enabled=False):
            moved = self.resample(planes[:, (0, 2)].float(), displacement)
        return moved + residual
