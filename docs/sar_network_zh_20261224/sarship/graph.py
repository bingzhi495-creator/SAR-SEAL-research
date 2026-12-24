"""可选的 CUDA Graph 缓存。只复用执行路径和缓冲区，每张图片都会重新计算。"""
import torch
from torch import nn


class Captured:
    def __init__(self, x, op, pool):
        # 图捕获要求后续重放时仍使用同一个显存地址。保持输入和输出张量存活。
        self.input = torch.empty_like(x)
        self.input.copy_(x)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                op(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.output = op(self.input)

    def replay(self, x):
        self.input.copy_(x)
        self.graph.replay()
        return self.output


class GraphCache:
    """单设备、单流、串行使用。一次重放的结果要在下一次重放之前消费完。"""

    def __init__(self):
        self.pool = torch.cuda.graph_pool_handle()
        self.cache = {}

    def __call__(self, key, x, op):
        key = (key, x.device, x.dtype, tuple(x.shape), tuple(x.stride()))
        if key not in self.cache:
            self.cache[key] = Captured(x, op, self.pool)
        return self.cache[key].replay(x)


class MaskRunner(nn.Module):
    """通用分割的批量随候选数变化。仅缓存常见批量，以限制显存开销。"""

    def __init__(self, net, run):
        super().__init__()
        self.net = net
        self.run = run
        self.eval()

    def apply_head(self, x):
        # 捕获时禁用自动混合精度的参数缓存，保证权重转换和原路径一致。
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda, cache_enabled=False):
            return self.net(x)

    def forward(self, x):
        if self.run is None or len(x) not in (1, 2, 4, 8, 16, 32, 64):
            return self.apply_head(x)
        return self.run(("mask", id(self.net)), x, self.apply_head)
