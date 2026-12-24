"""部署常量。两套校准系数分别取自原方案 plan.json 的 dual2 和 native。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    detector: str      # 选择通用检测器使用的缩放和旋转组合
    mask_turns: int    # 通用分割器使用多少个 90° 旋转视图
    cutoff: float      # 分割前的候选筛选阈值，0 表示关闭


ROUTES = {
    "graph":     Route("dual2", 4, 0.0),
    "half":      Route("dual2", 2, 0.0),
    "trim":      Route("dual2", 4, 0.07),
    "half_trim": Route("dual2", 2, 0.07),
    "single":    Route("dual2", 1, 0.07),
    "quick":     Route("native", 2, 0.07),
}
VARIANTS = (*ROUTES, "adaptive")
DETECTION = {
    "dual2": ((800, 1024, 1280, 640), 2),
    "native": ((800,), 4),
}
# 大船分支两次推理使用同一套专用权重，每组内部独立融合，再与通用结果竞争。
LARGE_SIDES = ((384, 512), (256, 320))
QUIET_THRESHOLD = 5.386937212944031
CALIBRATION = {
    "dual2": {
        "geometry": "plain",
        "calibration": (
            0.30298959095165046, 1.3395745587626633, -0.3135125246891412,
            0.6367958823478894, 0.0913474171499427, -0.077021913162497,
            0.026649733148848935,
        ),
    },
    "native": {
        "geometry": "plain",
        "calibration": (
            0.28206475114525137, 1.283088093630995, -0.30391198466598685,
            0.4496048688288646, 0.10446987795869998, -0.1189520927831989,
            0.02106778850432293,
        ),
    },
}
