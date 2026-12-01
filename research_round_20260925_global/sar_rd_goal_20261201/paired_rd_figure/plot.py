"""Render aggregate historical benchmark counts from the published scoring tables."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "dense_polar_channels"
names = {f.name for f in font_manager.fontManager.ttflist}
font = next(name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei") if name in names)
plt.rcParams.update({"font.family": font, "font.size": 10, "svg.fonttype": "none", "axes.unicode_minus": False})


def read(name):
    return json.loads((TABLES / name).read_bytes())


def main():
    pooled = read("pooled.json")["searchable"]
    per_date = [read("scores_" + d + ".json")["models"] for d in ("20200824", "20200910")]
    models = ["vh_copy", "aligned"]
    colors = ["#a99683", "#4b7668"]
    labels = ["单通道 VH", "同位置 VH + VV"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"wspace": .33})
    fig.subplots_adjust(left=.08, right=.98, top=.76, bottom=.22)
    fig.patch.set_facecolor("#fffdf6")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               ncol=2, loc="upper center", bbox_to_anchor=(.5, .995), frameon=False)
    for ax in axes:
        ax.set_facecolor("#fffdf6")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#e7e0d6", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_ylabel("额外报告数")
    fixed = [pooled["models"][k]["locked"]["cal_recall80"] for k in models]
    ax = axes[0]
    bars = ax.bar([0, 1], [v["fp"] for v in fixed], color=colors, width=.53)
    ax.bar_label(bars, padding=3, fmt="%d")
    ax.set_xticks([0, 1], [f'{v["tp"]} / {pooled["ships"]} 艘' for v in fixed])
    ax.set_xlabel("冻结阈值下实际检出的参考船")
    ax.set_title("七月定阈值，八九月直接回放", loc="left")
    ax.set_ylim(0, 1450)
    budget = int(pooled["area_km2"] // 1000)
    ax.axhline(budget, color="#c96938", linewidth=1.6)
    ax.text(.50, .07, f"面积预算 {budget} 次", transform=ax.transAxes, color="#98512c", ha="center",
            bbox=dict(facecolor="#fffdf6", edgecolor="none", pad=2))
    ax = axes[1]
    x = np.arange(3)
    hit_counts = []
    for i, k in enumerate(models):
        groups = [v[k]["searchable"]["ranking"]["first_group_at_recall80"] for v in per_date]
        groups.append(pooled["models"][k]["ranking"]["first_group_at_recall80"])
        hit_counts.append([v["tp"] for v in groups])
        bars = ax.bar(x + (i - .5) * .34, [v["fp"] for v in groups], width=.32, color=colors[i])
        ax.bar_label(bars, padding=3, fmt="%d")
    assert hit_counts[0] == hit_counts[1]
    ax.set_xticks(x, [f"{name}\n检出 {n} 艘" for name, n in zip(("8 月", "9 月", "两日合计"), hit_counts[0])])
    ax.set_title("事后比较，分别达到 80% 召回", loc="left")
    ax.set_ylim(0, 505)
    fig.text(.5, .025, "右图的两日合计使用同一个跨日阈值。各日单独定阈值的结果不能直接相加。", ha="center", color="#655a50")
    for ext in ("svg", "png"):
        fig.savefig(HERE / ("paired_rd." + ext), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
