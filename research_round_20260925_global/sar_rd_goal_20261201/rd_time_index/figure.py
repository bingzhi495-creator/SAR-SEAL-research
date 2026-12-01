"""Draw the coordinate example and plot held-out static-land correlations from public summaries."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parent
CREAM, INK, FAINT, GREEN, ORANGE = "#fffaf0", "#41382f", "#c8b9a6", "#537663", "#bd5b26"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Source Han Sans CN", "Noto Sans CJK SC", "DejaVu Sans"],
    "svg.fonttype": "none", "axes.unicode_minus": True, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": FAINT, "svg.hashsalt": "rd-time-study",
})


def grid(ax, x, y, width, height, cell, color):
    for row in range(4):
        for col in range(4):
            marked = (col, row) == cell
            tile = Rectangle((x + col * width / 4, y + row * height / 4), width / 4, height / 4,
                             linewidth=.7, edgecolor=FAINT, facecolor=color if marked else CREAM)
            ax.add_patch(tile)


def main():
    fig = plt.figure(figsize=(11.6, 5.0), facecolor=CREAM)
    fig.text(.055, .925, "RD 和聚焦 SAR 怎样对到同一块地面", size=21, weight="bold")
    fig.text(.055, .846, "同一次历史观测，沿时间比较一串频谱。", size=11.5)
    left = fig.add_axes([.055, .19, .47, .56], facecolor=CREAM)
    left.set(xlim=(0, 1), ylim=(0, 1)); left.axis("off")
    left.text(0, .955, "同一处静止地物在各窗口中的响应", size=12, weight="bold")
    for i, (x, cell) in enumerate(zip([.015, .247, .479], [(2, 2), (2, 1), (1, 0)])):
        grid(left, x, .47, .17, .24, cell, ORANGE)
        left.text(x + .085, .76, f"时刻 {i + 1}", ha="center", size=10)
    left.text(.33, .36, "各小格代表斜距和多普勒的组合", ha="center", size=9.5)
    left.add_patch(FancyArrowPatch((.655, .59), (.753, .59), arrowstyle="-|>", mutation_scale=14,
                                   linewidth=1.2, color=INK))
    grid(left, .77, .47, .19, .24, (1, 2), GREEN)
    left.text(.865, .76, "地面网格", ha="center", size=10)
    left.text(.865, .36, "同一位置", ha="center", size=9.5)
    left.text(0, .12, "橙色格的位置随观测几何变化。按每窗的时刻和几何，\n可以把这些响应汇总到绿色地面格。格点位置为示意。", size=10, linespacing=1.6)
    fig.text(.585, .724, "真实陆地与聚焦图的空间相关", size=12, weight="bold")
    ax = fig.add_axes([.654, .29, .277, .375], facecolor=CREAM)
    methods = ["ordered", "reversed", "full_native"]
    positions = [2, 1, 0]
    ax.set(xlim=(-.155, .47), ylim=(-.5, 2.58), yticks=positions,
           yticklabels=["85 窗按时序", "85 窗倒序", "整段仅一张"])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7, labelsize=9)
    ax.set_xticks([-.1, 0, .1, .2, .3, .4])
    ax.tick_params(axis="x", labelsize=8)
    ax.axvline(0, color=FAINT, lw=.9)
    for group, delta, color, name, marker in [(1, .13, ORANGE, "第一段", "o"), (4, -.13, GREEN, "第二段", "s")]:
        payload = json.loads((ROOT / f"result_{group}_120.json").read_text(encoding="utf-8"))
        scores = [payload["partitions"]["held_out"][key]["r"] for key in methods]
        ax.scatter(scores, [y + delta for y in positions], marker=marker, color=color, s=28, zorder=3, label=name)
        for score, y in zip(scores, positions):
            ax.text(score + .012, y + delta, f"{score:.3f}", color=color, ha="left", va="center", size=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.05, .74), frameon=False, fontsize=8.5, handlelength=.9,
              handletextpad=.4, borderaxespad=0)
    fig.text(.79, .19, "空间相关系数 r", ha="center", size=10)
    fig.text(.055, .074, "右图取丹麦同次过境两段回波，比较留出陆地区域，地面网格约 120 m。这组数值衡量静止地物的空间对应。", size=10)
    for suffix in ["svg", "png"]:
        fig.savefig(ROOT / f"time_and_ground.{suffix}", dpi=155, facecolor=fig.get_facecolor(),
                    metadata={"Date": None} if suffix == "svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
