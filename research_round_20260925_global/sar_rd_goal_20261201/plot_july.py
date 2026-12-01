"""Draw the two locked July operating points and their same-chart position controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def main(font):
    if font:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"svg.fonttype": "none", "axes.unicode_minus": False, "font.size": 11})
    scores = load("rolling_proposals/expanded/20200719/scores.json")["cases"]["ne"]["models"]["zero100"]
    positions = load("local_coverage/coverage.json")["20200706"]["stages"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    green, orange, grey = "#477664", "#BC682C", "#756B63"
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", alpha=.14)
    left.set_title("7 月 19 日　同一模型的两个阈值", loc="left")
    left.set(xlim=(0, 148), ylim=(.55, 18000), xlabel="在 146 艘参考船中找回的艘数", ylabel="基准误报数（对数刻度）")
    left.set_yscale("log")
    left.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    left.fill_between([117, 146], .55, 1, color=green, alpha=.24)
    left.vlines(117, .55, 1, color=green)
    left.annotate("目标   ≥117 艘\n且误报 ≤1 个", (129, .8), (118, 9), ha="center",
                  color=green, arrowprops=dict(arrowstyle="-", color=green))
    for key, label, color, tx, ty in (("best_budget","严格",grey,23,2.5), ("first80","宽松",orange,65,2700)):
        row = scores[key]["pooled"]
        left.scatter(row["tp"], row["fp"], color=color, s=55, zorder=3)
        left.annotate(f"{label}   {row['tp']} 艘 / {row['fp']:,} 个", (row["tp"], row["fp"]),
                      (tx, ty), color=color, arrowprops=dict(arrowstyle="-", color=color))
    right.set_title("7 月 6 日　200 米内有候选框的位置", loc="left")
    right.set(xlim=(0, 111), ylim=(-.6, 2.7), xlabel="覆盖比例（%）")
    right.set_yticks([2, 1, 0], ["初始候选", "标准输出", "严格阈值"])
    for y, key in ((2, "rpn"), (1, "standard"), (0, "strict_cut")):
        row = positions[key]["750"]
        for d, field, label, color in ((.13, "ship_coverage", "参考船位", green),
                                       (-.13, "mean_within_ship_offset_coverage", "旁移 750 米", grey)):
            v = 100 * row[field]
            right.barh(y+d, v, .18, color=color, label=label if y == 2 else None)
            right.text(v+1, y+d, f"{v:.1f}", fontsize=9, va="center", color=color)
    right.legend(frameon=False, ncol=2, fontsize=9, loc="upper center")
    for ext in ("svg", "png"):
        fig.savefig(ROOT / ("july_evaluation." + ext), dpi=155, facecolor="#fffdf8")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path)
    main(parser.parse_args().font)
