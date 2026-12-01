"""Draw paired-feature and sea-search checks from anonymous aggregate reports."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent


def draw(font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"],
                         "svg.fonttype": "none", "svg.hashsalt": "opensar-range-features", "axes.unicode_minus": False})
    values = json.loads((HERE / "pair_check.json").read_bytes())["values"]
    scores = json.loads((HERE / "results.json").read_bytes())["pooled"]["full"]["models"]
    ink, grid, accent, other, bg = "#403932", "#DBD4C8", "#4A725E", "#AF623E", "#FBF8F0"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.9), facecolor=bg)
    fig.subplots_adjust(left=.083, bottom=.21, right=.96, top=.75, wspace=.34)
    for ax in (left, right):
        ax.set_facecolor(bg)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.grid(axis="y", color=grid, lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=9, colors=ink, length=0, pad=6)
    dates = ("20200724", "20200824", "20200910")
    for j,(key,label,color) in enumerate((("correct_mse","正确图、正确带",accent),
                                           ("wrong_chart_mse","同波束其他图",other),
                                           ("reflected_mse","同图反向带","#9B9388"))):
        series = [np.mean([r[d]["paired"]["date_swath_edge_removed"]["all"][key] for r in values.values()]) for d in dates]
        left.bar(np.arange(3)+(j-1)*.23, series, width=.21, color=color, label=label)
    left.set(xticks=np.arange(3), xticklabels=["7月24日\n64 图", "8月24日\n31 图", "9月10日\n59 图"], ylim=(0,.23))
    left.set_title("对应带的特征预测误差（越低越好）", fontsize=12, loc="left", color=ink, pad=9)
    left.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", columnspacing=1, handlelength=1.1)
    names = ["base", "paired", "wrong_chart", "paired_shuffled"]
    vals = [scores[k]["ranking"]["first_group_at_recall80"]["fp"] for k in names]
    right.bar(np.arange(4), vals, width=.54, color=["#877D70", accent, other, "#AD9A8C"])
    for i,v in enumerate(vals):
        right.text(i, v+9, str(v), ha="center", fontsize=10, color=ink)
    right.axhline(3, color=other, linestyle="--", lw=1.4)
    right.set(xticks=np.arange(4), xticklabels=["地面基线", "正确配对\n训练", "错图配对\n训练", "正确训练\n图内乱读"],
              ylim=(0,510), yticks=[0,100,200,300,400,500])
    right.set_title("同检 132 艘时的额外报警（预算 3 次）", fontsize=12, loc="left", color=ink, pad=9)
    fig.text(.055,.915,"SAR 与 RD 的距离带能对应，整海搜船还要看误报", fontsize=16, color=ink)
    fig.text(.055,.035,"左图已扣除每图均值和同日同子波束共有带样式，按三种子取平均。右图为八、九月历史开发海域，3,207.90 km²。",fontsize=9,color=ink)
    fig.savefig(HERE / "transfer_and_detection.svg", metadata={"Date":None}, facecolor=bg)
    fig.savefig(HERE / "transfer_and_detection.png", dpi=145, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path, help="Path to a CJK font")
    draw(parser.parse_args().font)
