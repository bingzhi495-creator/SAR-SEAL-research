"""Render two different measured tasks with editable text and aggregate numbers only."""
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "svg.fonttype":"none","axes.unicode_minus":False})


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def main():
    data = read("support_results.json")
    pixel = read("../raw_pair_retrieval/retrieval.json")
    sea = read("sea_results.json")["pooled"]["full_supported"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.4), gridspec_kw={"width_ratios":[1, 1]})
    fig.subplots_adjust(left=.08, right=.97, bottom=.17, top=.76, wspace=.32)
    paper, ink, green, orange, grey = "#fffcf5", "#3e3732", "#659287", "#c7793b", "#b2a599"
    fig.patch.set_facecolor(paper)
    for ax in axes:
        ax.set_facecolor(paper)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e9e4db", linewidth=.7)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color(grey)
        ax.tick_params(length=0, labelcolor=ink, pad=5)
    ax, bx = axes
    fig.suptitle("两种图能认出同一处海面，搜船仍有大量额外报警", x=.08, y=.96,
                 ha="left", color=ink, fontsize=20, weight="bold")
    ax.set_title("在同类聚焦 SAR 候选中找回 RD 对应窗", loc="left", fontsize=13, color=ink, pad=13)
    pos = np.arange(3)
    for off, date, name, col in [(-.15,"20200824","8 月 24 日",green),(.15,"20200910","9 月 10 日",orange)]:
        values = np.array([data[date][mode]["paired"]["top1_by_seed"] for mode in ("full","outside","center")])*100
        mean = values.mean(axis=1)
        ax.bar(pos+off, mean, width=.27, label=name, color=col)
        direct = [100*pixel[date][mode]["pixel_cosine"]["pooled"]["top1"] for mode in ("full","outside","center")]
        ax.scatter(pos+off, direct, s=43, facecolor=paper, edgecolor=ink, marker="D", zorder=5,
                   label="逐像元比较" if off<0 else None)
        ax.errorbar(pos+off, mean, yerr=[mean-values.min(1),values.max(1)-mean], fmt="none",
                    ecolor=ink, elinewidth=1, capsize=3)
        for x,y,raw in zip(pos+off,mean,direct):
            label_height = max(y+5.8, raw+3.8) if abs(raw-y)<9 else y+5.8
            ax.text(x,label_height,f"{y:.0f}%",ha="center",color=ink,fontsize=10)
    ax.set_xticks(pos, ["完整 640 m 窗","遮去中央 160 m","仅中央 160 m"])
    ax.set_ylabel("首选命中率（%）",color=ink)
    ax.set_ylim(0,104)
    ax.legend(frameon=False,fontsize=9,loc="upper center",ncol=3)
    bx.set_title("在 3,207.90 km² 海面搜船",loc="left",fontsize=13,color=ink,pad=13)
    arms = ("baseline","focused_only","paired","same_class_shuffle")
    labels = ("原检测器","仅聚焦标签","真配对","同类换配")
    for off, key, names, col in [(-.17,"locked","七月冻结门槛 · 找到 136 艘",green),
                                 (.17,"ranking","事后相同召回 · 找到 132 艘",grey)]:
        heights = [sea[arm][key]["cal_recall80" if key=="locked" else "first_group_at_recall80"]["fp"] for arm in arms]
        bp = bx.bar(np.arange(4)+off,heights,width=.32,color=col,label=names)
        bx.bar_label(bp,padding=2,color=ink,fontsize=9)
    bx.set_xticks(np.arange(4),labels)
    bx.set_ylim(0,850)
    bx.set_ylabel("额外报警（次）", color=ink)
    bx.legend(frameon=False,fontsize=9,loc="upper center",ncol=1)
    fig.text(.08,.055,"左图柱为三种子的均值和范围，菱形为无需训练的像元比较。右图以 165 个参考船事件为分母，海域预算为 3 次额外报警。",
             color=ink,fontsize=10)
    fig.savefig(HERE/"retrieval_and_detection.svg",facecolor=paper)
    fig.savefig(HERE/"retrieval_and_detection.png",dpi=144,facecolor=paper)
    plt.close(fig)


if __name__ == "__main__":
    main()
