"""Plot aggregate, historical results directly from the registered score tables."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch


def make_figure():
    here = Path(__file__).resolve().parent
    source = here.parent / "focused_identity_full_sea" / "pooled_vh.json"
    results = json.loads(source.read_text(encoding="utf-8"))["full_supported"]
    known = results["complete_window_known_reference_comparison"]
    colors = {"ink": "#413B35", "cream": "#FFFCF5", "sand": "#D9CBAF",
              "green": "#69927C", "orange": "#CB8054", "grey": "#817C70"}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("Install a Chinese font listed in plot.py.")
    mpl.rcParams.update({"font.family": family, "font.size": 11, "text.color": colors["ink"],
                         "axes.unicode_minus": False, "axes.edgecolor": colors["sand"],
                         "axes.labelcolor": colors["ink"], "xtick.color": colors["grey"],
                         "ytick.color": colors["ink"], "svg.fonttype": "none"})
    fig = plt.figure(figsize=(10.8, 4.0), facecolor=colors["cream"])
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.22]})
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.255, top=0.72, wspace=0.66)
    fig.text(0.034, 0.925, "聚焦 SAR 上学到的船舶特征，搬到 RD 后表现如何？",
             fontsize=18, fontweight="bold")
    for ax in (left, right):
        ax.set_facecolor(colors["cream"])
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.grid(axis="x", color=colors["sand"], alpha=0.42, zorder=0, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.set_yticks([2, 1, 0], ["原模型", "真标签", "打乱标签"])
        ax.set_ylim(-0.52, 2.55)
    left.set_title("已知物体中，船能否排在非船前？", loc="left", fontsize=12.5, pad=12)
    for y, key, color in zip([2, 1, 0], ["baseline", "labelled", "permuted"],
                              [colors["grey"], colors["green"], colors["orange"]]):
        value = known["models"][key]["auroc"]
        left.scatter(value, y, c=color, s=76, zorder=4)
        left.text(value + 0.018, y, f"{value:.3f}", va="center", fontsize=10.5)
    left.axvline(0.5, linestyle=(0, (3, 3)), color=colors["grey"], linewidth=1)
    left.set_xlim(0.33, 0.81)
    left.set_xticks([0.4, 0.5, 0.6, 0.7])
    left.set_xlabel("AUROC（0.5 为随机排序，越高越好）", labelpad=7, fontsize=10)
    right.set_title("整片搜索找到相同船数，要多复核几次？", loc="left", fontsize=12.5, pad=12)
    groups = [("explicit_nonship", colors["orange"]), ("unmatched", colors["green"]),
              ("duplicate", colors["ink"])]
    seen = []
    for y, model in zip([2, 1, 0], ["baseline", "labelled_product", "permuted_product"]):
        entry = results["models"][model]["ranking"]["first_group_at_recall80"]
        offset = 0
        for role, color in groups:
            count = entry["breakdown"].get(role, 0)
            right.barh(y, count, left=offset, height=0.44, color=color)
            if count >= 30:
                right.text(offset + count / 2, y, str(count), ha="center",
                           va="center", color="white", fontsize=9.5, fontweight="bold")
            offset += count
        assert offset == entry["fp"]
        seen.append(entry["tp"])
        right.text(offset + 10, y, str(offset), va="center", fontweight="bold")
    assert len(set(seen)) == 1
    right.set_xlim(0, 590)
    right.set_xticks([0, 100, 200, 300, 400, 500])
    right.set_xlabel("基准额外报警次数（越少越好）", labelpad=7, fontsize=10)
    right.legend(handles=[Patch(color=color, label=label) for (_, color), label in
                          zip(groups, ["明确非船", "无匹配", "重复"])],
                 loc="upper left", bbox_to_anchor=(0, -0.37), ncol=3,
                 handlelength=1.0, columnspacing=1.25, frameon=False, fontsize=9, borderaxespad=0)
    fig.text(0.034, 0.035, f"左：完整窗内 {known['matched_ship']} 船、{known['explicit_nonship']} 非船。"
             f"右：{results['area_km2']:,.2f} km² 实测海面，各路均找到 {seen[0]}/{results['ships']} 艘。",
             color=colors["grey"], fontsize=9)
    for suffix in ["png", "svg"]:
        fig.savefig(here / f"identity_to_detection.{suffix}", dpi=175,
                    facecolor=fig.get_facecolor(), metadata={"Creator": "SAR–RD public research"})
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
