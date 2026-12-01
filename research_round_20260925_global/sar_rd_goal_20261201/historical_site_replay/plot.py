"""Plot only registered aggregate ship and alert counts at the single frozen threshold."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import NullLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent


def main(font):
    if font:
        fm.fontManager.addfont(font)
        family = fm.FontProperties(fname=font).get_name()
    else:
        family = "Noto Sans CJK SC"
    plt.rcParams.update({"font.family": [family, "DejaVu Sans"], "svg.fonttype": "none",
                         "axes.unicode_minus": False, "svg.hashsalt": "sar-rd-historical-public"})
    raw = json.loads((HERE / "joint.json").read_text(encoding="utf-8"))["pooled"]
    scope = json.loads((HERE / "replay.json").read_text(encoding="utf-8"))["pooled"]["full_supported"]
    n, area = scope["ships"], scope["area_km2"]
    target, budget = (4*n + 4)//5, int(area//1000)
    assert (n, target, budget) == (165, 132, 3)
    series = (("original", "只用当前 RD"), ("two_label_dates", "查早期非船名录"),
              ("repeat_in_images", "查两期历史影像"), ("two_labels_or_one_supported_by_images", "结合名录和影像"))
    ink, muted, green, orange, bg = "#453D36", "#6B635C", "#46735A", "#B55225", "#FCF9F1"
    fig = plt.figure(figsize=(9, 3.75), facecolor=bg)
    fig.text(.035, .90, "两次历史航过中，哪些船留下了，又多报了多少？", color=ink, fontsize=17)
    fig.text(.035, .815, "2020年8月24日、9月10日　·　共165艘参考船　·　3,207.90 km² 有效海面", fontsize=10, color=muted)
    ax = fig.add_axes([.235, .22, .27, .45], facecolor=bg)
    ay = fig.add_axes([.596, .22, .35, .45], facecolor=bg)
    for axis, title in [(ax, "检出参考船（艘）"), (ay, "基准额外报警（次，对数刻度）")]:
        axis.set_title(title, fontsize=12, color=ink, pad=12, loc="left")
        axis.set_ylim(3.5, -.5)
        axis.set_yticks([])
        axis.spines[["left", "right", "top"]].set_visible(False)
        axis.spines["bottom"].set_color("#CEC4B8")
        axis.tick_params(axis="x", colors=muted, labelsize=9, length=3)
        axis.grid(axis="x", color="#E7E1D6", linewidth=.7)
        axis.set_axisbelow(True)
    ax.set_xlim(111, 150)
    ax.set_xticks([115, 125, 135, 145])
    ay.set_xscale("log")
    ay.set_xlim(1, 1300)
    ay.set_xticks([1, 10, 100, 1000])
    ay.xaxis.set_major_formatter(ScalarFormatter())
    ay.xaxis.set_minor_locator(NullLocator())
    for axis, threshold, note, col in [(ax,target,"至少132艘",green),(ay,budget,"最多3次",orange)]:
        axis.axvline(threshold, color=col, linestyle=(0,(3,2)), linewidth=1.4)
        axis.text(threshold, -.25, note, transform=axis.get_xaxis_transform(), ha="center", color=col, fontsize=10)
    for i, (name, label) in enumerate(series):
        row = raw[name]
        extra = sum(row.get(k, 0) for k in ("explicit_nonship", "unmatched", "duplicate"))
        ax.text(-.06, i, label, ha="right", va="center", transform=ax.get_yaxis_transform(), fontsize=11, color=ink)
        for axis, value, col in [(ax, row["tp"], green), (ay, extra, orange)]:
            axis.plot(value, i, "o", color=col, ms=7)
            axis.annotate(str(value), (value, i), (7, 0), textcoords="offset points", va="center", fontsize=10, color=ink)
    fig.text(.035, .023, "四行沿用同一冻结阈值。额外报警含明确非船、无匹配及重复报告。影像与名录的组合属于回顾性比较。", color=muted, fontsize=9)
    fig.savefig(HERE / "comparison.svg", metadata={"Date": None})
    fig.savefig(HERE / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", type=Path)
    main(p.parse_args().font)
