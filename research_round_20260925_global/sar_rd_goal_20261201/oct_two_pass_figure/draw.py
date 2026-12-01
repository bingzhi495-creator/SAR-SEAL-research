"""Plot the public, one-to-one RD reference counts from two historical passes."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
LABELS = ("仅聚焦对象训练", "加入弱海面训练", "局部强度对照")
COLORS = ("#74685F", "#B75C29", "#52765B")
PAPER = "#FCFAF5"
INK = "#302B26"
MUTED = "#655E55"
LINE = "#DAD4C8"


def read_summary(relative):
    return json.loads((STUDY / relative).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Pass:
    name: str
    area: float
    references: int
    observations: tuple


def row(hits, misses, unknown, alarms, total):
    assert all(isinstance(x, int) and x >= 0 for x in (hits, misses, unknown, alarms, total))
    assert hits + misses == total and hits + unknown == alarms
    return hits, alarms


def april():
    model = read_summary("source_sea_background/results.json")
    baseline = read_summary("denmark_rd_blind_search/results.json")
    exposure = read_summary("source_sea_background/blind.json")
    classical_exposure = read_summary("denmark_rd_blind_search/blind_search.json")
    assert model["true_whole_sea_precision"] is None and baseline["true_false_alarm_rate"] is None
    assert exposure["uses_danish_references"] is False and classical_exposure["uses_broadcast"] is False
    assert math.isclose(exposure["exposure_km2"], classical_exposure["combined_exposure_km2"], abs_tol=1e-6)
    n = model["unique_reference"]
    assert n == baseline["unique_evaluable_references"]
    rows = []
    for key in ("centered_rd", "sea_background_rd"):
        op = model["results"][key]["low_cap"]
        m = op["240"]
        rows.append(row(m["matched"], m["missed"], m["unassociated"], op["alarms"], n))
    op = baseline["outcomes"]["rd"]["one_per_100"]
    m = op["within_240m"]
    rows.append(row(m["reference_matches"], m["unmatched_evaluable_references"], m["unassociated_alerts"], op["alarms"], n))
    return Pass("4 月 3 日  ·  VH", exposure["exposure_km2"], n, tuple(rows))


def october():
    score = read_summary("october_reference_scoring/results.json")
    assert score["date"].replace("-", "") == "20241026"
    assert score["true_precision"] is None and score["true_false_alert_density"] is None
    n = score["cohort"]["unique_inside_actual"]
    rows = []
    for key in ("cnn_centered_rd_low", "cnn_sea_background_rd_low", "rd_capped"):
        op = score["methods"][key]
        m = op["within_240m"]
        rows.append(row(m["reference_matches"], m["unmatched_references"], m["unassociated_alerts"], op["alarms"], n))
    return Pass("10 月 26 日  ·  VV", score["searched_union_km2"], n, tuple(rows))


def chart(passes):
    for p in passes:
        cap = math.floor(p.area / 100)
        assert all(alarms <= cap for _, alarms in p.observations)
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        try:
            font_manager.findfont(font, fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise ValueError("A Simplified Chinese font is needed")
    plt.rcParams.update({"font.family": font, "svg.fonttype": "none", "svg.hashsalt": "oct-two-pass"})
    fig = plt.figure(figsize=(10.4, 4.8), facecolor=PAPER)
    fig.text(.045, .906, "固定报警密度上限下的民船参考命中", color=INK, fontsize=22, weight="bold")
    fig.text(.047, .829, "2024 年实测 RD　·　每 100 km² 最多 1 次报警　·　240 m 内一对一关联",
             color=MUTED, fontsize=12)
    for i, p in enumerate(passes):
        left = (.205, .625)[i]
        fig.text(left, .692, p.name, fontsize=14, weight="bold", color=INK)
        nums = {a for _, a in p.observations}
        budget = f"各 {nums.pop()} 次报警" if len(nums) == 1 else f"报警上限 {math.floor(p.area / 100)} 次"
        fig.text(left, .622, f"{p.area:,.2f} km²  |  {p.references} 个参考  |  {budget}", color=MUTED, fontsize=12)
        ax = fig.add_axes([left,.258,.232,.300], facecolor=PAPER)
        ax.set(xlim=(0,1), ylim=(-.5,2.5), yticks=[], xticks=[0,.5,1],
               xticklabels=["0%", "50%", "100%"])
        ax.tick_params(axis="x", labelsize=12, colors=MUTED, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, linewidth=.7)
        for j, (hits, alarms) in enumerate(p.observations):
            y = 2-j
            if i == 0:
                ax.text(-.11, y, LABELS[j], ha="right", va="center", fontsize=12, color=INK,
                        transform=ax.get_yaxis_transform(), clip_on=False)
            if p.references:
                fraction=hits / p.references
                if hits:
                    ax.barh(y, fraction, height=.28, color=COLORS[j], zorder=3)
                else:
                    ax.plot(0, y, "o", ms=4.3, mfc=PAPER, mec=COLORS[j], zorder=3, clip_on=False)
                measured=f"{hits}/{p.references}   {100*fraction:.1f}%"
            else:
                measured="无可评价参考"
            if len({a for _,a in p.observations}) != 1:
                measured+=f"　{alarms} 报警"
            ax.text(1.055, y, measured, ha="left", va="center", fontsize=12,
                    color=INK, transform=ax.get_yaxis_transform(), clip_on=False)
    fig.text(.047,.114,"分母为各日实际搜索海域内可评价的不同广播参考。两次观测的海域和极化均不同。",fontsize=12,color=MUTED)
    fig.text(.047,.052,"未关联报警的身份未知，业务查准率与真实虚警密度尚未评分。",fontsize=12,color=MUTED)
    width_inches=178/25.4
    factor=width_inches/10.4
    fig.canvas.draw()
    fig.set_size_inches(width_inches,4.8*factor)
    for item in fig.findobj(Text):
        item.set_fontsize(item.get_fontsize()*factor)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text():
            box=t.get_window_extent(renderer)
            assert box.x0>=0 and box.x1<=fig.bbox.width and box.y0>=0 and box.y1<=fig.bbox.height
    fig.savefig(HERE/"two_passes.svg", metadata={"Date":None})
    fig.savefig(HERE/"two_passes.png", dpi=360, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    chart((april(), october()))
