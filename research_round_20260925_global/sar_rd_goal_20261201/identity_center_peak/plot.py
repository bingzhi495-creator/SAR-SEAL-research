"""Plot the two readings of an identical retrospective cohort."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
available = {f.name for f in font_manager.fontManager.ttflist}
font = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei") if f in available)
plt.rcParams.update({"font.family":font, "font.size":11, "svg.fonttype":"none", "axes.unicode_minus":False})


def main():
    result = json.loads((HERE / "results.json").read_bytes())
    dates = ("20200824", "20200910", "pooled")
    titles = ("8 月 24 日", "9 月 10 日", "两日合计")
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.1), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.25, wspace=.17)
    fig.patch.set_facecolor("#fffdf6")
    for ax, key, title in zip(axes, ("power", "all"), ("两路功率的分类器", "冻结卷积特征的分类器")):
        ax.set_facecolor("#fffdf6")
        ax.axhline(.5, color="#988e83", ls="--", lw=1)
        labels = []
        for i, (day, name) in enumerate(zip(dates, titles)):
            row = result[day]["full_supported"]["paired"]["all"]
            center, peak = [row[t]["models"][key]["auc"] for t in ("at_author_center", "at_detector_peak")]
            ax.plot([i-.13,i+.13],[center,peak],color="#ad9e8e",lw=1.4,zorder=1)
            for x,y,color,mark,desc,side in ((i-.13,center,"#a05f3b","s","标注中心","right"),
                                             (i+.13,peak,"#467567","o","检测峰值","left")):
                ax.scatter(x,y,s=52,marker=mark,color=color,zorder=2,label=desc if i==0 else None)
                ax.annotate(f"{y:.3f}",(x,y),xytext=(-2 if side=="right" else 2,8),
                            textcoords="offset points",ha=side,va="bottom",fontsize=8,color=color)
            n = row["at_author_center"]
            labels.append(f'{name}\n{n["ships"]} 船 / {n["nonships"]} 非船')
        ax.set_title(title,loc="left",pad=10)
        ax.set_xticks(range(3), labels, fontsize=9)
        ax.set_xlim(-.49,2.49)
        ax.set_ylim(.4,.8)
        ax.set_yticks([.4,.5,.6,.7,.8])
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.13)
    axes[0].set_ylabel("船得分高于非船的比例（AUROC）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.text(.5,.04,"每对标记对应同一组已匹配物体。虚线表示两类得分随机排序时的期望。",ha="center",fontsize=10,color="#6d6055")
    for ext in ("png","svg"):
        fig.savefig(HERE/("paired_positions."+ext),dpi=160,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    main()
