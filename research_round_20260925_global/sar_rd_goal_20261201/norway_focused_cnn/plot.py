"""Plot aggregate, historic per-reference visibility and geometric coverage controls."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
def read(f):return json.loads((HERE/f).read_bytes())
def main():
    visibility=read("signal_visibility.json")["by_signal_and_radius_m"]
    null=read("spatial_null_full.json")["methods"]
    matches=read("extended_reference.json")["matches"]
    available={f.name for f in font_manager.fontManager.ttflist}
    fonts=[n for n in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans CN","DejaVu Sans") if n in available]
    plt.rcParams.update({"font.family":fonts,
                         "axes.unicode_minus":False,"svg.fonttype":"none","font.size":11})
    cream="#fcfaf5"; brown="#403d36"; muted="#726e62"; green="#64836c"; orange="#ca7348"
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.6),facecolor=cream,gridspec_kw={"width_ratios":[1,1.12]})
    fig.subplots_adjust(left=.13,right=.975,bottom=.24,top=.78,wspace=.53)
    for ax in axes:
        ax.set_facecolor(cream)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bfb9aa")
        ax.tick_params(colors=brown,length=0,pad=5)
        ax.set_axisbelow(True)
    ax=axes[0]
    names=["聚焦 VH 局部对比","RD 局部对比","乱序 RD 局部对比"]
    keys=["focused_contrast","rd_contrast","shuffled_rd_contrast"]
    for y,(k,color) in enumerate(zip(keys,[green,orange,muted])):
        a,median,b=np.array(visibility[k]["240"]["min_median_max"])*100
        ax.plot([a,b],[y,y],color=color,lw=4,solid_capstyle="round")
        ax.plot(median,y,"o",color=color,markeredgecolor=cream,markeredgewidth=1.5,ms=11)
    ax.axvline(99,linestyle=":",color=muted,lw=1.1)
    ax.set(xlim=(-1,103),ylim=(2.6,-.6),yticks=[0,1,2],yticklabels=names,xticks=[0,25,50,75,100])
    ax.set_xlabel("相对均匀海面位置的百分位",color=brown,labelpad=8)
    ax.set_title("船位附近的回波有多突出？",loc="left",color=brown,fontweight="bold",pad=13)
    ax=axes[1]
    keys=["classical/focused_capped","true_rd/one_per_100","true_rd/one_per_20","true_rd/source_p50"]
    labels=["聚焦亮度 · 前 6","RD 模型 · 前 6","RD 模型 · 前 32","RD 模型 · 阈值 0.5"]
    for y,k in enumerate(keys):
        val=matches[k]["matches_by_radius_m"]["240"]
        bg=null[k]["coverage_by_radius_m"]["240"]["mean_uniform_references_covered"]
        ax.barh(y,val,height=.43,color=green if k.startswith("classical") else orange)
        ax.plot(bg,y,"D",color=brown,ms=5)
        ax.text(max(val,bg,.07)+.07,y+.02,f"{val}/4",va="center",color=brown,fontsize=10)
    ax.grid(axis="x",color="#e8e3d6",lw=.8)
    ax.set(xlim=(-.10,4.32),ylim=(3.7,-.7),yticks=range(4),yticklabels=labels,xticks=range(5))
    ax.set_xlabel("240 米内命中的历史航迹数",color=brown,labelpad=8)
    ax.set_title("同一次盲搜能找回几条航迹？",loc="left",color=brown,fontweight="bold",pad=13)
    fig.text(.13,.94,"挪威海域 · 同次卫星观测的 4 条历史航迹",fontsize=16,fontweight="bold",color=brown)
    fig.text(.13,.085,"左图取各位置 240 米内的最高分。线段为 4 条航迹的范围，圆点为中位数，虚线为第 99 百分位。",fontsize=9,color=muted)
    fig.text(.13,.033,"右图菱形表示随机放置 4 个同样可见的位置时，报警平均覆盖的个数。RD 阈值 0.5 发出 4,396 次报警。",fontsize=9,color=muted)
    for ext in ("svg","png"):
        fig.savefig(HERE/("norway_visibility."+ext),dpi=130,facecolor=cream)
    plt.close(fig)
if __name__=="__main__":main()
