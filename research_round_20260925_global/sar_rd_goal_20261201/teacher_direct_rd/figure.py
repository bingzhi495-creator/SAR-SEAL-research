"""Plot the frozen SAR detector's paired, acquisition-level operating points."""
import json
from math import ceil, floor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, PAPER, FOREST, RUST, GUIDE = "#40392f", "#fffaf1", "#527963", "#b45b31", "#8f806e"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "svg.fonttype": "none", "svg.hashsalt": "direct-rd-july", "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def main():
    records = [json.loads((HERE / f"score_{mode}.json").read_text(encoding="utf8"))
               for mode in ("focused", "raw", "rd")]
    ships, = {r["reference_roles"]["ship"] for r in records}
    area, = {r["original_water_km2"] for r in records}
    assert all(r["day"] == "20200724" and r["reference_centres_on_rd_support"]["ship"] == ships for r in records)
    hits, false = zip(*[(d["tp"], d["fp"]) for d in
                        (r["operating_points"]["author_vessel"]["original_domain"] for r in records)])
    fig = plt.figure(figsize=(9.6, 4.5), facecolor=PAPER)
    fig.text(.055,.88,"同一检测器看聚焦图和 RD，能找到多少船？",size=21,weight="bold")
    fig.text(.055,.796,f"2020 年 7 月 24 日　·　同一片 {area:,.0f} km² 海面　·　{ships} 艘参考船　·　权重和报警阈值固定",size=11)
    panels = [(.276,.345,hits,ships,ceil(.8*ships),FOREST,"找到的参考船（艘）","至少",[0,50,100,ships]),
              (.690,.254,false,31,floor(area/1000),RUST,"基准误报（次）","至多",[0,10,20,30])]
    labels = ["真实聚焦 SAR 图","同位置的双极化 RD","双极化 RD，校准亮度"]
    for i,(left,width,counts,edge,budget,color,title,direction,ticks) in enumerate(panels):
        ax = fig.add_axes((left,.250,width,.332),facecolor=PAPER)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#cbbba8")
        ax.set(xlim=(0,edge),ylim=(-.45,2.48),xticks=ticks,yticks=[])
        ax.tick_params(axis="x",length=3,labelsize=9,color=GUIDE)
        ax.axvspan(budget if i == 0 else 0, edge if i == 0 else budget,
                   facecolor="#e6ede0",edgecolor="none",zorder=0)
        ax.axvline(budget,color=GUIDE,lw=1,ls=(0,(3,3)),zorder=1)
        ax.barh([2,1,0],counts,height=.37,color=color,zorder=2)
        for y,n in zip((2,1,0),counts):
            ax.text(n+.017*edge,y,str(n),ha="left",va="center",weight="bold",size=12)
        ax.text(0,1.28,title,transform=ax.transAxes,size=14,weight="bold")
        ax.text(budget/edge,1.055,f"{direction} {budget}",transform=ax.transAxes,color=GUIDE,
                ha="center",size=10)
        if i == 0:
            for y,name in zip((2,1,0),labels):
                ax.text(-.06*edge,y,name,ha="right",va="center",size=11)
    fig.text(.055,.113,"浅绿色为本景的工程目标范围。亮度校准使用较早航过的数据。",size=10)
    fig.text(.055,.063,"基准误报包含明确非船、重复报船、未匹配报警；未匹配报警的实际身份仍待独立核验。",size=9,color=GUIDE)
    for ext in ("png","svg"):
        fig.savefig(HERE / ("operating_points."+ext),dpi=150,facecolor=PAPER,
                    metadata={"Date":None} if ext=="svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
