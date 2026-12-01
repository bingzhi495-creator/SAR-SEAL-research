"""Plot cross-domain alignment and false alarms at matched recall, using aggregate results only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
CREAM="#fcf8ef"
INK="#493c35"
GREEN="#52775f"
ORANGE="#b65d35"
GRAY="#8f8377"


def run():
    alignment=json.loads((HERE/"alignment.json").read_text())
    pool=json.loads((HERE/"result.json").read_text())["pooled"]["ne"]
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                         "svg.fonttype":"none","font.size":11,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#bdafa3","axes.titleweight":"bold"})
    fig,(left,right)=plt.subplots(1,2,figsize=(10.7,3.55),facecolor=CREAM,gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.105,right=.977,bottom=.22,top=.81,wspace=.38)
    for ax in (left,right):
        ax.set_facecolor(CREAM)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=7)
        ax.tick_params(axis="x",length=3)
    left.set_title("同位置的 SAR 和 RD 特征有多相似？",loc="left",fontsize=13.5,pad=13)
    left.axvline(0,color="#d7c9bb",lw=.9)
    dates=sorted(alignment)
    for n,(key,color,label,delta) in enumerate((("aligned",GREEN,"同一位置",.12),("wrong_same_swath",GRAY,"换成另一裁片",-.12))):
        for idx,date in enumerate(dates):
            a=alignment[date][key]
            y=2-idx+delta
            left.plot([a["q25"],a["q75"]],[y,y],c=color,lw=3,solid_capstyle="round",zorder=2)
            left.plot(a["median"],y,"o",ms=7,c=color,label=label if idx==0 else None,zorder=3)
            if key=="aligned":
                left.annotate(f'{a["median"]:.3f}',(a["median"],y),xytext=(2,7),textcoords="offset points",color=color,fontsize=9)
    left.set(yticks=[2,1,0],yticklabels=["7 月 24 日","8 月 24 日","9 月 10 日"],ylim=(-.35,2.62),xlim=(-.10,.86))
    left.set_xlabel("局部能量相关系数（点为中位数，线为中间 50%）",fontsize=10)
    left.legend(loc="upper right",fontsize=9,frameon=False,ncol=2,bbox_to_anchor=(1.02,1.035),columnspacing=.4,handletextpad=.2)
    right.set_title("同样找回 260 艘，要报错多少次？",loc="left",fontsize=13.5,pad=13)
    values=[pool["retrospective_single_threshold"][v]["first80"]["fp"] for v in ("slc","rd")]
    right.barh([1,0],values,color=[GREEN,ORANGE],height=.40)
    for i,v in enumerate(values):
        right.text(v+6,1-i,str(v),va="center",fontweight="bold",fontsize=13)
    budget=int(np.floor(pool["area_km2"]/1000))
    right.axvline(budget,color=INK,ls="--",lw=1.2)
    right.text(budget+6,1.50,f"面积预算  ≤ {budget} 个",fontsize=10,va="center")
    right.set(yticks=[1,0],yticklabels=["聚焦 SAR","同链 RD"],ylim=(-.47,1.74),xlim=(0,520))
    right.set_xlabel("基准误报数（同一搜索海面 6,706.78 km²）",fontsize=10)
    for ext in ("svg","png"):
        fig.savefig(HERE/("paired_domains."+ext),dpi=180,facecolor=CREAM)
    plt.close(fig)


if __name__=="__main__":
    run()
