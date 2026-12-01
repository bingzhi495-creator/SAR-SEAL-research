"""Show how weak sea-background supervision changes three separate public crop denominators."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent


def draw(font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family":[font_manager.FontProperties(fname=font).get_name(),"DejaVu Sans"],
        "svg.fonttype":"none","axes.unicode_minus":False,"svg.hashsalt":"sar-public-background-chart"})
    src=json.loads((HERE.parent/"native_rd_empty_training/results.json").read_bytes())["rows"]
    info=[src[k]["pooled"]["all"]["image_only"] for k in ("original","repeated_nonship","empty")]
    ink,muted,bg="#423B34","#615B54","#FBF8EF"
    fig=plt.figure(figsize=(9,3.7),facecolor=bg)
    fig.text(.045,.895,"把普通海面加入聚焦 SAR 训练，换成 RD 后会怎样？",fontsize=16.5,color=ink)
    fig.text(.045,.81,"三次历史航过　·　固定七月校准规则　·　图中每个数表示被模型判为有船的图幅",fontsize=10,color=muted)
    panels=(("有已知船的图","known_tp","known_positive","#3F7157"),("只有明确非船的图","known_fp","known_negative","#AC582D"),
            ("没有登记对象的海面","weak_empty_called","weak_empty","#AC582D"))
    for i,(title,key,den,color) in enumerate(panels):
        ax=fig.add_axes([.238+i*.25,.23,.192,.42],facecolor=bg)
        ax.set_title(title,color=ink,fontsize=11,loc="left",pad=12)
        ax.set_xlim(0,108);ax.set_ylim(2.52,-.55);ax.set_yticks([])
        ax.set_xticks([0,50,100],["0","50%","100%"])
        ax.tick_params(axis="x",length=2,labelsize=8,colors=muted)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#BFB6AA")
        ax.grid(axis="x",color="#E4DDD2",lw=.7);ax.set_axisbelow(True)
        for j,row in enumerate(info):
            val,n=row[key],row[den]
            rate=100*val/n
            ax.barh(j,rate,height=.36,color=color,alpha=1. if j==2 else .53)
            x=rate-2 if rate>=35 else rate+3
            ax.text(x,j,f"{val}/{n}",color=("white" if rate>=35 else ink),va="center",ha=("right" if rate>=35 else "left"),fontsize=9)
            if i==0:
                label=("原聚焦训练","重复已有非船图","加入未登记海面图")[j]
                ax.text(-.08,j,label,ha="right",va="center",fontsize=10,transform=ax.get_yaxis_transform(),color=ink)
    fig.text(.045,.072,"三次独立初始化的分数先取平均，再定阈。加入海面图后，三个单模型分别报出 8、7、174 张未登记海面。",fontsize=9,color=muted)
    fig.text(.045,.019,"无登记对象表示公开参考中没有记录；这些图的真实船舶数量未知。",fontsize=9,color=muted)
    fig.savefig(HERE/"training_comparison.svg",metadata={"Date":None})
    fig.savefig(HERE/"training_comparison.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font",type=Path,required=True)
    draw(parser.parse_args().font)
