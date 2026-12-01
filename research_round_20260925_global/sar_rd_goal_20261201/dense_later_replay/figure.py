"""Draw the two-date operating-point comparison from aggregate counts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent
def main():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next(s for s in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if s in fonts)
    plt.rcParams.update({"font.family":font,"svg.fonttype":"none","axes.unicode_minus":False})
    data=json.loads((HERE/"pooled.json").read_text(encoding="utf8"))
    cream,ink,gray,green,orange="#fbf8ef","#443d36","#c5b9a8","#627e6a","#cb8650"
    fig,ax=plt.subplots(figsize=(8,3.35),facecolor=cream)
    fig.subplots_adjust(left=.23,right=.93,bottom=.27,top=.74)
    ax.set_facecolor(cream)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=gray,alpha=.27)
    for i,arm in enumerate(("source","position_rd","random_rd")):
        point=data["models"][arm+"__rd"]["ranking"]["first_group_at_recall80"]
        assert point["tp"]==132
        known=point["breakdown"]["explicit_nonship"]
        other=point["breakdown"]["unmatched"]
        assert known+other==point["fp"]
        for left,n,color,label in ((0,known,orange,"已标明确非船"),(known,other,gray,"无匹配参考")):
            ax.barh(i,n,left=left,height=.53,color=color,label=label if i==0 else None)
            ax.text(left+n/2,i,str(n),va="center",ha="center",fontsize=10,color=ink)
        ax.text(known+other+18,i,str(known+other),va="center",fontsize=10,weight="bold",color=ink)
    ax.axvline(data["integer_false_report_budget"],color=green,ls="--",lw=1.8,label="两日合计预算为 3 次")
    ax.set(yticks=[0,1,2],yticklabels=["仅聚焦图训练","聚焦预训练＋早日 RD","随机初值＋早日 RD"],xlim=(-8,1420),ylim=(2.55,-.5))
    ax.set_xlabel("基准额外报告数",color=ink)
    ax.tick_params(colors=ink)
    ax.tick_params(axis="y",length=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color(gray)
    ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    fig.text(.045,.88,"两次过境合计找到八成参考船时，多报了多少？",color=ink,weight="bold",fontsize=16)
    fig.text(.046,.79,"8 月 24 日和 9 月 10 日，共 3,207.90 km²。各路均为事后首次找到 132 / 165 艘时的整组计数。",color=ink,fontsize=9)
    ax.legend(loc="upper center",bbox_to_anchor=(.45,-.32),frameon=False,ncol=3,fontsize=9)
    for ext in ("svg","png"):
        fig.savefig(HERE/("error_at_recall."+ext),dpi=170,facecolor=cream)
    plt.close(fig)
if __name__=="__main__":
    main()

