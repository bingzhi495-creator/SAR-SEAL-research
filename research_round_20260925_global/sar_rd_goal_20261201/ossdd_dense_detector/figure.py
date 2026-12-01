"""Plot verified aggregate counts on a single source operating point."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent
def main():
    src=json.loads((HERE/"source.json").read_text())["source_held"]
    day=json.loads((HERE/"20200724.json").read_text())["results"]
    cream,ink,green,orange,gray="#faf8f0","#423e37","#73917b","#cc854f","#b9aea0"
    plt.rcParams.update({"svg.fonttype":"none","font.family":"DejaVu Sans","font.size":8,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"axes.edgecolor":gray})
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.65),gridspec_kw={"width_ratios":[.9,1.55]})
    fig.patch.set_facecolor(cream)
    for ax in axes:
        ax.set_facecolor(cream)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=gray,alpha=.28)
    a,b=axes
    a.set_title("Focused SAR holdout",loc="left",fontweight="bold")
    for i,(key,col) in enumerate([("position",green),("shift",gray),("brightness",orange)]):
        val=src[key]["f1"]
        a.barh(i,val,color=col,height=.5)
        a.text(val+.035,i,f"{val:.2f}",va="center",fontsize=8)
    a.set(yticks=[0,1,2],yticklabels=["True centers","Shifted centers","Brightness"],xlim=(0,1.13),xlabel="Best F1 on 35 held-out chips")
    a.invert_yaxis()
    a.set_xticks([0,.5,1])
    b.set_title("Same sea, same weights and cutoff",loc="left",fontweight="bold")
    channels=("focused_position","rd_position")
    for i,k in enumerate(channels):
        rec=day[k]["outcomes"]["source_f1"]["breakdown"]
        left=0
        for label,cat,color in (("Ship","tp",green),("Known non-ship","explicit_nonship",orange),("Unmatched","unmatched",gray)):
            val=rec.get(cat,0)
            b.barh(i,val,left=left,height=.5,color=color,label=label if i==0 else None)
            b.text(left+val/2,i,str(val),ha="center",va="center",fontsize=8)
            left+=val
    b.set(yticks=[0,1],yticklabels=["Focused VH","RD VH"],xlabel="Scored reports on 24 July 2020",xlim=(0,190),ylim=(1.55,-.65))
    b.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    b.legend(frameon=False,ncol=3,fontsize=7,loc="upper left",bbox_to_anchor=(-.04,-.33),handlelength=.9,columnspacing=1.0)
    fig.subplots_adjust(left=.148,right=.986,bottom=.32,top=.86,wspace=.60)
    for ext in ("svg","png"):
        fig.savefig(HERE/f"source_and_rd.{ext}",dpi=230,facecolor=cream)
    plt.close(fig)
if __name__=="__main__":
    main()

