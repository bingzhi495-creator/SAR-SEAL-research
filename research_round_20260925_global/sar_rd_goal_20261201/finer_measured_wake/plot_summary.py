"""Make the anonymous diagnostic figure from released aggregates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent


def main():
    frames=json.loads((HERE/"results.json").read_bytes())["frames"]
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","svg.fonttype":"none",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#463d38","xtick.color":"#463d38","ytick.color":"#463d38"})
    fig,axes=plt.subplots(1,3,figsize=(8.3,2.85),gridspec_kw={"width_ratios":[1.25,1,1]})
    rd_color="#a95828";f_color="#456f5c"
    for i,frame in enumerate(frames):
        item=frame["paired"]["reverse"]["channels"]
        y=2-i
        pairs=[[item[k]["median_paired_db"] for k in ("rd","focused")]]
        pairs+=[[frame[key]["channels"][c]["correct_minimum_rank"] for c in ("rd","focused")] for key in ("direction_8","position_9")]
        for panel,(a,b) in zip(axes,pairs):
            panel.plot([a,b],[y+.11,y-.11],color="#b3a9a0",lw=1.4,zorder=1)
            panel.scatter(a,y+.11,s=38,c=rd_color,zorder=2)
            panel.scatter(b,y-.11,s=33,marker="s",c=f_color,zorder=2)
    for i,ax in enumerate(axes):
        ax.set_yticks([0,1,2]);ax.set_yticklabels(["3","2","1"] if i==0 else [])
        ax.set_ylim(-.48,2.48)
        ax.set_axisbelow(True);ax.grid(axis="y",color="#e4dfda",lw=.7)
        ax.spines["bottom"].set_color("#8e827c");ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
        ax.set_title(["Wake vs. reverse","Orientation","Position"][i],fontsize=10,loc="left",pad=8)
    axes[0].set_ylabel("Wake label");axes[0].set_xlabel("Paired median difference (dB)");axes[0].set_xlim(-.26,.46)
    axes[0].axvline(0,c="#70655d",ls=":",lw=1);axes[0].set_xticks([-.2,0,.2,.4])
    for ax,last in zip(axes[1:],(8,9)):
        ax.set_xlim(.65,last+.35);ax.set_xticks([1,3,5,7,last]);ax.set_xlabel("Rank of author template")
    handles=[Line2D([],[],color=rd_color,marker="o",lw=0,label="Measured RD power"),
             Line2D([],[],color=f_color,marker="s",lw=0,label="Official focused VH")]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,-.005))
    fig.subplots_adjust(left=.07,right=.985,top=.86,bottom=.33,wspace=.25)
    fig.savefig(HERE/"wake_summary.svg",metadata={"Date":None},facecolor="white")
    fig.savefig(HERE/"wake_summary.png",dpi=200,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()

