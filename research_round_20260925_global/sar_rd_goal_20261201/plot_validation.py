"""Plot aggregate validation FROC curves at fixed false-alert budgets."""
from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"]="none"
import matplotlib.pyplot as plt
import numpy as np


def make(files, out):
    entries = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if len({(v["area_km2"],v["n_ship"]) for v in entries})!=1:
        raise ValueError("Each curve must use identical reference and area")
    names = {
        "range":"Range energy, heatmap", "rd":"Eight Doppler bands, heatmap",
        "rd_ssdd_r50":"Eight bands + SSDD features", "opensar26s":"Published RC YOLO26s",
        "focused_ssdd":"Focused SLC, SSDD detector", "phase_ssdd":"Complex RD, SSDD detector",
        "phase_adapt":"Complex RD, adapted detector", "focused_adapt":"Focused SLC, adapted detector",
        "focused_to_phase":"Complex RD, SLC-adapted detector",
        "history_phase":"Complex RD + prior nonship reports", "foundation":"Dual-pol RD + SAR pretraining"}
    palette = {"range":"#8f8b83","rd":"#9c6543","rd_ssdd_r50":"#a58049",
               "opensar26s":"#71818c","focused_ssdd":"#678565","phase_ssdd":"#bd612c",
               "phase_adapt":"#a44218","focused_adapt":"#2b6951","focused_to_phase":"#b27d4e",
               "history_phase":"#83565a","foundation":"#426977"}
    fig,ax=plt.subplots(figsize=(8.1,4.6),constrained_layout=True)
    ax.set_facecolor("#fcfaf4")
    for v in entries:
        ordered=sorted((int(k),row) for k,row in v["by_fp_cap"].items())
        x=[1000*n/v["area_km2"] for n,row in ordered]
        y=[0 if row is None else 100*row["recall"] for n,row in ordered]
        name=v["model"]
        ax.plot(x,y,marker="o",ms=3,lw=1.8,color=palette.get(name),
                ls="--" if name.startswith("focused") else "-",label=names.get(name,name))
    ax.set_xscale("symlog",linthresh=1)
    ax.set_xticks([0,1,10,100,1000],["0","1","10","100","1,000"])
    ax.set_yticks(np.arange(0,101,20))
    ax.axvline(1,color="#56554d",lw=1,ls=":")
    ax.axhline(80,color="#56554d",lw=1,ls=":")
    ax.scatter([1],[80],color="#292b25",marker="x",s=50,zorder=5)
    ax.annotate("Engineering target",(1,80),xytext=(7,6),textcoords="offset points",fontsize=8)
    ax.set_ylim(-2,101)
    ax.set_xlabel("Allowed benchmark false alerts per 1,000 km²")
    ax.set_ylabel("Vessels found (%)")
    ax.set_title(f"Two validation acquisitions · {entries[0]['n_ship']} vessels · "
                 f"{entries[0]['area_km2']:,.0f} km²")
    ax.grid(axis="y",color="#cfcac1",alpha=.6)
    ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),frameon=False,fontsize=8)
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("curves",type=Path,nargs="+")
    a=p.parse_args()
    make(a.curves,a.out)
