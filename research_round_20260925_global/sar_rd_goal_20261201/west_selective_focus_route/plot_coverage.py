"""Render the two development dates' combined West area–coverage comparison."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent


def main(preview):
    data = json.loads((HERE/"results.json").read_bytes())
    west = data["pooled"]["full"]
    route = west["workload"]["window10"]
    caps = [str(v) for v in data["policy_bps"]]
    exposure = [100*route[k]["valid_cells"]/west["assessable_cells"] for k in caps]
    centers = [100*route[k]["center_hits"]/west["ships"] for k in caps]
    matched = [100*west["models"][f"window10_{k}"]["locked"]["full_cal_recall80"]["tp"]/
               west["ships"] for k in caps]
    upper = [100*route[k]["radius_upper"]/west["ships"] for k in caps]

    background="#fcf8ef"
    ink="#423d36"
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none","svg.hashsalt":"west-selective-route",
                         "text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":ink,"ytick.color":ink})
    fig, ax = plt.subplots(figsize=(6.9,3.7), layout="constrained", facecolor=background)
    ax.set_facecolor(background)
    ax.plot(exposure,upper,color="#8a8378",lw=1.8,ls=":",marker="^",ms=4,
            label="200 m geometric upper bound")
    ax.plot(exposure,centers,color="#697f69",lw=2.1,marker="o",ms=5,
            label="Reference positions retained")
    ax.plot(exposure,matched,color="#b35d33",lw=2,marker="s",ms=4.5,
            label="Focused detector at locked threshold")
    ax.axhline(80,color="#b1a293",lw=1,ls="--",zorder=0)
    ax.text(19.75,77.3,"80% target",ha="right",va="center",fontsize=9)
    ax.annotate("132 of 165 retained",xy=(exposure[1],centers[1]),xytext=(4.1,94.8),
                fontsize=9,color="#47634b",
                arrowprops={"arrowstyle":"-","color":"#697f69","lw":1.0})
    ax.annotate("121 of 165 matched",xy=(exposure[1],matched[1]),xytext=(4.1,65.5),
                fontsize=9,color="#94522f",
                arrowprops={"arrowstyle":"-","color":"#b35d33","lw":1.0})
    ax.set(xlim=(0,20.6),ylim=(27,100),xticks=(0,2.5,5,10,15,20),
           yticks=(30,50,70,80,90,100),
           xlabel="Observed sea area sent for review (%)",
           ylabel="Fraction of registered vessels (%)")
    for key in ("top","right"):
        ax.spines[key].set_visible(False)
    for key in ("bottom","left"):
        ax.spines[key].set_color("#a89d90")
    ax.legend(frameon=False,loc="lower right",fontsize=9)
    fig.savefig(HERE/"coverage_curve.svg",metadata={"Date":None})
    if preview:
        fig.savefig(preview,dpi=155)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview",type=Path)
    main(parser.parse_args().preview)
