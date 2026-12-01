"""Render the actual validation operating points from three fixed power-input models."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from shapely.geometry import shape
from shapely.prepared import prep
from score_ground import curve, geocode, mark_scene, reference_by_product


def records(root):
    geo = root/"engineering_local"
    sea = json.loads((geo/"val_searchable_water.geojson").read_text())["features"]
    regions = {f["properties"]["product"]: prep(shape(f["geometry"])) for f in sea}
    area = sum(f["properties"]["area_km2"] for f in sea)
    footprints = json.loads((geo/"val_searchable.geojson").read_text())["features"]
    pieces = {str(f["properties"]["id"]): prep(shape(f["geometry"])) for f in footprints}
    refs = reference_by_product(geo/"SLCvalidation.csv",regions)
    ships = sum(k=="ship" for rows in refs.values() for k,_ in rows)
    out = {}
    for name, folder, fname in (("vh","power_rd_projection","ridge"),("dual","power_rd_dual","dual"),
                                ("history","power_rd_dual","dual_history")):
        args = SimpleNamespace(predictions=root/folder/"private"/f"{fname}.json",format="projected",
                               validation=root/"weak_ranking/val_private",safe=geo/"safe_annotations")
        detections = geocode(args,regions,pieces)
        marks = [m for s in regions for m in mark_scene(refs[s],detections[s])[0]]
        points = curve(marks,ships,area)
        first = {}
        for p in points:
            if p["tp"]>0 and p["tp"] not in first:
                first[p["tp"]] = p["fp"]
        out[name] = sorted(first.items())
    if ships!=87:
        raise ValueError("Validation population changed")
    return out


def draw(rows, output, font=None):
    if font:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"svg.fonttype":"none","pdf.fonttype":42,"font.size":11})
    fig, ax = plt.subplots(figsize=(8.0,4.6),layout="constrained")
    for k, label, color in (("vh","当次 VH 功率","#8a7966"),("dual","当次 VV 与 VH 功率","#cc732e"),
                            ("history","双极化功率及历史非船记录","#3d7060")):
        x,y = zip(*rows[k])
        ax.plot(x,y,ls="none",marker=".",ms=4.5,color=color,label=label)
    ax.set(xlim=(-1,88),ylim=(-.18,4300),xlabel="在 87 艘参考船中找回的艘数",ylabel="两次航过合计的基准误报数")
    ax.set_yscale("symlog",linthresh=3)
    ax.set_yticks([0,1,2,5,10,30,100,300,1000,3000],["0","1","2","5","10","30","100","300","1,000","3,000"])
    ax.set_xticks([0,10,20,30,40,50,60,70,80,87])
    ax.add_patch(Rectangle((70,0),17,2,facecolor="#d9e6d7",edgecolor="#457160",lw=1.3,zorder=0))
    ax.text(78.5,1.05,"验收区",ha="center",va="center",color="#254f42",fontsize=11)
    ax.annotate("70 艘 / 121 个",xy=(70,121),xytext=(53,40),color="#315749",
                arrowprops=dict(arrowstyle="-",color="#315749",lw=.9))
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.15)
    ax.legend(loc="upper left",frameon=False,handletextpad=.4)
    for extension in ("svg","png"):
        fig.savefig(output.with_suffix("."+extension),dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--font",type=Path)
    a=p.parse_args()
    pts=records(a.root)
    if dict(pts["history"])[70]!=121 or dict(pts["dual"])[70]!=200 or dict(pts["vh"])[70]!=267:
        raise ValueError("Mismatch with reported independent score files")
    (a.root/"power_workpoints.json").write_text(json.dumps(pts,indent=2)+"\n",encoding="utf8")
    draw(pts,a.root/"power_workpoints",a.font)
