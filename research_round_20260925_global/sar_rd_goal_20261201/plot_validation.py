"""Plot aggregate validation FROC curves at fixed false-alert budgets."""
from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"]="none"
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def make(files, out):
    entries = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if len({(v["area_km2"],v["n_ship"]) for v in entries})!=1:
        raise ValueError("Each curve must use identical reference and area")
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if family in fonts:
            plt.rcParams["font.family"]=[family,"DejaVu Sans"]
            break
    names = {"range":"距离能量热图", "rd":"八个多普勒频带热图", "rd_ssdd_r50":"频带热图 + SSDD 特征",
             "opensar26s":"公开距压 YOLO26s 对照", "focused_ssdd":"真实聚焦图 + SSDD 检测器",
             "phase_ssdd":"复数 RD + SSDD 检测器", "phase_adapt":"复数 RD + 原生适配",
             "focused_adapt":"真实聚焦图 + 聚焦域适配", "focused_to_phase":"复数 RD + 聚焦域适配",
             "hist_1":"复数 RD + 历史非船过滤", "moco_dual":"双极化 RD + 大样本 SAR 预训练",
             "moco_vh":"单极化 RD + 大样本 SAR 预训练", "physics_history":"双极化 RD + 物理特征与既往记录"}
    palette = {"range":"#8f8b83","rd":"#9c6543","rd_ssdd_r50":"#a58049",
               "opensar26s":"#71818c","focused_ssdd":"#678565","phase_ssdd":"#bd612c",
               "phase_adapt":"#a44218","focused_adapt":"#2b6951","focused_to_phase":"#b27d4e",
               "hist_1":"#83565a","moco_dual":"#426977","moco_vh":"#46757b","physics_history":"#476b4c"}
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
    ax.annotate("工程目标",(1,80),xytext=(7,6),textcoords="offset points",fontsize=8)
    ax.set_ylim(-2,101)
    ax.set_xlabel("允许的基准误报数（次 / 1,000 km²）")
    ax.set_ylabel("检出的参考船比例（%）")
    ax.set_title(f"两个验证航过 · {entries[0]['n_ship']} 艘参考船 · "
                 f"{entries[0]['area_km2']:,.0f} km² 搜索海面")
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
