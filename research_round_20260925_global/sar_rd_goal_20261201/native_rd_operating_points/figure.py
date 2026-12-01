"""Plot only aggregate scores; explicitly distinguish threshold transfer from cohort composition."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "svg.fonttype":"none","axes.unicode_minus":False})


def read(path):
    return json.loads((HERE.parent/path).read_bytes())


def main():
    transfer=read("native_rd_focus_transfer/scores.json")
    groups=read("native_rd_focus_transfer/stratified.json")["methods"]
    rd=read("native_rd_crop_classification/results.json")["results"]["true"]["groups"]["later"]
    band=read("native_rd_range_pool/results.json")["models"]["select_frequency"]["ensemble"]["pooled"]
    preg=read("native_rd_range_pool/strata_results.json")["select_frequency"]["weighted_auc"]
    prior=read("native_rd_range_pool/metadata_results.json")["models"]["source_swath"]["later"]["pooled"]
    large=read("native_rd_dual_polar_probe/results.json")["moco_focus_to_rd"]["later"]
    bags=read("native_rd_bag_expansion/results.json")["results"]["expanded"]
    source_bags=read("native_rd_bag_sar_transfer/results.json")["results"]["rd_expanded"]
    methods=[("聚焦 SAR 直接迁移",transfer["sar_on_rd"]["later_all"]["source_cut"],
              groups["sar_on_rd"]["late_all"]["within_date_swath"]["auc"]),
             ("双极化大规模预训练迁移",large["training_view_cut"],large["within_date_swath"]["auc"]),
             ("聚焦 SAR 增加多物体裁片",source_bags["groups"]["later"],source_bags["stratified"]["later"]["auc_pair_weighted"]),
             ("聚焦 SAR 配对蒸馏",transfer["true_pair"]["later_all"]["own_cal_cut"],
              groups["true_pair"]["late_all"]["within_date_swath"]["auc"]),
             ("RD 标签监督",rd,groups["rd_supervised"]["late_all"]["within_date_swath"]["auc"]),
             ("RD 增加多物体训练裁片",bags["groups"]["later"],bags["stratified"]["later"]["auc_pair_weighted"]),
             ("RD 多普勒频带加权",band,preg),("仅用子波束编号",prior,.5)]
    paper,ink,green,orange="#fffcf5","#423a34","#548477","#b86b33"
    fig,axes=plt.subplots(1,2,figsize=(13.5,7.0))
    fig.subplots_adjust(top=.75,bottom=.18,left=.17,right=.96,wspace=.43)
    fig.patch.set_facecolor(paper)
    fig.suptitle("只看一张原生 RD 图，能判断里面是不是船吗？",x=.055,y=.96,ha="left",
                 fontsize=20,weight="bold",color=ink)
    fig.text(.055,.83,"三个后来日期  ·  102 个船裁片，52 个明确非船裁片",fontsize=11,color=ink)
    labels=[m[0] for m in methods]
    y=np.arange(len(labels))
    for ax in axes:
        ax.set_facecolor(paper)
        ax.grid(axis="x",color="#e7e2da")
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b1a499")
        ax.tick_params(length=0,pad=5,labelcolor=ink)
        ax.set_ylim(len(methods)-.45,-.95)
    ax,bx=axes
    ax.set_title("先定门槛，再到新日期分类",loc="left",fontsize=13,color=ink,pad=9)
    for offset,key,label,col in [(-.17,"precision","查准率",green),(.17,"recall","召回率",orange)]:
        values=[m[1][key]*100 for m in methods]
        bars=ax.barh(y+offset,values,height=.27,color=col,label=label)
        ax.bar_label(bars,fmt="%.1f%%",padding=3,fontsize=9,color=ink)
    ax.set_xlim(0,116)
    ax.set_xticks([0,20,40,60,80,100],["0%","20%","40%","60%","80%","100%"])
    ax.set_yticks(y,labels)
    ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=9,borderaxespad=0)
    bx.set_title("控制采集条件后，区分船与非船",loc="left",fontsize=13,color=ink,pad=9)
    for i,(_,vals,controlled) in enumerate(methods):
        a,b=vals["auc"],controlled
        bx.plot([a,b],[i,i],color="#c7bcb0",lw=2,zorder=1)
        bx.scatter([a],[i],color=green,s=44,label="总体 AUC" if i==0 else None,zorder=3)
        bx.scatter([b],[i],color=orange,marker="D",s=36,label="同日同子波束 AUC" if i==0 else None,zorder=3)
        bx.text(a+.007,i-.10,f"{a:.3f}",color=ink,fontsize=9,va="center")
        bx.text(b-.007,i+.18,f"{b:.3f}",color=ink,fontsize=9,ha="right",va="center")
    bx.axvline(.5,color="#b2a599",linestyle=":",lw=1)
    bx.set_xlim(.35,.84)
    bx.set_xticks([.4,.5,.6,.7,.8])
    bx.set_yticks(y,[])
    bx.legend(loc="upper left",frameon=False,ncol=2,fontsize=9,borderaxespad=0)
    fig.text(.055,.065,"前三行沿用七月聚焦 SAR 阈值，其余用七月 RD 标签校准。右图按同一天、同一子波束的 672 个可比船／非船对计分，0.5 为随机参照。",
             fontsize=10,color=ink)
    fig.savefig(HERE/"native_rd_summary.svg",facecolor=paper)
    fig.savefig(HERE/"native_rd_summary.png",dpi=144,facecolor=paper)
    plt.close(fig)


if __name__=="__main__":
    main()
