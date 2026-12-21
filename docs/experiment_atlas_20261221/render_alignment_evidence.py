"""Reproduce the evidence figure from published aggregate results. No model or data access.
See SAR_论文融合方案.md for source documents, protocols and the limits of each contrast.
Requires matplotlib. Run with python render_alignment_evidence.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ink, slate, sky, teal, amber = "#142C43", "#516579", "#2C609A", "#00776E", "#AD5219"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                     "axes.labelcolor": slate, "xtick.color": slate, "ytick.color": slate,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#A9B8C3",
                     "xtick.major.size": 0, "ytick.major.size": 0})
fig = plt.figure(figsize=(12.4, 5.35), facecolor="white")
axes = [fig.add_axes(rect) for rect in [(0.046,.245,.255,.515),(.361,.245,.257,.515),(.725,.245,.247,.515)]]
for ax in axes:
    ax.grid(axis="y", color="#DFE7EC", linewidth=.7)
    ax.set_axisbelow(True)
def header(x, title, subtitle):
    fig.text(x,.923,title,weight="bold",size=12)
    fig.text(x,.862,subtitle,size=9.3,color=slate)
header(.019,"a   One-pixel translation","RF-DETR 5202   /   Mask AP")
header(.335,"b   Where to edit","Aligned RF-DETR 5202   /   Mask AP")
header(.664,"c   Equal-count replication","Independent minus distance-first   /   IoU gain")
# A. Published full DEV705 raster scores, same supervision conditions, fixed shifts.
a,b,c=axes
a.set(xlim=(-1.35,1.35),ylim=(34.9,59.5),yticks=[35,40,45,50,55])
a.set_xticks([-1,0,1],["Up 1 px","No shift","Down 1 px"])
for ys,col,mark,offset in [([54.295,51.434,37.312],amber,"s",[(0,12),(-15,-22),(0,-17)]),
                           ([48.267,56.072,48.376],teal,"o",[(0,-18),(0,9),(9,12)])]:
    a.plot([-1,0,1],ys,marker=mark,color=col,lw=1.9,ms=7)
    for x,y,(dx,dy) in zip([-1,0,1],ys,offset):
        a.annotate(f"{y:.2f}",(x,y),xytext=(dx,dy),textcoords="offset points",
                   ha="center",size=9.7,color=col,weight="bold")
a.legend(["Legacy sampling","Center-aligned"],loc="upper left",bbox_to_anchor=(-.08,-.155),
         ncol=2,handlelength=1.3,handletextpad=.45,columnspacing=1.1,fontsize=9,frameon=False)
# B. Three frozen heads averaged. F, L and I have exactly matching signed edit counts.
b.set(xlim=(-.55,2.55),ylim=(55.75,57.12),yticks=[55.8,56.1,56.4,56.7,57.0])
b.set_xticks([0,1,2],["Distance\nfirst (F)","Bounded\nre-pair (L)","Independent\nranking (I)"])
b.axhline(56.072,ls=(0,(4,3)),color=slate,lw=1.1)
b.text(2.47,56.115,"Unedited 56.072",ha="right",color=slate,fontsize=9.2)
b.plot([0,1,2],[56.006,56.481,56.912],color=sky,marker="o",lw=2,ms=7.6)
for x,y,off in [(0,56.006,-18),(1,56.481,10),(2,56.912,13)]:
    b.annotate(f"{y:.3f}",(x,y),xytext=(-12 if x==1 else 0,off),textcoords="offset points",ha="center",weight="bold",color=sky)
# C. Fixed native matches only. Intervals are for continuous IoU, never for AP.
c.grid(False)
c.grid(axis="x",color="#DFE7EC",linewidth=.7)
c.axvline(0,color=slate,lw=1)
c.set(xlim=(-.07,.87),ylim=(-.63,3.92),xticks=[0,.2,.4,.6,.8])
c.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
c.set_yticks([3,2,1,0],["RF 5202","RF 5203","D-FINE","RF 5202"])
for y,m,lo,hi in [(3,.639,.548,.743),(2,.583,.488,.678),(1,.529,.455,.597),(0,.318,.217,.436)]:
    col=sky if y else teal
    c.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt="o",ms=7,elinewidth=2,capsize=3,color=col)
    c.text(m,y+.205,f"+{m:.3f}",ha="center",color=col,fontsize=9.6,weight="bold")
c.axhline(.52,color="#CBD7E0",lw=1)
c.text(.028,3.53,"HRSID · 705",color=sky,fontsize=9.3)
c.text(.84,.02,"RSDD · 74",color=teal,fontsize=9.3,ha="right")
fig.text(.851,.14,"Continuous IoU points (95% CI)",color=slate,ha="center",size=9.2)
fig.text(.019,.035,"Panels a–b use HRSID DEV705. Each panel has its own scale. Panel c uses paired group resampling with frozen models.",color=slate,size=9.5)
fig.savefig(Path(__file__).with_name("SAR_对齐与边界证据.png"),dpi=192,facecolor="white")
plt.close(fig)
