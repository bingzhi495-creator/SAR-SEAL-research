"""Generate a Chinese-language figure from the released aggregate results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def main():
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in available),None)
    if font is None:
        raise RuntimeError("Install a Chinese font (for example Noto Sans CJK SC).")
    plt.rcParams.update({"font.family":font,"svg.fonttype":"none","font.size":10,"axes.unicode_minus":False})
    paper,ink,green,orange,gray="#fbf8ef","#423e37","#72927b","#cc854f","#bfb3a2"
    results=read(HERE/"results.json")
    det=read(HERE.parent/"ossdd_dense_detector/20200724.json")
    fig=plt.figure(figsize=(9.2,3.9),facecolor=paper)
    fig.text(.035,.89,"同一片海面，两种检验",fontsize=20,color=ink,weight="bold")
    fig.text(.037,.79,"将分窗 RD 功率投到地面网格，再与同次采集的聚焦 SAR 比较。",fontsize=11,color=ink)
    a=fig.add_axes([.15,.25,.282,.39])
    b=fig.add_axes([.58,.25,.38,.39])
    for ax in (a,b):
        ax.set_facecolor(paper)
        ax.tick_params(colors=ink)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color(gray)
        ax.tick_params(axis="y",length=0,pad=5)
        ax.grid(axis="x",color=gray,alpha=.24)
        ax.set_axisbelow(True)
    a.set_title("16 块海面中，能否认出同一块？",loc="left",fontsize=12,color=ink,pad=8)
    vals=[results["results"]["position"]["direct"]["top1"],results["results"]["brightness"]["direct"]["top1"],1/16]
    for i,(v,col) in enumerate(zip(vals,[green,orange,gray])):
        a.barh(i,v*100,height=.53,color=col)
        a.text(v*100+.6,i,f"{v*100:.2f}%",va="center",fontsize=9,color=ink)
    a.set(yticks=[0,1,2],yticklabels=["船标注训练","亮度统计","随机选择"],xlim=(0,31),ylim=(2.55,-.55))
    a.set_xticks([0,10,20,30])
    a.set_xlabel("首选正确率（%），共 1,360 个位置",color=ink,fontsize=9)
    b.set_title("153 艘参考船中，实际找到了多少？",loc="left",fontsize=12,color=ink,pad=8)
    for i,k in enumerate(["focused_position","rd_position"]):
        info=det["results"][k]["outcomes"]["source_f1"]
        left=0
        for val,col in ((info["tp"],green),(info["breakdown"]["explicit_nonship"],orange),(info["breakdown"]["unmatched"],gray)):
            b.barh(i,val,left=left,height=.40,color=col)
            b.text(left+val/2,i,str(val),ha="center",va="center",color=ink,fontsize=9)
            left+=val
    b.set(yticks=[0,1],yticklabels=["聚焦 SAR","RD 功率"],xlim=(0,190),ylim=(1.65,-.6))
    b.set_xticks([0,50,100,150])
    b.set_xlabel("计入基准的报告数",color=ink,fontsize=9)
    for j,(label,col) in enumerate((("找到的船",green),("明确非船",orange),("无参考匹配",gray))):
        x=.61+j*.12
        fig.text(x,.088,"■",color=col,fontsize=11)
        fig.text(x+.018,.089,label,color=ink,fontsize=9)
    fig.text(.037,.025,"2020 年 7 月 24 日开发数据。两路用同一模型、同一源阈值。未决参考排除在右图之外。",fontsize=9,color=ink)
    for suffix in ("png","svg"):
        fig.savefig(HERE/("shared_space_zh."+suffix),dpi=175,facecolor=paper)
    plt.close(fig)
if __name__=="__main__":
    main()

