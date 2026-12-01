"""Draw two event-count matrices from the frozen, aggregate July-threshold replay."""
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt


def main():
    here = Path(__file__).resolve().parent
    data = json.loads((here/"results.json").read_text(encoding="utf-8"))["pooled_scope"]["full_supported"]
    result = data["operating_points"]["cal_recall80"]["ordinary"]
    for name in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("A Chinese font is required to render the figure.")
    mpl.rcParams.update({"font.family":name, "svg.fonttype":"none"})
    cream,ink,muted = "#FFFCF5","#413B35","#746B61"
    fig=plt.figure(figsize=(9.7,4.65),facecolor=cream)
    fig.text(.045,.925,"同一片海面，RD 和聚焦图会把哪些物体报成船？",
             fontsize=17.7,fontweight="bold",color=ink)
    fig.text(.045,.856,"七月锁定高召回阈值，在八、九月分别搜索同一片有效海面",
             fontsize=10.2,color=muted)
    for i,(key,kind,color,total) in enumerate([
            ("ships","参考船","#5D806D",data["reference"]["ship"]),
            ("nonship_sites","明确非船","#AF6945",data["reference"]["nonship"])]):
        ax=fig.add_axes([.045+.49*i,.18,.435,.61])
        ax.set(xlim=(-.86,2.04),ylim=(-.03,2.82))
        ax.set_axis_off()
        ax.text(-.84,2.64,f"{kind} · {total} 个事件",size=13.2,weight="bold",color=ink)
        for col,title in enumerate(["聚焦报船","聚焦未报"]):
            ax.text(.5+col,2.17,title,ha="center",size=10.3,color=muted)
        cells = result[key]
        for row,(label,parts) in enumerate([("RD 报船",("both","rd_only")),
                                            ("RD 未报",("focused_only","neither"))]):
            y=1-row
            ax.text(-.10,y+.50,label,ha="right",va="center",size=10.4,color=ink)
            for col,field in enumerate(parts):
                background=color if field=="both" else "#EFE9DC"
                ax.add_patch(FancyBboxPatch((col+.035,y+.035),.93,.93,
                      boxstyle="round,pad=0.01,rounding_size=0.055",linewidth=0,facecolor=background))
                ax.text(col+.50,y+.50,str(cells[field]),ha="center",va="center",fontsize=24,
                        fontweight="bold",color=cream if field=="both" else ink)
        assert sum(cells[k] for k in ("both","rd_only","focused_only","neither"))==total
    bounds=result["nonship_sites"]["exact_bounds_over_all_single_assignments"]["common_sites"]
    fig.text(.045,.075,f"按最近参考归属填表。允许在 200 米内改变歧义归属，两路共同错报的非船为 "
             f"{bounds['min']}–{bounds['max']} 个。",fontsize=9.6,color=muted)
    fig.text(.045,.028,"计数单位为单次过境中的参考物体。未知身份的报警另外统计。",fontsize=9,color=muted)
    for suffix in ("png","svg"):
        fig.savefig(here/f"agreement_matrix.{suffix}",dpi=170,facecolor=cream)
    plt.close(fig)


if __name__=="__main__":
    main()
