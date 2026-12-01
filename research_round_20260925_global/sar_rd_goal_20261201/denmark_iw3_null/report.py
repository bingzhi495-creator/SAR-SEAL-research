"""Render measured denominators, matching and limitations from completed aggregate inputs."""
from background import OUT,OPS,read


def pct(v):
    return f"{100*v:.2f}%"


def describe(q,labels):
    total=q["known_segment_pairs"]
    obj=q["observed_high"]
    bg=q["sampled_background_pooled"]
    control=q["spatially_balanced_same_size_replay"]
    r1,r2=control["central_95pct_counts"]
    return [f"| {labels}，{c} | {obj[j]}/{total} | {bg['high'][j]}/{bg['n']:,} ({pct(bg['fraction'][j])}) | "
            f"{q['matched_expected_high_from_cell_weighted_segments'][j]:.2f} | {r1[j]}–{r2[j]} |"
            for j,c in enumerate(("RD","聚焦 VH","两路同时"))]


def run():
    new=read(OUT/"comparison_new.json")
    old=read(OUT/"comparison_old.json")
    over=read(OUT/"overlap_new.json")
    c,five=[new["operators"][op] for op in OPS]
    report=["# 丹麦历史观测的已知船位与同段盲选海面背景","",
       f"新增十段中，实测 RD 在 {c['observed_high'][0]}/{c['known_segment_pairs']} 个合格的“已知位置－脉冲段”观测上，"
       f"中心响应达到其局部海面第 95 百分位；同样计算的盲背景有 {c['sampled_background_pooled']['high'][0]:,}/{c['sampled_background_pooled']['n']:,} "
       f"({pct(c['sampled_background_pooled']['fraction'][0])}) 达线。沿方位连续五格取最大后，已知位置为 {five['observed_high'][0]}/{five['known_segment_pairs']}，"
       f"背景为 {five['sampled_background_pooled']['high'][0]:,}/{five['sampled_background_pooled']['n']:,} ({pct(five['sampled_background_pooled']['fraction'][0])})。"
       "已知位置出现强 RD 响应的比例高于同段背景，但多数已知位置没有达到该线。单格与五格对照均使用相同运算后的 750–2,500 m 环状海面作为分位基准。 [新增十段汇总](comparison_new.json) · [预案](PROTOCOL_ZH.md)","",
       "## 同一过境内的比较","",
       "| 运算、通道 | 已知位置达线 / 可评估 | 随机海格达线 / 可评估 | 按各段已知数量配平的背景期望数 | 按地块均衡回放的 95% 计数范围 |",
       "|---|---:|---:|---:|---:|",*describe(c,"单格"),*describe(five,"五格"),""]
    report.append("全海格普查作为抽样复核。新增段的单格 RD 有 "
        f"{c['entire_lattice']['high'][0]:,}/{c['entire_lattice']['evaluable']:,}（{pct(c['entire_lattice']['fraction'][0])}）达线，"
        f"五格 RD 有 {five['entire_lattice']['high'][0]:,}/{five['entire_lattice']['evaluable']:,}（{pct(five['entire_lattice']['fraction'][0])}）达线。"
        "在每段的逐格循环中，按登记种子复取随机格点，单格、五格、两种通道和共同达线的计数全部与随机抽样程序一致。")
    report.append("")
    uniq=new["historical_position_reporting"]
    report.extend([f"十段名义范围共 {uniq['segment_pairs']} 条候选位置－段记录，对应 {uniq['unique_known']} 个不同广播对象；"
       f"{uniq['repeated_candidates']} 个出现在多个段中。每个对象只取首次两通道都可评估的位置后，"
       f"单格 RD 为 {uniq['first_evaluable'][OPS[0]]['rd']['at_or_above_p95']}/{uniq['first_evaluable'][OPS[0]]['evaluable']}，"
       f"五格 RD 为 {uniq['first_evaluable'][OPS[1]]['rd']['at_or_above_p95']}/{uniq['first_evaluable'][OPS[1]]['evaluable']}。"
       f"对应聚焦 VH 分别为 {uniq['first_evaluable'][OPS[0]]['focused']['at_or_above_p95']}/{uniq['first_evaluable'][OPS[0]]['evaluable']}、"
       f"{uniq['first_evaluable'][OPS[1]]['focused']['at_or_above_p95']}/{uniq['first_evaluable'][OPS[1]]['evaluable']}。"
       "该列按对象去重；表中比较按段匹配，保留重复观测。","",
       "| 新增段 | 名义候选 | 单格 RD 已知达线 / 可评估 | 单格 RD 背景达线 / 可评估 | 五格 RD 已知达线 / 可评估 | 五格 RD 背景达线 / 可评估 |",
       "|---|---:|---:|---:|---:|---:|"])
    for key,entry in new["strata"].items():
        cells=[]
        for op in OPS:
            measured=entry["operators"][op]
            a=measured["known"]
            z=measured["sampled_background"]
            cells.extend((f"{a['rd']['at_or_above_p95']}/{a['evaluable']}",f"{z['high'][0]}/{z['n']:,}"))
        report.append("| "+" | ".join([str(key),str(entry["nominal_known"]),*cells])+" |")
    report.extend(["","## 空间重复、适用范围和旧段回放",""])
    autoc=[new["operators"][op]["median_of_segment_neighbour_rho_and_shuffled_rho"]["power"] for op in OPS]
    report.extend([f"在约 90–180 m 的邻格间，新增段 RD 原响应的分段 Spearman 相关中位数为 {autoc[0][0]:.2f}（单格）、{autoc[1][0]:.2f}（五格）；"
        f"固定打乱后分别约为 {autoc[0][1]+0.0:.3f}、{autoc[1][1]+0.0:.3f}。全体新增海格中有 {over['summed_centres_near_earlier_group']:,} 个与较早段任一格中心相距 30 m 内；"
        f"实际抽取的背景中有 {over['summed_drawn_centres_near_earlier_draws']:,} 个与已抽背景如此接近。"
        "相邻海格与相邻脉冲段存在相关性。 [空间重合核查](overlap_new.json)","",
        "段内首先等概率抽取最多 2,048 个海格，分别保留可评估的中心和连续五格，两通道中心都须有值，环内每通道至少有 16 个有效背景值。"
        "背景直接取格心；既有广播位置被分配到距离不超过约 127 m 的最近合格格心，因而保留了格网离散化误差。"
        "第二种比较使每段的背景数与该段合格已知位置数一致，按 5 km 地块均衡抽取，重复 2,000 次。"
        "该回放描述同段背景的计数波动。只有聚合数据可用，无法逐船匹配离岸距离、海况或船型，也无法独立确认每个随机格点上均无船。"
        "局部分位高响应并不直接给出分类查准率、整海面误警密度，或全部在海船只的检出率。","",
        "单独的旧段 1、4 有 4 个合格位置。单格 RD 为 3/4，背景 183/4,096；五格 RD 为 4/4，背景 173/3,906。"
        "旧段只用于复核抽样与局部秩的实现，未并入新增十段的计数。 [旧段回放](comparison_old.json)",""])
    (OUT/"RESULT_ZH.md").write_text("\n".join(report),encoding="utf8")


if __name__=="__main__":
    run()
