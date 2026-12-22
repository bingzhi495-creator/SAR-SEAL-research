"""Build a portable, offline Chinese RF-DETR experiment viewer with the standard library."""
import argparse
import csv
import json
import math
from pathlib import Path
import re


GROUPS = {
    "main": ("主网络位置", "FIT 640 张 · 160 步 · 初始化 5217",
             "在 DINO 多层输出、投影层、解码器查询和掩膜头分别接入残差分支。比较相同位置的普通卷积与旧算子，分支参数量不完全相同。"),
    "sample": ("注意力采样", "FIT 640 张 · 160 步 · 初始化 5217",
               "根据框周围九点的局部特征，修改解码器交叉注意力的采样偏移或权重。O 只改位置，W 只改权重，省略后缀时两项同时改。另含跨层组合。"),
    "offset": ("位置复验", "FIT 2,937 张 · 735 步 · 初始化 5218",
               "只调整采样位置，保留原有注意力权重计算。与短预算组同时改变了训练量和初始化，不能单独归因于其中一个因素。"),
    "fine": ("掩膜与质量头", "FIT 2,937 张 · 735 步 · 初始化 5217",
             "分别训练掩膜细节分支与查询质量头。质量分数在联合排序取前 100 名之前混入船类分数。配置后缀中的数字表示质量分数所占百分比。"),
    "cal": ("同分辨率对照", "复用掩膜与质量头 · 无新增训练",
            "比较 432×432 掩膜分支时，请固定质量头和混合权重，即下划线后的配置。本表增量相对 fine/base 计算。与 fine 重复的配置只算复评，不能视为独立重复实验。"),
    "stack": ("冻结组合", "复用已有分支 · 无新增训练",
              "冻结采样分支及已训练的掩膜、质量头后重新推理。sample+ 是采样前缀，sample+base 只加入采样改动。表中增量相对未加采样的 fine/base 计算，不能直接归因于单个组件。"),
    "cross": ("采样与质量权重", "复用全量训练分支 · 单模型完整前向",
              "固定 432 格 LIE 掩膜和普通质量头，交叉比较第二层采样方式和质量权重。direct 表示保留原采样，plain 和 ps 分别用普通卷积或双向分支调整偏移。"),
    "single": ("单模型加 NORA", "复用单视角精修与质量预测 · 含后处理",
               "保留上一轮单视角 NORA 的所有候选和掩膜，只按原始查询身份混合质量分数。prior 是原精修方案。辨别排序带来的增量时，请与 prior 比较。"),
}
LOCATIONS = {"d1": "DINO 首组输出", "d4": "DINO 末组输出", "neck": "共享投影后",
             "q2": "解码器第 2 层查询", "q4": "解码器第 4 层查询",
             "m1": "掩膜第 1 块", "m2": "掩膜第 2 块", "m4": "掩膜第 4 块",
             "post": "掩膜投影后", "a2": "第 2 层交叉注意力", "a4": "第 4 层交叉注意力"}
OPERATORS = {"conv": "普通卷积", "plain": "普通卷积", "grid": "框周围九点融合",
             "mlp": "查询 MLP", "lie": "固定高斯核 LIE", "shuffle": "ShuffleUnitV1",
             "gray": "灰度与局部对比度", "cbam": "CBAM", "snake": "双轴 DSConv",
             "ps": "LIE 调制双轴 DSConv", "tem": "CBAM 与空间注意力"}
DETAIL = {"base": "原掩膜", "last": "微调掩膜末块", "bypass": "144 格 LIE 细节",
          "gray": "432 格灰度细节", "lie": "432 格 LIE 细节",
          "shuffle": "432 格 LIE 与 ShuffleUnitV1", "ps": "432 格 LIE、通道混洗与双轴 DSConv"}
QUALITY = {"plain": "普通卷积", "lie": "LIE", "shuffle": "ShuffleUnitV1", "avg": "三个质量头均值"}
FIELDS = ("AP5202", "AP5203", "AP", "AP75", "AP90", "delta", "lo", "hi")


def explain(arm, sampling="已训练的 a2-psO", group=""):
    if arm == "base":
        return "本组基线"
    if group == "cross":
        op, weight = arm.split("_plain")
        condition = {"direct": "原采样", "plain": "普通卷积偏移", "ps": "双轴偏移"}[op]
        return f"{condition} ＋ 432 格 LIE 细节 ＋ 普通质量头 {weight}%"
    if group == "single":
        if arm == "prior":
            return "上轮单模型 NORA 精修与排序"
        head, amount, field = re.fullmatch(r"(plain|lie|shuffle)(\d+)(?:_(lie|gray|ps)30)?", arm).groups()
        extra = f" ＋ {field} 掩膜一致性权重 0.3" if field else ""
        return f"上轮精修 ＋ {QUALITY[head]}质量头 {amount}%" + extra
    parts = []
    for tag in arm.split("+"):
        if tag == "sample":
            parts.append(sampling + "（第 2 层双轴采样，只改位置）")
            continue
        loc, sep, op = tag.partition("-")
        if sep and loc in LOCATIONS:
            mode = ""
            if loc in ("a2", "a4"):
                if op.endswith(("O", "W")):
                    mode = "，只改位置" if op.endswith("O") else "，只改权重"
                    op = op[:-1]
                else:
                    mode = "，位置与权重"
            parts.append(f"{LOCATIONS[loc]} · {OPERATORS.get(op, op)}{mode}")
            continue
        match = re.fullmatch(r"(base|last|bypass|gray|lie|shuffle|ps)(?:_(plain|lie|shuffle|avg)(\d+))?", tag)
        if match:
            head, quality, amount = match.groups()
            parts.append(DETAIL[head] + (f" · {amount}% 质量分数（{QUALITY[quality]}）" if quality else ""))
        else:
            parts.append(tag)
    return " ＋ ".join(parts)


def sampling_source(folder):
    """The sample+ label is shared by stack replays from different training groups."""
    path = folder / "stack.json"
    if not path.is_file():
        return "已训练的 a2-psO"
    receipts = json.loads(path.read_bytes()).get("receipts", {})
    if not receipts:
        return "已训练的 a2-psO"
    sources = {(r["origin"], r["upstream"]) for r in receipts.values()}
    if sources == {("offset", "a2-psO")}:
        return "offset/a2-psO · 全量位置复验"
    if sources == {("sample", "a2-psO")}:
        return "sample/a2-psO · 短预算采样"
    raise ValueError(f"{path} 的两个基座未使用同一已知采样来源")


def read_results(folder):
    payload = {}
    for group, (title, budget, note) in GROUPS.items():
        path = folder / f"{group}.csv"
        if not path.exists():
            continue
        reference = ("fine" if group in ("cal", "stack", "cross", "single") else group) + "/base"
        sampling = sampling_source(folder) if group == "stack" else ""
        if sampling:
            note += f" 采样来源为 {sampling}。"
        rows = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = {"group", "arm", *FIELDS} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path} 缺少列 {sorted(missing)}")
            for item in reader:
                arm = (item["arm"] or "").strip()
                if not arm or item["group"] != group or arm in rows:
                    raise ValueError(f"{path} 第 {reader.line_num} 行组别或配置有误，或配置重复")
                values = {key: float(item[key]) for key in FIELDS}
                if not all(map(math.isfinite, values.values())) or values["lo"] > values["hi"]:
                    raise ValueError(f"{path} 的 {arm} 指标或区间无效")
                description = "基线 · " + reference if arm == "base" else explain(arm, sampling, group)
                rows[arm] = dict(values, group=group, arm=arm, description=description)
        if "base" not in rows:
            raise ValueError(f"{path} 缺少 base 基线")
        base = rows["base"]
        if group in ("cal", "stack", "cross", "single") and "fine" in payload:
            original = next(r for r in payload["fine"]["rows"] if r["arm"] == "base")
            if any(abs(original[k] - base[k]) > 1e-6 for k in FIELDS):
                raise ValueError(f"{path} 的 base 与 fine/base 不符")
        for row in rows.values():
            mean = (row["AP5202"] + row["AP5203"]) / 2
            if abs(mean - row["AP"]) > 1e-6 or abs(row["AP"] - base["AP"] - row["delta"]) > 1e-6:
                raise ValueError(f"{path} 的 {row['arm']} 均值或组内 ΔAP 与原始 AP 不符")
        payload[group] = dict(title=title, budget=budget, note=note, reference=reference,
                              rows=list(rows.values()))
    if not payload:
        raise ValueError(f"在 {folder} 未找到实验 CSV")
    return payload


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RF-DETR 算子实验 · HRSID DEV705</title>
<style>
:root{--ink:#172d39;--muted:#526b79;--rule:#d9e3e7;--teal:#006d65;--neg:#a43b21;--pale:#e8f5f1}
*{box-sizing:border-box}
body{margin:0;background:#f4f7f8;color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1530px;margin:auto;padding:26px clamp(14px,3vw,46px) 36px}
header,.line,nav,.tools,.links,.stats,.foot{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.line,.foot{justify-content:space-between}
header{margin-bottom:22px}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:1.6px;color:var(--teal)}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,33px);letter-spacing:-.5px}h2{font-size:19px}
small,.hint,p{color:var(--muted)}small,.hint{font-size:12px}
a{color:var(--teal);text-underline-offset:3px}
button,select,input{font:inherit;color:inherit;background:white;border:1px solid #c9d8df;border-radius:7px;padding:8px 11px;max-width:100%}
button,select,summary{cursor:pointer}
button:hover,select:hover{background:#ebf3f5}
:focus-visible{outline:3px solid #1e82bc;outline-offset:2px}
nav{gap:7px}nav button{font-weight:600}nav button[aria-pressed=true]{color:white;background:#173f50;border-color:#173f50}
nav button span{font-size:12px;margin-left:8px;opacity:.85}
.panel{background:white;border:1px solid var(--rule);border-radius:12px;margin:14px 0}
.stats{gap:0;padding:18px 0;align-items:stretch}
.metric{padding:0 20px;flex:1;min-width:185px;display:flex;flex-direction:column;justify-content:center}
.metric+.metric{border-left:1px solid var(--rule)}
.metric strong{font-size:25px;letter-spacing:-.6px;line-height:1.5}
.metric small{overflow-wrap:anywhere}
details{border-top:1px solid var(--rule);padding:12px 20px}
summary{font-weight:600;color:var(--teal)}
details p{margin-top:7px}.desc{display:grid;grid-template-columns:minmax(130px,180px) auto;gap:12px;padding:12px 0 6px}
.desc p{margin:0}.desc a{font-size:12px}
.tools{padding:14px}.tools #search{flex:1;min-width:160px;max-width:360px}
.tools label{display:flex;align-items:center;gap:5px;white-space:nowrap}
.tools input[type=checkbox]{flex:none;width:15px;height:15px;accent-color:var(--teal)}
.track .left,.track .right{position:absolute;top:-2px;font:700 15px/20px system-ui}
.track .left{left:-10px}.track .right{right:-10px}
#count{margin-left:auto}.chartkey{padding:0 14px 11px}
.tablewrap{max-height:69vh;overflow:auto;border-radius:0 0 12px 12px;border-top:1px solid var(--rule)}
table{width:100%;border-spacing:0;border-collapse:separate;white-space:nowrap;font-size:13px}
th,td{padding:10px 9px;text-align:right;border-bottom:1px solid #e5ecef}
th{background:#edf3f5;position:sticky;top:0;z-index:2;color:#465f70;font-weight:600}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;padding-left:14px}
th:first-child{z-index:3}td:first-child{z-index:1;background:inherit;max-width:286px}
td:last-child,th:last-child{padding-right:14px}
th button,.arm,.bare{border:none;padding:0;background:transparent;color:inherit;font-weight:600}
th[aria-sort=ascending],th[aria-sort=descending]{color:var(--teal)}
tr{background:white}tr.base{background:#f0f4f9}tbody tr:hover{background:#f1f9f7}
.arm{font:600 13px/1.4 ui-monospace,Consolas,monospace;color:#11495d;text-align:left;white-space:normal;overflow-wrap:anywhere}
.arm:hover,.bare:hover{text-decoration:underline}
.caption{display:block;max-width:260px;text-overflow:ellipsis;overflow:hidden;font-size:12px;color:var(--muted)}
.bare{color:#346075;font-size:12px}
.pos{color:var(--teal)}.neg{color:var(--neg)}.flat{color:var(--muted)}
.effect{font-weight:700}
.badge{padding:3px 7px;border-radius:5px;font-size:12px}.badge.pos{background:var(--pale)}.badge.neg{background:#fcedea}.badge.flat{background:#edf2f5}
.plot{min-width:146px;width:17%;padding-inline:14px}
.axis,.track{position:relative;display:block;height:20px}
.axis{font-size:11px}.axis span{position:absolute;top:1px}.axis span:first-child{left:0}.axis span:nth-child(2){left:50%;transform:translateX(-50%)}.axis span:last-child{right:0}
.track:before{content:"";position:absolute;left:50%;width:1px;top:-20px;bottom:-20px;background:#b5c5cb}
.track i{position:absolute;top:9px;background:currentColor;height:2px}
.track i:before,.track i:after{content:"";position:absolute;top:-3px;height:8px;border-left:1px solid currentColor}
.track i:before{left:0}.track i:after{right:0}
.track b{position:absolute;top:6px;width:8px;height:8px;border-radius:100%;transform:translateX(-50%);background:currentColor;box-shadow:0 0 0 1px white}
dialog{padding:22px;max-width:min(94vw,580px);max-height:92vh;border:1px solid var(--rule);border-radius:14px;color:inherit}
dialog::backdrop{background:#102c3a66}
dialog h2{overflow-wrap:anywhere;max-width:82%}dialog p{margin:10px 0}dialog table{margin:14px 0;font-size:13px}dialog th,dialog td{padding:8px 6px}
.foot{font-size:12px;color:var(--muted)}.empty{text-align:center;padding:32px}
@media(max-width:890px){.metric{min-width:50%;padding:9px 14px}.metric:nth-child(3){border:0}.stats{padding:4px 0}.metric strong{font-size:21px}.desc{display:block}.desc p{margin-top:5px}.tools{padding:10px}#count{margin:0}.caption{max-width:165px}td:first-child{max-width:180px}.arm{max-width:164px}nav button{padding:6px 9px}th,td{padding-inline:7px}}
@media(max-width:540px){.metric{flex-basis:50%}.metric strong{font-size:18px}.metric small{font-size:11px}.tools #search{max-width:none;flex-basis:100%}.tools{gap:7px}.tablewrap{max-height:65vh}td:first-child{max-width:145px}.arm,.caption{max-width:130px}.chartkey{font-size:11px}dialog{padding:13px}dialog table{font-size:12px}dialog th,dialog td{padding:5px 2px}}
@media print{nav,.tools,dialog,.links{display:none}.tablewrap{max-height:none;overflow:visible}main{padding:0}table{font-size:10px}.plot{min-width:80px}}
</style>
</head>
<body>
<main>
<header>
<div><div class="eyebrow">HRSID　/　DEV705　·　实例分割</div><h1>RF-DETR 算子实验</h1>
<p>Seg Nano · 705 张开发集图像 · 1,782 个标注 · E24 EMA 基座 5202 与 5203</p></div>
<a href="./README.md">实验说明 ↗</a>
</header>
<noscript>请启用 JavaScript 查看内嵌数据和交互式区间图。</noscript>
<nav id="tabs" aria-label="实验组"></nav>
<section class="panel">
<div class="stats" id="stats"></div>
<details id="notes"><summary id="about">查看实验组说明与基线</summary><div id="descriptions"></div></details>
</section>
<p class="hint">ΔAP 相对各表指定基线计算，单位为 AP 点。汇总按行计数，含跨表复评。各组预算与初始条件可能不同。配置经过开发集筛选，区间未校正多次比较，不能据此确定因果或推断独立测试集表现。</p>
<section class="panel">
<div class="tools">
<input type="search" id="search" aria-label="搜索配置或算子" placeholder="搜索配置、位置或算子">
<select id="filter" aria-label="按增量与方向筛选">
<option value="any">全部方向</option><option value="up">两次均提升</option><option value="down">两次均下降</option>
<option value="mixed">方向不一致或持平</option><option value="plus">平均增量为正</option><option value="above">区间下限为正</option>
</select>
<label><input type="checkbox" id="showBase" checked>基线行</label>
<label><input type="checkbox" id="zoom">放大至 ±0.15</label>
<button id="reset">重置</button><span id="count" class="hint" aria-live="polite"></span>
</div>
<p class="hint chartkey">点击表头排序，点击配置查看明细。圆点为平均增量，横线为配对 95% 区间，竖线为零。图轴随筛选范围缩放，箭头表示超出显示范围。</p>
<div class="tablewrap" tabindex="0" aria-label="实验数据，可横向滚动">
<table aria-label="不同配置的掩膜 AP 与配对区间"><thead id="thead"></thead><tbody id="rows"></tbody></table>
<p id="empty" class="empty" hidden>未找到匹配项，请调整条件或重置。</p>
</div>
</section>
<div class="foot"><span>固定预测按来源分组配对重采样 1,000 次，每次先计算组内差值，再对两个基座取均值。区间不包含重新训练的不确定性。</span>
<div class="links" id="sources"></div></div>
</main>
<dialog id="detail" aria-labelledby="headline"><div class="line"><h2 id="headline"></h2><button id="close">关闭</button></div><div id="body"></div></dialog>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const data=JSON.parse(el("data").textContent), groups=Object.keys(data);
const all=groups.flatMap(g=>data[g].rows);
const baseline=g=>data[g].rows.find(r=>r.arm==="base");
const esc=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt=(v,n=3)=>v.toFixed(n);
const signed=(v,n=3)=>(v>0?"+":v<0?"−":"")+fmt(Math.abs(v),n);
const color=v=>v>0?"pos":v<0?"neg":"flat";
const csv=g=>'<a href="./results/'+g+'.csv">'+g+'.csv ↗</a>';
const interval=(r,n=3)=>"["+signed(r.lo,n)+", "+signed(r.hi,n)+"]";
const labels={up:"双升",down:"双降",mixed:"分歧 / 平",base:"基线"};
all.forEach((r,i)=>{
  r.id=i;
  const b=baseline(r.group), a=r.AP5202-b.AP5202, c=r.AP5203-b.AP5203;
  r.trend=r.arm==="base"?"base":a>0&&c>0?"up":a<0&&c<0?"down":"mixed";
});
const columns=[["arm","配置"],["delta","ΔAP"],["AP","平均 AP"],["group","实验组"],["AP5202","5202"],["AP5203","5203"],
  ["plot",""],["lo","95% 区间"],["trend","方向"],["AP75","AP75"],["AP90","AP90"]];
let group="all", by="delta", order=-1;
const groupsNow=()=>group==="all"?groups:[group];
function selectGroup(g){
  group=g;
  el("tabs").innerHTML=["all",...groups].map(k=>{
    const name=k==="all"?"全部实验":data[k].title;
    const n=all.filter(r=>r.arm!=="base"&&(r.group===k||k==="all")).length;
    return '<button data-g="'+k+'" aria-pressed="'+(group===k)+'">'+name+'<span>'+n+'</span></button>';
  }).join("");
  const gs=groupsNow(), base=gs.map(baseline);
  const variants=all.filter(r=>gs.includes(r.group)&&r.arm!=="base");
  const top=variants.slice().sort((a,b)=>b.delta-a.delta)[0];
  const metric=(label,value,sub,cls="")=>'<div class="metric"><p>'+label+'</p><strong class="'+cls+'">'+value+'</strong><small>'+sub+'</small></div>';
  const means=base.map(r=>r.AP);
  const level=base.length===1?fmt(means[0],5):fmt(Math.min(...means),5)+" – "+fmt(Math.max(...means),5);
  el("stats").innerHTML=metric(base.length===1?"基线 AP · "+data[gs[0]].reference:"各组基线 AP 范围",level,
      base.length===1?"5202 / 5203　"+fmt(base[0].AP5202)+" / "+fmt(base[0].AP5203):gs.length+" 组 · 各用表内指定基线")+
    metric("组内最大 ΔAP",top?signed(top.delta):"—",top?top.group+" · "+esc(top.arm):"无配置",top?color(top.delta):"")+
    metric("两次均提升",variants.filter(r=>r.trend==="up").length+" / "+variants.length,"两个基座各自高于基线")+
    metric("配对区间下限为正",variants.filter(r=>r.lo>0).length+" / "+variants.length,"按所选实验组的非基线行统计");
  el("about").textContent=gs.length===1?data[gs[0]].budget+"　·　查看组说明与基线":"查看各实验组的预算、基线与配置说明";
  el("descriptions").innerHTML=gs.map(k=>{
    const d=data[k], b=baseline(k);
    return '<div class="desc"><div><b>'+d.title+'</b><br>'+csv(k)+'</div><div><b>'+d.budget+
      '</b><p>'+d.note+'</p><small>基线 '+d.reference+'　·　均值 '+fmt(b.AP,6)+'　·　5202 为 '+fmt(b.AP5202,6)+'　·　5203 为 '+fmt(b.AP5203,6)+'</small></div></div>';
  }).join("");
  render();
}
function render(){
  const query=el("search").value.trim().toLowerCase(), f=el("filter").value;
  const rows=all.filter(r=>(group==="all"||r.group===group)
    &&(el("showBase").checked||r.arm!=="base")
    &&[r.group,data[r.group].title,r.arm,r.description].join(" ").toLowerCase().includes(query)
    &&(f==="any"||r.trend===f||(f==="plus"&&r.delta>0)||(f==="above"&&r.lo>0)));
  rows.sort((a,b)=>order*(typeof a[by]==="number"?a[by]-b[by]:a[by].localeCompare(b[by]))||a.id-b.id);
  const max=Math.max(.001,...rows.flatMap(r=>[Math.abs(r.lo),Math.abs(r.hi),Math.abs(r.delta)]));
  const unit=Math.pow(10,Math.floor(Math.log10(max))-1), extent=el("zoom").checked ? .15 : Math.ceil(max*1.05/unit)*unit;
  const pct=v=>50+50*v/extent+"%";
  const axis=fmt(extent,extent<.01?4:extent<.1?3:2);
  el("thead").innerHTML="<tr>"+columns.map(([key,title])=>{
    if(key==="plot")return '<th class="plot" aria-label="配对区间图"><div class="axis"><span>−'+axis+'</span><span>0</span><span>+'+axis+'</span></div></th>';
    const attr=key===by?(order===1?"ascending":"descending"):"none";
    return '<th scope="col" aria-sort="'+attr+'"><button data-sort="'+key+'">'+title+(key===by?(order===1?" ↑":" ↓"):"")+'</button></th>';
  }).join("")+"</tr>";
  el("rows").innerHTML=rows.map(r=>{
    const c=color(r.delta), base=r.arm==="base", sign=r.trend==="up"?"pos":r.trend==="down"?"neg":"flat";
    const summary=signed(r.delta,6)+"　"+interval(r,6);
    const left=Math.max(-extent,r.lo), right=Math.min(extent,r.hi);
    const bar=left<=right?'<i style="left:'+pct(left)+';width:'+50*(right-left)/extent+'%"></i>':'';
    const dot=Math.abs(r.delta)<=extent?'<b style="left:'+pct(r.delta)+'"></b>':'';
    const arrows=(r.lo< -extent?'<span class="left">←</span>':'')+(r.hi>extent?'<span class="right">→</span>':'');
    return '<tr class="'+(base?"base":"")+'"><td><button class="arm" data-id="'+r.id+'">'+esc(r.arm)+'</button>'+
      '<span class="caption" title="'+esc(r.description)+'">'+esc(r.description)+'</span></td>'+
      '<td class="effect '+c+'" title="'+summary+'">'+signed(r.delta)+'</td><td><b>'+fmt(r.AP)+'</b></td>'+
      '<td><button class="bare" data-g="'+r.group+'" title="查看'+data[r.group].title+'说明">'+r.group+'</button></td>'+
      '<td>'+fmt(r.AP5202)+'</td><td>'+fmt(r.AP5203)+'</td>'+
      '<td class="plot '+c+'" title="'+summary+'">'+
      '<div class="track">'+bar+dot+arrows+'</div></td>'+
      '<td title="'+summary+'">'+(base?"—":interval(r))+'</td><td><span class="badge '+sign+'">'+labels[r.trend]+'</span></td>'+
      '<td>'+fmt(r.AP75)+'</td><td>'+fmt(r.AP90)+'</td></tr>';
  }).join("");
  el("count").textContent=rows.filter(r=>r.arm!=="base").length+" 条配置 · "+rows.filter(r=>r.arm==="base").length+" 条基线";
  el("empty").hidden=rows.length>0;
  document.querySelector(".tablewrap").scrollTop=0;
}
function inspect(r){
  const d=data[r.group], b=baseline(r.group);
  el("headline").textContent=r.arm;
  const metrics=[["AP5202","5202 AP"],["AP5203","5203 AP"],["AP","平均 AP"],["AP75","AP75"],["AP90","AP90"]];
  el("body").innerHTML='<p><b>'+esc(r.description)+'</b></p><div>'+d.title+' · '+d.budget+' · 基线 '+d.reference+'</div>'+
    '<table><thead><tr><th>指标</th><th>基线</th><th>配置</th><th>差值</th></tr></thead><tbody>'+
    metrics.map(([k,title])=>'<tr><td>'+title+'</td><td>'+fmt(b[k],5)+'</td><td>'+fmt(r[k],5)+
    '</td><td class="'+color(r[k]-b[k])+'">'+signed(r[k]-b[k],5)+'</td></tr>').join("")+
    '</tbody></table>'+(r.arm==="base"?"":'<p>平均 ΔAP 的配对 95% 区间为 '+interval(r,5)+'。</p>')+
    '<p>'+d.note+'</p><p>AP 按 IoU 0.50 到 0.95 的十个阈值取均值。AP75、AP90 分别按 0.75、0.90 计算，表中均为两个基座的平均值。方向按未舍入的组内差值判定。</p>'+csv(r.group);
  el("detail").showModal();
}
document.addEventListener("click",e=>{
  const btn=e.target.closest("button");
  if(!btn)return;
  const {g,sort,id}=btn.dataset;
  if(g){
    const describe=btn.classList.contains("bare");
    selectGroup(g);
    if(describe){el("notes").open=true;el("notes").scrollIntoView({block:"center"});}
  }else if(sort){
    order=sort===by?-order:["arm","group","trend"].includes(sort)?1:-1;
    by=sort;render();
    el("thead").querySelector('[data-sort="'+sort+'"]').focus({preventScroll:true});
  }else if(id!==undefined)inspect(all[Number(id)]);
});
el("reset").onclick=()=>{
  el("filter").value="any";el("search").value="";el("showBase").checked=true;
  el("zoom").checked=false;by="delta";order=-1;selectGroup("all");
};
el("close").onclick=()=>el("detail").close();
el("search").oninput=render;el("filter").onchange=render;el("showBase").onchange=render;el("zoom").onchange=render;
el("sources").innerHTML=groups.map(csv).join(" ");
selectGroup("all");
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="实验 CSV 目录")
    parser.add_argument("--out", required=True, type=Path, help="输出 HTML，建议与 README.md 同目录")
    args = parser.parse_args()
    if args.out.suffix.lower() not in {".html", ".htm"}:
        parser.error("--out 必须为 HTML 文件")
    try:
        data = read_results(args.results)
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(PAGE.replace("__PAYLOAD__", payload), encoding="utf-8")
    print(f"{args.out} ({len(data)} groups, {sum(len(g['rows']) for g in data.values())} rows)")


if __name__ == "__main__":
    main()
