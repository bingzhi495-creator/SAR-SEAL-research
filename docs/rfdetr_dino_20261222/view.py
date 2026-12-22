"""Generate a self-contained RF-DETR joint training report (Python 3.8+)."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


LABELS = {
    "base": "原始 RF-DETR Seg Nano",
    "anchor": "已训 LIE 细节头与 65% 质量分数，未续训",
    "head": "仅续训细节头与质量头",
    "late": "联合续训，解冻 DINO 末 3 块",
    "full": "联合续训，解冻 DINO 全 12 块",
    "plain6": "第 6 块普通卷积对照",
    "lie6": "第 6 块原图 LIE",
    "cells6": "第 6 块保留块内九格",
    "pooled6": "第 6 块九格求均值后复制",
    "bridge6": "第 6 块九格跨接掩膜",
    "misaligned6": "九格跨接，图像条件循环移位",
    "graybridge6": "九格跨接，灰度替代 LIE",
    "multi": "四处组合接入",
}
for block in (3, 6, 9):
    LABELS["sar" + str(block)] = "第 {} 块局部归一化 LIE".format(block)

CONTROLS = ("anchor", "full")


def read_results(folder):
    def load(filename):
        return json.loads((folder / filename).read_text(encoding="utf-8-sig"))

    summary = load("summary.json")
    external = load("reserve.json")
    trained = load("trained.json")
    cases = summary["cases"]
    if not cases or "anchor" not in cases:
        raise ValueError("summary.json 缺少 anchor")
    pairs = {}
    for pair in [case["vs_ref"] for case in cases.values()] + summary["comparisons"]:
        pairs[pair["candidate"], pair["control"]] = pair

    def average(name, seeds, key="AP", reserve=False):
        bank = external["results"].get(name, {}) if reserve else cases[name]["seeds"]
        if not seeds or any(s not in bank for s in seeds):
            return None
        values = [bank[s]["metrics"][key] for s in seeds]
        if any(v is None for v in values):
            return None
        if not all(math.isfinite(v) for v in values):
            raise ValueError("{} 的 {} 含无效数字".format(name, key))
        return mean(values)

    def contrast(name, ref, seeds):
        # Never subtract case means drawn from different checkpoint rosters.
        common = [s for s in seeds if s in cases.get(ref, {}).get("seeds", {})]
        if not common:
            return None
        a, b = average(name, common), average(ref, common)
        result = dict(seeds=common, delta=a - b, candidate=a, control=b, interval=None)
        if name == ref:
            return result
        for key, sign in (((name, ref), 1), ((ref, name), -1)):
            pair = pairs.get(key)
            if not pair:
                continue
            # Multi-seed limits must come from the joint draws, never averaged endpoints.
            stats = None
            if len(common) == 1:
                stats = pair["by_seed"].get(common[0])
            if not stats and sorted(pair["common_seeds"]) == common:
                stats = pair["paired_mean"]
            if not stats:
                continue
            ap = stats["AP"]
            if abs(sign * ap["delta"] - result["delta"]) > 1e-8 or ap["lo"] > ap["hi"]:
                raise ValueError("{} 与 {} 的配对结果不一致".format(name, ref))
            result["interval"] = [ap["lo"], ap["hi"]] if sign == 1 else [-ap["hi"], -ap["lo"]]
            break
        return result

    def row(name, seeds):
        metrics = {k: average(name, seeds, k) for k in ("AP", "AP75", "AP90")}
        metrics["reserve"] = average(name, seeds, reserve=True)
        return dict(name=name, label=LABELS.get(name, name), seeds=seeds, metrics=metrics,
                    contrasts={ref: contrast(name, ref, seeds) for ref in CONTROLS})

    rows, single, training = [], {}, {}
    for name, case in cases.items():
        seeds = sorted(case["seeds"])
        if not seeds or len(seeds) != case["n_seeds"]:
            raise ValueError("{} 的种子记录不一致".format(name))
        rows.append(row(name, seeds))
        single[name] = {s: row(name, [s]) for s in seeds}
        training[name] = {}
        for s in seeds:
            info = trained.get(name, {}).get(s)
            if not info:
                continue
            if info["name"] != name or str(info["seed"]) != s:
                raise ValueError("{} 的训练记录种子不一致".format(name))
            trace = {k: int(info[k]) for k in ("limit", "steps", "init", "depth", "matched")}
            trace["sites"] = info["sites"]
            trace["params"] = sum(g["count"] for g in info["groups"].values())
            trace["active"] = info["groups"].get("dino", {}).get("active_blocks", [])
            training[name][s] = trace
    metadata = {k: summary[k] for k in ("split", "images", "annotations", "groups", "draws")}
    metadata["external"] = {k: external[k] for k in ("dataset", "images", "annotations", "groups")}
    return dict(meta=metadata, rows=rows, single=single, training=training)


PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RF-DETR · DINO 联合训练对照</title>
<style>
:root{--ink:#183242;--muted:#536b79;--line:#d8e4e7;--green:#046a58;--orange:#a33c22;--soft:#f1f7f7}
*{box-sizing:border-box}
body{margin:0;background:#f5f8f9;color:var(--ink);font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1440px;margin:auto;padding:28px clamp(14px,3vw,48px)}
header,.line,nav,.tools{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header,.line{justify-content:space-between}
header{padding-bottom:20px}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,33px);line-height:1.5}h2{font-size:18px}
small,p,.hint{color:var(--muted)}small,.hint{font-size:12px}
.brand{font-size:12px;color:var(--green);font-weight:700;letter-spacing:1.5px}
.key{padding:9px 15px 9px 16px;border-left:3px solid #249988;background:#eaf4f2;font-size:13px}
.key code{display:inline-block;width:58px;font-size:14px;color:var(--green);font-weight:bold}
input,button,select{font:inherit;color:inherit;background:white;border:1px solid #c9d8df;border-radius:7px;padding:7px 12px}
button,select,summary{cursor:pointer}
button:hover,select:hover{background:#ecf5f4}
button[aria-pressed=true]{background:#173e50;color:white;border-color:#173e50}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #287ba1;outline-offset:2px}
nav{margin-right:auto;gap:6px}
.tools{padding:14px 0;border-block:1px solid var(--line);margin-bottom:10px}
input{min-width:0;max-width:100%}
.panel{background:white;border:1px solid var(--line);border-radius:12px;margin:18px 0;overflow:hidden}
.panel .line{padding:14px 18px}
.clip{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:13px}
th{background:#edf3f6;color:#47616f;font-weight:600}
th,td{border-top:1px solid #e3ebee;padding:10px 13px}
th:first-child,td:first-child{text-align:left;padding-left:18px}
tbody tr:hover{background:#f1faf8}
tr.ref{background:#f6f9fc}
td small{display:block}
.name{display:block;border:none;padding:0;background:none;color:#134f63;font:700 14px/1.6 ui-monospace,Consolas,monospace}
.name:hover{text-decoration:underline}
.ap{font-weight:700;font-size:15px}
.delta{display:inline-block;font-size:14px;font-weight:700;border-radius:4px;padding:1px 6px}
.up{color:var(--green);background:#e3f5ee}.down{color:var(--orange);background:#fcece5}
.tag{font-size:12px;margin-right:6px;color:var(--muted)}
.note{padding:15px 18px;background:var(--soft);border:1px solid var(--line);border-radius:10px}
.note summary{font-weight:600}.note p{margin-top:7px;font-size:13px}
dialog{color:inherit;max-width:min(94vw,760px);max-height:94vh;border:1px solid var(--line);border-radius:14px;padding:20px}
dialog::backdrop{background:#0e233563}
dialog .clip,dialog p{margin-top:12px}
dialog h2{max-width:80%;overflow-wrap:anywhere}
dialog table{font-size:13px}
.training{border-left:3px solid #8db7bd;padding-left:10px;font-size:13px}
footer{font-size:12px;color:var(--muted);margin-top:14px}
@media(max-width:1020px){th,td{padding:9px}.panel .line{padding:12px}.tools nav{width:100%}}
@media(max-width:760px){
 main{padding-top:16px}.key{width:100%}.tools input{width:100%}button,select{font-size:13px;padding:7px 9px}
 .panel table,.panel tbody{display:block}.panel thead{display:none}
 .panel tr{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--line);padding:10px 12px;gap:7px}
 .panel td,.panel td:first-child{text-align:left;border:none;padding:0;white-space:normal;min-width:0;overflow-wrap:anywhere}
 .panel td:first-child{grid-column:1/-1}
 .panel td:not(:first-child):before{content:attr(data-key);display:block;font-weight:400;font-size:11px;color:var(--muted)}
 .panel td:last-child,.panel td:nth-last-child(2){grid-column:span 2}
 .panel td small{font-size:11px}
 .panel td:nth-last-child(-n+2){padding-top:6px;border-top:1px dashed var(--line)}
 dialog{padding:13px}dialog table{font-size:12px}
}
@media print{.tools,dialog{display:none}.panel,.clip{overflow:visible}tr{break-inside:avoid}table{font-size:10px}th,td{padding:6px}}
</style></head>
<body>
<main>
<header><div><div class="brand">RF-DETR SEG NANO　/　实例分割</div>
<h1>DINO 联合训练对照</h1><p id="cohort"></p></div>
<div class="key"><div><code>anchor</code>已训双头，尚未续训</div>
<div><code>full</code>直接联合续训，解冻全部 12 块</div></div></header>
<noscript>请启用 JavaScript 查看内嵌的实验数据。</noscript>
<div class="tools">
<nav id="tabs" aria-label="选择基座种子"></nav>
<input type="search" id="search" placeholder="搜索配置或算子" aria-label="搜索配置或算子">
<select id="order" aria-label="表内排序">
<option value="record">按实验顺序</option><option value="AP">按 HRSID AP 降序</option>
<option value="AP75">按 AP75 降序</option><option value="AP90">按 AP90 降序</option>
<option value="reserve">按外部 AP 降序</option>
</select>
<button id="reset">重置</button></div>
<p class="hint">不同种子组合分表呈现。点击配置可看逐种子差值与训练记录。ΔAP 使用共同种子，正值表示高于对照，括号内为配对 95% 区间。</p>
<section id="results" aria-live="polite"></section>
<details class="note" open><summary>如何解读这些对照</summary>
<p>HRSID 掩膜 AP 按 COCO 规则计算，每图最多 100 个预测。AP75 和 AP90 分别使用 IoU 0.75 和 0.90。表中增量均为 HRSID AP 点，细节头和质量头来自同一基座的已训练权重。</p>
<p id="method"></p><p id="reserve"></p>
</details>
<footer>数据来自 summary.json、reserve.json 和 trained.json。页面可离线使用。</footer>
</main>
<dialog id="detail" aria-labelledby="title"><div class="line"><h2 id="title"></h2><button id="close">关闭</button></div><div id="content"></div></dialog>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const d=JSON.parse(el("data").textContent), m=d.meta;
const order=[...new Set(d.rows.flatMap(r=>r.seeds))].sort();
const esc=v=>String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt=(v,n=3)=>v==null?"—":v.toFixed(n);
const signed=(v,n=3)=>(v>0?"+":v<0?"−":"")+fmt(Math.abs(v),n);
const controls=["anchor","full"];
const keys=["AP","AP75","AP90","reserve"];
const columns=["配置","HRSID AP","AP75","AP90","外部 AP","ΔAP 对 anchor","ΔAP 对 full"];
const seedName=seeds=>seeds.join(" + ");
const headings=names=>"<thead><tr>"+names.map(t=>"<th>"+t+"</th>").join("")+"</tr></thead>";
let scope="all";
el("cohort").textContent="HRSID "+m.split+"　·　"+m.images+" 张图像　·　"+m.annotations.toLocaleString("zh-CN")+" 个标注";
el("method").textContent="按 "+m.groups+" 个来源前缀配对重采样 "+m.draws.toLocaleString("zh-CN")+" 次。每次先计算同一种子的差值，再对共同种子求均值。区间只反映固定预测的抽样变化，未包含重新训练和开发集选型的不确定性。缺少配对记录时只列点差。";
el("reserve").textContent="外部 AP 来自 Instance-RSDD 作者训练子集，共 "+m.external.images+" 张图像、"+m.external.annotations+" 个标注。仅展示与本行相同种子齐全的结果，供迁移观察。";
function delta(r,control,n=3){
  if(r.name===control)return '<span class="hint">参照项</span>';
  const c=r.contrasts[control];
  if(!c)return '<span class="hint">无共同种子</span>';
  const partial=c.seeds.length!==r.seeds.length;
  const tag=partial?'<span class="tag">仅 '+esc(seedName(c.seeds))+'</span>':"";
  const ci=c.interval?"["+c.interval.map(v=>signed(v,n)).join(", ")+"]":"区间未提供";
  const tip=seedName(c.seeds)+"　"+fmt(c.candidate,6)+" − "+fmt(c.control,6);
  return tag+'<span title="'+esc(tip)+'" class="delta '+(c.delta>0?"up":c.delta<0?"down":"")+'">'+signed(c.delta,n)+'</span><small>'+ci+'</small>';
}
function row(r){
  const i=d.rows.findIndex(v=>v.name===r.name);
  const config='<button class="name" data-index="'+i+'">'+esc(r.name)+'</button><small>'+esc(r.label)+'</small>';
  const cells=[config,...keys.map(k=>fmt(r.metrics[k])),...controls.map(k=>delta(r,k))];
  return '<tr class="'+(controls.includes(r.name)?"ref":"")+'">'+cells.map((v,j)=>
    '<td data-key="'+columns[j]+'" class="'+(j===1?"ap":"")+'">'+v+'</td>').join("")+'</tr>';
}
function render(){
  const q=el("search").value.toLowerCase().trim(), k=el("order").value;
  const inputs=scope==="all"?d.rows:d.rows.map(r=>d.single[r.name][scope]).filter(Boolean);
  const groups=new Map();
  for(const r of inputs){
    if(!(r.name+" "+r.label).toLowerCase().includes(q))continue;
    const key=seedName(r.seeds);
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(r);
  }
  el("tabs").innerHTML=["all",...order].map(s=>'<button data-seed="'+esc(s)+'" aria-pressed="'+
    (scope===s)+'">'+(s==="all"?"按种子分组":"仅 "+esc(s))+'</button>').join("");
  const sections=[...groups.values()].sort((a,b)=>b[0].seeds.length-a[0].seeds.length);
  el("results").innerHTML=sections.map(rows=>{
    const seeds=rows[0].seeds;
    if(k!=="record")rows.sort((a,b)=>(b.metrics[k]??-1)-(a.metrics[k]??-1));
    const desc=seeds.length>1?"双基座均值":"单基座结果";
    const refs=controls.map(key=>{
      const values=seeds.map(s=>d.single[key]?.[s]?.metrics.AP);
      const value=values.every(Number.isFinite)?values.reduce((x,y)=>x+y,0)/seeds.length:null;
      return key+" "+fmt(value);
    });
    const hdr='<div class="line"><h2>'+desc+'　'+esc(seedName(seeds))+'</h2><span class="hint">'+rows.length+
      ' 项 · 同种子参照 AP　'+refs.join('　')+'</span></div>';
    return '<article class="panel">'+hdr+'<div class="clip"><table>'+headings(columns)+
      '<tbody>'+rows.map(row).join("")+'</tbody></table></div></article>';
  }).join("")||'<div class="panel"><p class="line">没有匹配的配置，请调整筛选条件。</p></div>';
}
function inspect(index){
  const r=d.rows[index], name=r.name;
  const seeds=scope==="all"?r.seeds:[scope];
  const train=d.training[name];
  el("title").textContent=name;
  let html='<p>'+esc(r.label)+'</p><div class="clip"><table>'+
    headings(["种子",...columns.slice(1)])+'<tbody>';
  for(const seed of seeds){
    const item=d.single[name][seed];
    html+='<tr><td>'+esc(seed)+'</td>'+keys.map(k=>'<td>'+fmt(item.metrics[k],4)+'</td>').join("")+
      controls.map(c=>'<td>'+delta(item,c,4)+'</td>').join("")+'</tr>';
  }
  html+='</tbody></table></div>';
  for(const seed of seeds){
    const t=train[seed];
    if(!t)continue;
    const sites=t.sites.length?" · 接入 "+esc(t.sites.join("、")):"";
    const blocks=t.active.length?" · 第 2 步有梯度的 DINO 块为 "+esc(t.active.join("、")):"";
    html+='<p class="training"><b>'+esc(seed)+'</b>　FIT '+t.limit+' 张 · '+t.matched+' 次匹配 · '+
      t.steps+' 步 · 初始化 '+t.init+' · '+t.params.toLocaleString("zh-CN")+' 个训练参数'+sites+blocks+'</p>';
  }
  if(!seeds.some(s=>train[s]))html+='<p>此项未附本轮续训记录。</p>';
  html+='<p class="hint">每个增量只减去同一种子的参照 AP。双基座区间由配对重采样直接估计，不对上下界求均值。</p>';
  el("content").innerHTML=html;
  el("detail").showModal();
}
document.addEventListener("click",event=>{
  const btn=event.target.closest("button");
  if(!btn)return;
  if(btn.dataset.seed){scope=btn.dataset.seed;render();}
  if(btn.dataset.index!==undefined)inspect(Number(btn.dataset.index));
});
el("close").onclick=()=>el("detail").close();
el("reset").onclick=()=>{scope="all";el("order").value="record";el("search").value="";render();};
el("search").oninput=render;
el("order").onchange=render;
render();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() not in (".html", ".htm"):
        parser.error("--out 必须为 HTML 文件")
    try:
        report = read_results(args.results)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print("{} cases -> {}".format(len(report["rows"]), args.out))


if __name__ == "__main__":
    main()
