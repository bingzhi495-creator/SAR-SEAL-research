"""Build the standalone HRSID results viewer from released JSON files."""

import argparse
import hashlib
import json
import math
from pathlib import Path


METRICS = ("AP", "AP50", "AP75", "AP90", "AP95", "APs", "APm", "APl", "AR100")
ARMS = {
    "weak_q": "主方案 · 混合掩膜、重评分与额外候选",
    "ref": "本地参照 · 原候选策略",
    "no_native": "移除自研掩膜分支",
    "no_inverse": "移除逆向轮廓分支",
    "weak_one": "混合与重评分 · 每簇单掩膜",
    "one": "本地参照 · 每簇单掩膜",
    "weak_ref": "混合与重评分 · 原候选策略",
    "score_only": "仅重评分与额外候选",
    "alt_none": "质量指数 0.5 · 每簇单掩膜",
    "alt_ref": "质量指数 0.5 · 原候选策略",
    "f_b": "原评分、混合掩膜与额外候选",
    "b_single": "原评分与混合掩膜 · 每簇单掩膜",
    "b_original": "原评分与混合掩膜 · 原候选策略",
    "direct": "不使用质量和确定性评分",
    "trio": "三个提示掩膜分支",
    "unaligned": "三个提示分支 · 未对齐",
    "r50": "R50 提示掩膜",
    "dino": "DINO 提示掩膜",
    "polygon": "自研头 · 整数轮廓",
    "local": "自研头 · 局部网格",
}
CONTRASTS = {
    ("weak_q", "ref"): "主方案总体变化",
    ("weak_q", "no_native"): "自研掩膜分支",
    ("weak_one", "one"): "每簇单掩膜",
    ("weak_ref", "ref"): "沿用原候选策略",
    ("weak_q", "weak_ref"): "额外候选",
    ("weak_q", "no_inverse"): "逆向轮廓分支",
    ("weak_q", "score_only"): "混合掩膜",
    ("weak_q", "f_b"): "重评分",
    ("b_single", "one"): "原评分下每簇单掩膜",
    ("b_original", "ref"): "原评分与原候选策略",
    ("one", "direct"): "质量与确定性评分",
    ("one", "trio"): "像素修正",
    ("trio", "unaligned"): "掩膜对齐",
}


def read_split(folder, split, file_name):
    raw = (folder / file_name).read_bytes()
    report = json.loads(raw)
    pairs = json.loads((folder / ("pairs_" + split + ".json")).read_bytes())
    if pairs["source_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError(file_name + " 与配对结果中的源文件摘要不符")
    if (report["split"] != split or report["base"] != "ref"
            or report["metric"] != "COCO segm" or report["units"] != "percent"
            or report["max_dets"] != [1, 10, 100]
            or any(report[k] != pairs[k] for k in ("split", "draws", "groups", "weights_sha256"))):
        raise ValueError(file_name + " 评估设置与预期或配对结果不符")
    results = report["results"]
    if set(results) != set(ARMS):
        raise ValueError(file_name + " 方案清单与预期不符")
    arms = {}
    for key, row in results.items():
        metrics = {k: row["metrics"][k] for k in METRICS}
        count = row["detections"]
        if not all(0 <= x <= 100 for x in metrics.values()) or not isinstance(count, int) or count < 0:
            raise ValueError(file_name + " 无效的指标或候选数 " + key)
        arms[key] = dict(metrics=metrics, count=count)
    comparisons = {(p["arm"], p["control"]): p["paired"] for p in pairs["comparisons"]}
    if set(comparisons) != set(CONTRASTS) or len(pairs["comparisons"]) != len(CONTRASTS):
        raise ValueError(file_name + " 配对清单与预期不符")
    rows = []
    for (a, b), label in CONTRASTS.items():
        paired = comparisons[a, b]
        for k in METRICS[:3]:
            stats = paired[k]
            delta = arms[a]["metrics"][k] - arms[b]["metrics"][k]
            if not math.isclose(stats["delta"], delta, abs_tol=1e-8) or not stats["lo"] <= stats["hi"]:
                raise ValueError(file_name + " 配对差值或区间异常 " + label + " " + k)
        rows.append(dict(a=a, b=b, label=label, paired=paired))
    return dict(arms=arms, pairs=rows, **{k: report[k] for k in ("images", "annotations", "groups", "draws")})


def render(folder):
    data = {"val": read_split(folder, "val", "lock_val.json")}
    if (folder / "official.json").exists() or (folder / "pairs_test.json").exists():
        data["test"] = read_split(folder, "test", "official.json")
    payload = json.dumps(dict(data=data, names=ARMS, metrics=METRICS),
                         ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__RESULTS__", payload.replace("<", "\\u003c"))


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HRSID 舰船实例分割 · 配对实验</title>
<style>
:root{--ink:#102b40;--light:#5a6d7b;--rule:#dde6e9;--teal:#00745e;--rust:#ae4620;--mint:#e4f6ef}
*{box-sizing:border-box}
body{margin:0;background:#f1f5f6;color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1190px;margin:auto;padding:22px}
header,.bar,.line,.tools,.switch{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar,.line{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:23px;letter-spacing:-.04em}h2{font-size:17px}
.tag{letter-spacing:.12em;font-size:11px;font-weight:750;color:var(--teal)}
button,input,select{font:inherit;color:inherit;background:white;border:1px solid #bccbd1;border-radius:7px;padding:6px 11px}
button,select{cursor:pointer}button:hover:enabled{background:var(--mint)}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #27a88a;outline-offset:2px}
.switch{padding:3px;background:#e0e8eb;border-radius:10px;gap:2px}
.switch button{background:transparent;border:0;font-weight:600}
.switch [aria-pressed=true],.switch [aria-pressed=true]:hover:enabled{background:var(--ink);color:white}
button:disabled{opacity:.5;cursor:default}
section,aside{margin-top:14px;background:white;border-radius:15px;border:1px solid var(--rule);padding:16px 20px}
.hero{background:#123149;color:white;border:none;padding:19px 22px}
.hero .line{color:#c0d7e3;font-size:13px}
.hero strong{color:#96edd1}
.kpis{display:grid;grid-template-columns:1fr 1fr 1.6fr 1.5fr;margin:16px 0;gap:14px}
.kpis div+div{border-left:1px solid #456075;padding-left:20px}
.kpis small{display:block;font-size:13px;color:#cedee6}
.kpis b{display:block;font-size:clamp(22px,2.6vw,34px);line-height:1.38;letter-spacing:-.03em}
.kpis div:first-child b{color:#9af2d2}
.hero p{border-top:1px solid #456075;padding-top:10px;font-size:13px;color:#e0edf4}
aside{background:#fff9ed;border-color:#ecdcb8;font-size:13px}a{color:#0a5a77;text-underline-offset:3px}
.note{font-size:12.5px;color:var(--light);margin:6px 0}.table{overflow-x:auto;margin:8px 0}
table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:13px;text-align:right}
td,th{padding:8px 10px;border-bottom:1px solid var(--rule)}
thead th{font-size:12px;color:var(--light);font-weight:550;background:#f6f9fa}
tbody th,.left{text-align:left}
tbody tr:hover{background:#f1f7f8}
.focus{background:var(--mint)}.base{background:#eff4f7}
code{font:600 13px ui-monospace,Consolas,monospace}
.pos{color:var(--teal)}.neg{color:var(--rust)}.neutral{color:var(--light)}
.plot{min-width:165px;width:30%}
.track{position:relative;height:18px;background:linear-gradient(to right,transparent calc(50% - .5px),#96a8b1 calc(50% - .5px),#96a8b1 calc(50% + .5px),transparent calc(50% + .5px))}
.track i,.track b{position:absolute;top:7px;height:4px;border-radius:8px;background:currentColor}
.track b{height:10px;width:10px;top:4px;transform:translateX(-50%);box-shadow:0 0 0 1px #fff}
.axis{display:flex;justify-content:space-between}
.tools{gap:7px;font-size:13px}input{width:185px}
#more{font-size:12px;padding:4px 9px}
#counts{font-size:13px;color:var(--light)}
footer{font-size:12px;color:var(--light);margin:14px 3px}
@media(max-width:770px){
main{padding:12px}section,aside,.hero{padding:14px}
.kpis{grid-template-columns:1fr 1fr}.kpis div:nth-child(3){border:0;padding-left:0}
h1{font-size:20px}.switch button{padding:6px 8px}td,th{padding:7px}
.table th:first-child{position:sticky;left:0;background:#f6f9fa;z-index:1}
.table .focus th:first-child{background:var(--mint)}
}
@media print{main{max-width:none;padding:0}.table{overflow:visible}td,th{font-size:10px;padding:4px}tr{break-inside:avoid}body{print-color-adjust:exact}}
</style>
<main>
<header>
<div><div class="tag">HRSID &nbsp; / &nbsp; COCO SEGM</div><h1>舰船实例分割 · 配对实验</h1></div>
<div class="switch" aria-label="评估划分">
<button id="val">锁定验证集</button><button id="test">历史官方测试集</button>
</div>
</header>
<section class="hero" aria-live="polite">
<div class="line"><strong id="context"></strong><span id="size"></span></div>
<div class="kpis">
<div><small id="primary"></small><b id="main"></b><small>预先选定的主方案</small></div>
<div><small id="reference"></small><b id="ref"></b><small>本地参照配方</small></div>
<div><small>主方案 − 参照 · 点</small><b id="delta"></b><small id="ci"></small></div>
<div><small>输出候选 · 主方案 / 参照</small><b id="candidates"></b><small id="ratio"></small></div>
</div>
<p>主方案同时改变掩膜融合、重评分和备用候选数量。总增益无法单独归给自研分支。用下表的移除分支、每簇单掩膜和原候选策略三组对照分别检查。</p>
</section>
<aside id="external" hidden>
<strong>作者报告的历史测试集掩膜 AP</strong> &nbsp;
<a href="https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO" target="_blank" rel="noopener">RSI4EO</a>
论文 68.68，公开版本 68.51 &nbsp; · &nbsp;
<a href="https://github.com/Evarray/LFG-Net#performance-on-hrsid" target="_blank" rel="noopener">LFG-Net*</a> 63.9
<p>本地 ref 只复用了部分公开组件。数据使用、初始化和训练推理预算尚未统一，数值高低不能证明同条件胜出或达到 SOTA。历史测试集也不能充当新的盲测。</p>
</aside>
<section>
<div class="bar">
<h2>配对差值 <span class="note">　前者 − 后者，单位为点</span></h2>
<label class="tools">全页指标 <select id="metric"></select></label>
</div>
<p class="note" id="legend"></p>
<div class="table" tabindex="0" aria-label="配对差值，可横向滚动">
<table>
<thead><tr><th class="left">检验内容</th><th class="left">方案 / 对照</th><th>差值</th>
<th class="plot"><div class="axis"><span id="min"></span><span>0</span><span id="max"></span></div></th>
<th>95% 区间</th><th>候选数变化</th></tr></thead>
<tbody id="paired"></tbody>
</table>
</div>
<div class="line"><button id="more" aria-controls="paired"></button><span class="note" id="bootstrap"></span></div>
</section>
<section>
<div class="bar">
<h2>方案明细　<span id="counts" aria-live="polite"></span></h2>
<div class="tools">
<input type="search" id="query" aria-label="按方案名或说明搜索" placeholder="搜索方案名或说明">
<select id="filter" aria-label="按相对参照变化筛选">
<option value="all">全部方案</option><option value="key">核心对照</option>
<option value="up">高于 ref</option><option value="down">低于 ref</option>
</select>
<select id="sort" aria-label="排序">
<option value="default">主方案优先</option><option value="high">指标从高到低</option><option value="low">指标从低到高</option><option value="count">候选从少到多</option>
</select><button id="reset">重置</button>
</div>
</div>
<div class="table" tabindex="0" aria-label="全部方案，可横向滚动">
<table><thead><tr><th class="left">方案</th><th id="value"></th><th>相对 ref</th><th>输出候选</th><th>候选 / 图</th><th class="left">配方摘要</th></tr></thead>
<tbody id="rows"></tbody></table>
</div>
<p class="note">指标以百分数显示。差值使用未舍入的数值计算。筛选和排序仅影响方案明细，主方案始终为 weak_q。</p>
</section>
<footer id="foot"></footer>
<noscript>请启用浏览器 JavaScript，所有实验数据均已嵌入此页。</noscript>
</main>
<script type="application/json" id="payload">__RESULTS__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const {data,names,metrics} = JSON.parse($('payload').textContent);
const fmt = n => n.toFixed(3);
const num = n => n.toLocaleString('en-US');
const signed = (n,format=fmt) => (n>0?'+':n<0?'−':'')+format(Math.abs(n));
const interval = v => '['+signed(v.lo)+', '+signed(v.hi)+']';
const keyArms = ['weak_q','ref','no_native','weak_one','one','weak_ref'];
let split = data.test?'test':'val', expanded = false;
$('metric').innerHTML = metrics.map(k=>'<option>'+k+'</option>').join('');
$('test').disabled = !data.test;
if (!data.test) $('test').textContent = '历史官方测试集 · 未载入';

function renderPairs(report,k){
  const hasCI = metrics.slice(0,3).includes(k);
  const pairs = expanded ? report.pairs : report.pairs.slice(0,5);
  const arms = report.arms;
  const points = pairs.map(p=>p.paired[k] || {delta:arms[p.a].metrics[k]-arms[p.b].metrics[k]});
  const scale = Math.max(0.001, ...points.flatMap(v=>[v.delta,v.lo||0,v.hi||0].map(Math.abs)));
  const limit = Math.ceil(scale*110)/100;
  const x = n => 50+50*n/limit;
  $('min').textContent = '−'+limit.toFixed(2);
  $('max').textContent = '+'+limit.toFixed(2);
  $('legend').textContent = hasCI ? '圆点为观测差值，横线为配对 95% 区间。绿色区间在零以上，橙色在零以下，灰色包含零。' :
    '仅展示观测差值。原始报告只提供 AP、AP50 和 AP75 的配对区间。';
  $('paired').innerHTML = pairs.map((p,i)=>{
    const v = points[i], c = !hasCI?'neutral':v.lo>0?'pos':v.hi<0?'neg':'neutral';
    const line = hasCI?'<i style="left:'+x(v.lo)+'%;width:'+(x(v.hi)-x(v.lo))+'%"></i>':'';
    return '<tr class="'+(i===0?'focus':'')+'"><th scope="row">'+p.label+'</th><td class="left"><code>'+p.a+
      '</code> / <code>'+p.b+'</code></td><td class="'+c+'"><b>'+signed(v.delta)+'</b></td><td>'+
      '<div aria-hidden="true" class="track '+c+'">'+line+'<b style="left:'+x(v.delta)+'%"></b></div></td>'+
      '<td>'+(hasCI?interval(v):'—')+'</td><td>'+signed(arms[p.a].count-arms[p.b].count,num)+'</td></tr>';
  }).join('');
  $('more').textContent = expanded?'收起至 5 组':'展开全部 '+report.pairs.length+' 组';
  $('more').setAttribute('aria-expanded',String(expanded));
  $('bootstrap').textContent = hasCI ? '固定预测，按 '+report.groups+' 个场景前缀配对重采样 '+num(report.draws)+' 次。百分位区间不含重训变异。':'';
}

function renderRows(){
  const {arms,images} = data[split], k = $('metric').value;
  const q = $('query').value.toLowerCase().trim(), f = $('filter').value;
  const score = id => arms[id].metrics[k], diff = id => score(id)-score('ref');
  const ids = Object.keys(names).filter(id=>{
    if (!(id+' '+names[id]).toLowerCase().includes(q)) return false;
    return f==='all'||(f==='key'&&keyArms.includes(id))||(f==='up'&&diff(id)>0)||(f==='down'&&diff(id)<0);
  });
  const order = $('sort').value;
  if(order==='count') ids.sort((a,b)=>arms[a].count-arms[b].count);
  if(order==='high'||order==='low') ids.sort((a,b)=>(score(a)-score(b))*(order==='high'?-1:1));
  $('counts').textContent = ids.length+' / '+Object.keys(names).length;
  $('value').textContent = k+' (%)';
  $('rows').innerHTML = ids.map(id=>{
    const className = id==='weak_q'?'focus':id==='ref'?'base':'';
    return '<tr class="'+className+'"><th scope="row"><code>'+id+'</code></th><td><b>'+fmt(score(id))+
      '</b></td><td class="'+(diff(id)>0?'pos':diff(id)<0?'neg':'neutral')+'">'+signed(diff(id))+'</td><td>'+
      num(arms[id].count)+'</td><td>'+(arms[id].count/images).toFixed(2)+'</td><td class="left">'+names[id]+'</td></tr>';
  }).join('') || '<tr><td colspan="6" class="left">没有匹配的方案，可重置筛选。</td></tr>';
}

function render(){
  const report = data[split], k = $('metric').value;
  const a = report.arms.weak_q, b = report.arms.ref, ci = report.pairs[0].paired[k];
  for(const id of ['val','test']) $(id).setAttribute('aria-pressed',String(split===id));
  $('context').textContent = (split==='val'?'锁定验证集':'历史官方测试集')+'　/　'+k;
  $('size').textContent = num(report.images)+' 张影像　·　'+num(report.annotations)+' 个实例　·　'+report.groups+' 个场景前缀';
  $('primary').textContent = 'weak_q · '+k+' (%)';
  $('reference').textContent = 'ref · '+k+' (%)';
  $('main').textContent = fmt(a.metrics[k]);
  $('ref').textContent = fmt(b.metrics[k]);
  $('delta').textContent = signed(a.metrics[k]-b.metrics[k]);
  $('ci').textContent = ci?'95% '+interval(ci):'未提供配对区间';
  $('candidates').textContent = num(a.count)+' / '+num(b.count);
  $('ratio').textContent = '候选变化 '+signed(a.count-b.count,num)+(b.count?'（'+signed(100*(a.count/b.count-1),v=>v.toFixed(1))+'%）':'');
  $('external').hidden = split!=='test'||k!=='AP';
  $('foot').textContent = 'COCO segm · maxDets 1 / 10 / 100　·　'+(split==='test'?'official.json + pairs_test.json':'lock_val.json + pairs_val.json')+
    '　·　'+(split==='test'?'历史划分，仅作回顾性评估。':'验证集用于内部比较，不与外部测试成绩排名。');
  renderPairs(report,k);
  renderRows();
}
for(const id of ['val','test']) $(id).onclick = ()=>{split=id;render();};
$('metric').onchange = render;
$('more').onclick = ()=>{expanded=!expanded;renderPairs(data[split],$('metric').value);};
$('query').oninput = $('filter').onchange = $('sort').onchange = renderRows;
$('reset').onclick = ()=>{$('query').value='';$('filter').value='all';$('sort').value='default';renderRows();};
render();
</script>
</html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    page = render(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
