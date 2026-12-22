"""Build an offline Chinese score browser containing aggregate numbers only."""
import csv
import json
from pathlib import Path
import sys


def main(folder):
    rows=list(csv.DictReader((folder/"scores.csv").open(encoding="utf-8-sig")))
    assert all("<" not in value for row in rows for value in row.values())
    data=json.dumps([list(r.values()) for r in rows],ensure_ascii=False,separators=(",",":"))
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RF-DETR 开发集对照</title>
<style>
body{margin:0 auto;padding:32px 4vw;max-width:1240px;color:#143039;background:#f7f8f4;font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif}
h1{font-size:clamp(23px,3.4vw,38px);margin:4px 0;line-height:1.3;letter-spacing:-.04em}
small,b{color:#086651;font-weight:650}p{margin:8px 0 20px;max-width:78em}article{background:#fff;border:1px solid #dae3dd;padding:18px 20px;border-radius:8px}
label{display:inline-grid;gap:3px;margin:10px 12px 10px 0;font-size:13px}input,select,button{border:1px solid #abc1b8;padding:8px;font:inherit;border-radius:4px;background:white;color:inherit}button{cursor:pointer}button:hover{background:#d7ede4}table{border-collapse:separate;border-spacing:0;font-size:14px;width:100%;font-variant-numeric:tabular-nums}td,th{white-space:nowrap;text-align:right;padding:8px;border-bottom:1px solid #e2e9e4}td:nth-child(-n+4),th:nth-child(-n+4){text-align:left}th{background:#183d40;color:white;position:sticky;top:0;z-index:2}th button{border:0;padding:0;background:transparent}th button:hover{background:#406364}tr:hover{background:#eff6f1}.scroll{overflow:auto;max-height:62vh}#n{float:right;color:#426662}.bars{display:grid;gap:6px;font-size:14px}.row{display:grid;grid-template-columns:minmax(145px,280px) 1fr 120px;align-items:center;gap:10px}.track{height:12px;background:#ecf0ea}.track div{height:100%;background:#0a806a}.row span:last-child{text-align:right;font-variant-numeric:tabular-nums}.bad{color:#a94a25}.good{color:#076d59}@media(max-width:640px){body{padding:15px}article{padding:12px}.row{grid-template-columns:134px 1fr 98px;font-size:12px}.bars{gap:12px}#n{float:none;display:block}}
</style>
<small>HRSID · DEV705 · 1,782 条标注 · COCO segm</small>
<h1>RF-DETR 的掩膜 AP 与推理开销</h1>
<p>单模型行取 5202 和 5203 两个种子的平均值。双模型行是一次合并评估。括号内是相对原模型均值的 AP 增量。条形从 55 AP 起算。</p>
<article><div class="bars" id="bars"></div></article>
<p>前向次数只计算检测器，未计精修、打分及合并的额外时间。开发集参与选型，曲线和表格不代表独立测试。具体配方与限制见 <a href="README.md">实验报告</a>。</p>
<article><b>逐项核对</b><span id="n"></span><br>
<label>试验组<select id="fam"><option value="">全部</option></select></label>
<label>检测器<select id="seed"><option value="">全部</option><option>5202</option><option>5203</option><option>5202+5203</option></select></label>
<label>查找分支或评分规则<input id="q" placeholder="oaem、meanF、rich…"></label>
<button id="reset">清空筛选</button><div class="scroll"><table><thead id="head"></thead><tbody id="body"></tbody></table></div></article>
<p>点击表头排序。相同预测可能出现在多组对照中，行数不能作为独立试验次数。5202+5203 以两基线均值为参照。其他行按种子或锚定来源对比。带 d4、a16 或 share 的结果共用了两模型的前向，锚定来源不同也不构成独立重复。小、中、大目标按 COCO 面积分组。破折号表示原权重筛选未保存该指标。</p>
<script>
const source=__DATA__, el=id=>document.getElementById(id);
const label={primary:'基线与末层',controls:'重排对照',heads:'采样和掩膜头',ops:'算子初筛',std:'标准采样',det:'检测头',follow:'串并联',anchor:'锚定融合',fusion:'聚类融合',query:'查询特征',views:'视角投票',mirror:'跨模型掩膜',more:'严格水平翻转',scale:'分辨率',nora:'NORA',nora_last:'末层与 NORA',joint:'重排权重',transfer:'固定评分器',stack:'检测头与重排',union:'双模型合并'};
const rows=source.map(r=>r.map((v,i)=>i>3?(v===""?null:Number(v)):v));
const pick=(f,a,s)=>rows.filter(r=>r[0]===f&&r[2]===a&&r[3]===s);
const avg=r=>r.reduce((s,x)=>s+x[4],0)/r.length;
const base=pick("primary","base","native"),ref=avg(base);
const delta=x=>(x>=0?"+":"")+x.toFixed(3);
for(let row of rows){const b=base.find(x=>x[1]===row[1]);row.push(row[4]-(b?b[4]:ref))}
function bar(title,v){const row=document.createElement('div');row.className='row';row.innerHTML='<span>'+title+'</span><div class="track"><div style="width:'+Math.min(100,Math.max(0,(v-55)*20))+'%"></div></div><span>'+v.toFixed(3)+' ('+delta(v-ref)+')</span>';el('bars').append(row)}
bar('原模型 · 1 次',ref);
bar('原图监督 · 1 次',avg(pick('heads','last_native','native')));
bar('原图监督与精修重排 · 1 次',avg(pick('stack','native_meanF','both25')));
bar('水平翻转与精修重排 · 2 次',avg(pick('stack','a2tight_meanF','both25')));
bar('八视角与精修重排 · 8 次',avg(pick('stack','a8tight_meanF','both25')));
for(let [m,t] of [['single','双模型各单视角 · 2 次'],['two','双模型各两视角 · 4 次'],['eight','双模型各八视角 · 16 次'],['share','双模型共享掩膜 · 4 次']])bar(t,avg(pick('union',m,'agree75')));
const titles=['组别','检测器','分支','评分或规则','AP','AP50','AP75','AP90','小目标','中目标','大目标','AR100','Δ AP'];
for(let f of new Set(rows.map(r=>r[0]))){el('fam').add(new Option(label[f]||f,f))}
let by=4,dir=-1;
function show(){
const filtered=rows.filter(r=>(!el('fam').value||r[0]===el('fam').value)&&(!el('seed').value||r[1]===el('seed').value)&&r.slice(0,4).join(" ").toLowerCase().includes(el('q').value.trim().toLowerCase()));
filtered.sort((a,b)=>a[by]===null?Number(b[by]!==null):b[by]===null?-1:dir*(by<4?a[by].localeCompare(b[by]):a[by]-b[by]));
el('head').innerHTML='<tr>'+titles.map((t,i)=>'<th><button data-i="'+i+'">'+t+(i===by?(dir>0?' ↑':' ↓'):'')+'</button></th>').join("")+'</tr>';
el('body').innerHTML=filtered.map(r=>'<tr>'+r.map((v,i)=>i===12?'<td class="'+(v>=0?'good':'bad')+'">'+delta(v)+'</td>':'<td>'+(i===0?(label[v]||v):i>3?(v===null?'—':v.toFixed(3)):v)+'</td>').join('')+'</tr>').join('');
el('n').textContent='显示 '+filtered.length+' / '+rows.length+' 条记录'}
el('head').onclick=e=>{if(e.target.dataset.i===undefined)return;const i=+e.target.dataset.i;dir=i===by?-dir:i<4?1:-1;by=i;show()};
for(const k of ['fam','seed','q'])el(k).oninput=show;
el('reset').onclick=()=>{for(const k of ['fam','seed','q'])el(k).value='';by=4;dir=-1;show()};show()
</script></html>"""
    (folder/"results.html").write_text(html.replace("__DATA__",data),encoding="utf-8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
