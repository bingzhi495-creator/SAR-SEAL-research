"""Generate an offline comparison from closed aggregate measurements."""
import json
from hashlib import sha256
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'results'
def read(k):
    p=DATA/(k+'.json')
    return json.loads(p.read_bytes()),sha256(p.read_bytes()).hexdigest()

def collect():
    a,ha=read('historical')
    b,hb=read('paired_systems')
    c,hc=read('thresholds')
    plan,pin=read('locked_plan')
    assert a['pin']==pin and b['primary_summary']==c['primary_sha256']==ha and c['secondary_sha256']==hb
    assert a['split']==c['split']=='test' and c['arm']==a['primary']=='main_quality'
    assert a['images']==c['images']==1962 and a['annotations']==c['annotations']==5922
    assert all(r['independent']['exact_detections_and_order'] for r in a['checked'].values())
    titles=dict(single='自研单路',own='自研组合',extended='含 RF 的扩展')
    params=dict(d_base_8201=24831154,d_detail_8201=24850938,d_detail_8202=24850938,
                deep8201=43823282,rf=30147944,m_iso_8113=25812231,m_iso_8112=25812231,b_edge_8302=64900)
    systems={}
    for s in plan['systems']:
        key=s['category']
        name=s['name']
        main=a['checked'][name+'.main_quality']
        one=a['checked'][name+'.main_one']
        old='previous_extended' if key=='extended' else 'previous_own'
        contrast=c['pairs'][key+'-'+old]
        primary=a['paired'][name]['vs_historical']['paired']['AP']
        pair=b['paired']['extended-history']['AP'] if key=='extended' else primary
        assert abs(pair['delta']-contrast['delta_AP'])<1e-9
        weights=s['detectors']+s['heads']+s['edges']
        systems[key]=dict(title=titles[key],name=name,m=main['metrics'],one=one['metrics']['AP'],
                          val=s['validation'],counts=[len(s['detectors']),len(s['heads']),len(s['edges'])],
                          params=sum(params[k] for k in weights)/1e6,delta=contrast,interval=pair,
                          primary=primary,ref=old,prev=c['scores'][old],now=c['scores'][key])
    return dict(systems=systems,empty=c['empty_gt_raster'],pin=pin,
                oldExt=a['checked']['history.extended']['metrics']['AP'],
                sameExt=b['history_metrics']['AP'])


PAGE="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>舰船分割实验 | HRSID 官方测试复评</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#172d39;background:#f2f5f4;font:15px/1.65 "Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1090px;margin:auto;padding:26px 24px 50px}header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:7px 0 14px;border-bottom:1px solid #bacfc9;color:#33575a}
header b{font:700 13px/1.8 Consolas,monospace;letter-spacing:1.2px}h1{font-size:clamp(25px,3vw,36px);line-height:1.25;margin:26px 0 8px}p{margin:7px 0;color:#405961}
h2{font-size:19px;margin:0 0 10px}a{color:#006958}section{background:white;padding:21px 24px;border:1px solid #dbe5e2;border-radius:13px;margin:17px 0}.row{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap}
nav{display:flex;gap:6px;margin:22px 0 12px;flex-wrap:wrap}button,select{padding:8px 12px;font:inherit;color:inherit;background:white;cursor:pointer;border-radius:6px;border:1px solid #bccfc9}button[aria-pressed=true]{background:#0a4f49;border-color:#0a4f49;color:#fff}
button:focus-visible,select:focus-visible{outline:3px solid #f4ae44;outline-offset:2px}.score{font:700 40px/1.25 Consolas,monospace}.big{font-size:24px;font-weight:bold}.up{color:#057661}.down{color:#ab451c}.small,small{font-size:13px;color:#536974}
.numbers{display:grid;grid-template-columns:1fr 1.4fr 1fr;gap:16px;padding:4px 0 15px}.numbers>div{border-left:3px solid #c3d7d3;padding-left:15px}.numbers>div:first-child{border-color:#008c76}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}th,td{padding:8px;border-bottom:1px solid #e3eae7}
th:first-child,td:first-child{text-align:left}th{color:#45606a;background:#f2f7f6;font-weight:500}tr.active{background:#e2f5ef;font-weight:700}
#plot{min-width:655px;display:grid;grid-template-columns:repeat(10,1fr);column-gap:5px;padding:10px 0 0}.cell{text-align:center;font-size:13px}.meter{height:152px;position:relative;background:linear-gradient(transparent 49.5%,#97aaa6 49.5% 50.5%,transparent 50.5%)}.meter i{position:absolute;left:24%;width:52%;background:#0b8871;border-radius:3px}.meter i.neg{background:#bc552d}
#sum{display:flex;justify-content:space-between;flex-wrap:wrap;gap:7px;background:#f0f5f4;padding:12px 14px;margin:14px 0 0}
footer{margin-top:22px}.meta{overflow-wrap:anywhere;font:12px/1.7 Consolas,monospace;color:#5e746e}
@media(max-width:650px){main{padding:12px}section{padding:16px 12px}.numbers{grid-template-columns:1fr}.numbers>div{padding:3px 12px}.score{font-size:32px}}
@media print{main{padding:0}section{break-inside:avoid}body,section{background:white}nav{display:none}*{print-color-adjust:exact}#plot{min-width:0}}
</style></head>
<body><main>
<header><b>SAR / HRSID · 2026.12.23</b><span class="small">官方测试复评　1,962 张图　5,922 条标注　136 个来源前缀</span></header>
<h1>舰船实例分割的精度变化</h1>
<p>切换模型查看十档 IoU、匹配得失和来源分布。主指标为 COCO mask AP，每张图最多保留 100 个结果。</p>
<nav aria-label="选择系统" id="nav"></nav>
<section aria-live="polite"><div class="numbers" id="numbers"></div>
<div class="scroll"><table><thead><tr><th>官方测试</th><th>AP</th><th>AP50</th><th>AP75</th><th>AP90</th><th>AR100</th><th>单掩膜 AP</th><th>参数 M</th></tr></thead><tbody id="summary"></tbody></table></div>
<p id="detail"></p><p class="small" id="note"></p>
</section>
<section><h2>哪些阈值拉动了 AP</h2><p class="small">柱高表示新旧同评分 AP 差值。下方依次为 IoU、旧版 AP 和新版 AP。各档等权。</p>
<div class="scroll"><div id="plot"></div></div><div id="sum"></div>
<p class="small">三组贡献相加等于总 AP 变化，按未取整结果计算。每组的贡献是组内各档差值之和除以 10。</p></section>
<section><div class="row"><h2>逐船匹配变化</h2>
<label>掩膜 IoU <select id="threshold"><option value="50">0.50</option><option value="75" selected>0.75</option><option value="90">0.90</option></select></label></div>
<div class="scroll"><table><thead><tr><th>真值分组</th><th>实例数</th><th>旧版命中</th><th>新版命中</th><th>新增</th><th>丢失</th><th>净增</th></tr></thead><tbody id="gt"></tbody></table></div>
<p id="prefix"></p><p class="small" id="bands"></p></section>
<section><h2>如何解读</h2>
<p>两套自研方案都与历史自研对比，含 RF 的扩展与旧扩展对比。图表统一使用 main_quality。区间为对固定预测按来源前缀配对重采样 1,000 次得到的 95% 百分位区间。历史测试集已有使用记录，区间不涵盖训练随机性和选型。</p>
<p>单掩膜 main_one 既去掉了低分备用轮廓，也调整了排序。带备用的结果条数不能当作舰船数量。参数量按实际参与生成预测的各网络求和。验证集只用于选型。</p>
<p>公开参照 <a href="https://github.com/Evarray/LFG-Net#performance-on-hrsid">LFG-Net* 作者报告</a> 为 63.9 mask AP。训练、权重来源和推理预算未统一，本表不提供外部排名。</p>
</section><footer>
<a href="LOCK.md">冻结规则</a> · <a href="SOURCES.md">候选来源实验</a> · <a href="results/historical.json">主评估</a> · <a href="results/paired_systems.json">系统配对</a> · <a href="results/thresholds.json">阈值明细</a>
<p id="pin" class="meta"></p></footer></main>
<script>
const data=__STUDY__,systems=data.systems,el=id=>document.getElementById(id)
const fmt=(x,n=3)=>Number(x).toFixed(n),sign=(x,n=3)=>(x>0?'+':'')+fmt(x,n),cls=x=>x>=0?'up':'down'
let current='own'
const tr=r=>r.map(s=>'<td>'+s+'</td>').join('')
const groups={nonempty:'全部非空实例',near:'邻近',isolated:'远离',small:'1–99 像素',medium:'100–399 像素',large:'至少 400 像素',large_near:'其中邻近',large_isolated:'其中远离'}
function detail(){
 const x=systems[current].delta.transitions[el('threshold').value],p=x.prefix_counts
 el('gt').innerHTML=Object.keys(groups).map(k=>{const r=x[k];return '<tr>'+tr([groups[k],r.gt,r.baseline,r.candidate,r.gained,r.lost,'<b class="'+cls(r.net)+'">'+sign(r.net,0)+'</b>'])+'</tr>'}).join('')
 el('prefix').textContent='按来源统计，'+p.improved+' 组命中增加，'+p.same+' 组持平，'+p.worse+' 组减少。单组净变化范围为 '+sign(p.min_net,0)+' 到 '+sign(p.max_net,0)+'。'
 el('bands').textContent='邻近指最近标注框的边缘间距不超过 8 像素。面积按掩膜栅格计数。分组有交叉。逐船统计排除 '+data.empty+' 个空栅格标注，COCO 评分保留全部标注。来源组的命中变化不能代表该组 AP 变化。'
}
function render(key){
 current=key
 const s=systems[key],ci=s.interval,base=s.m.AP-ci.delta,d=s.delta.delta_AP_by_iou
 const max=Math.max(.001,...Object.values(d).map(Math.abs))
 for(const b of el('nav').children)b.setAttribute('aria-pressed',b.dataset.key===key)
 el('numbers').innerHTML='<div>'+s.title+' · mask AP<div class="score">'+fmt(s.m.AP)+'</div></div><div>相对同评分旧版 '+fmt(base)+'<div class="score '+cls(ci.delta)+'">'+sign(ci.delta)+'</div><small>95% 区间 ['+sign(ci.lo)+', '+sign(ci.hi)+']</small></div><div>检测 / 分割 / 边界头<div class="big">'+s.counts.join(' / ')+'</div><small>'+s.name+'</small></div>'
 el('summary').innerHTML=Object.entries(systems).map(([k,r])=>'<tr class="'+(k===key?'active':'')+'">'+tr([r.title,...['AP','AP50','AP75','AP90','AR100'].map(m=>fmt(r.m[m])),fmt(r.one),fmt(r.params)])+'</tr>').join('')
 el('detail').textContent='此方案在 552 张验证图上取得 '+fmt(s.val)+' AP。官方测试相对原预定主结果变化 '+sign(s.primary.delta)+' 点，95% 区间 ['+sign(s.primary.lo)+', '+sign(s.primary.hi)+']。'
 el('note').textContent=key==='extended'?'旧扩展预定主评分为 main_certainty，AP '+fmt(data.oldExt)+'。图表使用同评分 main_quality 的旧版 '+fmt(data.sameExt)+'。':'旧自研预定主评分和同评分复算均为 main_quality。'
 el('plot').innerHTML=Object.entries(d).map(([k,v])=>'<div class="cell"><b class="'+cls(v)+'">'+sign(v)+'</b><div class="meter"><i class="'+(v<0?'neg':'')+'" style="height:'+Math.abs(v)/max*47+'%;'+(v>=0?'bottom':'top')+':50%"></i></div><b>'+fmt(k/100,2)+'</b><br><span class="small">'+fmt(s.prev[k].AP,2)+'</span><br>'+fmt(s.now[k].AP,2)+'</div>').join('')
 el('sum').innerHTML=Object.entries(s.delta.block_contribution).map(([k,v])=>'<span>AP '+k.replace('_','–')+' 贡献 <b class="'+cls(v)+'">'+sign(v)+'</b></span>').join('')
 detail()
}
for(const [k,r] of Object.entries(systems)){let b=document.createElement('button');b.textContent=r.title;b.dataset.key=k;b.onclick=()=>render(k);el('nav').appendChild(b)}
el('pin').textContent='SHA256 / '+data.pin
el('threshold').onchange=detail
render(current)
</script></body></html>"""

if __name__=='__main__':
    payload=json.dumps(collect(),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert '<' not in payload and PAGE.count('__STUDY__')==1
    with (ROOT/'comparison.html').open('x',encoding='utf8',newline='\n') as f:
        f.write(PAGE.replace('__STUDY__',payload)+'\n')
