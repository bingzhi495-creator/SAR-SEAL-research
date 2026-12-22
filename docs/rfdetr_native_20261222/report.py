"""Put the historical evaluation first. Show the DEV pilots separately."""
from pathlib import Path
import sys
import argparse
from html.parser import HTMLParser
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dashboard as d


class Validate(HTMLParser):
    def __init__(self):
        super().__init__()
        self.counts=Counter()
        self.stack=[]

    def handle_starttag(self,tag,attrs):
        self.counts[tag]+=1
        assert tag not in ('script','iframe','object')
        if tag not in ('meta','br','hr','img','input','link'):
            self.stack.append(tag)

    def handle_endtag(self,tag):
        assert self.stack.pop()==tag


def render():
    audit=d.read(d.ROOT/'validation.json')
    source=d.read(d.ROOT/'official.json')
    content=d.page()
    start=content.index('<section class="official">')
    end=content.index('</section>',start)+len('</section>')
    section=content[start:end]
    content=content[:start]+content[end:]
    official=source['arms']['fusion']['official']['metrics']
    own=official['AP']
    stock=source['groups']['stock']['official']['AP']
    lead=f"""<header><div class="eyebrow">RF-DETR SEG NANO　/　HRSID　/　船舶实例分割</div>
<h1>官方划分复评与开发集实验</h1></header>
<div class="cards">
<article><h3>锁定融合 · 掩膜 AP</h3><strong>{d.fmt(own)}</strong>2 份模型 × 4 个视角 · 每个局部窗口 8 个方向</article>
<article><h3>相对同划分联合模型均值</h3><strong>{d.signed(own-stock)}</strong>包含额外计算及多视角融合</article>
<article><h3>与公开高位参照的分差</h3><strong>{d.signed(own-68.68)}</strong>本项目减去 RSI4EO 论文成绩 68.68</article>
</div>"""
    extra='<section><h2>公开参照 · 全图掩膜 AP</h2>'
    refs=[('RF-DETR-Seg · GCIE-Net 表 4',56.7),('Mask RT-DETR · 同表',60.4),
          ('GCIE-Net、LFG-Net · 同表',63.9),('本项目 · sd_focus',own),
          ('RSI4EO · 发布检查点',68.51),('RSI4EO · 论文',68.68)]
    for label,score in sorted(refs,key=lambda pair:pair[1],reverse=True):
        color='#087965' if '本项目' in label else '#7087a9'
        extra+=f'<div class="chart"><div>{label}</div><div class="track"><div style="background:{color};width:{score}%"></div></div><b>{d.fmt(score)}</b></div>'
    extra+='''<p class="foot">横轴从 0 到 100。输入格式、训练来源和推理成本不同，分差不能用于认定架构优越性。其余方法采用作者报告，本轮未重训。</p>
<p><a href="https://www.mdpi.com/2072-4292/18/15/2512">GCIE-Net 表 4</a>　<a href="https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/README_zh.md">RSI4EO 任务与模型卡</a></p></section>'''
    style=""".chart{display:grid;grid-template-columns:minmax(185px,28%) 1fr 70px;gap:14px;align-items:center;margin:.5em 0}
.track{background:#eef1f4;height:11px;border-radius:3px;overflow:hidden}.track div{height:100%}
.chart b{text-align:right}a{color:#0d665f}header{padding-top:20px}
@media(max-width:600px){.chart{grid-template-columns:1fr 60px;gap:6px;font-size:13px}.track{grid-row:2;grid-column:1/3}.chart b{grid-row:1;grid-column:2}}"""
    content=content.replace('</style>',style+'</style>').replace('<body>','<body>'+lead+section+extra)
    content=content.replace('DEV 共 ','锁定前 DEV 共 ')
    pilot=f"""<section><h2>锁定后的开发集探索</h2>
<p>以下两组没有进入官方测试。连同锁定前结果，按预测摘要去重为 {audit['unique_including_pilots']} 项。所有差值均以 sd_focus 为参照。</p>"""
    for name,label in [('quality','FIT 质量预测与排序'),('scale','预测面积与轮廓修正')]:
        doc=d.read(d.ROOT/name/'summary.json')
        data=[]
        for model,r in sorted(doc['results'].items(),key=lambda item:-item[1]['metrics']['AP']):
            m=r['metrics']
            pair=r['comparisons'][name+'_base']['AP']
            data.append([model,d.fmt(m['AP']),d.signed(pair['delta']),d.interval(pair),
                         d.fmt(m['AP50']),d.fmt(m['AP75']),d.fmt(m['AP90'])])
        pilot+=f'<details><summary>{label} · {len(data)} 项</summary>'
        pilot+=d.table(['配置','AP','ΔAP','配对 95% 区间','AP50','AP75','AP90'],data)+'</details>'
    pilot+='<h3>同一批簇内的轮廓覆盖</h3><p>逐个标注检查有无达标掩膜。单个掩膜可多次命中，此处的数量不能视作 COCO 召回率或 AP。</p>'
    counts=d.read(d.ROOT/'coverage.json')['coverage']['all']
    parts=[]
    for t in ['50','75','80','85','90','95']:
        c=counts[t]
        parts.append(['0.'+t]+[c[key] for key in ('fusion_hits','any_member_hits','both','fusion_only','member_only')])
    pilot+=d.table(['IoU','融合达标','至少一个成员达标','两者达标','仅融合达标','仅成员达标'],parts)+'</section>'
    html=content.replace('<footer>',pilot+'<footer>')
    check=Validate()
    check.feed(html)
    check.close()
    assert not check.stack and check.counts['table']>=12
    assert all(d.fmt(v) in html for v in (own,stock,official['AP50'],official['AP75'],63.1296261746232))
    assert '尚未载入' not in html and '无法核对' not in html
    print(check.counts['table'],'tables',check.counts['tr'],'rows')
    return html


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    html=render()
    with a.out.open('x',encoding='utf8') as f:f.write(html)
