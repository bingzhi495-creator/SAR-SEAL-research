"""Offline result plate from six closed model exports. No images in source control."""
import argparse
import base64
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from pycocotools import mask as mu
from scipy.ndimage import binary_erosion

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_compare_20261223'))
from cases import Archive, digest, ev, plane, pool, read

COLS=['unet_clean','freq','unet_edge','freq_edge']
NAMES=['基础 UNet++','仅散射门控','仅辅助边界头','门控与边界头']
TEAL=[32,219,189]
GOLD=[255,204,36]
CORAL=[255,83,75]
BLUE=[87,166,255]


def tint(base,mask,color,opacity):
    base[mask]=np.rint((1-opacity)*base[mask]+opacity*np.asarray(color))


def embed(arr):
    stream=BytesIO()
    Image.fromarray(arr).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')


def tile(arr,label,stat,alt=None):
    uri=embed(arr)
    attr=''
    if alt is not None:
        attr=' data-mask="'+embed(alt)+'" data-error="'+uri+'"'
    return (f'<button class="tile" title="{label}"><img src="{uri}" alt="{label}"{attr}>'
            f'<span>{stat}</span></button>')


def row(case,gt,fields,gray):
    x,y,side=case['window']
    i=case['i']
    img=np.repeat(gray[y:y+side,x:x+side,None],3,2)
    truth=plane(gt['truth'],side).astype(bool)
    assert len(truth)==side and int(truth.sum())>0
    blue=img.copy()
    tint(blue,truth,BLUE,.48)
    tint(blue,truth&~binary_erosion(truth),BLUE,1)
    tiles=[tile(img,'原图','SAR 灰度图'),tile(blue,'真值',str(gt['n'])+' 艘船')]
    diffs=[]
    for tag,label in zip(COLS,NAMES):
        enc=fields[tag][i]
        mask=np.repeat(np.repeat(mu.decode(enc),2,0),2,1)[y:y+side,x:x+side].astype(bool)
        tp=truth&mask
        fn=truth&~mask
        fp=~truth&mask
        dice=200*int(tp.sum())/int(mask.sum()+truth.sum())
        diffs.append([dice,int(fn.sum()),int(fp.sum())])
        color=img.copy()
        tint(color,tp,TEAL,.68)
        tint(color,fn,GOLD,1)
        tint(color,fp,CORAL,1)
        overlay=img.copy()
        tint(overlay,mask,TEAL,.55)
        tint(overlay,mask&~binary_erosion(mask),TEAL,1)
        tiles.append(tile(color,label,f'{dice:.1f}%　−{fn.sum()} / +{fp.sum()}',overlay))
    print(i,diffs)
    return ''.join(tiles),diffs


def main(a):
    assert __debug__ and not a.out.exists()
    pin=read(HERE/'results/local_sar.json')
    assert len(pin['systems'])==6
    old=read(a.examples)
    assert old['gt_sha256']==pin['gt_sha256']==ev.JPG_TEST
    assert old['source_sha256']==digest(HERE.parent/'sar_compare_20261223/cases.py')
    db,_=ev.ground_truth(a.root/'annotations/test2017.json','test')
    gt=pool(db)
    assert len(gt)==old['pool']
    images={r['id']:r['file_name'] for r in db['images']}
    cases=old['panels'][:4]
    assert len(cases)==4 and all(c['prior'] for c in cases)
    database=Archive(a.root)
    fields={}
    rows=[]
    for k in COLS:
        spec=pin['systems'][k]
        path=a.bank/(k+'.native.json')
        assert digest(path)==spec['semantic_sha256']
        assert all(digest(a.root/f)==sha for f,sha in spec['image_zip'].items())
        fields[k]={r['image_id']:r['native'] for r in read(path)}
        assert set(fields[k])==set(images)
    for letter,c in zip('ABCD',cases):
        i=c['i']
        assert tuple(c['window'])==tuple(gt[i]['window']) and gt[i]['n']==c['n']
        tiles,devices=row(c,gt[i],fields,database.image(images[i]))
        side=c['window'][2]
        rows.append(f'<div class="obs"><b>{letter}　{c["title"]}</b>'
                    f'<span>联合相对基础的局部 Dice 变化　{devices[-1][0]-devices[0][0]:+.1f} 点</span>'
                    f'<small>ID {i}　{side} × {side} px</small></div>'+tiles)
    database.close()
    headings=''.join(f'<div class="head">{s}</div>' for s in ['原始影像','人工标注',*NAMES])
    table=[]
    for label,values in [('前景 Dice',[pin['systems'][k]['semantic800']['dice'] for k in COLS]),
                         ('实例 AP',[pin['systems'][k]['metrics']['AP'] for k in COLS])]:
        table.append('<div class="key">'+label+'</div>'+''.join(f'<div class="value">{v:.3f}</div>' for v in values))
    html=TEMPLATE.replace('@HEAD@',headings).replace('@TILES@',''.join(rows)).replace('@TABLE@',''.join(table))
    html=html.replace('@POOL@',str(old['pool'])).replace('@N@',f'{len(images):,}')
    with a.out.open('x',encoding='utf8',newline='\n') as h:
        h.write(html)
    print('VERIFIED',digest(a.out),digest(a.examples))


TEMPLATE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HRSID 散射门控与边界头消融</title>
<style>
*{box-sizing:border-box} body{background:#edf2f4;margin:0;color:#173749;font:16px/1.5 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1400px;min-width:1090px;margin:auto;padding:26px 36px;background:#fff}
header,.legend,.obs{display:flex;align-items:center;gap:18px}header{padding-bottom:12px;border-bottom:2px solid #14394a;justify-content:space-between}
h1{margin:0;font-size:27px}p{margin:0;font-size:15px}header p{color:#476273}
.legend{padding:13px 0;font-size:15px}.legend span{display:inline-flex;gap:7px;align-items:center}
i{display:inline-block;width:15px;height:15px}button{font:inherit;color:inherit;background:white;cursor:pointer}
#switch,#close{border:1px solid #347668;border-radius:4px;font-size:14px;padding:4px 12px;color:#145f53}
#switch{margin-left:auto}.matrix,.stats{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px}
.head,.key,.value{background:#e9f0f3;text-align:center;font-weight:700;padding:6px}
.head:nth-child(6),.value{background:#ddf2ed;color:#096455}
.obs{grid-column:1/-1;padding-top:4px}.obs span,.obs small{color:#466574;font-size:14px}.obs small{margin-left:auto}
.tile{border:0;padding:0;min-width:0;cursor:zoom-in}.tile span{font-size:14px;display:block;padding:3px 0;border-bottom:1px solid #d6dfe3;white-space:nowrap}
img{width:100%;image-rendering:pixelated;display:block}.stats{padding-top:12px;gap:4px 8px}.key{grid-column:span 2;background:#173749;color:white}
footer{padding:12px 14px;margin-top:11px;background:#f1f5f6;color:#3a5b6d}footer p{font-size:14px}footer p+p{margin-top:4px}
dialog{border:0;padding:15px;width:min(76vh,85vw);color:#173749}dialog::backdrop{background:#051f32a9}dialog div{display:flex;justify-content:space-between;padding-bottom:7px}
@media print{body{background:white}#switch,dialog{display:none}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
</style></head>
<body><main>
<header><h1>散射门控与辅助边界头的 2 × 2 消融</h1><p>HRSID JPG　·　UNet++　·　固定种子 42　·　阈值 0.50</p></header>
<div class="legend"><span><i style="background:#57a6ff"></i>标注</span><span><i style="background:#20dbbd"></i><span id="correct">正确覆盖</span></span>
<span class="miss"><i style="background:#ffcc24"></i>分割缺失</span><span class="miss"><i style="background:#ff534b"></i>多分像素</span>
<span>图下依次为局部 Dice、−漏分像素 / +多分像素</span><button id="switch">仅看预测</button></div>
<div class="matrix">@HEAD@@TILES@</div><div class="stats">@TABLE@</div>
<footer><p>上图沿用按真值形态和密度从 @POOL@ 个候选窗口中选择的四例。原图和预测同窗缩放，400 像素预测经最近邻还原至 800 像素。像素误差不等同于舰船级漏警或虚警。</p>
<p>表中为 @N@ 张官方测试图的百分制结果。前景 Dice 用未截断的像素并集计算。实例 AP 由四连通域转为实例后按 COCO 规则计算。四组均来自历史权重，单种子差异不能代表跨种子收益。</p></footer>
</main>
<dialog><div><b id="description"></b><button id="close">关闭</button></div><img alt="局部放大"></dialog>
<script>
const $=x=>document.querySelector(x),all=x=>[...document.querySelectorAll(x)]
let masks=false
$('#switch').onclick=()=>{
 masks=!masks
 all('[data-mask]').forEach(a=>a.src=masks?a.dataset.mask:a.dataset.error)
 all('.miss').forEach(a=>a.style.display=masks?'none':'inline-flex')
 $('#correct').textContent=masks?'预测前景':'正确覆盖'
 $('#switch').textContent=masks?'查看分割误差':'仅看预测'
}
$('.matrix').onclick=e=>{
 const tile=e.target.closest('.tile')
 if(!tile)return
 $('dialog img').src=tile.querySelector('img').src
 $('#description').textContent=tile.title+'　'+tile.textContent
 $('dialog').showModal()
}
$('#close').onclick=()=>$('dialog').close()
</script></body></html>"""


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('bank','examples','root','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    main(cli.parse_args())
