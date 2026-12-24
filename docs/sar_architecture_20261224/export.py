"""Finish both vector editions, rasterize previews, and test the release."""
from pathlib import Path
import json,subprocess,shutil,re
import fitz
from PIL import Image,ImageChops,ImageStat
from xml.etree import ElementTree as ET
from zipfile import ZipFile,ZIP_DEFLATED
from html import escape
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_text(encoding='utf8'))
pages=read('index.json')
report=read('layout.json')
assert len(pages)==len(report)==16
for folder in ['png','paper_pdf','tmp']:
    (D/folder).mkdir(exist_ok=True)
pdf=D/'SAR-architecture.pdf'
def save(d,fn):
    d.set_metadata(dict(title='SAR 舰船实例分割  |  '+('结构图册' if fn==pdf else fn.stem),subject='HRSID · PSeg-SSDD   /   2026-12-24'))
    d.save(str(fn),garbage=4,deflate=True)
def clean(t):return ''.join(t.split())
with fitz.open(D/'tmp/full.pdf') as doc,fitz.open(D/'tmp/panels.pdf') as art:
    assert len(doc)==len(art)==len(pages)
    doc.set_toc([[1,f"{i:02}   {p['title']}",i] for i,p in enumerate(pages,1)])
    save(doc,pdf)
    for i,page in enumerate(pages):
        with fitz.open() as single:
            single.insert_pdf(art,from_page=i,to_page=i)
            save(single,D/'paper_pdf'/(page['file']+'.pdf'))
assert shutil.which('pdftoppm')
for prefix,outsize in [('p',1000),('h',3200)]:
    subprocess.run(['pdftoppm','-png','-scale-to-x',str(outsize),'-scale-to-y',str(outsize*9//16),str(pdf),str(D/'tmp'/prefix)],check=True)
with fitz.open(pdf) as doc:
    assert len(doc.get_toc())==16
    for i,(meta,stats) in enumerate(zip(pages,report)):
        stem=meta['file']
        assert not stats['issues']
        for folder in ('svg','paper_svg'):
            root=ET.parse(D/folder/(stem+'.svg')).getroot()
            assert not root.findall('.//{*}image')
            assert len(root.findall('.//{*}text'))==stats['labels']-(0 if folder=='svg' else 6)
        dest=D/'png'/(stem+'.png')
        shutil.copyfile(D/'tmp'/f'h-{i+1:02}.png',dest)
        with Image.open(dest) as im:assert im.size==(3200,1800)
        p=doc[i]
        assert not p.get_images() and len(p.get_drawings())>10
        assert clean(meta['title']) in clean(p.get_text()),stem
        with fitz.open(D/'paper_pdf'/(stem+'.pdf')) as fig:
            assert len(fig)==1 and not fig[0].get_images() and len(fig[0].get_drawings())>10
            # Compare the standalone print with the corresponding region in the complete PDF.
            def bitmap(page,clip=None):
                pm=page.get_pixmap(matrix=fitz.Matrix(4/3,4/3),clip=clip)
                return Image.frombytes('RGB',(pm.width,pm.height),pm.samples)
            a=bitmap(p,fitz.Rect(24,111,1176,627))
            b=bitmap(fig[0]).crop((0,0,a.width,a.height))
            diff=ImageStat.Stat(ImageChops.difference(a,b)).mean
            assert max(diff)<6,(stem,diff)
            print(stem,stats['labels'],'text elements, mean absolute RGB diff',round(max(diff),3))
preview=Image.new('RGB',(1600,4*236+22),'#d2dae0')
for k in range(16):
    with Image.open(D/'tmp'/f'p-{k+1:02}.png') as im:
        preview.paste(im.resize((384,216),Image.Resampling.LANCZOS),(11+397*(k%4),14+236*(k//4)))
preview.save(D/'overview.png')
# A portable, self-contained vector viewer with keyboard navigation.
slides=[(D/'svg'/(p['file']+'.svg')).read_text(encoding='utf8') for p in pages]
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SAR 舰船实例分割 · 结构图册</title><style>
*{box-sizing:border-box}body{margin:0;background:#e6edf2;font:16px Arial,'Microsoft YaHei',sans-serif;color:#14212c}
nav{display:flex;align-items:center;justify-content:center;gap:12px;padding:10px;flex-wrap:wrap}
button,select{background:white;color:inherit;border:1px solid #9db1bd;border-radius:6px;padding:10px;max-width:94vw;font:inherit}
button{cursor:pointer}button:hover{color:#08628f}button:disabled{opacity:.35}
article{background:white;width:min(98vw,calc((100vh - 88px)*16/9));margin:0 auto;box-shadow:0 2px 12px #14212c24}
article svg{width:100%;height:auto;display:block}article.zoom{width:1600px}article[hidden]{display:none}
@media(max-width:700px){article{width:100%}nav{gap:4px}select{order:-1;width:99vw}}
@media print{nav{display:none}article,article[hidden]{display:block;width:100%;break-after:page;box-shadow:none}@page{size:1600px 900px;margin:0}}
</style><nav><button id="prev">← 上一页</button><select aria-label="选择图号" id="list">"""
html+=''.join(f'<option value="{i}">{i+1:02}　{escape(p["title"])}</option>' for i,p in enumerate(pages))
html+='</select><button id="next">下一页 →</button><button id="zoom">原大 / 适应窗口</button></nav>'
html+=''.join('<article hidden>'+s.replace('id="g',f'id="page{i}g')+'</article>' for i,s in enumerate(slides))
html+="""<script>
const pages=[...document.querySelectorAll('article')], el=x=>document.getElementById(x)
let n=0;function show(i){n=Math.min(Math.max(i,0),pages.length-1);pages.forEach((a,j)=>a.hidden=j!==n);el('list').value=n;el('prev').disabled=n===0;el('next').disabled=n===pages.length-1}
el('prev').onclick=()=>show(n-1);el('next').onclick=()=>show(n+1);el('list').onchange=e=>show(+e.target.value);el('zoom').onclick=()=>pages[n].classList.toggle('zoom')
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))show(n+(e.key==='ArrowLeft'?-1:1))};show(0)
</script></html>"""
(D/'viewer.html').write_text(html,encoding='utf8')
if (D/'README.md').is_file() and (D/'QA.md').is_file():
    names=['SAR-architecture.pdf','viewer.html','overview.png','README.md','CODE_MAP.md','QA.md','index.json','layout.json','probe.json','probe.py','render.cjs','atlas.py','export.py','review.yaml']
    with ZipFile(D/'SAR-architecture.zip','w',ZIP_DEFLATED,compresslevel=7) as z:
        for f in names:z.write(D/f,f)
        for folder,ext in [('png','png'),('paper_pdf','pdf'),('svg','svg'),('paper_svg','svg')]:
            for page in pages:
                rel=f"{folder}/{page['file']}.{ext}"
                z.write(D/rel,rel)
    with ZipFile(D/'SAR-architecture.zip') as z:
        assert z.testzip() is None and len(z.namelist())==len(names)+4*len(pages)
        print('Verified archive:',len(z.namelist()),'entries')

