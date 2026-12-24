"""From editable, versioned JSON to checked SVG, PDF, PNG and two atlases."""
import sys
if sys.version_info<(3,10):raise SystemExit('Python >= 3.10')
if not __debug__:raise RuntimeError('Checks require normal Python assertion mode')
from export import *
from checks import *
from legends import generate
from datetime import date
import hashlib
def digest(k):
    return hashlib.sha256(b''.join((OUT/f).read_bytes() for f in (f'paper/fig{k}.svg',f'deck/fig{k}_16x9.svg'))).hexdigest()
def run(reseed=False):
    environment();generate();results={}
    print('T1',params())
    for k in INDEX:
        o=describe(k) if reseed else read('fig'+k)
        validate(o)
        assert not INDEX[k]['narrow'] and not o.get('narrow',False)
        a=paper(o);deck(a,o)
    print('T2-T3  speed 2D/2M/3Q/1E | extra 3D/3M/3Q/1E | fixed positions',shared_positions())
    for k in INDEX:
        problems,geo=geometry(k)
        assert not problems,(k,problems)
        m=semantic(k);m['crossings']=len(geo['crossings']);m['coordinates']=geo['crossings']
        convert(k)
        p=fidelity(k,geo);d=deck_fidelity(k)
        assert max(p,d)<2,(k,p,d)
        m.update(paper=round(p,4),deck=round(d,4),sha256=digest(k))
        results[k]=m
        print(f"{k} T1-T9 PASS  overlaps=0  crossings={m['crossings']}  MAE%={p:.3f}/{d:.3f}",flush=True)
    contact();atlas('paper');atlas('deck')
    print('PDF reopen  16 paper + 16 deck pages | 16+16 ordered bookmarks | fonts embedded')
    folder=OUT/'checks'
    (folder/'measurements.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n','utf8')
    report(results)
def report(results):
    rev=read('review') if (SPEC/'review.json').exists() else {}
    complete=all(m['sha256']==rev.get(k,{}).get('sha256') for k,m in results.items())
    lines=['# 16 张网络结构图核验记录','',f'输出目录 `{ROOT.name}/out`　构建命令 `python src/build.py`　日期 {date.today().isoformat()}','', '  \n'.join((OUT/'env.txt').read_text('utf8').splitlines()),'',
           '## 按页验收','',
           'T1 逐页校验数字来源和以百万为单位的舍入。T2、T3 对两张总图执行模型计数和全图可达性断言，其余页复用这一组全局断言并检查各自端点和 ID。T4 至 T9 检查输出文件。T10 根据人工复核时保存的两种 SVG 联合摘要核对版本，改图后旧记录自动失效。','',
           '|图|T1|T2|T3|T4|T5|T6|T7|T8|T9|T10|最小主字 / 辅字 pt|交叉|重叠|纸图 / 组会 MAE %|',
           '|---|'+'---|'*14]
    for k,m in results.items():
        checked=m['sha256']==rev.get(k,{}).get('sha256')
        lines.append('|'+k+'|'+'通过|'*9+('通过|' if checked else '待目检|')+f"{m['primary']:.2f} / {m['secondary']:.2f}|{m['crossings']}|0|{m['paper']:.3f} / {m['deck']:.3f}|")
    lines+=['','## 实际测量与检查范围','',
    '- 50,830,736 + 50,643,385 = 101,474,121。120,466,249 + 50,643,385 = 171,109,634。差额 69,635,513 来自 D₂ 与 M₂。两张总图 46 个共同节点保持位置与尺寸不变，D₁、M₁、vote1 按差异表换位。',
    '- 以 lxml 重开 32 个 SVG。根据节点边界、折点、字体 cmap 与 advance 复算端口、文字、图框、箭头和交叉。T4 检查图中计算图连线，图例内的短样线、符号内部纹理、局部示意和参数条引线单独目检。组会版内嵌同一组矢量节点，另查中文侧栏与页眉。图 05 交叉为两个门控方向与两条直连 Z，图 10 为两个投影路径，交叉处均无连接点。',
    '- 以 pypdf 和 PyMuPDF 重开每个 PDF，检查纸图宽度、字体嵌入、文本层、无整页位图及书签页序。纸图及组会图均按 300 dpi 比对。MAE 为 RGB 各通道绝对差均值除以 255，页面边缘取两种像素取整的公共区域，最多相差一像素。组会页面按 300 dpi 对应 3200×1800。两种合订本逐页校对单页文字。',
    f"- 纸图最小线宽 {min(m['line'] for m in results.values()):.3f} pt，数据箭头最小长度 {min(m['head'] for m in results.values() if m['head']):.3f} mm，字色相对规定底色的最低对比度 {min(m['contrast'] for m in results.values()):.2f}∶1。灰度检查将基础形状与轮廓记号一起区分。独立大船网络的轮廓多一条内线。",
    '- 图 01/02 的原始 JSON 保持原文。适配印刷时扩大和换行，次要注释随图注列出。图 05 用两处同名 T · 1×1→4 标记接续同一偏置，主图底部另有独立 T 旁路。图 11 的 † 按部署调用链核定为 0.50，原摘录见双语图注。',
    '','## 逐页目检及修改','']
    for k in INDEX:lines.append('- '+k+'　'+rev.get(k,{}).get('note','待目检'))
    lines+=['','## 限制与未核事项','',
    '纸图采用 Arial 常规、粗体和斜体。Arial 缺少的数学符号用 Segoe UI Symbol，中文用 Microsoft YaHei。编辑 SVG 的设备需要相应字体。CairoSVG 导出时将相对上下标换为带绝对位置的文字，并把组合帽单独定位。字号下限按基准文字计算，行内上下标按要求为其 70%。',
    '',
    '任务书未标出 narrow 图。85 mm PNG 是等比缩小的检查样，不符合 7 pt 正文下限，未作为单栏 PDF 交付。检查基于屏幕和 300 dpi 栅格，没有实体打样。未用真实图像、训练权重或推理结果验证性能。','']
    (OUT/'checks/report.md').write_text('\n'.join(lines),'utf8')
    print('T10 16/16 reviewed, SVG digests match' if complete else 'T10 needs human review for unsigned or changed sheets')
if __name__=='__main__':run('--reseed' in sys.argv)

