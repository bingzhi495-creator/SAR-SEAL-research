"""Local illustrated atlas. Build after the standalone technical edition."""
from visual import *
from model import OUT,read
from pypdf import PdfReader,PdfWriter
from pypdf.annotations import Link
import pymupdf as fitz, numpy as np, copy, hashlib
NOTES=[
'主路和大船分支各自读图，掩膜去重后再调分和补边',
'新增一套检测器和掩膜网络，仍只用三个查询器和一个边界头',
'同一候选框从原图取三种窗口，两个数据集分别评估',
'多看一个尺度只增加调用，增加一套独立权重才增加参数',
'四级特征对齐到同一网格，逐点分配权重后加和',
'同一艘船的候选框先在单视图投票，再跨视图与检测器合并',
'用近邻关系补充局部图像证据，查询概率只参与评分',
'沿五条跳连追踪分辨率，观察框提示与灰度特征的汇合位置',
'格心表示面积，格点表示顶点，质量向量绕过残差分支',
'以原图像素为单位，沿船体轮廓的法线调整采样位置',
'先按框长边选择解码，再对主掩膜去重并加入备选',
'两组低分辨率视图复用大船权重，按长框回到原图取样',
'新加入的行来自哪条分支，决定它要与哪些已保留掩膜比较',
'左侧只改实例分数，右侧只补充紧贴原轮廓的像素',
'五组监督分别作用于对应模块，训练损失均不进入在线推理',
'只切换主路配方，共用相同的大船分支配置并关闭两项后处理']
DEST=[5,7,8,10,11,12,13,14,14]
def presentation(v):
    root=base(3200,1800)
    g=el(root,'g',id='group-title')
    k=v.k;i=int(k)
    title=INDEX[k]['title'];note=NOTES[i-1]
    accent=getattr(v,{5:'blue',6:'blue',7:'violet',8:'teal',9:'teal',10:'edge',11:'rank',12:'gold',13:'merge',14:'shore',15:'red'}.get(i,'ink'))
    el(g,'rect',x=165,y=53,width=11,height=75,fill=accent)
    label(g,203,91,k,64,True,'start',False,accent)
    label(g,310,91,title,61,True,'start',False,accent)
    label(g,3036,99,note,42,False,'end',False,v.gray)
    assert 310+width(title,61,True)+65<3036-width(note,42),(title,note)
    el(g,'rect',x=165,y=157,width=2870,height=3,fill=v.light)
    g=el(root,'g',id='group-plate',transform='translate(259 173) scale(1.49)')
    for child in v.root:g.append(copy.deepcopy(child))
    nav=Visual(v.k);nav.root=root;nav.group('module-key')
    nav.line([(165,1686),(3035,1686)],v.light,3)
    for j,(num,name,zh,key) in enumerate(MODULES):
        x=196+323*j;c=getattr(v,key)
        nav.symbol(x,1737,key,c,19)
        nav.t(x+41,1737,num+' '+zh,36,True,c,'start')
        active=i==DEST[j] or (i==6 and j==0) or (i==9 and j==2)
        if active:nav.line([(x-12,1686),(x+234,1686)],c,8)
    return root
def nodes(root,kind):return root.xpath('//*[local-name()="'+kind+'"]')
def validate_svg(root,v):
    ids=[a.get('id') for a in root.xpath('//*[@id]')]
    assert len(set(ids))==len(ids)
    images=nodes(root,'image')
    assert len(images)==len(v.trace)>0
    for j,z in zip(images,v.trace):
        ref=sample(z['key'])[0]
        assert base64.b64decode(j.get(XLINK).split(',')[1])==ref
    assert len(nodes(root,'text'))>9 and nodes(root,'path')
def open_pdf(f,n=1,mm=False,photo=True):
    with fitz.open(f) as pdf:
        r=PdfReader(f)
        assert len(pdf)==n==len(r.pages)
        if n>1:assert [r.get_destination_page_number(b) for b in r.outline]==list(range(n))
        for p in pdf:
            assert p.get_fonts() and p.get_text().strip() and p.get_drawings()
            assert all(pdf.extract_font(x[0])[3] for x in p.get_fonts())
            assert '�' not in p.get_text() and '\x00' not in p.get_text()
            if photo or p.number%2==0:
                assert p.get_images(),(f,p.number)
                if n>1 and not mm:
                    assert [link['page'] for link in p.get_links()]==[(x-1)*(1 if n==16 else 2) for x in DEST]
            if mm:assert abs(p.rect.width*25.4/72-178)<.5
            else:assert abs(p.rect.width/p.rect.height-16/9)<.00001
def check_pdf(file,png,paper,k):
    open_pdf(file,mm=paper)
    with fitz.open(file) as d:
        pix=d[0].get_pixmap(dpi=300,alpha=False)
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        a=np.asarray(im,dtype=np.int16);b=np.asarray(png.convert('RGB'),dtype=np.int16)
        u,w=min(a.shape[0],b.shape[0]),min(a.shape[1],b.shape[1])
        assert max(abs(a.shape[j]-b.shape[j]) for j in [0,1])<=1
        err=float(np.mean(abs(a[:u,:w]-b[:u,:w]))*100/255)
        assert err<2,(k,err)
        if paper:
            im.save(LOCAL/'checks'/f'print178_{k}.png',dpi=(300,300))
            im.convert('L').save(LOCAL/'checks'/f'gray_{k}.png',dpi=(300,300))
        return round(err,4)
def render(k):
    v=make(k);problems=check(v.root)
    assert not problems,(k,problems)
    row=dict(text=len(nodes(v.root,'text')),images=len(v.trace),errors=problems)
    for mode in ['paper','deck']:
        paper=mode=='paper'
        path=LOCAL/mode/('fig'+k+('' if paper else '_16x9')+'.svg')
        source=v.root if paper else presentation(v)
        path.write_bytes(xml(source))
        doc=ET.parse(str(path));validate_svg(doc,v)
        row[mode+'_svg_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        buf=cairo_source(source)
        pdf=path.with_suffix('.pdf') if paper else TMP/f'visual{k}.pdf'
        cairosvg.svg2pdf(bytestring=buf,dpi=96 if paper else 300,write_to=str(pdf))
        if paper:
            with fitz.open(pdf) as f:w,h=f[0].rect.width*300/72,f[0].rect.height*300/72
            png=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=buf,output_width=w,output_height=h)))
        else:
            cairosvg.svg2png(bytestring=buf,write_to=str(path.with_suffix('.png')))
            png=Image.open(path.with_suffix('.png'));assert png.size==(3200,1800)
        with png:row[mode+'_mae_pct']=check_pdf(pdf,png,paper,k)
    vtrace=[dict(r,rotation_convention='CCW, rot90') for r in v.trace]
    (TMP/f'vis{k}.json').write_text(json.dumps([row,vtrace]),'utf8')
    print(k,'OK |',row['images'],'views | MAE%',row['paper_mae_pct'],row['deck_mae_pct'],flush=True)


def collect():
    rows={};refs={}
    for k in INDEX:
        rows[k],refs[k]=json.loads((TMP/f'vis{k}.json').read_text('utf8'))
        for mode in ['paper','deck']:
            path=LOCAL/mode/('fig'+k+('' if mode=='paper' else '_16x9')+'.svg')
            assert rows[k][mode+'_svg_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    (LOCAL/'checks'/'review.json').write_text(json.dumps(rows,indent=2),'utf8')
    (LOCAL/'sources.json').write_text(json.dumps(refs,indent=2),'utf8')
    for mode in ['paper','deck','guide']:
        out=PdfWriter()
        if mode=='guide':tech=PdfReader(OUT/'atlas_deck.pdf')
        for i,k in enumerate(INDEX):
            f=LOCAL/'paper'/f'fig{k}.pdf' if mode=='paper' else TMP/f'visual{k}.pdf'
            out.add_page(PdfReader(f).pages[0])
            out.add_outline_item(title=INDEX[k]['bookmark'] if mode!='guide' else k+'  图解  '+INDEX[k]['title'],page_number=len(out.pages)-1)
            if mode=='guide':
                out.add_page(tech.pages[i])
                out.add_outline_item(title=k+'  结构  '+INDEX[k]['title'],page_number=len(out.pages)-1)
        if mode!='paper':
            step=1 if mode=='deck' else 2
            for i in range(16):
                for j,number in enumerate(DEST):
                    x=165+j*323
                    box=[r*72/300 for r in (x,0,x+300,114)]
                    out.add_annotation(i*step,Link(rect=box,target_page_index=step*(number-1)))
        out.compress_identical_objects()
        path=LOCAL/(f'atlas_{mode}.pdf' if mode!='guide' else 'SAR_visual_guide.pdf')
        out.write(path)
        open_pdf(path,32 if mode=='guide' else 16,mode=='paper',mode!='guide')
        print(path.name,len(out.pages),'pages and bookmarks OK',flush=True)
    with fitz.open(LOCAL/'atlas_deck.pdf') as doc:
        sheet=Image.new('RGB',(2880,1660),'#D6E1EA')
        for i,p in enumerate(doc):
            z=706/p.rect.width;pix=p.get_pixmap(matrix=fitz.Matrix(z,z),alpha=False)
            page=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            sheet.paste(page,(7+(i%4)*720,9+(i//4)*415))
            page.save(TMP/('small'+str(i+1).zfill(2)+'.png'))
        sheet.save(LOCAL/'checks'/'contact_sheet.png')
    report=['# 实景图解版复核','',
        '重建命令为 python src/visual_export.py，使用本地 HRSID 原始数据。共 16 张实景图，含纸版与组会版。图中影像以原始 JPEG 字节嵌入，取景用矢量裁窗，标注、连线、算子和文字独立。每个嵌入图均已与对应原始字节比对，来源和窗口见 [sources.json](../sources.json)。','',
        '在 300 dpi 下逐页比较由 SVG 导出的 PNG 与 PDF 重栅格化图像，误差按 RGB 平均绝对差除以 255 计。已重新解析两套 SVG，检查图解区域文字的字形覆盖、最低字号、重叠、画布边界与 ID 唯一性。PDF 用两种库回读，检查嵌入字体、矢量内容、图像、页宽或比例和书签次序。组会版和带技术附图的合订版逐页检查 9 个模块入口的目标页。','',
        '|图号|实景窗数|正文标签|文字冲突|纸图误差 %|组会误差 %|','|---|---:|---:|---:|---:|---:|']
    for k,r in rows.items():report.append(f"|{k}|{r['images']}|{r['text']}|{len(r['errors'])}|{r['paper_mae_pct']:.3f}|{r['deck_mae_pct']:.3f}|")
    report+=['','实景版另行检查。用户最初指定的纯矢量 T1–T10 检查只适用于 [技术版](../../out/checks/report.md)。实景版未应用禁止位图和固定节点形状等规则。未做实体打样或模型推理。灰度校样用于阅读检查，颜色承担路径区分时请同时参考文字。']
    (LOCAL/'checks'/'report.md').write_text('\n'.join(report)+'\n','utf8')
    print('16/16 checked | SAR views',sum(r['images'] for r in rows.values()),'| max MAE%',max(r[m+'_mae_pct'] for r in rows.values() for m in ('paper','deck')))
if __name__=='__main__':
    args=sys.argv[1:]
    if not args or args!=['--collect']:
        for k in ([a.zfill(2) for a in args] if args else INDEX):render(k)
    if not args or args==['--collect']:collect()
