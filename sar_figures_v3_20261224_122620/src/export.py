from render_svg import *
from runtime import cairosvg
from pypdf import PdfReader,PdfWriter
from PIL import Image,ImageDraw,ImageFont
import pymupdf as fitz, numpy as np, io,platform,importlib.metadata,cairocffi
def environment():
    v=['Python '+platform.python_version()]+[n+' '+importlib.metadata.version(n) for n in ('lxml','fonttools','pypdf','pymupdf','pillow','cairosvg','numpy','cairocffi')]
    v+=['Cairo '+cairocffi.cairo_version_string(),'Windows · Arial regular, italic and bold · Segoe UI Symbol for uncovered math glyphs · Microsoft YaHei for Chinese']
    (OUT/'env.txt').write_text('\n'.join(v)+'\n','utf8')
def convert(k):
    from checks import sheet,content
    for mode in ['paper','deck']:
        d=mode=='deck'
        doc=content(OUT/'deck'/f'fig{k}_16x9.svg') if d else sheet(k)
        src=cairo_source(doc)
        file=TMP/f'deck{k}.pdf' if d else OUT/'paper'/f'fig{k}.pdf'
        cairosvg.svg2pdf(bytestring=src,dpi=300 if d else 96,write_to=str(file))
        if d:cairosvg.svg2png(bytestring=src,write_to=str(OUT/'deck'/f'fig{k}_16x9.png'))
def reopen(f,count=1,mm=None):
    doc=fitz.open(f)
    reader=PdfReader(f)
    assert len(reader.pages)==len(doc)==count
    if count>1:assert [t.title for t in reader.outline]==[i['bookmark'] for i in INDEX.values()] and [reader.get_destination_page_number(t) for t in reader.outline]==list(range(16))
    for p in doc:
        if mm:assert abs(p.rect.width*25.4/72-mm)<.5,(f,p.rect)
        assert p.get_text().strip() and not p.get_images() and p.get_fonts(),(f,p.number)
        assert all(doc.extract_font(x[0])[3] for x in p.get_fonts()),(f,p.number)
        assert '�' not in p.get_text() and '\u0000' not in p.get_text()
    return doc
def atlas(mode):
    folder=OUT/mode;writer=PdfWriter()
    for k,item in INDEX.items():
        f=folder/f'fig{k}.pdf' if mode=='paper' else TMP/f'deck{k}.pdf'
        writer.add_page(PdfReader(f).pages[0])
        writer.add_outline_item(item['bookmark'],int(k)-1)
    writer.compress_identical_objects()
    dest=OUT/f'atlas_{mode}.pdf'
    writer.write(dest)
    with reopen(dest,16,178 if mode=='paper' else None) as d:
        for i,k in enumerate(INDEX):
            if mode=='deck':
                with reopen(TMP/f'deck{k}.pdf') as single:assert single[0].get_text()==d[i].get_text()
                assert abs(d[i].rect.width/d[i].rect.height-16/9)<1e-5
            else:
                with reopen(OUT/'paper'/f'fig{k}.pdf',mm=178) as single:assert single[0].get_text()==d[i].get_text()
def fidelity(k,geo):
    from checks import sheet
    folder=OUT/'checks'
    with reopen(OUT/'paper'/f'fig{k}.pdf',mm=178) as pdf:
        p=pdf[0];pix=p.get_pixmap(dpi=300,alpha=False)
        out=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        out.save(folder/f'print178_{k}.png',dpi=(300,300))
        out.convert('L').save(folder/f'gray_{k}.png',dpi=(300,300))
        w=round(85*300/25.4)
        out.resize((w,round(w*out.height/out.width)),Image.Resampling.LANCZOS).save(folder/f'print85_{k}.png',dpi=(300,300))
        svg=cairo_source(sheet(k));w=p.rect.width*300/72;h=p.rect.height*300/72
        raster=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg,output_width=w,output_height=h))).convert('RGB')
        a=np.asarray(out,dtype=np.int16);b=np.asarray(raster,dtype=np.int16);u=min(a.shape[0],b.shape[0]);v=min(a.shape[1],b.shape[1])
        assert abs(a.shape[0]-b.shape[0])<=1 and abs(a.shape[1]-b.shape[1])<=1
        err=float(np.mean(np.abs(a[:u,:v]-b[:u,:v]))*100/255)
        dr=ImageDraw.Draw(out);scale=w/1800
        for r,_ in geo['boxes'].values():dr.rectangle([z*scale for z in r],outline='#DC3939',width=1)
        for x,y in geo['ports']+list(geo['dots'].values()):
            s=7 if (x,y) in geo['dots'].values() else 4
            dr.ellipse([x*scale-s,y*scale-s,x*scale+s,y*scale+s],outline='#D90B20',width=2)
        out.save(folder/f'overlay_{k}.png')
    with Image.open(OUT/'deck'/f'fig{k}_16x9.png') as im:assert im.size==(3200,1800);im.verify()
    return err
def contact():
    folder=OUT/'checks';out=Image.new('RGB',(3200,2140),'#E6EDF1')
    d=ImageDraw.Draw(out);face=ImageFont.truetype(str(FONTDIR/'msyhbd.ttc'),25)
    for i,(k,v) in enumerate(INDEX.items()):
        x=i%4*800;y=i//4*535;d.rectangle([x+10,y+10,x+790,y+525],fill='white')
        d.text((x+30,y+24),k+'    '+v['title'],font=face,fill=INK)
        with Image.open(folder/f'print178_{k}.png') as im:
            im.thumbnail((758,439),Image.Resampling.LANCZOS)
            out.paste(im,(x+400-im.width//2,y+290-im.height//2))
    out.save(folder/'contact_sheet.png')
