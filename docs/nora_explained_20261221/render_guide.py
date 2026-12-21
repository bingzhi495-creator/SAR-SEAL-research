"""Render the matching Chinese Markdown into a paginated expert guide.
Run in a Python environment with reportlab, matplotlib and numpy.
Defaults to Windows Microsoft YaHei and Consolas. Override CN_REG, CN_BOLD and MONO_FONT as needed.
"""
import os, re, io
from pathlib import Path
from functools import lru_cache
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MP
import matplotlib as mpl
import numpy as np
mpl.rcParams['mathtext.fontset'] = 'stix'
here=Path(__file__).resolve().parent
source=here / "NORA_算法与实验详解.md"
dest=source.with_suffix(".pdf")
for name, env, fname in [('r','CN_REG','msyh.ttc'),('b','CN_BOLD','msyhbd.ttc'),('m','MONO_FONT','consola.ttf')]:
    fm.registerFont(TTFont(name,os.environ.get(env,'C:/Windows/Fonts/'+fname)))
W,H=A4
L=44
R=W-L
TW=R-L
dark='#112F42'
ink='#193141'
slate='#4C6372'
teal='#006F68'
orange='#AD4C1C'
blue='#255992'
tint='#E9F5F3'
paper='#F4F7F9'
line='#CEDDE3'
bg='#FFFFFF'
stroke=HexColor
section_names=['研究问题','任务与指标','发现过程','训练采样','配对训练','发现过程','算子定义','输入特征','网络与损失','数学推导','手算实例','串联实验','实际得失','条件扩展','设计归属','代码复核','证据索引']
def rect(x,y,w,h,color):
    if not dry:
        c.setFillColor(stroke(color));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def rule(x,y,u,v,col=line,th=.65):
    if not dry:
        c.setStrokeColor(stroke(col));c.setLineWidth(th);c.line(x,H-y,u,H-v)
def label(x,y,t,sz=10,font='r',color=ink,align='left'):
    if dry:return
    c.setFillColor(stroke(color));c.setFont(font,sz)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,H-y,t)
def dot(x,y,r,col):
    if not dry:
        c.setFillColor(stroke(col));c.circle(x,H-y,r,fill=1,stroke=0)
@lru_cache(maxsize=30000)
def width(t,font,size):
    return fm.stringWidth(t,font,size)
def wrap(s,size,font='r',available=TW):
    chunks=re.split(r'(\*\*.*?\*\*|\[[^]]+\]\([^)]+\))',s)
    rows=[]; row=[];used=0
    for chunk in chunks:
        f=font
        url=None
        if not chunk:continue
        if chunk.startswith('**'):
            chunk=chunk[2:-2];f='b'
        if '](' in chunk:
            chunk,url=chunk[1:-1].split('](',1)
        tokens=re.findall(r'[a-zA-Z0-9_+\-−.×/%]+|.',chunk)
        for word in tokens:
            w=width(word,f,size)
            if not row and word==' ':continue
            if used+w>available and row:
                carry=[]
                if word in '，。、？）】”！：；％,.)]》' or row[-1][0] in '（【“《':
                    if len(row)>1:carry=[row.pop()]
                rows.append(row);row=carry;used=sum(x[3] for x in row)
                if word==' ':continue
            row.append((word,f,url,w));used+=w
    if row:rows.append(row)
    return rows
def paint(rows,x,y,size,leading,color=ink,right=0):
    if dry:return
    for i,row in enumerate(rows):
        base=y+size+i*leading;pos=x
        if right:pos=right-sum(v[3] for v in row)
        groups=[]
        for t,f,url,w in row:
            if groups and groups[-1][1:3]==[f,url]:
                groups[-1][0]+=t;groups[-1][3]+=w
            else:groups.append([t,f,url,w])
        for val,f,url,w in groups:
            label(pos,base,val,size,f,teal if url else color)
            if url:
                rule(pos,base+1.8,pos+w,base+1.8,'#9ACECA',.45)
                c.linkURL(url,(pos,H-base-2,pos+w,H-base+size),relative=0,thickness=0)
            pos+=w

@lru_cache(None)
def mathshape(string):
    return TextPath((0,0),'$'+string+'$',size=15.6,prop=FontProperties(family="DejaVu Sans"))
def equation(s,y):
    mp=mathshape(s)
    bb=mp.get_extents()
    scale=min(1,(TW-36)/bb.width)
    height=bb.height*scale+18
    if not dry:
        rect(L,y,TW,height,paper)
        c.saveState()
        c.translate(W/2-scale*(bb.x0+bb.x1)/2,H-y-height/2-scale*(bb.y0+bb.y1)/2)
        c.scale(scale,scale)
        c.setFillColor(stroke(dark))
        p=c.beginPath()
        for pts,code in mp.iter_segments(curves=True,simplify=False):
            if code==MP.MOVETO:p.moveTo(*pts);last=pts
            elif code==MP.LINETO:p.lineTo(*pts);last=pts
            elif code==MP.CURVE3:
                mid,end=pts[:2],pts[2:]
                p.curveTo(*((last+2*mid)/3),*((end+2*mid)/3),*end)
                last=end
            elif code==MP.CURVE4:p.curveTo(*pts);last=pts[-2:]
            elif code==MP.CLOSEPOLY:p.close()
        c.drawPath(p,stroke=0,fill=1,fillMode=1)
        c.restoreState()
    return height
def table(rows,y,number,idx,f):
    specs={2:[.15,.24,.61],3:[.38,.22,.40],5:[[.44,.17,.16,.23],[.455,.185,.18,.18]][idx] if number==5 else [],
           6:[.437,.19,.17,.203],8:[.105,.48,.415],11:[.24,.19,.19,.19,.19],
           12:[[.426,.15,.15,.274],[.385,.16,.455]][idx] if number==12 else [],
           13:[.387,.14,.473],15:[.295,.45,.255],16:[.246,.41,.344]}
    cols=specs[number]
    align=[a.strip().endswith(':') for a in rows[1].strip('|').split('|')]
    font=min(10.3,f*.914)
    for j,ln in enumerate(rows):
        if j==1:continue
        arr=ln.strip('|').split('|');assert len(cols)==len(arr)
        wids=[TW*w for w in cols]
        texts=[wrap(t,font,'b' if not j else 'r',w-14) for t,w in zip(arr,wids)]
        lead=font*1.46
        height=max(len(t) for t in texts)*lead+8
        rect(L,y,TW,height,dark if j==0 else (paper if j%2==0 else bg))
        x=L
        for k,(tx,w) in enumerate(zip(texts,wids)):
            paint(tx,x+7,y+(height-lead*len(tx))/2-0.3,font,lead,bg if j==0 else ink,x+w-7 if align[k] else 0)
            x+=w
        y+=height
    rule(L,y,R,y)
    return y
def grid(x,y,n,m,z,fn):
    for r in range(m):
        for j in range(n):
            rect(x+j*z,y+r*z,z-.75,z-.75,fn(r,j))
def diagram(name,y):
    if name=='ship':
        for i,t in enumerate(['标注轮廓  G','预测掩膜  M','叠加比较']):
            x=L+12+i*171;z=12
            label(x+70,y+12,t,10,'b',dark,'center')
            def col(r,j):
                a=1<=r<=4 and 1<=j<=10
                b=2<=r<=5 and 1<=j<=10
                if i==0:return teal if a else '#E4ECF0'
                if i==1:return blue if b else '#E4ECF0'
                return teal if a and b else '#EEB967' if a else '#628CBD' if b else '#E4ECF0'
            grid(x,y+21,12,7,z,col)
            label(x+70,y+119,['40 格','40 格，向下偏 1 格','30 格相交，50 格并集'][i],9,'r',slate,'center')
        label(W/2,y+139,'图 1    矩形示例。右图绿色为重合，黄为漏分，蓝为误分。格子面积均为 1。',9,'r',slate,'center')
        return 146
    if name=='sample':
        for i,(name0,ids) in enumerate([('源格索引',list(range(8))),('旧采样位置',[0,1,3,4,6]),('中心采样位置',[0,2,4,5,7])]):
            label(L+2,y+16+i*28,name0,10,'b')
            z=37 if i==0 else 59.2
            for j,v in enumerate(ids):
                x=L+95+j*z
                rect(x,y+28*i,z-2,22,teal if v in (2,3) else '#E7EFF2')
                label(x+z/2-1,y+i*28+15,str(v),10.5,'b',bg if v in (2,3) else dark,'center')
            if i:label(R-5,y+16+i*28,'0 0 1 0 0' if i==1 else '0 1 0 0 0',11,'m',teal,'right')
        label(L,y+94,'图 2    长度 8 缩到 5。格内为选中的源索引，绿色是船体，右侧为输出标签。',9,'r',slate)
        return 101
    if name=='oracle':
        for j,(name0,v) in enumerate(zip(['原掩膜','固定搭档','独立、等量','独立、配比可变'],[7,11,27,38])):
            label(L+4,y+j*21+11,name0,9.8)
            rect(L+103,y+j*21,345,13,paper)
            rect(L+103,y+j*21,345*v/40,13,[slate,blue,teal,teal][j])
            label(L+110+345*v/40,y+j*21+11,str(v),10,'b',dark)
        label(L,y+96,'图 3    使用真值选位置的上界。横条表示达到阈值的个数，分母均为 412。',9,'r',slate)
        return 103
    if name=='band':
        z=11.5
        grid(L+5,y,18,10,z,lambda r,j: ('#5885B1' if 3<=r<=6 and 3<=j<=14 else
            ('#C4E9E2' if 1<=r<=8 and 1<=j<=16 else '#E5ECEF')))
        for j,(t,col) in enumerate([('外侧两层，允许补入','#C4E9E2'),('内侧两层，允许删除','#5885B1'),('区域外，保留原值','#E5ECEF')]):
            rect(L+240,y+13+24*j,13,13,col)
            label(L+263,y+24+24*j,t,10)
        label(L+240,y+98,'窄船宽 4 格，两侧内带恰好覆盖全宽。',9.1,'r',slate)
        label(L,y+130,'图 4    候选带示意。假设检测框包含整幅示意网格，尚未做不确定性筛选。',9,'r',slate)
        return 137
    if name=='points':
        for j,(letter,dr,val) in enumerate([('F',2,'0.30'),('L',4,'0.45'),('I',10,'0.70')]):
            x=L+5+j*171
            label(x+74,y+13,letter+'    +'+val,11,'b',teal,'center')
            z=10.8; top=y+22
            grid(x,top,14,8,z,lambda r,j:'#BCD3E7' if 2<=r<6 and 2<=j<12 else '#EFF3F6')
            xx=lambda u:x+(u+.5)*z
            yy=lambda v:top+(v+.5)*z
            rule(xx(3),yy(1),xx(dr),yy(2),dark,1.5)
            for u in [3,5,10]:dot(xx(u),yy(1),3.7 if u==3 else 2.4,teal if u==3 else '#8BB9B5')
            for u in [2,4,10]:dot(xx(u),yy(2),3.7 if u==dr else 2.4,orange if u==dr else '#D2A686')
            label(x+74,y+122,'A1    /    D'+str(j+1),9.8,'b',dark,'center')
        label(L,y+140,'图 5    绿色点补入，橙色点删除。细线仅表示被共同选中。分数和位置均为教学设定。',9,'r',slate)
        return 147
    if name=='effect':
        for j,(text,v,col) in enumerate([('改善',1012,teal),('退步',252,orange),('持平',197,slate)]):
            w=TW*v/1461
            x=L+TW*[0,1012,1264][j]/1461
            rect(x,y,w-1,24,col)
            label(x+w/2,y+16,f"{text} {v:,}",9.4,'b',bg,'center')
        label(L+4,y+46,'改善实例    80.630 → 81.361',11,'b',teal)
        label(L+267,y+46,'退步实例    76.190 → 75.874',11,'b',orange)
        label(L,y+64,'图 6    单头固定匹配连续 IoU。两个实例分别接近改善组、退步组的变化中位数。',9,'r',slate)
        return 70
    raise ValueError(name)

def read_page(txt):
    title,*lines=txt.strip().splitlines()
    num=int(title[:2])
    blocks=[]
    i=0
    while i<len(lines):
        ln=lines[i]
        if ln.startswith('```'):
            j=lines.index('```',i+1)
            blocks.append(('code',lines[i+1:j]))
            i=j
        elif ln.startswith('|'):
            j=i
            while j+1<len(lines) and lines[j+1].startswith('|'):j+=1
            blocks.append(('table',lines[i:j+1]))
            i=j
        elif ln.startswith('> '):blocks.append(('hero',ln[2:]))
        elif ln.startswith('### '):blocks.append(('h3',ln[4:]))
        elif ln.startswith('$$'):blocks.append(('eq',ln[2:-2].strip()))
        elif ln.startswith('<!-- draw:'):blocks.append(('dia',ln.split(':')[1].split()[0]))
        elif ln.strip():blocks.append(('text',ln))
        i+=1
    return num,title[3:],blocks

def flow(number,blocks,font,gap):
    idx=0
    y=120 if number==1 else 97
    for kind,value in blocks:
        if kind=='table':
            y=table(value,y,number,idx,font)
            idx+=1
        elif kind=='h3':
            y+=1.4
            label(L,y+12.5,value,13.4,'b',teal)
            y+=17
        elif kind=='eq':
            y+=equation(value,y)
        elif kind=='dia':
            y+=diagram(value,y)
        elif kind=='hero':
            fs=font+.45
            lines=wrap(value,fs,'b',TW-26)
            lead=fs*1.56
            hh=lead*len(lines)+13
            rect(L,y,TW,hh,tint);rect(L,y,3,hh,teal)
            paint(lines,L+13,y+6,fs,lead,dark)
            y+=hh
        elif kind=='code':
            fs=min(10.25,(TW-22)/max(width(t,'m',1) for t in value))
            lead=fs*1.36
            rect(L,y,TW,lead*len(value)+14,'#112F42')
            for j,t in enumerate(value):
                label(L+11,y+j*lead+fs+6,t,fs,'m','#E3F6F4')
            y+=lead*len(value)+14
        else:
            f=font if number!=17 or not value.startswith(('[R','[C')) else min(font,9.7)
            rows=wrap(value,f,'r',TW)
            lead=f*1.61
            paint(rows,L,y,f,lead)
            y+=lead*len(rows)
        y+=gap
    return y-gap
def render():
    global dry,c
    chunks=re.split(r'^## ',source.read_text(encoding='utf-8-sig'),flags=re.M)
    doc_title=chunks[0].strip('# \n')
    pages=[read_page(chunk) for chunk in chunks[1:]]
    c=Canvas(str(dest),pagesize=A4,pageCompression=1,invariant=1)
    c.setTitle(doc_title)
    c.setAuthor('SAR / SEAL')
    for number,title,blocks in pages:
        dry=True
        for f in [11.7,11.5,11.3,11.1,10.9,10.7,10.5,10.3,10.1,9.9,9.7,9.5,9.3,9.1,8.9]:
            height=flow(number,blocks,f,6.5)
            if height<780:break
        gap=min(14,6.5+(785-height)/(len(blocks)-1))
        if gap<3:raise ValueError((number, height,gap))
        dry=False
        dest_id='p'+str(number)
        c.bookmarkPage(dest_id)
        c.addOutlineEntry(f'{number:02d}  {title}',dest_id)
        label(L,33,"SAR    /    NORA",10,'b',teal)
        label(L+104,33,"舰船实例分割    ·    算法与实验详解",9,'r',slate)
        label(R,33,section_names[number-1],9,'b',teal,'right')
        rule(L,43,R,43,line)
        if number==1:
            label(L,78,doc_title,23.2,'b',dark)
            label(L,104,title,14,'b',teal)
        else:
            label(L,77,f'{number:02d}',17.3,'b',teal)
            label(L+38,77,title,18.6,'b',dark)
        h=flow(number,blocks,f,gap)
        print(number,round(h,1),f,round(gap,1))
        assert h<797
        rule(L,803,R,803)
        label(L,820,'SAR 舰船感知研究    /    2026.12.21',8.6,'r',slate)
        label(R,820,f'{number:02d}    /    {len(pages):02d}',9.5,'b',teal,'right')
        c.showPage()
    c.save()
if __name__=='__main__':
    render()
