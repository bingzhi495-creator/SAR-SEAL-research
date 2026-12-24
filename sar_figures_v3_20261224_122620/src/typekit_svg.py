"""Live labels with cmap-checked spans. All measurements are in viewBox units."""
from model import *
from lxml import etree as ET
from fontTools.ttLib import TTFont
from functools import lru_cache
from itertools import groupby
import os
PT=1800*25.4/(178*72); SM=7.05*PT; LG=9*PT
INK=STYLE['ink']; WHITE='#FFFFFF'; NS='http://www.w3.org/2000/svg'
def num(v):return str(round(v,4)) if isinstance(v,float) else str(v)
def el(parent,kind,**a):
    return ET.SubElement(parent,kind,**{k.replace('_','-'):num(v) for k,v in a.items() if v is not None})
FONTDIR=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
FACES={'R':('arial.ttf','Arial'),'I':('ariali.ttf','Arial'),'B':('arialbd.ttf','Arial'),'S':('seguisym.ttf','Segoe UI Symbol'),'C':('msyh.ttc','Microsoft YaHei'),'H':('msyhbd.ttc','Microsoft YaHei')}
@lru_cache(None)
def font(f):
    t=TTFont(FONTDIR/FACES[f][0],fontNumber=0)
    return t,t.getBestCmap(),t['head'].unitsPerEm
@lru_cache(None)
def metric(c,f):
    t,mp,u=font(f);assert ord(c) in mp,(c,f)
    name=mp[ord(c)];g=t['glyf'][name]
    if g.numberOfContours and not hasattr(g,'xMin'):g.recalcBounds(t['glyf'])
    return (t['hmtx'][name][0]/u,getattr(g,'xMin',0)/u,getattr(g,'yMin',0)/u,getattr(g,'xMax',0)/u,getattr(g,'yMax',0)/u)
def extent(s,f,z):
    a=0;left=right=bot=top=0
    for c in s:
        w,l,b,r,t=metric(c,f)
        left=min(left,a+l);right=max(right,a+r);top=max(top,t);bot=min(bot,b);a+=w
    return a*z,(left*z,-top*z,max(a,right)*z,-bot*z)
sub=dict(zip('₀₁₂₃₄₅₆₇₈₉₋ₓₖⱼₜ','0123456789−xkjt'))
sup=dict(zip('ᴸ²³','L23'))
@lru_cache(None)
def chunks(s,bold=False):
    italic={m.start() for m in re.finditer(r'(?<![A-Za-z])(?:[A-Zabdghklmopqrstvwxyzα-ωÂ])(?![A-Za-z])',s)}
    if re.search(r'\w_(?:base|iso|edge)_',s):italic.clear()
    seq=[];fmt={};skip=set()
    for m in re.finditer(r'\^(\d+(?:\.\d+)?)|(?<![a-z]{2})_(\{[^}]+\}|box|anchor|recipe|det|fg|bg|area|vertex|[ijkwh])(?![A-Za-z])',s):
        skip.add(m.start())
        for j in range(m.start()+1,m.end()):
            if s[j] in '{}':skip.add(j)
            else:fmt[j]='super' if m[1] else 'sub'
    for j,c in enumerate(s):
        if j in skip:continue
        if c=='.' and j and j+1<len(s) and s[j-1] in sub and s[j+1] in sub:fmt[j]='sub'
        shift='sub' if c in sub else 'super' if c in sup else ''
        shift=fmt.get(j,shift)
        c=sub.get(c,sup.get(c,c))
        face='B' if bold else ('I' if j in italic or c=='̂' else 'R')
        if ord(c)>=0x4e00 or c=='、':face='H' if bold else 'C'
        if ord(c) not in font(face)[1]:face='S'
        assert ord(c) in font(face)[1],(c,s)
        seq.append(((face,shift),c))
    return [(f,h,''.join(z[1] for z in it)) for (f,h),it in groupby(seq,key=lambda z:z[0])]
@lru_cache(None)
def width(s,z=SM,bold=False):return sum(extent(t,f,z*(.7 if h else 1))[0] for f,h,t in chunks(s,bold))
def label(g,x,y,s,z=SM,bold=False,align='middle',halo=False,fill=INK):
    if not s:return
    w=width(s,z,bold);x=x-{'middle':.5,'start':0,'end':1}[align]*w
    base=y+.347*z
    a=el(g,'text',x=x,y=base,font_size=z,fill=fill,font_family='Arial',text_anchor='start',data_label=s,**{'{http://www.w3.org/XML/1998/namespace}space':'preserve'})
    if halo:a.set('data-halo','1');a.set('stroke',WHITE);a.set('stroke-width','7');a.set('paint-order','stroke fill');a.set('stroke-linejoin','round')
    for f,h,u in chunks(s,bold):
        t=el(a,'tspan',font_family=FACES[f][1],font_size='70%' if h else None,baseline_shift=h or None,font_style='italic' if f=='I' else None,font_weight='bold' if f in ('B','H') else None,data_face=f)
        if h:t.set('style','baseline-shift:'+('-0.257em' if h=='sub' else '0.514em'))
        t.text=u
    return a
def measure(a):
    x=float(a.get('x'));y=float(a.get('y'));z=float(a.get('font-size'))
    for t in a:
        f=t.get('data-face');s=t.text;sh=t.get('baseline-shift','')
        zz=z*(.70 if sh else 1);yy=y+z*{'sub':.18,'super':-.36,'':0}[sh]
        dx,(l,b,r,u)=extent(s,f,zz)
        yield t,x,yy,zz,(x+l,yy+b,x+r,yy+u)
        x+=dx
def lines(s,w,z=SM,bold=False):
    rows=[]
    for line in s.split('\n'):
        if width(line,z,bold)<=w+1:rows.append(line);continue
        cur=''
        for t in line.split():
            if cur and width(cur+' '+t,z,bold)>w+1:rows.append(cur);cur=''
            cur=(cur+' '+t).strip()
        if cur:rows.append(cur)
    return rows
def block(g,x,y,w,h,s,primary=False,bold=False,limit=True):
    items=[]
    for i,t in enumerate(s.split('\n')):
        z=LG if primary and not i else SM; b=(primary and not i) or bold
        for r in lines(t,w,z,b):items.append((r,z,b))
    H=sum(z+4.6 for _,z,_ in items)
    if limit and (H>h+6 or any(width(r,z,b)>w+2 for r,z,b in items)):
        g.set('data-fit',f'{s} needs {max(width(r,z,b) for r,z,b in items):.0f}x{H:.0f} in {w:.0f}x{h:.0f}')
    yy=y-H/2
    for r,z,b in items:
        label(g,x,yy+(z+4.6)/2,r,z,b)
        yy+=z+4.6
