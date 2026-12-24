"""Local image edition. Load unmodified JPG bytes from the supplied HRSID archive.
Only the diagram SVGs and illustrated exports contain pixels and sample geometry.
"""
import base64,math,sys,os,io,importlib
from zipfile import ZipFile
from functools import lru_cache
from render_svg import base,label,width,el,xml,cairo_source,ET,INK,NS
from model import ROOT,INDEX,TMP,json,Path
from checks import overlap,bbox_of
from runtime import cairosvg
from PIL import Image
LOCAL=ROOT/'illustrated'
MODULES=[('05–06','Detector','检测','blue'),('07','Queries','查询','violet'),('08–09','Dual grid','双网格','teal'),('10','Boundary','边界校正','edge'),('11','Ranking','解码评分','rank'),('12','Large','大船','gold'),('13','Fusion','跨路去重','merge'),('14a','Shore','近岸调分','shore'),('14c','Rim','轮廓补全','rim')]
ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
XLINK='{http://www.w3.org/1999/xlink}href'
for suffix in ('paper','deck','checks'): (LOCAL/suffix).mkdir(parents=True,exist_ok=True)
def data_root():
    if 'HRSID_JPG' in os.environ:return Path(os.environ['HRSID_JPG'])
    return Path(json.loads((TMP/'location.json').read_text('utf8'))['HRSID_JPG'])
# HRSID train2017 image / annotation ids and field of view in source pixels.
SAMPLES={'ship':(2924,6738,146),'long':(3356,10063,520),'scene':(3356,10063,800),
         'port':(3457,10377,493),'fleet':(3449,10329,650),'sea':(3449,10329,800),
         'shore':(3457,10377,800),'small':(3356,10058,160),'chip':(2924,6738,167),
         'window':(2924,6738,128),'tiny':(3356,10056,96),'single':(2924,6738,800)}
@lru_cache(None)
def archive():
    root=data_root()
    with (root/'annotations/train2017.json').open(encoding='utf8') as f:d=json.load(f)
    zips=[ZipFile(root/f'JPEGImages{i}.zip') for i in (1,2)]
    index={Path(p).name:(z,p) for z in zips for p in z.namelist() if p.lower().endswith('.jpg')}
    return d,index
@lru_cache(None)
def sample(key):
    d,index=archive()
    img,aid,z=SAMPLES[key]
    f=next(row['file_name'] for row in d['images'] if row['id']==img)
    file,p=index[f];jpg=file.read(p)
    with Image.open(io.BytesIO(jpg)) as im:assert im.size==(800,800)
    rows=sorted((row for row in d['annotations'] if row['image_id']==img),key=lambda a:a['id']!=aid)
    assert rows[0]['id']==aid
    x,y,w,h=rows[0]['bbox'];cx=min(800-z/2,max(z/2,x+w/2));cy=min(800-z/2,max(z/2,y+h/2))
    polys=[list(zip(a['segmentation'][0][::2],a['segmentation'][0][1::2])) for a in rows]
    return jpg,f,cx,cy,z,polys
class Visual:
    edge='#A03962';rank='#43558F';merge='#73513B';shore='#526932';rim='#9E4636'
    ink='#152A3F';blue='#2364A2';teal='#087F75';gold='#B45A20';violet='#7751A7';red='#BD4253';gray='#465E70';light='#C6D4DD';white='#FFFFFF';lemon='#FFD166';mint='#55E5CB'
    def __init__(self,k):
        self.k=k;self.root=base(1800,1000,True);self.g=self.root;self.i=0;self.trace=[]
        self.defs=el(self.root,'defs')
    def group(self,name):
        self.g=el(self.root,'g',id='group-'+name)
        return self.g
    def tint(self,color,amount=.15):
        return '#'+''.join(f'{min(255,max(0,round(255+(int(color[j:j+2],16)-255)*amount))):02x}' for j in (1,3,5))
    def t(self,x,y,s,z=28,b=False,c=None,anchor='middle'):
        return label(self.g,x,y,str(s),z,b,anchor,False,c or self.ink)
    def width(self,s,z=28,b=False):return width(s,z,b)
    def section(self,x,y,s,c=None):
        self.rect(x,y-15,7,31,c or self.blue,'none')
        self.t(x+21,y,s,32,True,c or self.blue,'start')
    def symbol(self,x,y,key,c,s=12):
        if key=='blue':
            for j in range(3):self.rect(x-s+2*j*s/3,y-s*(1-.23*j),.53*s,2*s*(1-.23*j),c,'none')
        elif key=='violet':
            for i,j in [(-.54,-.44),(.54,-.44),(0,.56)]:self.circle(x+i*s,y+j*s,s*.42,c)
        elif key=='teal':
            for i in [-1,1]:
                for j in [-1,1]:self.rect(x+(i*.51-.41)*s,y+(j*.51-.41)*s,.82*s,.82*s,c,'none')
        elif key=='edge':self.line([(x-s,y+s*.35),(x-.35*s,y-.65*s),(x+s*.35,y+s*.65),(x+s,y-.35*s)],c,.36*s)
        elif key=='rank':
            for j in range(3):self.rect(x-s,y-s+2*j*s/3,(2-j*.55)*s,.5*s,c,'none')
        elif key=='gold':self.poly([(x-s,y-s),(x-.23*s,y-s*.84),(x+s,y+.75*s),(x+.32*s,y+s),(x-s,y-.7*s)],c,'none')
        elif key=='merge':
            for j in [-.42,.42]:self.circle(x+j*s,y,s*.66,'none',c,.24*s)
        elif key=='shore':self.poly([(x-s,y-s*.8),(x+s,y-s*.8),(x,y+s)],c,'none')
        elif key=='rim':
            self.circle(x,y,s*.85,'none',c,.29*s);self.circle(x,y,s*.24,c)
    def path(self,d,fill='none',stroke=None,sw=2.5,opacity=1,dash=None):
        return el(self.g,'path',d=d,fill=fill,stroke=stroke or self.ink,stroke_width=sw,stroke_linejoin='round',stroke_linecap='round',opacity=opacity,stroke_dasharray=dash)
    def line(self,points,c=None,sw=2.5,dash=None):
        return self.path('M'+' L'.join(f'{x:.3f},{y:.3f}' for x,y in points),stroke=c,sw=sw,dash=dash)
    def arrow(self,points,c=None,sw=3,dash=None,size=19):
        self.line(points,c,sw,dash)
        (a,b),(x,y)=points[-2:];d=math.hypot(x-a,y-b);dx=(x-a)/d;dy=(y-b)/d
        self.poly([(x,y),(x-dx*size+dy*size*.36,y-dy*size-dx*size*.36),(x-dx*size-dy*size*.36,y-dy*size+dx*size*.36)],c or self.ink,'none')
    def rect(self,x,y,w,h,fill='none',stroke=None,sw=2,r=0,opacity=1):
        return el(self.g,'rect',x=x,y=y,width=w,height=h,rx=r,fill=fill,stroke=stroke or self.ink,stroke_width=sw,opacity=opacity)
    def circle(self,x,y,r,fill=None,stroke='none',sw=2,opacity=1):
        return el(self.g,'circle',cx=x,cy=y,r=r,fill=fill or self.ink,stroke=stroke,stroke_width=sw,opacity=opacity)
    def poly(self,points,fill='none',stroke=None,sw=2,opacity=1):
        return self.path('M'+' L'.join(f'{x:.3f},{y:.3f}' for x,y in points)+' Z',fill,stroke,sw,opacity)
    def grid(self,x,y,w,h,nx,ny,c=None,sw=2):
        for i in range(nx+1):self.line([(x+w*i/nx,y),(x+w*i/nx,y+h)],c,sw)
        for i in range(ny+1):self.line([(x,y+h*i/ny),(x+w,y+h*i/ny)],c,sw)
    def stack(self,x,y,w,h,c=None,n=3):
        c=c or self.blue
        gap=min(11,min(w,h)*.21/max(n-1,1));a=gap*(n-1);dw=w-a;dh=h-a;sl=min(dh*.235,dw*.25)
        for i in range(n):
            u=x+a-i*gap;t=y+i*gap
            self.poly([(u+sl,t),(u+dw,t),(u+dw-sl,t+dh),(u,t+dh)],self.tint(c,.12+.32*(1-i/max(1,n-1))),c,2.3)
        count=min(7,max(3,round(dw/20)))
        for i in range(1,count):
            f=i/count;X=x+(dw-sl)*f;Y=y+a+dh*f
            self.line([(X+sl,y+a),(X,y+h)],self.tint(c,.38),1.85)
            self.line([(x+sl*(1-f),Y),(x+dw-sl*f,Y)],self.tint(c,.38),1.85)
    def op(self,x,y,s,c=None,r=23):
        c=c or self.ink;self.circle(x,y,r,self.tint(c,.09),c,2.7)
        self.t(x,y,s,29,True,c)
    def bbox(self,points):
        a,b=zip(*points);return min(a),min(b),max(a)-min(a),max(b)-min(b)
    def mapped(self,key,x,y,w,h=None,angle=0):
        jpg,f,cx,cy,z,polys=sample(key);h=h or w;scale=max(w,h)/z
        xx=x+w/2;yy=y+h/2;cu=math.cos(math.radians(-angle));su=math.sin(math.radians(-angle))
        def xy(u,v):return xx+scale*(cu*(u-cx)-su*(v-cy)),yy+scale*(su*(u-cx)+cu*(v-cy))
        return [[xy(*p) for p in hull] for hull in polys]
    def hull(self,key,x,y,w,h=None,angle=0):return self.mapped(key,x,y,w,h,angle)[0]
    def neighbors(self,key,x,y,w,h=None):
        p=self.mapped(key,x,y,w,h)
        return [p[0]]+[hull for hull in p[1:] if all(x<=u<=x+w and y<=v<=y+(h or w) for u,v in hull)]
    def photo(self,key,x,y,w,h=None,angle=0):
        h=h or w;jpg,f,cx,cy,z,polys=sample(key);scale=max(w,h)/z
        xx=x+w/2;yy=y+h/2;self.i+=1
        id='clip-'+str(self.i);g=el(self.defs,'clipPath',id=id)
        el(g,'rect',x=x,y=y,width=w,height=h)
        group=el(self.g,'g',id='photo-'+str(self.i),clip_path=f'url(#{id})')
        im=el(group,'image',x=xx-cx*scale,y=yy-cy*scale,width=800*scale,height=800*scale,transform=f'rotate({-angle} {xx} {yy})')
        im.set(XLINK,'data:image/jpeg;base64,'+base64.b64encode(jpg).decode('ascii'))
        self.trace.append(dict(key=key,source=f,ref=SAMPLES[key],view=[cx,cy,z],tile=[x,y,w,h],rotation=angle))
        return self.hull(key,x,y,w,h,angle)
def make(k):
    v=Visual(k)
    name='vision_overview' if k in ['01','02','03','04','16'] else 'vision_features' if k<'08' else 'vision_fields' if k<'12' else 'vision_late'
    getattr(importlib.import_module(name),'fig'+k)(v)
    v.group('legend-provenance')
    v.line([(28,964),(1772,964)],v.light,1.85)
    v.t(28,982,'HRSID  /  SAR imagery',25.2,True,v.gray,'start')
    v.t(1772,982,'GT = dataset annotation     ·     Schematic operations     ·     No predictions',25.2,False,v.gray,'end')
    return v
def check(doc):
    boxes=[];problems=[]
    for a in doc.xpath('//*[local-name()="text"]'):
        s=a.get('data-label');b=bbox_of(a)
        for z,t in boxes:
            if overlap(b,z):problems.append(('overlap',s,t))
        if min(b[:2])<0 or b[2]>1800 or b[3]>1000:problems.append(('outside',s))
        if float(a.get('font-size'))<24.98:problems.append(('size',s))
        boxes.append((b,s))
    return problems
def preview(k):
    v=make(k);print(k,check(v.root))
    cairosvg.svg2png(bytestring=cairo_source(v.root),write_to=str(TMP/f'v{k}.png'),output_width=1800,output_height=1000)
if __name__=='__main__':
    for k in sys.argv[1:]:preview(k.zfill(2))
