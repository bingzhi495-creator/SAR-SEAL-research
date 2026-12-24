"""Illustrated mask pathway. Real chips and GT outlines come from the caller."""
import math

def _h(v,x1,y,x2,c=None,sw=2):
    v.line([(x1,y),(x2,y)],c or v.light,sw)

def _div(v,x,top=28,bottom=949):
    v.line([(x,top),(x,bottom)],v.light,2)

def _hint(v,x,y,s,c=None):
    v.t(x,y,s,25.5,False,c or v.gray)

def _conv(v,x,y,c,n=3,d=16):
    r=n*d/2
    v.rect(x-r,y-r,2*r,2*r,v.tint(c,.12),'none')
    v.rect(x-d/2,y-d/2,d,d,c,'none')
    v.grid(x-r,y-r,2*r,2*r,n,n,c,2)

def _scale(v,p,f=1,dx=0,dy=0):
    a,b,w,h=v.bbox(p)
    x=a+w/2;y=b+h/2
    return [(x+f*(u-x)+dx,y+f*(z-y)+dy) for u,z in p]

def _outline(v,p,c,opacity=.18,sw=3):
    if opacity:v.poly(p,c,'none',2,opacity)
    v.poly(p,'none',c,sw)

def _chips(v,x,y,size,key='ship',k=0,show=True):
    p=v.photo(key,x,y,size,angle=k)
    if show:_outline(v,p,v.mint)
    return p

def _sig(v,x,y,c):
    v.line([(x-31,y+24),(x+31,y+24)],v.light,2)
    v.line([(x,y+31),(x,y-31)],v.light,2)
    v.path(f'M{x-31} {y+20} C{x+8} {y+20} {x-8} {y-20} {x+31} {y-20}',stroke=c,sw=4)

def _channel(v,x,y,s,i):
    """Prompt channels are schematic basis functions, not inferred responses."""
    if i==0:
        v.photo('chip',x,y,s)
        return
    c=v.teal if i in (1,4) else '#186D69'
    v.rect(x,y,s,s,v.tint(c,.05),c,1.8)
    cx=x+s/2;cy=y+s/2
    for j in range(7):
        color=v.tint(c,.12+j*.12)
        if i==1:
            v.rect(x+6+j,y+12+j,s-12-2*j,s-24-2*j,color,'none',1,2)
        if i==2:
            v.rect(x+j*3,y+2,s-6*j,s-4,color,'none')
        if i==3:
            v.rect(x+2,y+j*3,s-4,s-6*j,color,'none')
        if i==4:
            v.circle(cx,cy,s*(.45-.055*j),color)

def fig08(v):
    t=v.t;ar=v.arrow;li=v.line;C=v.teal;B='#125E5E';G='#147669'
    v.group('prompt')
    v.section(29,49,'(a)  Box prompt',C)
    p=_chips(v,41,98,314)
    l,u,w,h=v.bbox(p)
    v.rect(l,u,w,h,'none',v.white,2.6)
    t(196,445,'GT box  ·  SAR',28,True)
    ar([(197,470),(197,510)],C)
    _hint(v,196,536,'0.93 · max(80, 1.75L + 8)')
    t(196,576,'Bilinear → 160²',27,True,C)
    for i,lbl in enumerate(['g','P','dx','dy','centre']):
        xx=28+70*i
        _channel(v,xx,613,59,i)
        _hint(v,xx+29,701,lbl)
    _hint(v,197,750,'5×160²  ·  schematic')
    _h(v,34,784,364)
    for i in range(4):
        xx=44+i*81
        v.photo('chip',xx,812,66,angle=90*i)
    t(197,905,'↻ ×4 rotations',26,True,C)
    _hint(v,197,942,'Odd turns swap dx ↔ dy')
    v.group('dualgrid')
    v.section(439,49,'(b)  DualGrid',C)
    _hint(v,889,49,'[g, l, high, P, dx, dy, centre, P·g]')
    _div(v,1291)
    li([(371,644),(402,644),(402,342)],v.ink,3)
    v.circle(402,342,7)
    ar([(402,342),(402,171),(470,171)])
    ar([(402,342),(457,342)])
    _hint(v,444,310,'g')
    v.stack(470,116,106,110,C,4)
    ar([(576,171),(607,171)])
    _conv(v,635,171,C,3,15)
    ar([(659,171),(695,171)])
    v.stack(696,111,115,120,C,3)
    _hint(v,519,255,'8 channels')
    _hint(v,748,255,'raw · 24×160²')
    _hint(v,635,120,'×2')
    li([(811,171),(864,171)])
    v.circle(864,171,7)
    ar([(864,171),(864,93),(1043,93),(1043,171),(1120,171)],C)
    t(953,137,'raw',27,True,C)
    v.stack(1120,111,119,121,C,4)
    t(1181,77,'U₅ = Ymask',26,True,C)
    _hint(v,1180,253,'32×160²')
    ar([(864,171),(864,285),(590,285),(590,318)])
    _hint(v,980,250,'3×3/s2 · 1×1')
    v.stack(457,302,78,81,v.gray,2)
    ar([(535,342),(568,342)])
    v.op(590,342,'+',C,22)
    ar([(612,342),(666,342)])
    v.stack(666,300,113,86,C,3)
    _hint(v,515,407,'R50 stem')
    _hint(v,694,413,'64×80²')
    li([(779,342),(821,342)])
    v.circle(821,342,7)
    ar([(821,342),(905,342)],C)
    v.stack(905,318,51,48,C,2)
    _hint(v,934,296,'1×1 (pre)')
    ar([(956,342),(1111,342)],C)
    v.stack(1111,298,100,88,C,3)
    t(1029,390,'U₄ · 48×80²',25.5,True,C)
    ar([(1160,298),(1160,273),(1260,273),(1260,170),(1239,170)])
    ar([(821,342),(821,439),(713,439),(713,460)])
    _hint(v,538,453,'maxpool')
    v.group('five-skips')
    for i,(cx,cy,size,lab,dec,nam,sh) in enumerate([
        (713,508,96,'C₂   256×40²',1172,'U₃ · mid · Axial','80×40²'),
        (737,639,84,'C₃   512×20²',1124,'U₂ · Axial','112×20²'),
        (761,770,72,'C₄   1024×10²',1076,'U₁','160×10²')]):
        r=size/2
        v.stack(cx-r,cy-r,size,size,B,3)
        t(cx-r-24,cy,lab,27,True,B,'end')
        branch=cx+r+28
        li([(cx+r,cy),(branch,cy)])
        v.circle(branch,cy,7)
        tx=dec-r
        ar([(branch,cy),(tx,cy)],C)
        t((branch+tx)/2,cy-29,nam,26,True,C)
        _hint(v,(branch+tx)/2,cy+31,sh)
        v.stack(tx,cy-r,size,size,C,3)
        top=[386,556,681][i]
        anchor=[1164,1172,1124][i]
        mid=(cy-r+top)/2
        ar([(dec,cy-r),(dec,mid),(anchor,mid),(anchor,top)])
        nxt=[737,761,787][i]
        down=[597,734,874][i]
        mid=(cy+down)/2
        ar([(branch,cy),(branch,mid),(nxt,mid),(nxt,down)])
    v.stack(756,874,62,62,B,3)
    t(723,906,'C₅   2048×5²',27,True,B,'end')
    ar([(818,905),(927,905)])
    _hint(v,871,870,'1×1')
    v.stack(927,874,62,62,C,3)
    ar([(989,905),(1076,905),(1076,806)])
    t(1181,895,'seed',28,True,C)
    _hint(v,1181,932,'256×5²')

    v.group('merge')
    v.section(1325,49,'(c)  Merge',C)
    t(1419,109,'deep',27,True,B)
    t(1651,109,'skip',27,True,C)
    v.stack(1386,151,65,61,B,3)
    v.stack(1602,138,96,88,C,3)
    ar([(1419,215),(1419,279)])
    ar([(1651,227),(1651,285)])
    _hint(v,1360,248,'1×1')
    _hint(v,1711,256,'1×1')
    v.grid(1385,280,68,68,5,5,B)
    v.stack(1615,285,73,61,C,2)
    ar([(1453,314),(1511,314)])
    ar([(1615,314),(1561,314)])
    v.op(1536,314,'C',C)
    _hint(v,1419,376,'bilinear ↑')
    ar([(1536,338),(1536,407),(1397,407),(1397,433)])
    _conv(v,1397,459,C)
    ar([(1421,459),(1481,459)])
    t(1539,459,'[Axial]',28,True,G)
    ar([(1593,459),(1651,459)])
    _conv(v,1677,459,C)
    _h(v,1322,520,1755)
    v.group('axial')
    v.section(1325,567,'(d)  Axial',G)
    v.stack(1323,677,65,70,C,2)
    _hint(v,1365,628,'1×1')
    _hint(v,1365,658,'c/2')
    li([(1388,712),(1419,712)])
    v.circle(1419,712,7)
    ar([(1419,712),(1419,626),(1452,626)])
    ar([(1419,712),(1419,796),(1505,796)])
    v.grid(1452,616,126,20,7,1,G,2.4)
    v.grid(1505,736,20,119,1,7,G,2.4)
    _hint(v,1517,655,'groups 2')
    ar([(1578,626),(1632,626),(1632,673)])
    ar([(1525,796),(1632,796),(1632,751)])
    ar([(1419,712),(1593,712)])
    t(1508,689,'σ(1×1)',25.5,False,G)
    v.circle(1632,712,39,v.tint(G,.10),G,2.6)
    t(1632,712,'lerp',27,True,G)
    ar([(1671,712),(1714,712),(1714,867)])
    li([(1323,712),(1310,712),(1310,890),(1691,890)],C,2.8)
    ar([(1642,890),(1691,890)],C)
    v.op(1714,890,'+',C)
    _hint(v,1531,939,'BN · SiLU · 1×1 · Shuffle₂')


def _grid_on_hull(v,x,y,z,vertex=False):
    p=_chips(v,x,y,z,show=False)
    v.grid(x,y,z,z,5,5,'#ADBFCE',1.6)
    _outline(v,p,v.mint,.12,3)
    d=z/5
    for j in range(5+int(vertex)):
        for i in range(5+int(vertex)):
            xx=x+(i+(0 if vertex else .5))*d
            yy=y+(j+(0 if vertex else .5))*d
            v.circle(xx,yy,5.5,v.mint if vertex else v.white,v.ink,2)

def _rays(v,x,y,z,r):
    d=z/9
    v.grid(x-z/2,y-z/2,z,z,9,9,v.light,1.6)
    for (dx,dy),c in zip([(0,1),(1,0),(1,1),(1,-1)],['#114B4A',v.teal,'#39AB97','#418581']):
        v.line([(x-2*r*d*dx,y-2*r*d*dy),(x+2*r*d*dx,y+2*r*d*dy)],c,2.5)
        for k in (-2,-1,1,2):
            v.circle(x+dx*k*r*d,y+dy*k*r*d,5,c)
    v.circle(x,y,6,v.ink)

def _bar(v,x,y,c,n=11,w=176,h=34):
    for j in range(n):
        v.rect(x+j*w/n,y,w/n,h,v.tint(c,.26 if j else .8),v.ink,1.9)

def fig09(v):
    ar=v.arrow;li=v.line;t=v.t;C=v.teal;B='#125E5E';G='#07776B'
    v.group('sampling')
    v.section(30,45,'(a)  Dual grids',C)
    for i,(x,text) in enumerate([(58,'A  ·  cell centres'),(361,'V  ·  vertices')]):
        _grid_on_hull(v,x,92,233,bool(i))
        t(x+116,358,text,28,True,C if not i else G)
    _hint(v,326,401,'GT outline  ·  sampling schematic')
    _h(v,32,432,629)
    v.group('mask-heads')
    v.stack(39,479,93,84,C,3)
    _hint(v,84,596,'Ymask')
    _hint(v,84,633,'32×160²')
    li([(132,520),(159,520)])
    v.circle(159,520,7)
    ar([(159,520),(245,520)])
    _hint(v,201,486,'1×1')
    v.stack(245,488,58,62,C,1)
    t(275,464,'V',26,True,C)
    li([(303,520),(334,520)])
    v.circle(334,520,7)
    ar([(334,520),(368,520)])
    v.op(392,520,'σ',C)
    ar([(415,520),(462,520)])
    t(482,520,'v',28,True,C)
    li([(482,544),(482,579),(208,579),(208,681)])
    v.circle(482,579,7)
    v.circle(367,579,7)
    v.circle(253,579,7)
    for x,lbl in [(253,'Avg₃'),(367,'Min₃'),(482,'Max₃')]:
        ar([(x,579),(x,610)])
        _conv(v,x,630,B,3,13)
        _hint(v,x,677,lbl)
    li([(208,681),(208,698),(482,698)])
    for xa in [253,367,482]:li([(xa,691),(xa,698)])
    ar([(332,698),(332,718)])
    ar([(159,520),(159,741),(308,741)])
    v.op(332,741,'C',C)
    _hint(v,233,775,'36 ch')
    ar([(356,741),(440,741)])
    v.stack(440,714,57,57,C,1)
    t(406,789,'A',26,True,C)
    ar([(497,741),(545,741)])
    v.stack(545,703,78,78,C,2)
    ar([(334,520),(334,459),(584,459),(584,703)])
    t(553,802,'[A, V] logits',26,True,C)
    v.group('support')
    v.section(681,45,'(b)  Support(iso)',C)
    li([(623,741),(656,741),(656,111)])
    v.circle(656,240,7)
    ar([(656,111),(1240,111)],C)
    t(1036,82,'[A, V]',25.5,True,C)
    ar([(656,240),(704,240)])
    v.stack(704,203,75,75,B,3)
    t(748,164,'Z',28,True,B)
    _hint(v,746,310,'3×80²')
    li([(779,240),(814,240)])
    v.circle(814,240,7)
    for i,y in enumerate([224,416]):
        ar([(814,240),(814,y),(855,y)])
        _rays(v,921,y,130,i+1)
        t(1040,y,'r = '+str(i+1),25.5,True,B)
        ar([(985,y-35),(1141,y-35),(1141,295)]) if not i else ar([(985,y-35),(1094,y-35),(1094,320),(1115,320)])
    v.op(1141,320,'μ',G,25)
    _hint(v,1190,281,'iso')
    _hint(v,1141,369,'− Z')
    _hint(v,922,323,'4 × 5')
    ar([(1141,392),(1141,454),(1060,454),(1060,518)])
    v.stack(1009,518,101,74,C,4)
    t(1060,622,'Δ₁, Δ₂',26,True,C)
    _hint(v,1060,659,'2 × 12 ch')
    _hint(v,839,519,'Z, P, dx, dy')
    ar([(1009,555),(955,555)])
    ar([(838,539),(838,555),(905,555)])
    v.op(930,555,'C',C)
    t(930,606,'30',26,True,C)
    ar([(930,626),(930,702)])
    v.stack(885,704,90,69,C,3)
    _hint(v,788,623,'1×1 · 3×3')
    _hint(v,788,657,'Shuffle₂ · 3×3')
    _hint(v,777,701,'↑ ×2')
    _hint(v,777,736,'bilinear')
    ar([(975,740),(1112,740)])
    v.op(1137,740,'C',C)
    t(1087,793,'38  ·  g, high, σ, 4σ(1−σ)',25.5,True,C)
    _hint(v,1203,687,'σ(A, V)')
    ar([(1161,740),(1264,740),(1264,576)])
    _conv(v,1264,553,C,3,14)
    ar([(1264,531),(1264,464)])
    v.stack(1227,390,75,74,C,2)
    ar([(1264,390),(1264,136)])
    v.op(1264,111,'+',C)
    _hint(v,1205,586,'3×3')
    _hint(v,1205,534,'1×1')
    t(1182,157,'residual',26,True,C)

    v.group('aggregate')
    v.section(1344,45,'(c)  Aggregation',C)
    ar([(1288,111),(1414,111)])
    v.op(1439,111,'σ',C)
    t(1620,112,'Inverse rotation',26,True)
    for i in range(4):
        x=1351+105*i
        v.photo('ship',x,165,87,angle=90*i)
        ar([(x+44,262),(x+44,316)],C)
        _chips(v,x,325,87)
    _hint(v,1552,450,'GT  ·  rotation schematic')
    li([(1395,474),(1395,492),(1710,492),(1710,474)],C)
    ar([(1552,492),(1552,526)])
    v.op(1552,552,'μ',C)
    _hint(v,1648,553,'4 rot')
    ar([(1552,576),(1552,617)])
    v.op(1552,644,'μ',C)
    _hint(v,1646,645,'M₁, M₂')
    _hint(v,1647,682,'in pair')
    ar([(1552,668),(1552,703)])
    v.stack(1511,704,81,71,C,2)
    t(1552,801,'N×2×160²',27,True,C)
    v.group('quality')
    _h(v,30,830,1765)
    t(150,863,'seed · mid · Ymask',25.5,True,B)
    _hint(v,150,907,'256 + 80 + 32')
    ar([(282,891),(331,891)])
    v.op(355,891,'C',B)
    ar([(378,891),(427,891)])
    t(540,891,'368 → 128 → 11',26,True,B)
    ar([(655,891),(710,891)])
    _bar(v,710,875,B)
    _hint(v,798,940,'q₀, q₁…q₁₀')
    ar([(886,891),(1250,891)])
    _hint(v,1067,856,'q bypasses residual')
    v.op(1274,891,'σ',B)
    for x in [1396,1528]:
        ar([(x-92,891),(x-24,891)])
        v.op(x,891,'μ',B)
    _hint(v,1396,940,'4 rot')
    _hint(v,1528,940,'nets')
    ar([(1552,891),(1632,891)])
    t(1696,891,'N×11',28,True,B)



def _normals(v,points,length):
    """Local outward normals on GT for an enlarged sampling diagram."""
    p=points
    d=[0.]
    for i,a in enumerate(p):d.append(d[-1]+math.dist(a,p[(i+1)%len(p)]))
    def sample(t):
        t=t%d[-1]
        i=next(i for i in range(len(p)) if d[i+1]>t)
        alpha=(t-d[i])/(d[i+1]-d[i])
        return tuple(x+(y-x)*alpha for x,y in zip(p[i],p[(i+1)%len(p)]))
    clockwise=sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(p,p[1:]+p[:1]))>0
    for i in range(8):
        t=(i+.35)*d[-1]/8
        x,y=sample(t)
        a,b=sample(t-d[-1]*.025),sample(t+d[-1]*.025)
        q=math.dist(a,b)*(1 if clockwise else -1)
        nx,ny=(b[1]-a[1])/q,(a[0]-b[0])/q
        ray=[(x-nx*.38*length,y-ny*.38*length),(x+nx*length,y+ny*length)]
        v.arrow(ray,v.white,6,size=19)
        v.arrow(ray,v.edge,3.8,size=16)
        v.circle(x,y,5,v.white,v.ink,2.1)

def _sample_plane(v,x,y,k):
    c=v.teal
    s=104
    v.rect(x,y,s,s,v.tint(c,.06),v.light)
    v.grid(x,y,s,s,7,7,v.light,1.9)
    off=0 if k else -s/14
    p=v.hull('window',x+off,y+off,s)
    _outline(v,p,c,.22,2.8)
    for a in range(2):
        for b in range(2):v.circle(x+(1+a)*s/7+off,y+(5+b)*s/7+off,3.2,c)

def fig10(v):
    t=v.t;ar=v.arrow;li=v.line;B=v.teal;C=v.edge;G=v.edge;dark='#782648'
    v.group('projection')
    v.section(30,48,'(a)  Native projections',B)
    v.section(582,48,'(b)  Boundary head',C)
    v.section(1227,48,'(c)  Normal sampling',G)
    p=_chips(v,37,130,212,'chip')
    v.rect(37+19.5*212/167,130+19.5*212/167,128*212/167,128*212/167,'none',v.tint(C,.35),2.6)
    _hint(v,144,372,'GT · 160² chip')
    _hint(v,143,416,'1:1 window')
    _chips(v,37,455,212,'window')
    _hint(v,143,698,'128² native  ·  GT')
    for k,(y,lab,formula) in enumerate([(145,'P₁','A(−½, −½)'),(351,'P₂','A(0, 0)'),(552,'P₃','V(0, 0)')]):
        _sample_plane(v,312,y,k)
        t(281,y+53,lab,26,True,B)
        _hint(v,364,y+134,formula)
        if k!=1:
            li([(416,y+52),(453,y+52)])
            v.circle(453,y+52,7)
            ar([(453,y+52),(472,y+52),(472,343 if not k else 455),(520,343 if not k else 455)])
        else:ar([(416,y+52),(520,y+52)])
    li([(249,570),(266,570),(266,512),(482,512)])
    ar([(482,512),(494,512),(494,485),(520,485)])
    v.group('context')
    v.stack(520,299,114,196,C,4)
    t(578,256,'24 ch',27,True,C)
    _hint(v,590,554,'12 + 4 + 8')
    _hint(v,590,593,'gray / prior')
    _hint(v,590,632,'means')
    _hint(v,590,671,'products')
    ar([(634,390),(729,390)])
    _hint(v,682,356,'3×3')
    v.stack(729,338,91,107,C,3)
    t(781,277,'here',27,True,C)
    _hint(v,781,311,'32×128²')
    li([(820,390),(858,390)])
    v.circle(858,390,7)
    ar([(858,390),(858,210),(1024,210),(1024,365)],C)
    t(943,168,'32×128²',26,True,C)
    v.op(1024,390,'C',C)
    _hint(v,956,346,'64 ch')
    ar([(858,390),(858,485),(764,485),(764,533)])
    v.stack(723,533,82,85,dark,4)
    _hint(v,766,652,'128×64²')
    _hint(v,744,490,'↓2')
    ar([(805,574),(870,574)])
    _conv(v,895,574,C,3,16)
    ar([(919,574),(982,574)])
    v.stack(982,533,83,85,C,2)
    ar([(1024,533),(1024,414)])
    _hint(v,1060,486,'↑2')
    t(903,696,'CrossScale ×2',27,True,C)
    _hint(v,733,160,'↓  PixelUnshuffle₂')
    _hint(v,732,201,'↑  PixelShuffle₂')
    _hint(v,895,637,'64 ch')
    _hint(v,1025,652,'32×128²')
    ar([(1048,390),(1101,390)])
    _conv(v,1125,390,C,3,15)
    li([(1147,390),(1191,390)])
    v.circle(1191,390,7)
    _hint(v,1125,349,'1×1')
    ar([(1191,390),(1191,256),(1325,256)],C)
    _hint(v,1256,212,'shift',C)
    _hint(v,1256,291,'2×128²')
    v.group('local-normal')
    p=_chips(v,1326,136,406,'window')
    _normals(v,p,38)
    ar([(453,197),(453,94),(1529,94),(1529,136)],B)
    _hint(v,1457,117,'P₁',B)
    ar([(453,604),(453,729),(1529,729),(1529,542)],B)
    _hint(v,1483,583,'P₃',B)
    t(1377,637,'GT normals',26,True,G)
    _hint(v,1377,679,'enlarged')
    t(1654,630,'|shift|',27,True,G)
    _hint(v,1654,671,'≤ 1.35 px')
    ar([(1732,340),(1761,340),(1761,800),(1415,800)],G)
    ar([(1191,390),(1191,800),(1367,800)],C)
    _hint(v,1279,767,'residual',C)
    v.op(1390,800,'+',C)
    ar([(1390,823),(1390,881),(1452,881)],C)
    v.op(1476,881,'σ',C)
    ar([(1499,881),(1557,881)],C)
    v.stack(1557,841,84,78,C,2)
    t(1706,882,'Â, V̂',32,True,C)
    _hint(v,1460,940,'All boxes  ·  decode if 4 ≤ L ≤ 108')
    v.group('crossscale')
    _h(v,32,759,1137)
    v.section(32,811,'(d)  CrossScale',C)
    v.stack(54,861,84,81,C,3)
    li([(138,900),(187,900)])
    v.circle(187,900,7)
    ar([(187,900),(279,900)])
    v.stack(279,863,73,72,dark,2)
    li([(352,900),(384,900)])
    v.circle(384,900,7)
    ar([(384,900),(384,836),(440,836)])
    ar([(384,900),(384,919),(440,919)])
    _conv(v,468,836,C,3,17)
    v.grid(444,894,50,50,5,5,dark)
    for i in range(3):
        for j in range(3):v.rect(444+i*20,894+j*20,10,10,dark,'none')
    _hint(v,556,836,'g4 d1')
    _hint(v,556,919,'g4 d2')
    ar([(608,836),(675,836),(675,857)])
    ar([(608,919),(675,919),(675,905)])
    v.op(675,881,'C',C)
    ar([(699,881),(763,881)])
    for i in range(4):
        a=845+24*i
        b=845+24*[0,2,1,3][i]
        cc=C if i<2 else v.tint(C,.5)
        li([(763,a),(780,a),(845,b),(862,b)],cc,5)
    ar([(862,881),(933,881)])
    _hint(v,900,851,'1×1')
    v.stack(933,846,72,71,C,2)
    ar([(1005,881),(1064,881)])
    v.op(1088,881,'+',C)
    ar([(187,900),(187,845),(324,845),(324,785),(1088,785),(1088,857)],C)


def _raster(v,x,y,z,key='ship',n=20):
    """Toy point-in-polygon sampling of a GT outline, not a predicted field."""
    p=v.hull(key,x,y,z)
    h=z/n
    for j in range(n):
        yy=y+(j+.5)*h
        cuts=sorted(a+(yy-b)*(c-a)/(d-b) for (a,b),(c,d) in zip(p,p[1:]+p[:1]) if (b>yy)!=(d>yy))
        for i in range(n):
            xx=x+(i+.5)*h
            if sum(c<xx for c in cuts)%2:v.rect(x+i*h,y+j*h,h,h,v.teal,'none')
    v.grid(x,y,z,z,n,n,v.light,1.9)
    _outline(v,p,v.rank,0,2.6)

def _offsets(v,x,y,diag):
    v.grid(x-31,y-31,62,62,2,2,v.light,2)
    for a,b in ([(1,1),(-1,-1),(-1,1),(1,-1)] if diag else [(1,0),(-1,0),(0,1),(0,-1)]):
        v.circle(x+a*31,y+b*31,5.9,v.rank)
    v.circle(x,y,6,v.ink)

def _formula(v,x,y,parts,z=25.5,bold=False):
    # Keep each coloured variable and its exponent editable.
    left=x-sum(v.width(s,z,bold)+1.5 for s,color in parts)/2
    for s,color in parts:
        lead=v.width(s[:len(s)-len(s.lstrip())],z,bold)
        v.t(left+lead,y,s.strip(),z,bold,color,'start')
        left+=v.width(s,z,bold)+1.5

def fig11(v):
    C=v.teal;B=v.rank;P=v.violet;G=v.rank;ar=v.arrow;t=v.t;li=v.line
    v.group('contour')
    v.section(30,46,'(a)  Contour decoding',B)
    for xx in [33,315,597]:
        yy=97;z=206
        if xx==33:
            p=_chips(v,xx,yy,z)
            _hint(v,xx+z/2,340,'GT  ·  SAR')
        elif xx==315:
            p=v.hull('ship',xx,yy,z)
            v.rect(xx,yy,z,z,v.tint(B,.04),v.light)
            _outline(v,p,B,.12,3)
            for a,b in p[::max(1,len(p)//17)]:v.circle(a,b,4.5,v.white,B,2.4)
            _hint(v,xx+z/2,340,'Outer polygon')
        else:
            _raster(v,xx,yy,z)
            _hint(v,xx+z/2,340,'Re-rasterise')
    for x in [251,533]:ar([(x,200),(x+52,200)])
    t(418,388,'Cₜ(X)  ·  threshold X > t',28,True,B)
    _h(v,35,421,800)
    t(33,459,'4 ≤ L ≤ 108',26,True,v.edge,'start')
    _formula(v,523,458,[('A′ = ',B),('0.35A',C),(' + ',v.gray),('0.65Â',v.edge),('     V′ = ',B),('0.30V',C),(' + ',v.gray),('0.70V̂',v.edge)])
    _hint(v,414,506,'M = 0.55A′ + 0.45 · [C₀.₅₀(V′) + 2C₀.₄₂(V′)] / 3')
    t(37,568,'adapt_diagonal',26,True,B,'start')
    li([(294,568),(782,568)],v.light,5)
    li([(294,568),(487,568)],B,7)
    li([(487,568),(782,568)],v.tint(B,.58),7)
    for xx,s in [(294,'4'),(487,'20'),(782,'108')]:
        v.circle(xx,568,6.5,v.ink)
        _hint(v,xx,598,s)
    _hint(v,389,541,'M > 0.42',B)
    _hint(v,638,541,'M > 0.52',B)
    t(39,640,'plain',26,True,B,'start')
    _hint(v,389,640,'M > 0.50',B)
    _h(v,35,676,800)
    t(33,713,'L < 4  or  L > 108',26,True,B,'start')
    _hint(v,548,713,'M > 0.50    ·    A′ = A',C)
    _hint(v,416,763,'M = 0.4A + 0.2C₀.₅₀(V) + 0.4C₀.₄₂(V)',C)
    _div(v,844,31,785)

    v.group('score')
    v.section(883,46,'(b)  Main score',B)
    p=_chips(v,900,99,139,show=False)
    l,u,w,h=v.bbox(p)
    v.rect(l-4,u-3,w+5,h+7,'none',v.tint(v.blue,.5),3)
    _hint(v,970,273,'d  ·  detector',v.blue)
    _bar(v,1087,143,C,11,191,43)
    _hint(v,1182,219,'presence + IoU')
    t(1182,272,'q₀, Q',27,True,C)
    _raster(v,1357,98,139,n=13)
    _hint(v,1427,273,'U  ·  certainty',C)
    for i in range(3):
        xx=1572+i*47;yy=142+i*9
        v.rect(xx,yy,61,64,v.tint(P,.12),P,2.3,5)
        t(xx+25,yy+32,'Q'+'₁₂₃'[i],26,True,P)
    _hint(v,1651,273,'p  ·  mean',P)
    _formula(v,1213,330,[('s₀ = min(1, ',B),('d^0.72',v.blue),(' · ',B),('q₀^0.5 · Q^0.15 · U²',C),(')',B)],30,True)
    ar([(1651,299),(1651,381),(1547,381)],P)
    _formula(v,1262,381,[('s = min(1, s₀ · (max(0.001, ',B),('p',P),(') / ',B),('d',v.blue),(')^0.432)',B)],29,True)
    _h(v,881,421,1764)
    v.group('alternates')
    v.section(883,466,'(c)  Mask NMS & alternatives',G)
    p=v.hull('ship',886,525,197)
    _outline(v,_scale(v,p,1.01,-3,3),v.red,.19,3)
    _outline(v,_scale(v,p,1.02,0,0),C,.25,3)
    _hint(v,980,529,'main / main')
    _hint(v,980,730,'IoU > 0.60')
    t(980,766,'drop duplicate',25.5,True,v.red)
    _div(v,1103,510,786)
    _formula(v,1434,531,[('d',v.blue),(' · ',B),('U',C),(' ≥ 0.035    →    ≤ 6 distinct alternatives',B)],25.5,True)
    for i,y in enumerate([612,711]):
        t(1127,y,'plain' if i else 'adapt_diagonal',25.5,True,B,'start')
        _hint(v,1464,y,'A > 0.20, A > 0.82' if i else 'A′ > 0.15, A′ > 0.85',C)
        _offsets(v,1665,y,not i)
    _hint(v,1464,777,'×0.05')
    _hint(v,1665,777,'×0.014')
    v.group('calibration')
    _h(v,32,812,1767)
    v.section(32,854,'(d)  Calibration',B)
    t(166,916,'Top 100  ·  main + alts',25.5,True)
    ar([(311,916),(384,916)])
    t(647,867,'f = [1, z, a, max(a, 0), r, a·z, r·z]',27,True,B)
    _hint(v,751,916,'z = logit(s)  ·  a = ln(√area / 24)  ·  r = |ln(w_box / h_box)|')
    ar([(1104,916),(1188,916)])
    _sig(v,1256,911,B)
    t(1256,849,'σ(f · β_recipe)',26,True,B)
    ar([(1320,916),(1408,916)])
    for i in range(3):
        v.rect(1435,860+i*30,137-i*31,18,v.tint(B,.8-.24*i),'none')
    ar([(1595,897),(1650,897)])
    t(1713,897,'base',28,True,B)

