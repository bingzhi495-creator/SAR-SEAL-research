"""Illustrated large-vessel route, mask rules and independent supervision.

Photographs and reference outlines are injected at render time. All constructed
overlaps, thresholds and grid symbols are operator illustrations.
"""
import math
from render_svg import el


def _text(v, x, y, s, c=None, z=26, b=False, a='middle'):
    v.t(x, y, s, z, b, c or v.ink, a)


def _caption(v, x, y, s, c=None):
    _text(v, x, y, s, c or v.gray, 25.5)


def _ink(v, c, x, y, text, dash=False):
    v.line([(x,y),(x+32,y)],c,4,'8 5' if dash else None)
    _text(v,x+44,y,text,c,26,True,'start')


def _photo(v, key, x, y, w, gt=False, angle=0):
    p=v.photo(key,x,y,w,angle=angle)
    if gt:
        v.poly(p,v.mint,v.mint,2,.16)
        v.poly(p,'none',v.mint,3)
    v.rect(x,y,w,w,'none',v.ink,2)
    return p


def _brackets(v,x,y,w,h,c,sw=3,dash=None):
    v.line([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],c,sw,dash)


def _sym(v,x,y,w,c,scale=1,shift=(0,0),theta=.47,opacity=.75):
    # A simplified vessel glyph encodes a candidate, never a measured mask.
    raw=v.hull('long',0,0,1)
    u0,z0=min(raw,key=lambda p: p[1]);u1,z1=max(raw,key=lambda p:p[1])
    phi=theta-math.atan2(z1-z0,u1-u0)
    cs,sn=math.cos(phi),math.sin(phi)
    k=w*scale/math.hypot(z1-z0,u1-u0)
    r=[(cs*a-sn*b,sn*a+cs*b) for a,b in raw]
    l,t,rw,rh=v.bbox(r)
    points=[(x+shift[0]+k*(u-l-rw/2),y+shift[1]+k*(z-t-rh/2)) for u,z in r]
    body=v.poly(points,c,c,2,opacity)
    border=v.poly(points,'none',c,2.5)
    if scale<1:
        # The 0.50 field is a subset of the 0.28 field, even at a concave tip.
        main=[(x+k*(u-l-rw/2)/scale,y+k*(z-t-rh/2)/scale) for u,z in r]
        clip_id=f"main-footprint-{x}-{y}"
        cp=el(v.defs,'clipPath',id=clip_id)
        el(cp,'path',d='M'+' L'.join(f'{a:.3f},{b:.3f}' for a,b in main)+' Z')
        for path in (body,border):
            path.set('clip-path',f'url(#{clip_id})')
        # Recover the small stretches of contour introduced by clipping.
        alt_id=f"alt-footprint-{x}-{y}"
        el(el(v.defs,'clipPath',id=alt_id),'path',d=body.get('d'))
        v.poly(main,'none',c,2.5).set('clip-path',f'url(#{alt_id})')
    return points


def _card(v,x,y,w,c):
    h=w*.62
    v.rect(x-w/2,y-h/2,w,h,v.white,v.light,2)
    _sym(v,x,y,w*.62,c,theta=.93,opacity=.83)


def _scales(v,x,y,w,c):
    # Two offset rotated context views behind the native orientation.
    for i in (3,2,1,0):
        _photo(v,'scene',x+i*6,y-i*6,w,False,i*90)
    v.line([(x-3,y+w+6),(x+w+3,y+w+6)],c,3)


def _shared(v,x,y,w,h,mask=False):
    a=x-w/2;b=x+w/2;t=y-h/2;u=y+h/2
    if mask:
        points=[(a,t),(x,t+.20*h),(b,t),(b,u),(x,u-.20*h),(a,u)]
    else:
        points=[(a,t),(b,t+.11*h),(b,u-.11*h),(a,u)]
    v.poly(points,v.tint(v.gold,.11),v.gold,3)
    v.line([(a+8,t+12),(a+8,u-12)],v.gold,2.5)
    for center in (y-106,y+106):
        for i in range(3):
            size=([62,36,62] if mask else [65,50,35])[i]
            v.stack(x-69+47*i,center-size/2,40,size,v.gold,2)
    _text(v,x,y-37,'Mᴸ' if mask else 'Dᴸ',v.gold,39,True)
    _text(v,x,y+3,'longmask' if mask else 'wide',v.ink,26,True)
    _text(v,x,y+42,'25.81 M' if mask else '24.83 M',v.gold,26)


def fig12(v):
    v.group('two-view-groups')
    v.section(32,46,'(a)  Whole-image detection',v.gold)
    v.section(1018,46,'(b)  Box-prompted masks',v.gold)
    _caption(v,1753-v.width('schematic',26)/2,45,'schematic')
    # One input and two scale groups. Both rows cross the same two model glyphs.
    _photo(v,'scene',35,216,218)
    _text(v,144,179,'I · 800×800',v.ink,30,True)
    _caption(v,144,475,'HRSID')
    v.line([(253,325),(288,325)],v.gold,3)
    v.circle(288,325,8,v.gold)
    _shared(v,691,325,168,426)
    _shared(v,1337,325,180,426,True)
    _text(v,691,578,'↻ 8 views / group',v.gold,26,True)
    _text(v,1337,578,'↻ 4 rotations',v.gold,26,True)
    for name,sizes,amount,y in [('OLD','384, 512',(90,120),205),('LOW','256, 320',(60,75),445)]:
        v.group(name+'-scale-vote')
        _text(v,440,y-105,name+' · '+sizes,v.gold,27,True)
        v.arrow([(288,325),(288,y),(371-amount[0]/2,y)],v.gold)
        _scales(v,371-amount[0]/2,y-amount[0]/2+8,amount[0],v.gold)
        _scales(v,508-amount[1]/2,y-amount[1]/2+8,amount[1],v.gold)
        v.arrow([(587 if name=='OLD' else 566,y),(607,y)],v.gold)
        v.arrow([(775,y),(823,y)],v.gold)
        p=_photo(v,'scene',823,y-80,160)
        a,b,w,h=v.bbox(p)
        for dx,dy,c in [(-6,-5,v.lemon),(6,4,v.mint),(0,0,v.white)]:
            _brackets(v,a+dx,b+dy,w,h,c,2.8)
        v.arrow([(983,y),(1047,y)],v.gold)
        p=_photo(v,'long',1047,y-80,160)
        a,b,w,h=v.bbox(p)
        _brackets(v,a,b,w,h,v.lemon,3)
        _text(v,1127,y-106,'I',v.ink,26,True)
        v.line([(1127,y-92),(1127,y-80)],v.gold,3)
        v.arrow([(1207,y),(1247,y)],v.gold)
        v.arrow([(1427,y),(1474,y)],v.gold)
        v.stack(1476,y-64,112,128,v.gold,3)
        _sym(v,1520,y+11,60,v.gold,theta=.93,opacity=.60)
        v.arrow([(1592,y),(1636,y)],v.gold)
        _card(v,1701,y,130,v.gold)
        _text(v,1701,y+73,name.lower(),v.gold,27,True)
    v.group('shared-weights')
    _text(v,903,99,'vote → 800²',v.gold,26,True)
    _text(v,903,578,'long boxes',v.gray,26)
    _text(v,1127,578,'5×160² chip',v.gray,26)
    _text(v,1532,99,'σ(A) · q₀ · Q',v.gold,28,True)
    _text(v,1530,578,'(−½, −½)',v.gray,26)
    v.line([(32,617),(1768,617)],v.light,2.5)
    v.group('long-box-gate')
    v.section(32,661,'(c)  Long-box filter',v.gold)
    p=_photo(v,'long',44,710,223,True)
    a,b,w,h=v.bbox(p)
    _brackets(v,a,b,w,h,v.lemon,3)
    _text(v,309,740,'GT',v.teal,26,True,'start')
    _text(v,309,797,'L ≥ 110 px',v.ink,28,True,'start')
    _text(v,309,846,'box area ≥ 5500 px²',v.ink,26,False,'start')
    _text(v,309,901,'top 16 / group',v.gold,28,True,'start')
    v.line([(574,655),(574,938)],v.light,2)
    v.group('paired-area-thresholds')
    v.section(606,661,'(d)  Area masks',v.gold)
    _text(v,1205,660,'U ≥ 0.12',v.ink,28,True,'end')
    for x,level,s,lbl in [(754,'0.28',1.0,'main'),(1053,'0.50',.78,'alt')]:
        v.grid(x-105,722,210,133,11,7,v.light,1.9)
        _sym(v,x,788,144,v.gold,s,theta=.93,opacity=.72)
        _text(v,x,889,lbl+' · A > '+level,v.gold,27,True)
    _caption(v,904,935,'≥ 2800 px per mask')
    v.line([(1234,655),(1234,938)],v.light,2)
    v.group('list-concat')
    v.section(1266,661,'(e)  List concat',v.gold)
    for i,(y,key) in enumerate([(757,'old'),(876,'low')]):
        _text(v,1296,y,key,v.gold,26,True)
        _card(v,1416,y,121,v.gold)
        v.arrow([(1477,y),(1535,y),(1535,803+25*i),(1594,803+25*i)],v.gold)
    for i in (2,1,0):
        _card(v,1664+i*17,834-i*28,139,v.gold)
    _text(v,1682,920,'old + low',v.gold,27,True)



def _sample_mask(v,key,x,y,size,dx,dy,c,opacity=.45):
    p=[(a+dx,b+dy) for a,b in v.hull(key,x,y,size)]
    v.poly(p,c,c,3,opacity)
    v.poly(p,'none',c,3)
    return p


def fig13(v):
    v.group('prompt-agreement')
    v.section(31,47,'(a)  Large-mask eligibility',v.merge)
    # The annotation and the perturbation study occupy separate patches.
    p=_photo(v,'long',37,96,261,True)
    _caption(v,168,395,'HRSID · GT')
    _photo(v,'long',348,96,261)
    a,b,w,h=v.bbox(p)
    _brackets(v,a+311,b,w,h,v.lemon,3)
    _brackets(v,a+327,b+12,w*.96,h*.94,v.mint,3,'9 6')
    v.line([(312,395),(348,395)],v.gold,4)
    _text(v,361,395,'mask bbox',v.gold,25.5,False,'start')
    v.line([(514,395),(550,395)],v.teal,4,'9 5')
    _text(v,563,395,'prompt box',v.teal,25.5,False,'start')
    _text(v,657,120,'A > 0.28',v.gold,30,True,'start')
    _text(v,657,168,'mask area ≥ 4200',v.ink,27,False,'start')
    _text(v,657,211,'bbox long side ≥ 110',v.ink,27,False,'start')
    _text(v,657,260,'J ≥ 0.25',v.merge,30,True,'start')
    _text(v,657,306,'J = IoU(mask bbox,',v.ink,26,False,'start')
    _text(v,657,342,'prompt box)',v.ink,26,False,'start')
    v.line([(944,39),(944,404)],v.light,2)
    v.group('rank-both-sources')
    v.section(982,47,'(b)  Sort all rows by score',v.merge)
    for i,(title,y,col) in enumerate([('base',154,v.rank),('old + low',319,v.gold)]):
        _text(v,1060,y,title,col,28,True)
        for j in (2,1,0):
            _card(v,1215+j*14,y-j*13,123,col)
        v.arrow([(1310,y),(1382,y),(1382,222+42*i),(1458,222+42*i)],col)
    v.arrow([(1492,105),(1492,388)],v.merge)
    for i,c in enumerate([v.rank,v.gold,v.gold,v.rank]):
        y=128+i*79
        v.rect(1526,y-30,218,60,v.tint(c,.10),'none')
        v.line([(1527,y-30),(1527,y+30)],c,6)
        _sym(v,1583,y,57,c,theta=.93)
        _text(v,1680,y,'base' if c==v.rank else 'large',c,26,True)
    v.group('large-score')
    v.line([(30,435),(1768,435)],v.light,2)
    _text(v,902,475,'sᴸ = min(0.999, d^0.58 · q₀^0.34 · U^1.25 · (0.35 + 0.65Q) · (0.5 + 0.5J))',v.merge,31)
    v.line([(30,515),(1768,515)],v.light,2)
    v.group('asymmetric-sets')
    v.section(31,561,'(c)  Asymmetric mask comparison',v.merge)
    _text(v,1137,562,'schematic',v.gray,26,False,'end')
    for i,(x,new,kept,col1,col2) in enumerate([(35,'new large main','kept (all)',v.gold,v.rank),
                                                    (605,'main row','kept large mains only',v.rank,v.gold)]):
        _text(v,x+127,631,new,col1,27,True)
        _sym(v,x+127,701,108,col1,theta=.93)
        v.line([(x+8,756),(x+246,756)],v.light,2)
        _text(v,x+127,797,kept,v.merge,25.5,True)
        for j,c in enumerate(([v.gold,v.rank,v.rank] if not i else [v.gold]*3)):
            _sym(v,x+37+90*j,855,72,c,theta=.93)
        v.arrow([(x+255,755),(x+306,755)],v.merge)
        u=x+315
        v.grid(u,647,220,220,11,11,v.light,1.8)
        _sample_mask(v,'long',u,647,220,-5,-4,col2,.34)
        _sample_mask(v,'long',u,647,220,5,4,col1,.52)
    _text(v,603,929,'max mask IoU > 0.60 → drop',v.red,29,True)
    v.line([(1190,548),(1190,942)],v.light,2)
    v.group('restore-alternative')
    v.section(1221,561,'(d)  Retained large main',v.merge)
    _sym(v,1348,710,198,v.gold,theta=.93)
    _sym(v,1623,710,198,v.gold,.78,theta=.93,opacity=.38)
    _text(v,1483,711,'+',v.merge,37,True)
    _text(v,1348,824,'main · sᴸ',v.gold,27,True)
    _text(v,1623,824,'alt · 0.07 sᴸ',v.gold,27,True)
    _caption(v,1485,874,'distinct non-empty 0.50 mask')
    _text(v,1485,929,'sort → top 100',v.merge,29,True)


def _grid_mask(v,cx,cy,n,key):
    s=n/12; l=cx-n/2; t=cy-n/2
    m={(i,j) for i in range(1,11) for j in range(1,11) if 9<=i+j<=13 and abs(i-j)<=6}
    d={(i+a,j+b) for i,j in m for a in (-1,0,1) for b in (-1,0,1)}
    w=m|{(2,6),(3,5),(4,4),(5,3),(8,6),(9,5),(10,4),(10,3),(10,2),(11,2),(11,1)}
    for i,j in {'M':m,'W':w,'D':d,'R':m|(w&d)}[key]:
        x=l+i*s;y=t+j*s
        # Teal denotes alternative support. Dilation alone adds a lighter rim.
        extra=v.tint(v.rim,.22) if key=='D' else v.tint(v.teal,.48)
        fill=v.tint(v.rim,.62) if (i,j) in m else extra
        v.rect(x,y,s,s,fill,'none')
        if key=='R' and (i,j) not in m:
            v.line([(x,y+s),(x+s,y)],v.ink,2.5)
            v.line([(x+s/2,y+s),(x+s,y+s/2)],v.ink,2.5)
    v.grid(l,t,n,n,12,12,v.gray,1.9)


def fig14(v):
    v.group('coverage')
    v.section(32,43,'(a)  Shore · scores only',v.shore)
    _text(v,822,43,'overlap / combined',v.gray,26,False,'end')
    p=_photo(v,'port',41,100,271,True)
    _caption(v,177,403,'HRSID · GT')
    # M and a shifted comparison mask are marked as a schematic.
    v.grid(370,100,271,271,12,12,v.light,1.8)
    _sample_mask(v,'port',370,100,271,10,12,v.violet,.45)
    _sample_mask(v,'port',370,100,271,-10,-12,v.shore,.49)
    _caption(v,504,403,'schematic')
    _ink(v,v.shore,671,148,'M')
    _ink(v,v.violet,671,206,'Mₖ')
    _text(v,676,278,'s ≥ 0.20',v.ink,27,True,'start')
    _text(v,676,329,'r > 1/3',v.shore,27,True,'start')
    _text(v,430,463,'r = max |M ∩ Mₖ| / |M|',v.shore,30,True)
    _text(v,430,509,'s ×= max(0.15, 1 − r)',v.ink,27)
    v.line([(30,555),(835,555)],v.light,2)
    v.group('local-test')
    v.section(32,600,'(b)  Local gray test',v.shore)
    _text(v,819,600,'combined only',v.gray,26,False,'end')
    # Highlight two local sample regions around the annotated mask.
    p=_photo(v,'ship',43,653,212,True)
    x,y,w,h=v.bbox(p)
    _brackets(v,x,y,w,h,v.lemon,2.7)
    _caption(v,148,903,'HRSID · GT')
    _text(v,298,661,'0.20 ≤ s < 0.50 · box long side < 110',v.shore,27,True,'start')
    _text(v,298,715,'σ_bg > 60  ·  (μ_fg − μ_bg)/(σ_bg + 8) < 0.90',v.ink,25.5,False,'start')
    _text(v,298,765,'otherwise: < 256 px · σ_fg < 40',v.ink,25.5,False,'start')
    _text(v,298,805,'long+1 < 2·(short+1)',v.ink,25.5,False,'start')
    for yy,rate in [(683,'×0.85'),(774,'×0.80')]:
        _text(v,794,yy+32,rate,v.red,26,True)
    v.line([(289,833),(835,833)],v.light,2)
    _text(v,298,862,'Both modes',v.shore,26,True,'start')
    _text(v,830,862,'s ≥ 0.30 → add M to set',v.shore,26,True,'end')
    _text(v,298,915,'Re-sort by score · retain all rows',v.ink,26,True,'start')
    v.line([(862,35),(862,943)],v.light,2.5)
    v.group('rim-intersection')
    v.section(901,43,'(c)  large_rim · masks only',v.rim)
    _text(v,1758,43,'schematic',v.gray,26,False,'end')
    for k,x,y in [('M',1095,232),('W',1544,232),('D',1095,668),('R',1544,668)]:
        _grid_mask(v,x,y,264,k)
    _text(v,1095,402,'M · s ≥ 0.30',v.rim,28,True)
    _text(v,1095,449,'area a ≥ 4200',v.ink,26)
    _text(v,1544,402,'W · s < 0.30',v.teal,28,True)
    _text(v,1544,449,'IoU ≥ 0.68 · 0.76a ≤ |W| ≤ 1.45a',v.ink,26)
    _text(v,1544,488,'largest · |W| > a',v.gray,26)
    v.arrow([(1095,475),(1095,526)],v.rim)
    v.arrow([(1685,232),(1763,232),(1763,668),(1684,668)],v.teal)
    v.arrow([(1235,668),(1403,668)],v.rim)
    _text(v,1095,846,'Dilate₃ₓ₃(M)',v.rim,28,True)
    _text(v,1544,846,'M ∪ (W ∩ Dilate₃ₓ₃(M))',v.rim,28,True)
    _text(v,1326,916,'score and order unchanged',v.rim,28,True)



def _grid_target(v,x,y,w,vertex=False):
    p=v.hull('ship',x,y,w)
    v.poly(p,v.tint(v.teal,.32),v.teal,2.5)
    v.grid(x,y,w,w,6,6,v.light,1.8)
    offset=0 if vertex else .5
    for i in range(6+int(vertex)):
        for j in range(6+int(vertex)):
            v.circle(x+(i+offset)*w/6,y+(j+offset)*w/6,3.7,v.ink if vertex else v.white,v.ink,1.8)


def fig15(v):
    v.group('supervision')
    _text(v,900,36,'Training only',v.red,29,True)
    v.line([(33,36),(778,36)],v.light,2.5)
    v.line([(1022,36),(1767,36)],v.light,2.5)
    v.group('detector-training')
    v.section(33,88,'(a)  ScaleNet · D₁, D₂',v.blue)
    p=_photo(v,'ship',42,127,207,True)
    x,y,w,h=v.bbox(p)
    _brackets(v,x,y,w,h,v.lemon)
    v.arrow([(273,230),(328,230)],v.blue,3,'10 6 2 6')
    v.grid(350,127,207,207,9,9,v.light,1.9)
    p=v.hull('ship',350,127,207)
    v.poly(p,v.tint(v.blue,.28),v.blue,2.5)
    x,y,w,h=v.bbox(p)
    _brackets(v,x,y,w,h,v.blue)
    mx=x+w/2;my=y+h/2
    v.circle(mx,my,11,v.red,v.white,2)
    v.line([(mx-24,my),(mx+24,my)],v.red,2.7)
    v.line([(mx,my-24),(mx,my+24)],v.red,2.7)
    _caption(v,145,363,'HRSID · GT')
    _caption(v,453,363,'centre + box')
    _text(v,302,409,'centre focal + loc + 0.5·quality BCE',v.ink,26)
    _text(v,302,451,'foreground · 0.5·(Dice + 5·BCE)',v.blue,26,True)
    v.line([(600,73),(600,470)],v.light,2)
    v.group('query-training')
    v.section(632,88,'(b)  CandidateQuery',v.violet)
    p=_photo(v,'fleet',657,127,207,True)
    x,y,w,h=v.bbox(p)
    _brackets(v,x+10,y-9,w,h,v.lemon,3,'10 4')
    v.arrow([(892,230),(945,230)],v.violet,3,'10 6 2 6')
    v.grid(966,127,203,207,8,8,v.light,1.9)
    v.rect(980,201,142,78,v.teal,v.teal,3,0,.22)
    v.rect(1013,175,142,78,v.violet,v.violet,3,0,.20)
    v.rect(1013,201,109,52,v.violet,'none',2,0,.30)
    _brackets(v,980,201,142,78,v.teal,3)
    _brackets(v,1013,175,142,78,v.violet,3,'10 6')
    _text(v,1067,227,'IoU',v.ink,27,True)
    _caption(v,760,363,'GT + schematic box')
    _caption(v,1057,363,'soft label')
    _text(v,901,409,'BCE with soft labels',v.violet,27,True)
    _text(v,901,451,'clip((max GT IoU − 0.40) / 0.50, 0, 1)',v.ink,26)
    v.line([(1198,73),(1198,470)],v.light,2)
    v.group('two-grid-supervision')
    v.section(1229,88,'(c)  Support · M₁, M₂',v.teal)
    _grid_target(v,1247,127,207)
    _grid_target(v,1526,127,207,True)
    _caption(v,1350,363,'area · 0.58')
    _caption(v,1629,363,'vertex · 0.42')
    _text(v,1488,409,'4·BCE + Dice (pos.) + 0.42·band BCE',v.ink,26)
    _text(v,1488,451,'0.12·quality BCE + 0.12·presence BCE',v.teal,26,True)
    v.line([(30,493),(1767,493)],v.light,2.5)
    v.group('edge-training')
    v.section(33,539,'(d)  Boundary · E',v.edge)
    p=_photo(v,'ship',42,590,206,True)
    v.arrow([(272,693),(332,693)],v.edge,3,'10 6 2 6')
    p=v.hull('ship',352,590,206)
    v.grid(352,590,206,206,12,12,v.light,1.8)
    v.poly(p,'none',v.tint(v.edge,.59),19)
    v.poly(p,v.tint(v.edge,.17),v.edge,2.5)
    _caption(v,146,829,'GT')
    _caption(v,455,829,'edge band',v.edge)
    _text(v,302,886,'Dice + 5·BCE + 0.60·band BCE',v.ink,26)
    _text(v,302,927,'0.32·squared Hellinger',v.edge,26,True)
    v.line([(600,531),(600,940)],v.light,2)
    v.group('large-training')
    v.section(632,539,'(e)  Large-ship branch',v.gold)
    _text(v,1756,539,'longmask auxiliary loss · positives only',v.gray,26,False,'end')
    p=_photo(v,'long',651,598,241,True)
    _caption(v,770,888,'large ship · GT')
    for i,(title,sub) in enumerate([('wide · from D₁','1600 steps · batch 8'),
                                    ('longmask · from M₁','1000 steps · batch 16')]):
        y=635+146*i
        _text(v,1105,y,title,v.gold,28,True)
        _text(v,1105,y+51,sub,v.ink,26)
    v.line([(1284,599),(1284,927)],v.light,2)
    # Two marginal projections. The height of each bar is a support indicator.
    v.grid(1451,609,194,194,10,10,v.light,1.8)
    p=v.hull('long',1451,609,194)
    v.poly(p,v.tint(v.gold,.56),v.gold,2.5)
    x,y,w,h=v.bbox(p)
    v.rect(x,819,w,10,v.gold,'none')
    v.rect(1426,y,10,h,v.gold,'none')
    for a in (x,x+w):
        v.line([(a,609),(a,816)],v.gray,2,'4 6')
    for b in (y,y+h):
        v.line([(1437,b),(1645,b)],v.gray,2,'4 6')
    _text(v,1531,875,'0.075·two-axis max-projection',v.ink,26)
    _text(v,1531,920,'0.64·asymmetric Tversky',v.gold,26,True)

