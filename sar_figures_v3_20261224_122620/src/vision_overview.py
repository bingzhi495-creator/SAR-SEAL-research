"""Five visual plates for the system and its entry points."""
import math
from model import FACTS
from visual import MODULES
def encoder(v,x,y,w,h,c,mask=False,count=4):
    # Scale is encoded by plane height, rather than the number of parameters.
    heights=([1,.72,.45,.72,1] if mask else [1,.81,.64,.49])[:count if not mask else 5]
    a=w/(len(heights)+.35)
    for i,k in enumerate(heights):
        u=x+i*a;hh=h*k;d=a*.34
        col=v.tint(c,.23+i/len(heights)*.54)
        v.poly([(u,y-hh/2+7),(u+d,y-hh/2),(u+a*1.17,y-hh/2),(u+a*.83,y-hh/2+7)],v.tint(c,.13),c,1.9)
        v.poly([(u+a*.83,y-hh/2+7),(u+a*1.17,y-hh/2),(u+a*1.17,y+hh/2-7),(u+a*.83,y+hh/2)],c,c)
        v.rect(u,y-hh/2+7,a*.83,hh-7,col,c,1.9)
        for j in range(1,4):
            yy=y-hh*.5+7+(hh-7)*j/4;v.line([(u+2,yy),(u+a*.83-2,yy)],v.white,1.9)
    if mask:
        v.line([(x+6,y-h*.51),(x+6,y-h*.63),(x+w-12,y-h*.63),(x+w-12,y-h*.51)],c,2.4)
def vote(v,x,y,s,c):
    for i,(u,w) in enumerate([(-.12,-.09),(.09,.11),(0,0)]):
        v.rect(x-s*.42+u*s,y-s*.4+w*s,s*.82,s*.76,'none',v.tint(c,(.4,.65,1)[i]),3)
    v.circle(x,y,4.5,c)
def hull(v,key,x,y,s,c,offset=0):
    p=v.hull(key,x,y,s)
    if offset:p=[(a+offset,b-offset) for a,b in p]
    v.poly(p,v.tint(c,.52),c,2.7)
def contours(v,x,y,s,c):
    p=v.hull('ship',x,y,s)
    v.poly(p,v.tint(c,.14),c,2)
    for a,b in p[::max(1,len(p)//7)]:
        a0=a-x-s/2;b0=b-y-s/2
        q=(a0-b0*.8,b0-a0*.8)
        l=math.hypot(*q) or 1
        v.arrow([(a,b),(a+q[0]/l*18,b+q[1]/l*18)],c,2,size=9)
def rle(v,x,y,w,h):
    v.rect(x,y,w,h,v.tint(v.ink,.04),'none')
    for j,parts in enumerate([[(.08,.23)],[(.19,.44)],[(.24,.56)],[(.31,.61),(.83,.93)],[(.4,.73)],[(.51,.82)],[(.65,.88)]]):
        for a,b in parts:v.rect(x+(j+.5)*w/8,y+h*a,w*.092,h*(b-a),v.ink,'none')
def pane(v,k,x,y,w,c):
    v.photo(k,x,y,w)
    v.rect(x,y,w,w,'none',c,2.5)
def overview(v,pair):
    edge,rk,mg,sh,rm=v.edge,v.rank,v.merge,v.shore,v.rim
    b,t,g,q,d,gr=v.blue,v.teal,v.gold,v.violet,v.ink,v.gray
    v.group('system')
    v.t(28,55,'extra' if pair else 'speed',51,True,d,'start')
    v.t(30,111,'171.11 M' if pair else '101.47 M',46,True,b,'start')
    v.t(30,156,'3 detectors · 3 masks' if pair else '2 detectors · 2 masks',25.5,False,gr,'start')
    v.t(30,192,'3 queries · 1 boundary',25.5,False,gr,'start')
    v.line([(298,27),(298,944)],v.light,2)
    v.section(325,45,'Main path',b)
    v.t(326,92,'pair  /  120.47 M' if pair else 'mono  /  50.83 M',28,True,b,'start')
    v.t(327,133,'ALL × R4',27,False,gr,'start')
    v.t(327,166,'adapt_diagonal',25.5,False,gr,'start')
    v.group('image')
    v.photo('scene',28,233,245)
    v.t(150,513,'I   /   800 × 800',30,True)
    v.t(150,552,'HRSID · grayscale',25.5,False,gr)
    v.line([(273,355),(306,355)],d,3.6);v.circle(306,355,7,d)
    v.arrow([(306,355),(306,325),(347,325)],b)
    v.line([(306,355),(306,884)],g,3)
    for y in [736,884]:v.arrow([(306,y),(345,y)],g)
    v.circle(306,736,6.3,g)
    v.group('view-set')
    for i in range(4):
        xx=352+i*11;yy=246+i*12
        v.rect(xx-3,yy-3,111,111,'#FFFFFF',b,2)
        v.photo('scene',xx,yy,105,angle=i*90)
    v.t(422,425,'16 views',28,True,b)
    v.t(418,467,'800 · 1024',25.4,False,gr)
    v.t(418,500,'1280 · 640',25.4,False,gr)
    v.line([(493,325),(512,325)],b,3)
    if pair:v.circle(512,325,6.2,b)
    for i,y in enumerate([233,417] if pair else [325]):
        v.group('scale-net-'+str(i))
        v.arrow([(512,325),(512,y),(539,y)],b)
        encoder(v,544,y,119,98,b)
        v.t(601,y-76,'D₁ · R50' if not i else 'D₂ · R101',27,True,b)
        v.arrow([(667,y),(694,y)],b)
        vote(v,733,y,60,b)
        v.t(732,y+60,'vote',25.5,True,b)
        v.arrow([(768,y),(801,y),(801,325 if not pair else (302 if not i else 348))] if pair else [(768,y),(786,y)],b)
    if pair:v.t(656,529,'box merge · IoU ≥ 0.53',25.3,True,b)
    v.group('boxes')
    for j in [2,1,0]:v.rect(785+j*5,307-j*5,37,38,v.white,b,2.3)
    v.t(802,325,'B',25.4,True,b)
    v.line([(824,325),(850,325)],d,3)
    v.line([(850,110),(850,535)],d,3)
    v.circle(850,325,7)
    v.circle(850,180,6)
    v.arrow([(850,180),(1504,180),(1504,202)],gr,2.4)
    v.t(1214,204,'B, d',25.3,False,gr)
    for y in [110,325,535]:v.arrow([(850,y),(879,y)],d)
    v.group('candidate-query')
    v.photo('small',883,72,77)
    v.t(923,42,'I · 32²',25.5,True,q)
    v.line([(964,110),(983,110)],q,3)
    v.circle(983,110,5,q)
    v.t(1095,28,'CandidateQuery',27,True,q)
    for i,yq in enumerate([68,110,152]):
        v.arrow([(983,110),(983,yq),(1010,yq)],q,2.5,size=14)
        v.t(1033,yq,['Q₁','Q₂','Q₃'][i],26,True,q)
        for j in range(4):
            hh=27-4*j
            v.rect(1065+j*17,yq-hh/2,11,hh,v.tint(q,.24+j*.18),q,2)
        v.line([(1137,yq),(1154,yq)],q,2.3)
        v.circle(1164,yq,8,v.tint(q,.15),q,2)
        if i==1:v.arrow([(1174,yq),(1209,110)],q,2.5,size=14)
        else:v.arrow([(1174,yq),(1235,yq),(1235,86 if not i else 134)],q,2.5,size=13) 
    v.op(1235,110,'μ',q)
    v.arrow([(1260,110),(1660,110),(1660,203)],q)
    v.t(1431,78,'p  ·  scoring only',27,True,q)
    v.group('dualgrid')
    p=v.photo('small',883,278,94);v.poly(p,'none',v.mint,2.5)
    v.t(930,246,'I · 160²',25.5,True,t)
    v.t(930,407,'5 ch',25.5,False,t)
    v.line([(977,325),(1010,325)],t,3)
    if pair:v.circle(1010,325,6,t)
    for i,y in enumerate([262,389] if pair else [325]):
        v.arrow([(1010,325),(1010,y),(1040,y)],t)
        encoder(v,1046,y,117,75 if pair else 86,t,True)
        v.t(1101,y+(57 if pair else 67),('M₁' if i==0 else 'M₂')+' · R4',26,True,t)
        v.arrow([(1165,y),(1229,y),(1229,300 if not i else 350)] if pair else [(1165,y),(1204,y)],t)
    v.op(1229,325,'μ',t)
    v.arrow([(1254,325),(1283,325)],t)
    v.stack(1289,277,95,94,t,2)
    v.t(1317,236,'σ(A), σ(V), q',27,True,t)
    v.t(1339,399,'160² · 11',25.6,False,gr)
    v.line([(1385,325),(1410,325)],t,3);v.circle(1410,325,6.5,t)
    v.arrow([(1410,325),(1452,325)],t)
    v.group('boundary')
    v.arrow([(1410,325),(1410,471),(923,471),(923,490)],t)
    v.t(1292,440,'A, V',25.4,True,t)
    p=v.photo('small',883,495,80);v.poly(p,'none',v.mint,3)
    v.t(923,598,'I · 128²',25.4,True,t)
    v.arrow([(967,535),(1034,535)],edge)
    v.stack(1040,500,106,76,edge,3)
    v.arrow([(1149,535),(1191,535)],edge)
    contours(v,1192,480,112,edge)
    v.t(1100,601,'E  ·  Boundary',26,True,edge)
    v.arrow([(1292,535),(1504,535),(1504,390)],edge)
    v.t(1394,507,'Â, V̂',27,True,edge)
    v.group('main-instances')
    hull(v,'small',1440,261,128,rk)
    v.arrow([(1504,251),(1504,282)],gr,2.4)
    v.arrow([(1660,251),(1660,274)],q)
    v.t(1504,232,'decode by L',25.5,True,rk)
    v.arrow([(1561,325),(1596,325)],rk)
    for j,w in enumerate([102,74,44]):
        v.rect(1606,280+j*36,118,21,v.tint(gr,.12),'none')
        v.rect(1606,280+j*36,w,21,[rk,v.tint(rk,.75),v.tint(rk,.53)][j],'none')
    v.t(1664,231,'rank',27,True,rk)
    v.t(1666,399,'Mask NMS',26,True,rk)
    v.t(1665,436,'alternates',25.3,False,gr)
    v.t(1665,472,'calibration',25.3,False,gr)
    v.arrow([(1664,492),(1664,517)],rk)
    for j in range(3):hull(v,'small',1572+j*61,515,72,[rk,v.tint(rk,.80),v.tint(rk,.58)][j])
    v.t(1667,603,'base',25.5,True,rk)
    v.line([(324,630),(1404,630)],v.light,2)
    v.group('independence')
    v.line([(27,588),(272,588)],v.light,2)
    for j,(num,name,zh,key) in enumerate(MODULES):
        c=getattr(v,key) if not (pair and j>=7) else gr
        y=620+j*39
        v.symbol(41,y,key,c)
        v.t(69,y,name,25.5,True,c,'start')
        v.t(276,y,('off' if pair and j>=7 else num),25.2,False,c,'end')
    v.group('large-branch')
    v.section(328,664,'Large-ship branch  /  50.64 M',g)
    v.t(801,665,'Independent weights',25.3,True,g,'start')
    for y,txt,sizes in [(736,'OLD','384 · 512'),(884,'LOW','256 · 320')]:
        for i in range(2):pane(v,'scene',350+i*43,y-34+i*9,67-i*9,g)
        v.t(399,y+57,txt,26,True,g)
        v.t(533,y,sizes,25.2,False,gr)
        v.arrow([(595,y),(611,y),(611,765 if y<800 else 856),(638,765 if y<800 else 856)],g)
    encoder(v,644,809,105,140,g)
    v.t(694,707,'Dᴸ',30,True,g)
    v.t(694,916,'2 × 8 views',25.4,True,g)
    for y in [736,884]:
        h=770 if y<800 else 848
        v.arrow([(746,h),(769,h),(769,y),(798,y)],g)
        vote(v,836,y,57,g)
        v.arrow([(871,y),(901,y)],g)
        p=v.photo('long',906,y-45,90);v.poly(p,'none',v.lemon,2.2)
        v.arrow([(996,y),(1017,y),(1017,h),(1040,h)],g)
        v.arrow([(1163,h),(1181,h),(1181,y),(1206,y)],g)
        hull(v,'long',1199,y-55,110,g)
        v.arrow([(1301,y),(1326,y),(1326,785 if y<800 else 833)],g)
    v.t(849,814,'L ≥ 110',25.5,True,g)
    v.t(953,814,'I · 160²',25.5,True,g)
    encoder(v,1047,809,116,147,g,True)
    v.t(1105,683,'Mᴸ',30,True,g)
    v.t(1099,915,'2 × 4 rot',25.3,True,g)
    v.t(1244,812,'0.28',25.3,True,g)
    for j in range(3):v.rect(1304,789+15*j,45,11,v.tint(g,.3+j*.22),g,1.9)
    v.t(1331,690,'list concat',25.5,True,g)
    v.arrow([(1355,809),(1390,809)],g)
    v.group('dedup-and-output')
    v.arrow([(1734,579),(1734,626),(1443,626),(1443,749)],rk)
    v.t(1555,688,'mask dedup',26,True,mg)
    hull(v,'long',1389,755,109,g,7)
    hull(v,'long',1389,755,109,rk,-6)
    v.t(1443,910,'IoU > 0.60',25.5,True,mg)
    if pair:
        v.arrow([(1494,809),(1685,809)],mg)
        v.t(1603,874,'shore: off',25.2,True,gr)
        v.t(1656,915,'complete: off',25.2,True,gr)
    else:
        v.arrow([(1493,809),(1518,809)],mg)
        for j,w in enumerate((52,37,18)):v.rect(1521,778+j*22,w,13,sh,'none')
        v.t(1536,743,'shore',25.4,True,sh)
        v.t(1545,862,'combined',25.3,False,sh)
        v.arrow([(1579,809),(1599,809)],sh)
        p=v.hull('long',1595,765,87)
        v.poly(p,v.tint(rm,.27),rm,3)
        v.poly([(1640+.74*(a-1640),808+.74*(h-808)) for a,h in p],rm,'none')
        v.t(1655,743,'complete',25.2,True,rm)
        v.t(1660,904,'large_rim',25.3,False,rm)
    rle(v,1694,767,77,84)
    if not pair:v.arrow([(1669,809),(1690,809)],rm)
    v.t(1725,717,'RLE',25.5,True)
def fig01(v):overview(v,False)
def fig02(v):overview(v,True)

def fig03(v):
    d,b,t,g,q,r=v.ink,v.blue,v.teal,v.gold,v.violet,v.gray
    v.group('hrsid')
    v.section(26,43,'(a)  HRSID   /   mono',b)
    v.t(28,104,'50,830,736',45,True,b,'start')
    v.t(28,152,'Main path only',28,False,r,'start')
    v.t(760,42,'Resample I using B',28,True,r)
    v.line([(1204,25),(1204,704)],v.light,2.2)
    # Projection of the actual sample boxes onto the frame.
    p=v.photo('scene',28,225,267)
    v.rect(*v.bbox(v.hull('scene',28,225,267)), 'none',v.lemon,2.4)
    for poly in v.neighbors('scene',28,225,267)[1:]:
        v.rect(*v.bbox(poly),'none',v.mint,2)
    v.t(161,528,'800 × 800   /   GT boxes',25.5,True)
    v.t(162,581,'Train 3,090   ·   Val 552',25.3,False,r)
    v.t(161,618,'Test 1,962',25.3,False,r)
    v.arrow([(297,350),(334,350)],b)
    encoder(v,341,350,141,128,b)
    v.t(411,252,'D₁ · R50',29,True,b)
    v.t(411,454,'16 views',27,True,b)
    v.line([(485,350),(506,350)],b,3)
    vote(v,544,350,67,b)
    v.t(541,277,'B',30,True,b)
    v.t(541,422,'N × 5',26,True,b)
    v.line([(585,350),(604,350)],d,3);v.arrow([(604,144),(604,653)],d,3)
    v.circle(604,350,6.4);v.circle(604,548,6.4)
    for i,(y,txt,c) in enumerate([(144,'32²',q),(350,'5 × 160²',t),(548,'128²',t)]):
        v.group('crop-'+str(i))
        v.arrow([(604,y),(639,y)])
        poly=v.photo('small',645,y-49,98)
        if i:v.poly(poly,'none',v.mint,2.4)
        v.t(694,y+73,txt,25.6,True,c)
        v.arrow([(749,y),(788,y)],c)
    for j in range(3):
        x=795+j*47
        v.stack(x,105,40,78,q,2);v.t(x+16,210,'Q'+'₁₂₃'[j],25.5,True,q)
    v.arrow([(932,144),(960,144)],q);v.op(985,144,'μ',q)
    v.arrow([(1011,144),(1056,144)],q)
    for j,h in enumerate([41,24,57,44,34]):v.rect(1065+j*19,172-h,13,h,v.tint(q,.55+j*.1),'none')
    v.t(1110,84,'p [N]',27,True,q)
    v.t(1110,211,'score only',25.5,True,q)
    encoder(v,795,350,152,114,t,True)
    v.t(868,260,'M₁ · R4',27,True,t)
    v.t(866,433,'DualGrid',26,True,t)
    v.arrow([(950,350),(977,350)],t)
    v.stack(984,297,107,101,t,2)
    for j in range(11):v.rect(1112,294+10*j,46,7,v.tint(t,.26+.6*((j*5)%11)/10),'none')
    v.t(1039,260,'σ(A), σ(V)',26,True,t);v.t(1142,260,'q',27,True,t)
    v.t(1139,430,'11',25.5,True,t)
    v.arrow([(1026,404),(1026,466),(694,466),(694,493)],t)
    v.t(971,435,'A, V',25.5,True,t)
    v.stack(795,501,128,94,v.edge)
    v.t(858,627,'E · Boundary',26,True,v.edge)
    v.arrow([(929,548),(991,548)],v.edge)
    contours(v,982,485,126,v.edge)
    v.t(1138,546,'Â, V̂',28,True,v.edge)
    v.t(637,684,'B, d   +   original fields   +   corrections   +   scores     →     decode, rank & calibrate',26,True,d)
    v.group('psseg-ssdd')
    v.section(1236,44,'(b)  PSeg-SSDD',q)
    v.t(1238,104,'Separate evaluation',31,True,q,'start')
    v.t(1238,147,'HRSID init   →   SSDD fine-tuning',27,False,r,'start')
    for x,y,w,h in [(1239,260,142,84),(1448,222,148,148),(1652,260,120,71)]:
        v.rect(x,y,w,h,v.tint(r,.115),r,2.3)
    v.rect(1449,252,146,88,v.white,'none')
    for x,y,w,h in [(1239,260,142,84),(1448,252,148,88),(1652,260,120,71)]:
        v.grid(x,y,w,h,6,4,v.tint(q,.44),1.9)
    v.arrow([(1387,299),(1442,299)],q);v.arrow([(1601,299),(1648,299)],q)
    v.t(1309,395,'H × W',26,True,q);v.t(1520,396,'800²',26,True,q);v.t(1712,395,'restore',26,True,q)
    v.t(1502,196,'Fit if oversized  ·  centre pad',25.5,True,r)
    v.t(1501,452,'weak_base   /   train 742  ·  val 160  ·  test 232',25.4,True)
    v.line([(1237,483),(1768,483)],v.light,2)
    for j,(s,u) in enumerate([('D₁','2,200 steps  ·  800 × R4'),('M₁','1,800 steps  ·  plain decode'),('Q₁–Q₃, E','reuse  ·  canvas calibration')]):
        v.t(1239,521+j*53,s,26,True,q,'start')
        v.t(1402,521+j*53,u,25.5,False,d,'start')
    v.t(1500,684,'50.83 M   /   no large-ship branch',27,True,q)
    v.group('parameters')
    v.line([(27,726),(1774,726)],v.light,2.3)
    v.section(27,765,'(c)  Parameter composition',t)
    v.t(1770,763,'Q₁–Q₃ and E enlarged at right',25.5,False,r,'end')
    total=FACTS['totals'];models=FACTS['models']
    z=1114/total['mono']
    x=29
    for key,count,c in [('D₁',models['D1'],b),('M₁',models['M1'],t),('',total['queries']+models['E'],q)]:
        w=z*count;v.rect(x,812,w,49,c,'none')
        if key:v.t(x+w/2,912,key+'   /   '+f'{count:,}',29,True,c)
        x+=w
    for y in [812,861]:v.line([(1145,y),(1190,y)],q,2.2,'6 5')
    w=572*total['queries']/(total['queries']+models['E'])
    v.rect(1193,812,w,49,q,'none');v.rect(1193+w,812,572-w,49,v.edge,'none')
    for j in [1,2]:v.line([(1193+w*j/3,812),(1193+w*j/3,861)],v.white,2.1)
    v.t(1193+w/2,912,'Q₁–Q₃   /   3 × 40,817',27,True,q)
    v.t(1479+w/2,912,'E   /   64,900',26,True,v.edge)

def fig04(v):
    d,b,t,g,q,r=v.ink,v.blue,v.teal,v.gold,v.violet,v.gray
    v.group('model-counts')
    v.section(27,42,'(a)  Independent weights',b)
    v.t(1178,42,'D₂ + M₂   /   +69,635,513',30,True,t,'end')
    totals=FACTS['totals'];unit=862/totals['extra']
    for i,(name,keys) in enumerate([('mono',['mono']),('speed',['mono','large']),('extra',['mono','large','delta'])]):
        y=118+i*88
        v.t(32,y,name,30,True,d,'start')
        v.t(303,y,f"{totals[name]/1e6:.2f} M",28,True,b,'end')
        x=330
        for key,c,s in zip(keys,[b,g,t],['D₁  M₁  Q × 3  E','Dᴸ  Mᴸ','D₂  M₂']):
            dx=totals[key]*unit
            if key=='large':
                v.rect(x,y-31,dx-2,62,c,'none')
                v.t(x+dx/2,y,s,27,True,v.white)
            else:
                left=unit*FACTS['models']['D1' if key=='mono' else 'D2']
                v.rect(x,y-31,left,62,b,'none')
                v.rect(x+left,y-31,unit*FACTS['models']['M1'],62,t,'none')
                if key=='mono':v.rect(x+dx-unit*(totals['queries']+FACTS['models']['E']),y-31,unit*(totals['queries']+FACTS['models']['E']),62,q,'none')
                v.t(x+left/2,y,'D₁' if key=='mono' else 'D₂',27,True,v.white)
                v.t(x+(dx+left)/2,y,'M₁' if key=='mono' else 'M₂',27,True,v.white)
            x+=dx
    v.t(332,366,'* Main  50.83 M',26,True,b,'start')
    v.t(590,366,'Large  50.64 M',26,True,g,'start')
    v.t(872,366,'Pair addition  69.64 M',26,True,t,'start')
    v.t(985,117,'* Main includes Q₁–Q₃ and E',25.4,True,v.violet)
    v.line([(1223,26),(1223,390)],v.light,2)
    v.section(1250,42,'(b)  Repeated calls',q)
    for i in range(4):
        x=1252+128*i
        v.photo('long',x,88,108,angle=90*i)
        v.t(x+54,224,str(i*90)+'°',25.5,False,r)
        xx=x+54;v.line([(xx,249),(xx,270)],q,2.7)
    v.line([(1306,270),(1690,270)],q,2.7)
    v.arrow([(1498,270),(1498,304)],q,3)
    encoder(v,1448,308+38,104,71,b)
    v.t(1333,338,'4 views',28,True,q)
    v.t(1666,337,'1 detector',28,True,q)
    v.group('seven-configurations')
    v.line([(27,411),(1774,411)],v.light,2.2)
    v.section(27,450,'(c)  infer.py   /   seven configurations',b)
    v.t(1768,450,'All   ·   mask R4   ·   calibration on   ·   level 1   ·   boost 0',26,True,r,'end')
    cols=[114,305,506,758,1000,1229,1458,1669]
    for x,s in zip(cols,['Entry','Main','Detector','Decode','Large','Shore','Complete','Params']):
        v.t(x,515,s,28,True,d)
    for i,row in enumerate(FACTS['runs']):
        key,m,det,dec,lar,shore,complete,params=row
        y=568+53*i
        if key in ['extra','speed']:
            v.rect(28,y-24,1744,48,v.tint(t if key=='extra' else b,.082),'none')
        else:v.line([(28,y-26.5),(1772,y-26.5)],v.light,1.9)
        v.t(cols[0],y,key,27.5,True,d)
        for j in range(2):
            for k,c in enumerate([b,t]):
                x=226+40*j+20*k
                v.rect(x,y-12,16,24,c if not j or m=='pair' else v.white,c if not j or m=='pair' else v.light,2.1)
        v.t(350,y,'pair' if m=='pair' else 'mono',25.5,True,b)
        v.t(cols[2],y,det,25.6,True,d)
        v.t(cols[3],y,dec,25.6,False,r)
        for j in range(2):
            x=917+j*86
            active=(not j or lar!='OLD only')
            if active:
                v.line([(x,y+17),(x+72,y+17)],g,3.2)
                v.t(x+36,y-2,'LOW' if j else 'OLD',25.4,True,g)
            else:v.t(x+36,y,'–',26,False,r)
        for j,val in enumerate([shore,complete]):
            x=cols[5+j]
            if val=='off':v.t(x,y,'off',25.5,False,r)
            else:
                if not j:
                    for h,w in enumerate([28,21,13]):v.rect(x-94,y-13+10*h,w,6,v.shore,'none')
                else:
                    p=v.hull('long',x-105,y-20,40);v.poly(p,v.tint(v.rim,.36),v.rim,2)
                v.t(x+18,y,val,25.5,True,v.rim if j else v.shore)
        v.t(cols[7],y,params,25.5,True,d)
    v.line([(27,914),(1774,914)],v.light,2)
    v.t(29,940,'Internal route   /   ref → ref    ·    all other entries → extra',25.4,True,r,'start')
    v.t(1770,940,'ALL = 800, 1024, 1280, 640     ·     R4 = four rotations',25.4,False,r,'end')

def fig16(v):
    d,b,t,g,q,r=v.ink,v.blue,v.teal,v.gold,v.violet,v.gray
    v.group('balance')
    v.section(27,47,'(a)  balance/settings.py   /   choose one main recipe',b)
    v.t(1132,47,'Q₁–Q₃ + E  ·  masks R4',27,True,q,'end')
    v.line([(1171,27),(1171,948)],v.light,2)
    for x,s in [(111,'Recipe'),(335,'Detection views'),(570,'Detector'),(766,'Mask'),(1004,'Decode')]:
        v.t(x,129,s,28,True,d)
    for i,(key,nrot,xscale) in enumerate([('pair',4,4),('mono',4,4),('dual2',2,4),('native',4,1)]):
        v.group('recipe-'+key)
        y=239+176*i;pair=(i==0)
        v.line([(28,y-81),(1132,y-81)],v.light,1.9)
        v.t(111,y-15,key,33,True,b)
        v.t(111,y+28,'171.11 M' if pair else '101.47 M',26,True,r)
        for j in range(nrot):
            xx=228+55*j+27.5*(4-nrot)
            for k in reversed(range(xscale)):
                v.rect(xx+3*k-1,y-46-4*k,45,45,v.white,b,1.9)
            v.photo('long',xx,y-45,43,angle=j*90)
        v.t(338,y+38,('ALL × R4' if i<2 else ('ALL × {0°, 90°}' if i==2 else '800 × R4')),25.5,True,d)
        for x,c,mask in [(568,b,False),(765,t,True)]:
            for j in range(2 if pair else 1):
                u=x-40+(2*j-1)*45*pair
                encoder(v,u,y-15,82,77,c,mask)
            v.t(x,y+49,('M₁ + M₂' if mask else 'D₁ + D₂') if pair else ('M₁' if mask else 'D₁'),26,True,c)
        p=v.hull('ship',959,y-62,90)
        v.poly(p,v.tint(t,.25),t,2.5)
        if i<2:
            a,b0,w,h=v.bbox(p)
            v.line([(a-8,b0-7),(a+w+8,b0+h+7)],t,3,'6 6')
            for u,z in [(a-8,b0-7),(a+w+8,b0+h+7)]:v.circle(u,z,5,t)
        else:v.rect(*v.bbox(p),'none',r,2.1)
        v.t(1004,y+49,'adapt_diagonal' if i<2 else 'plain',25.6,True,d)
    v.line([(28,861),(1134,861)],v.light,2.1)
    v.t(31,912,'dual2 is exclusive to balance    ·    main detector calls per model',26,True,r,'start')
    v.t(1126,912,'16 / 16 / 8 / 4',27,True,b,'end')
    v.group('shared-rules')
    v.section(1202,47,'(b)  Common fusion rule',g)
    v.t(1488,117,"Internal route   /   extra",28,True,r)
    v.photo('scene',1409,161,158)
    v.line([(1488,322),(1488,350)],d,3);v.circle(1488,350,6.5,d)
    for j,c in [(0,b),(1,g)]:
        x=1318+329*j
        v.arrow([(1488,350),(x,350),(x,390)],c)
        v.t(x,419,'Chosen recipe' if not j else 'OLD + LOW',27.5,True,c)
        if j:
            encoder(v,x-105,499,88,81,g);encoder(v,x+11,499,93,81,g,True)
            v.t(x,587,'Dᴸ   +   Mᴸ',27,True,g)
        else:
            for k in range(3):hull(v,'small',x-118+k*76,450,96,[v.rank,v.tint(v.rank,.79),v.tint(v.rank,.6)][k])
            v.t(x,587,'Main masks',26,True,v.rank)
        v.arrow([(x,616),(x,707),(1412 if not j else 1563,707)],c)
    hull(v,'long',1408,628,162,g,7)
    hull(v,'long',1408,628,162,v.rank,-7)
    v.t(1488,800,'level 1   ·   boost 0',27,True,v.merge)
    v.arrow([(1490,824),(1490,863)],d)
    rle(v,1441,871,99,73)
    v.t(1327,859,'shore off',26,True,r)
    v.t(1641,859,'complete off',26,True,r)
    v.t(1643,920,'COCO RLE',26,True,d)
