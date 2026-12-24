"""Shared collision-free print placement for the two immutable JSON graphs."""
from glyphs import *
def parameter_bar(g,n):
    l,t,r,b=box(n);y=t+69
    m=FACTS['models'];p=FACTS['totals']
    label(g,l+10,t+21,'(c)  exact parameter composition (not a result)',SM,True,'start')
    label(g,r-10,t+21,'50,830,736 (50.83 M)',LG,True,'end')
    a=l+13;end=r-15
    for v,role,s in [(m['D1'],'main_det','D₁  24,831,154'),(m['M1'],'main_mask','M₁  25,812,231'),(p['queries'],'query','Q₁₋₃  122,451'),(m['E'],'boundary','E  64,900')]:
        w=(end-l-13)*v/p['mono'];u=a+w*.5
        rect(g,a,y-21,w,48,STYLE[role] if w>5 else ('#694689' if role=='query' else '#28795B'),'none')
        if w>5:label(g,u,y+3,s)
        else:
            yy=t+(118 if role=='query' else 153)
            path(g,[(u,y+27),(u-(62 if role=='query' else 0),yy),(r-260,yy)])
            label(g,r-271,yy,s,SM,False,'end')
        a+=w
    rect(g,l+13,y-21,end-l-13,48,'none',INK)
    cut=l+13+(end-l-13)*m['D1']/p['mono']
    path(g,[(cut,y-21),(cut,y+27)])
def inset(g,n):
    if n['shape']=='bar':return parameter_bar(g,n)
    details(g,n)
def adjust(o,N):
    pair=o['figure']=='02'
    def n(key,x,y,w=0,h=0,primary=False,**kw):
        N[key].update(x=x,y=y,w=w,h=h,primary=primary,**kw)
    for a in N.values():a['pair']=pair
    n('hdr',423,29,820,45,True);n('count',1312,29,948,45,True)
    n('I',60,443,113,120,True)
    n('J0',128,443);n('views_m',200,289,102,88,False,display='16\nviews')
    n('D1',345,230 if pair else 289,125,100,True);n('vote1',466,230 if pair else 289,74,49)
    if pair:
        n('Jd',262,289);n('D2',345,348,125,100,True);n('vote2',466,348,74,49)
        n('boxmerge',551,289,96,76)
    n('B',643,289,46,64,True);n('J1',688,289);n('J2',688,186)
    n('Iq',775,81,40,32);n('crop_q',775,139,132,45)
    n('Q',950,139,169,69);n('mu_q',1086,139,50,50);n('p',1192,139,93,76,True)
    n('Im',775,215,40,32);n('crop_m',775,289,132,76,False,display='160² chip\n5 ch')
    n('M1',950,233 if pair else 289,120,86,True,drop2=True)
    if pair:n('Jm',863,289);n('M2',950,345,120,86,True,drop2=True)
    n('mu_m',1086,289,52,52);n('AVq',1192,289,112,78)
    n('J3',1278,289);n('crop_e',1278,416,142,73,display='128²\nwindow')
    n('Ie',1278,487,39,31)
    n('E',1423,416,100,78,True);n('Acal',1542,416,90,80,True)
    n('dec',1542,289,134,85,False,display='decode\nby L')
    n('rank',1701,289,106,65,True);n('base',1701,416,111,72)
    for row,y in [('old',604),('low',694)]:
        n('views_'+row,200,y,102,72)
        n('vote_'+row,466,y,74,53)
        n('filt_'+row,585,y,121,55)
        n('crop_'+row,775,y,130,50)
        n('dec_'+row,1116,y,164,55)
    n('IL1',775,544,40,31);n('IL2',775,754,40,31)
    n('DL',345,649,118,160,True,drop2=True);n('ML',950,649,111,160,True,drop2=True)
    n('cat',1301,649,140,80,False,display='old + low\nlist concat')
    n('merge',1456,649,126,90,False,display='mask\ndedup')
    if pair:n('offnote',1661,732,243,60,False,display='shore: off ·\ncomplete: off')
    else:n('shore',1612,649,135,80);n('rim',1608,745,126,67)
    n('out',1746,649,91,92,False,display='COCO\nRLE')
    for i,l,r in [('Z1',8,467),('Z2',476,802),('Z3',810,1216),('legend',1224,1792)]:
        n(i,(l+r)*.5,892,r-l,202)
    for g in o['groups']:
        g['bbox']={'band_main':[139,62,1789,505],'band_large':[139,519,1371,775],'band_fuse':[1381,519,1795,784],'zooms':[10,791,1790,993]}[g['id']]
        g['label_at']=[g['bbox'][0]+11,g['bbox'][1]+21]
    V={'e02':[(128,289)],'e03':[(128,604)],'e04':[(128,694)],'e05b':[(262,230)],'e05c':[(262,348)],'e07a':[(551,230)],'e07b':[(551,348)],'e11':[(688,139)],'e12':[(1542,186)],'e13':[(688,416)],'e20':[(1701,139)],'e21b':[(863,233)],'e21c':[(863,345)],'e22a':[(1086,233)],'e22b':[(1086,345)],'e47':[(1211,604),(1211,629)],'e48':[(1211,694),(1211,669)],'z1':[(345,791)],'z2':[(792,781),(950,781)],'e51':[],'e52':[(1746,745)]}
    for a,b,key,xx in [(33,34,'in',260),(35,36,'out',410),(43,44,'in',860),(45,46,'out',1014)]:
        for j,i in enumerate((a,b)):
            u,v=(604,623) if not j else (694,675)
            V[f'e{i}']=[(xx,u),(xx,v)] if key=='in' else [(xx,v),(xx,u)]
    L={'e12':(1373,186),'e13':(843,416),'e20':(1396,139),'e25':(1376,289),'e26':(1278,340),'e29':(1600,354),'e32':(1701,481),'e39':(678,575),'e40':(678,725),'e49':(1335,562)}
    for e in o['edges']:
        key=e['id']
        if key in V:e['via']=V[key]
        if key in L:e['label_at']=L[key]
        if key=='e51':e.update(from_port='S',to_port='N')
        if key=='e52':e.update(to_port='S')
        if key=='e32':e.update(via=[(1701,565),(1456,565)])
        if key=='e49':e['label_at']=[1305,715]
    for id in ('DL','ML','D1','D2','M1','M2'):
        if id in N:N[id].pop('repeat',None)
def notes(g,k):
    a=el(g,'g',id='group-annotations')
    def txt(x,y,t):label(a,x,y,t)
    def repeat(x,y,w,s):
        path(a,[(x-w/2,y+9),(x-w/2,y),(x+w/2,y),(x+w/2,y+9)],dash='8 6')
        label(a,x,y-18,s)
    txt(364,117,'800·1024·1280·640 × 0/90/180/270°')
    txt(579,395 if k=='02' else 349,'N×5, N≤100')
    txt(447 if k=='01' else 560,393 if k=='01' else 435,'cross-view' if k=='01' else 'IoU≥0.53')
    txt(54,535,'gray')
    txt(62,567,'schematic')
    txt(962,84,'3 × 40.8 K')
    txt(1388,83,'3 ch · geom · ≤6 nbrs')
    txt(1195,215,'N×2×160²')
    txt(1180,358,'N×11')
    txt(1540,477,'N×2×128²')
    txt(1157,464,'+3 proj.')
    txt(1429,221,'masks · U · s₀')
    txt(1667,83,'Mask NMS · alts')
    txt(1668,111,'7-term calib.')
    if k=='02':txt(535,156,'each ↻×16 views')
    if k=='02':
        repeat(345,163,125,'↻')
        repeat(345,442,125,'↻')
    else:repeat(345,213,125,'↻×16')
    for y in ([233,345] if k=='02' else [289]):
        path(a,[(898,y-15),(898,y-22),(914,y-22)],dash='5 4')
        path(a,[(1003,y-15),(1003,y-22),(985,y-22)],dash='5 4')
        txt(909,y,'↻')
    txt(947,446,'each ↻×4 rot · own weights' if k=='02' else '↻×4 rot')
    txt(949,477,'25.81 M')
    txt(272,754,'24.83 M')
    txt(1044,754,'25.81 M')
    for x,s in [(345,'↻ 2×8'),(950,'↻ 2×4')]:repeat(x,688,96,s)
    txt(1015,545,'A>0.50 alt · U≥0.12')
    txt(553,754,'L≥110, area≥5500, top 16')
    txt(62,606,'384·512')
    txt(62,634,'×4 rot')
    txt(62,696,'256·320')
    txt(62,724,'×4 rot')
    if k=='01':
        txt(1578,588,'score only')
        txt(1734,769,'mask only')
        txt(1457,752,'IoU>0.60')
    else:txt(1457,752,'IoU>0.60')
    txt(1457,715,'cross-branch,')
    txt(1718,584,'≤100 / image')
def details(g,n):
    l,t,r,b=box(n);x=n['x'];s=n['id'];pair=n['pair']
    rect(g,l,t,r-l,b-t,WHITE,BAND)
    label(g,l+12,t+21,n['label'],SM,True,'start')
    if s=='Z1':
        for i in range(4):
            y=t+62+i*35
            poly(g,[(l+16,y-15),(l+64,y-15),(l+57,y+15),(l+9,y+15)],STYLE['main_det'])
            label(g,l+36,y,'Z'+'₁₂₃₄'[i])
            path(g,[(l+61,y),(l+103,y)])
            circ(g,l+73+i*6,y,4.4)
            rect(g,l+104,y-15,65,30,STYLE['main_det'])
            label(g,l+136,y,'1×1')
            path(g,[(l+169,y),(l+185,y),(l+185,t+106)])
        for j in range(4):
            a=l+73+j*6;v=t+62+j*35
            path(g,[(a,v),(a,t+194-j*4.7),(l+338-j*7,t+194-j*4.7),(l+338-j*7,t+170)])
        path(g,[(l+185,t+106),(l+198,t+106)])
        label(g,l+217,t+106,'ⓒ',LG)
        label(g,l+273,t+54,'1×1(T)')
        path(g,[(l+273,t+70),(l+273,t+88)])
        label(g,l+273,t+106,'⊕',LG)
        path(g,[(l+232,t+106),(l+256,t+106)])
        arrow(g,[(l+286,t+106),(l+304,t+106)],size=18.3)
        label(g,l+352,t+106,'softmax')
        label(g,l+436,t+106,'α')
        arrow(g,[(l+401,t+106),(l+424,t+106)],size=18.3)
        arrow(g,[(l+435,t+121),(l+435,t+142)],size=18.3)
        label(g,l+336,t+155,'Σ (0.8α+0.05)Z → F')
    if s=='Z2':
        sample_grid(g,l+83,t+119,130,'both')
        label(g,l+230,t+72,'σ(A): cells')
        label(g,l+233,t+147,'σ(V): vertices')
        circ(g,l+231,t+104,6,WHITE,INK)
        circ(g,l+231,t+178,6)
    if s=='Z3':
        poly(g,[(l+13,t+52),(l+44,t+65),(l+76,t+52),(l+76,t+97),(l+44,t+84),(l+13,t+97)],STYLE['large'])
        label(g,l+44,t+74,'Mᴸ')
        label(g,l+245,t+61,'↻ 2 groups × 4 rot = 8 calls')
        label(g,l+245,t+92,'25,812,231 counted once')
        path(g,[(l+8,t+94),(l+8,t+45),(l+81,t+45),(l+81,t+94)],dash='8 5')
        if pair:label(g,x,t+127,'2 mask nets: 2 × 25,812,231')
        else:label(g,x,t+127,'3 models:')
        cards(g,l+14,t+146,129,47,['Q₁','Q₂','Q₃'],STYLE['query'])
        label(g,l+279,t+169,'3 × 40,817 = 122,451')
    if s=='legend':
        label(g,l+118,t+21,'D: ScaleNet (R50: D₁, Dᴸ; R101: D₂)' if pair else 'D: ScaleNet (R50)',align='start')
        label(g,l+12,t+56,'M: DualGrid + Support(iso)',align='start')
        for i,s0 in enumerate(['tensor / instances','branch','zoom locator','same weights reused','probability mean','re-sampled from I','independent weights','list concat']):
            xx=l+(9 if i<4 else 290);yy=t+88+(i%4)*31
            if i==0:arrow(g,[(xx,yy),(xx+34,yy)])
            if i==1:circ(g,xx+15,yy,7)
            if i==2:path(g,[(xx,yy),(xx+34,yy)],dash='8 5')
            if i==3:label(g,xx+14,yy,'↻')
            if i==4:label(g,xx+14,yy,'μ')
            if i==5:rect(g,xx+3,yy-14,24,28,WHITE,INK,THIN,5);label(g,xx+15,yy,'I')
            if i==6:
                for j in range(3):rect(g,xx+j*5,yy-11+j*3,20,16,STYLE['query'])
            if i==7:rect(g,xx,yy-10,30,20);path(g,[(xx+5,yy-10),(xx+5,yy+10)])
            label(g,xx+(29 if i==3 else 41),yy,s0,align='start')
