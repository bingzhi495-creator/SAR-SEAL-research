"""Build the editable network atlas. Only published configuration and counts are read."""
from pathlib import Path
from html import escape
import math,json,re
D=Path(__file__).resolve().parent
P=D.parent/'sar_priority_20261224'/'results'
E=D.parent/'sar_efficiency_20261223'/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
cfg=read(P/'followup.json')['runs']
plan=read(E/'plan.json')['models']
params={k:sum(r['parameters'].values()) for k,r in plan.items()}
wide=sum(plan['mono']['parameters'][k] for k in ('detector','masks'))
def M(n):return f'{n/1e6:.2f} M'
def count(key):return params[cfg[key]['arm']]+wide
for f in ['speed','extra_speed']:
    for k,v in read(P/(f+'.json'))['results'].items():assert count(k)==v['params']
S=D/'svg'
S.mkdir(exist_ok=True)
B='#145E89';T='#13644F';O='#AF5015';V='#774897';I='#14212C';G='#344351';L='#CDDCE5';W='#FFFFFF'
palette={B:('#DDF1FA','#529ACA'),T:('#DCF4E5','#53A784'),O:('#FFE3C8','#D88A48'),V:('#EDE4F4','#986FB3'),I:('#ECEFEB','#869690'),G:('#F3F6F9','#BBCEDA')}
N=16
titles=[]
def add(s):out.append(s)
def group(name):add(f'<g id="g{len(out)}" inkscape:label="{escape(name)}">')
def end():add('</g>')
def rect(x,y,w,h,fill=W,stroke='none',sw=1.6,r=8,dash=''):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}" stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash or "none"}"/>')
def txt(x,y,s,size=21,color=I,bold=0,a='middle',maxw=0):
    content=escape(str(s))
    def exp(t):
        return f'<tspan dy="-6" font-size="{size*.8:g}">{t.group(1)}</tspan><tspan dy="6">{t.group(2)}</tspan>'
    content=re.sub(r'\^([0-9]+\.[0-9]+)(.)',exp,content)
    add(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{700 if bold else 400}" font-size="{size}" text-anchor="{a}" data-w="{maxw}">{content}</text>')
def left(x,y,s,size=21,c=I,b=0,w=0):txt(x,y,s,size,c,b,'start',w)
def right(x,y,s,size=21,c=I,b=0,w=0):txt(x,y,s,size,c,b,'end',w)
def dot(x,y,c=G,r=4.5):add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def path(pts,c=G,sw=2.6,dash='',arrow=False):
    a,b=pts[-2:];p=list(pts)
    if arrow:
        t=math.atan2(b[1]-a[1],b[0]-a[0]);u,v=math.cos(t),math.sin(t)
        p[-1]=(b[0]-u*7,b[1]-v*7)
    line=' '.join(f'{x:g},{y:g}' for x,y in p)
    add(f'<polyline points="{line}" stroke="{c}" stroke-width="{sw}" stroke-linejoin="round" fill="none" stroke-dasharray="{dash or "none"}"/>')
    if arrow:
        x,y=b
        add(f'<path d="M{x:g} {y:g} l{-11*u+5.5*v:g} {-11*v-5.5*u:g} l{-11*v:g} {11*u:g} Z" fill="{c}"/>')
def arr(*points,c=G,dash=''):path(points,c,2.6,dash,True)
def ln(x,y,X,Y,c=L,sw=1.5):path([(x,y),(X,Y)],c,sw)
def op(x,y,s,c=G,r=19):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="{c}" stroke-width="2.5"/>')
    txt(x,y+7,s,22,c,1)
def row(x1,x2,y,c=G):arr((x1,y),(x2,y),c=c)
def col(x,y1,y2,c=G):arr((x,y1),(x,y2),c=c)
def box(x,y,w,h,title,*notes,c=B,solid=False,fs=22,ns=18,white=False,dash=False):
    group(title)
    bg,border=palette[c]
    rect(x,y,w,h,bg if solid else W if white else bg,I if solid else border,2.2 if solid else 1.8,2,'8 5' if dash else '')
    gap=ns+8
    ty=y+h/2-len(notes)*gap/2+fs*.35
    txt(x+w/2,ty,title,fs,I,1,maxw=w-14)
    for i,s in enumerate(notes):txt(x+w/2,ty+(i+1)*gap,s,ns,I,maxw=w-14)
    end()
def lab(x,y,label,c=I,size=20):
    if label[0] in 'ABCD' and label[1]==' ':
        left(x,y,'('+label[0].lower()+')',size,'#A12C29',1);left(x+43,y,label[1:].strip(),size,I,1)
    else:left(x+2,y,label,size,c,1)
def band(x,y,w,h,c=G):
    rect(x,y,w,h,palette[c][0],r=10)
def stack(x,y,w,h,c=B,n=4):
    slab(x,y,w,h,"",c,4+n*2)
def ship(x,y,w,h,c=I,angle=-27):
    add(f'<path transform="translate({x} {y}) rotate({angle}) scale({w/100} {h/30})" d="M-50 -12 L-40 -15 H27 Q41 -13 50 0 Q41 13 27 15 H-40 L-50 12Z" fill="{c}"/>')
def scene(x,y,s,seg=False):
    group('掩膜示意' if seg else '灰度输入示意')
    rect(x,y,s,s,'#F4F8FB' if seg else '#30465B',L,1.4,5)
    for i in range(1,6):
        c='#DAE7EF' if seg else '#415A6F'
        ln(x,y+s*i/6,x+s,y+s*i/6,c,1);ln(x+s*i/6,y,x+s*i/6,y+s,c,1)
    for i,(u,v,z,ang,c) in enumerate([(.31,.29,.28,-42,B),(.68,.69,.52,-58,O),(.26,.69,.21,19,T)]):
        ship(x+u*s,y+v*s,z*s,z*s*.27,c if seg else '#F2F7FA',ang)
        if not seg:ship(x+u*s,y+v*s,z*s*.55,z*s*.12,'#9EADBD',ang)
    end()
def start(slug,title,section,sub,ref,c=B):
    global out,idx,filename
    idx=len(titles)+1;filename=f'{idx:02}_{slug}'
    out=[f'<svg width="1600" height="900" viewBox="0 0 1600 900" xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>{escape(title)}</title><desc>{escape(sub)}</desc>']
    titles.append(dict(file=filename,title=title,note=sub,src=ref))
    rect(0,0,1600,900,r=0)
    group('图题与图注')
    left(48,72,title,37,I,1,1150)
    right(1552,67,section,20,c,1,310)
    left(50,116,sub,22,G,0,1500)
    ln(48,142,1552,142)
    ln(48,842,1552,842)
    left(48,875,'SAR   /   舰船实例分割',17,I,1)
    left(278,875,ref,17,G,0,1110)
    right(1552,875,f'{idx:02}   /   {N}',18,c,1)
    end()
def finish():
    body=out[out.index('</g>')+1:]
    paper=D/'paper_svg'
    paper.mkdir(exist_ok=True)
    root=out[0].replace('width="1600" height="900" viewBox="0 0 1600 900"', 'width="1536" height="688" viewBox="32 148 1536 688"')
    (paper/(filename+'.svg')).write_text('\n'.join([root,*body,'</svg>']),encoding='utf-8')
    add('</svg>');(S/(filename+'.svg')).write_text('\n'.join(out),encoding='utf-8')
def chain(xs,y,c=G):
    for x,X in xs:row(x,X,y,c)

def poly(points,fill,edge=I,sw=2):
    s=' '.join(f'{x:g},{y:g}' for x,y in points)
    add(f'<polygon points="{s}" stroke="{edge}" stroke-width="{sw}" fill="{fill}" stroke-linejoin="round"/>')
def panel(x,y,w,h,c=G,dashed=False):
    rect(x,y,w,h,('#FCFDFD' if dashed else {B:'#EFF8FD',T:'#EFF8F3',V:'#F5F1FA',O:'#FFF5E9',G:'#F5F6F6',I:'#F1F4F7'}[c]),palette[c][1],1.8,13,'10 7' if dashed else '')
def bar(x,y,w,h,s,c=I,fs=19,bold=0):
    rect(x,y,w,h,palette[c][0],I,1.7,1)
    txt(x+w/2,y+h/2+fs*.34,s,fs,I,bold,maxw=w-8)
def slab(x,y,w,h,s='',c=B,d=8,fs=19):
    a=x-w/2;b=y-h/2
    colr=palette[c]
    poly([(a,b),(a+d,b-d),(a+w+d,b-d),(a+w,b)],W,colr[1])
    poly([(a+w,b),(a+w+d,b-d),(a+w+d,b+h-d),(a+w,b+h)],colr[1],colr[1])
    rect(a,b,w,h,colr[0],colr[1],2,0)
    if s:txt(x,y+fs*.35,s,fs,I,1,maxw=w-4)
def plate(x,y,w,s='',c=B,fs=18):
    z=w*.22;h=w*.32;d=7
    a=x-w/2-z/2;b=y+h/2
    bg,e=palette[c]
    poly([(a,b),(a+w,b),(a+w,b+d),(a,b+d)],W,e)
    poly([(a+w,b),(a+w+z,b-h),(a+w+z,b+d-h),(a+w,b+d)],e,e)
    poly([(a,b),(a+z,b-h),(a+z+w,b-h),(a+w,b)],bg,e)
    if s:txt(x,y+fs*.35,s,fs,I,1)
def funnel(x,y,w,h,s,c=B):
    poly([(x,y),(x+w,y+h*.20),(x+w,y+h*.80),(x,y+h)],palette[c][0],I,1.8)
    txt(x+w*.48,y+h/2+7,s,20,I,1)
def rule(x,y,X,Y,c=V):path([(x,y),(X,Y)],c,1.8,'8 6')
def mark(x,y,s):
    txt(x,y,s,21,'#A12C29',1)
def overview(name):
    paired=name=='extra'
    r=cfg[name];a=r['arm']
    assert r['route']=='extra' and (a=='pair')==paired and bool(r['shore'])==bool(r['complete'])== (not paired)
    start(name,('精度版  extra' if paired else '速度版  speed')+'    /    '+M(count(name)),'HRSID     /     整体网络',
          ('主路融合两套检测器和两套掩膜网络。大船候选合入后直接输出，联合抑制和轮廓补全均关闭。' if paired else '主路使用一套检测器和一套掩膜网络。独立大船分支保留四档整图尺度，融合后依次调整分数与轮廓。'),
          'infer.py   /   predictor.py   /   network.py   /   views.py   /   route.py     ·     舰船与特征块均为示意')
    panel(185,158,1156,379,G,True)
    mark(214,187,'(a)')
    left(243,187,f'{name}    ·    主路  {a}   /   {M(params[a])}',22,I,1)
    right(1203,187,'整图边长  800 / 1024 / 1280 / 640    ×    4 个旋转角',19,I)
    scene(48,281,107)
    txt(101,251,'灰度图',21,I,1);txt(101,421,'800 × 800',19,I)
    path([(155,335),(170,335)],I);dot(170,335,I)
    arr((170,335),(170,276),(208,276),c=I)
    arr((170,335),(170,460),(212,460),c=O)
    if paired:
        for j,(s,yy) in enumerate([('R50',240),('R101',312)]):
            funnel(230,yy-31,99,62,s)
            arr((208,276),(216,276),(216,yy),(230,yy),c=I)
            row(329,354,yy,I)
            bar(354,yy-18,106,36,'多视图投票',B,17)
            arr((460,yy),(478,yy),(478,276),(501,276),c=B)
    else:
        funnel(208,227,120,98,'R50')
        row(328,354,276,I)
        bar(354,251,113,50,'多视图投票',B,18)
        row(467,501,276,I)
        txt(269,351,'d_base_8201',18,G)
    txt(387,211,'ScaleNet',18,I,1)
    bar(501,246,99,60,'框合并' if paired else '框筛选',I,19,1)
    txt(550,337,'N × 5',19,G)
    path([(600,276),(622,276)],I);dot(622,276,I)
    arr((622,276),(622,234),(651,234),c=V)
    bar(651,212,232,44,'CandidateQuery × 3',V,20,1)
    arr((883,234),(1100,234),(1100,258),c=V)
    txt(985,224,'查询概率 p',18,V,1)
    arr((622,276),(622,321),(644 if paired else 651,321),c=T)
    if paired:
        bar(651,279,139,35,'iso  8113',T,18,1);bar(651,329,139,35,'iso  8112',T,18,1)
        path([(644,321),(644,296),(651,296)],T,2)
        path([(644,321),(644,346),(651,346)],T,2)
        arr((790,296),(806,296),(806,321),(823,321),c=T)
        arr((790,346),(806,346),(806,321),(823,321),c=T)
        op(841,321,'μ',T,18)
        row(859,897,321,T)
    else:
        bar(651,296,183,50,'Support · iso 8113',T,18,1)
        row(834,897,321,T)
    bar(897,299,125,44,'Boundary',T,18,1)
    row(1022,1052,321,I)
    arr((877,321),(877,274),(1052,274),c=T)
    txt(965,264,'双场与质量',17,T)
    dot(877,321,T)
    bar(1052,258,147,53,'解码与评分',I,20,1)
    bar(1052,311,147,41,'去重、校准',I,18)
    arr((1199,305),(1231,305),(1231,355),(1252,355),c=I)
    ln(201,379,1210,379)
    left(212,411,'独立大船分支    /    '+M(wide),21,O,1)
    right(1198,411,'每组独立提框，跨组复用大船权重',18,O)
    for j,s in enumerate(['384 / 512','256 / 320']):
        bar(227,423+43*j,140,35,s+'   × 4',O,18)
        yy=440+43*j
        path([(212,460),(212,yy),(227,yy)],O,2)
        arr((367,yy),(386,yy),(386,460),(409,460),c=O)
    funnel(409,419,128,82,'wide · R50',O)
    row(537,568,460,O)
    bar(568,434,151,52,'每组 ≤ 16 框',O,19,1)
    row(719,746,460,O)
    bar(746,434,176,52,'longmask · iso',O,19,1)
    row(922,960,460,O)
    bar(960,434,239,52,'面积场解码与大船评分',O,19,1)
    arr((1199,460),(1231,460),(1231,404),(1252,404),c=O)
    rect(1252,316,67,122,'#F8DCD6','#B65D55',2,3)
    for j,t in enumerate(['跨路','融合']):txt(1285,371+j*28,t,21,I,1)
    if paired:arr((1319,377),(1367,377),(1367,335),(1402,335),c=I)
    else:
        row(1319,1349,377,I)
        arr((1371,353),(1371,335),(1402,335),c=I)
    scene(1402,281,108,True)
    txt(1456,248,'原图实例',21,I,1);txt(1456,426,'≤ 100 条 RLE',19,I)
    if not paired:
        bar(1349,353,44,47,'P',V,20,1)
        txt(1456,463,'P  启用后处理',18,V,1)
    else:txt(1456,463,'直接输出',18,I,1)
    # Detail insets keep the diagram and its operator legend independently editable.
    rule(408,505,368,565,O);rule(537,505,674,565,O)
    panel(48,565,652,256,B)
    mark(81,598,'(b)');left(114,598,'ScaleNet 的尺度融合',21,I,1)
    for i in range(4):plate(159,646+43*i,58+16*i,f'C{5-i}',B,17)
    for i in range(4):row(194+10*i,274,646+43*i,I)
    for i in range(4):bar(274,630+i*43,124,32,'投影与对齐',B,17)
    for i in range(4):
        yy=646+i*43
        arr((398,yy),(438,yy),(438,738),(474,738),c=V)
    bar(474,716,95,44,'加权和',V,18,1)
    bar(484,629,171,42,'纹理特征 T',T,18,1)
    col(520,671,716,T)
    row(569,604,738,I);op(625,738,'C',I)
    col(625,671,719,T)
    col(625,758,773,I);txt(577,799,'144 通道 → 96',19,I,1)
    panel(718,565,508,256,T)
    mark(752,598,'(c)');left(785,598,'主路的框提示分割',21,I,1)
    slab(794,675,85,60,'5 通道',T,8,18)
    row(845,877,675,I)
    bar(877,648,150,54,'双网格 + 残差',T,18,1)
    arr((1027,675),(1047,675),(1047,651),(1069,651),c=T)
    arr((1047,675),(1047,716),(1069,716),c=T)
    slab(1129,651,120,42,'2 × 160²',T,6,18)
    slab(1129,716,120,42,'质量 11 维',T,6,18)
    left(745,760,'按原图框采样，四旋转对齐后平均概率。',18,I)
    left(745,793,'单个 Boundary 校正 128² 窗口，保留原场。',18,I)
    panel(1244,565,308,256,G)
    left(1265,599,'图例与输出路径',20,I,1)
    op(1282,636,'C',I,15);left(1310,642,'通道拼接',18,I)
    row(1264,1300,678,O);left(1310,684,'大船权重独立',18,I)
    row(1264,1300,720,V);left(1310,726,'查询或尺度信息',18,I)
    left(1265,766,('μ   两头概率均值' if paired else 'P   联合抑制 → 轮廓补全'),18,I)
    left(1265,798,('无联合抑制和补全' if paired else '主路与大船掩膜共同输入 P'),17,I)
    finish()
overview('speed');overview('extra')

start('base','基础模型    /    '+M(params['mono']),'主路   /   数据集边界',
      '一个检测器提供候选框。查询器估计候选可信度，分割头与边界头从灰度图提取掩膜，两个结果在实例评分时汇合。',
      'network.py   /   deploy.py   /   deployment.py · Domain   /   ssdd.py   /   transfer.py     ·     图标为示意')
lab(48,185,'A    单主路的四类可学习模块',B,23)
right(1552,185,'默认省略批次维度    ·    n² 表示 n × n',19,G)
scene(50,300,122)
txt(111,461,'灰度图',21,I,1)
row(172,216,361)
d=plan['mono']['parameters']
box(216,286,196,150,'ScaleNet','R50',f"{d['detector']:,}",c=B,solid=True,fs=24)
row(412,456,361,B)
box(456,306,155,110,'原图框','N × 5',c=I)
path([(611,361),(644,361)],I);dot(644,361,I)
arr((644,361),(644,266),(680,266),c=B)
arr((644,361),(644,446),(680,446),c=T)
box(680,216,442,100,'CandidateQuery  × 3',f"3 × {d['query']//3:,}  =  {d['query']:,}     ·     输出 N 个概率",c=B)
box(680,384,212,124,'Support · iso','R50 + 双网格',f"{d['masks']:,}",c=T)
row(892,930,446,T)
arr((910,446),(910,367),(1140,367),(1140,360),(1180,360),c=T)
dot(910,446,T)
box(930,384,192,124,'Boundary','原生像素网格',f"{d['edge']:,}",c=T)
arr((1122,266),(1150,266),(1150,318),(1180,318),c=B)
arr((1122,446),(1150,446),(1150,399),(1180,399),c=T)
box(1180,268,188,186,'主路组装','场融合与阈值','候选评分','去重与备选','按配方校准',c=I)
row(1368,1428,361)
scene(1428,300,122,True)
txt(1489,461,'实例 RLE',20,I,1)
txt(894,352,'按框重新采样灰度图，保留原场与质量分数',18,G)
ln(48,557,1552,557)
lab(48,605,'B    HRSID  ·  架构基础与主路权重',B,22)
lab(826,605,'C    PSeg-SSDD  ·  本域训练的单路模型',T,22)
for xx,tt,nn,c in [(48,'mono','四尺度 × 四旋转',B),(407,'native 配方','800 × 四旋转',B),(826,'weak 检测器','本域训练 2,200 步',T),(1190,'base 分割头','本域训练 1,800 步',T)]:
    box(xx,639,328 if xx<800 else 360 if xx==1190 else 338,89,tt,nn,c=c)
for x,y,t in [(48,771,'单主路可独立执行。speed 在 mono 上增加大船分支。'),(48,805,'priority 的 native 也带大船分支，合计 101.47 M。'),(826,771,'由 HRSID 初始化，沿用查询器和边界头，原尺度居中补齐。'),(826,805,'选定 weak_base，映射回原图。未接入 HRSID 大船分支。')]:
    left(x,y,t,20,I,0,724)
finish()
start('recipes','参数构成与推理配置','HRSID    /    七档对照',
      '参数量按实际加载的网络累加。同一组权重重复执行多尺度、旋转或规则后处理时，参数量保持不变。',
      'results/plan.json · models   /   results/followup.json · runs   /   results/speed.json   /   results/extra_speed.json')
lab(48,184,'A    权重构成',I,22)
parts=[('基础主路',params['mono'],B),('增配 R101 和第二个掩膜头',params['pair']-params['mono'],T),('独立大船分支',wide,O)]
for i,(name,val,c) in enumerate(parts):
    x=[48,520,1110][i];box(x,207,[440,558,442][i],92,name,f'{val:,}     /     {M(val)}',c=c,solid=True)
for x,s in [(268,'d_base + 8113 + 3 个查询器 + 1 个边界头'),(800,'deep8201  43,823,282   +   8112  25,812,231'),(1331,'wide  24,831,154   +   longmask  25,812,231')]:
    txt(x,329,s,18,G)
lab(48,386,'B    各配置实际启用的路径',I,22)
right(1552,386,'四尺度 = 800 / 1024 / 1280 / 640      OLD = 384 / 512      LOW = 256 / 320',19,G)
cols=[125,294,495,738,977,1186,1419]
rect(48,408,1504,49,I,r=4)
for x,s in zip(cols,['配置','主路参数','检测边长','主路几何解码','大船输入','分数调整','轮廓补全 / 总参数']):
    txt(x,440,s,19,W,1)
for i,k in enumerate(['speed','native','extra','full','ref','overlap','filtered']):
    a=cfg[k];m=plan[a['arm']];pair=m['arm']=='pair';y=457+45*i
    hi=k in ['speed','extra'];co=T if pair else B
    if hi or i%2==0:rect(48,y,1504,45,palette[co][0] if hi else '#F5F8FA',r=0)
    if hi:rect(48,y,6,45,co,r=0)
    for j,(x,s) in enumerate(zip(cols,[k,m['arm']+'  '+M(params[a['arm']]).split()[0], '四尺度' if m['profile']=='all' else '仅 800',m['geometry'],'OLD + LOW' if a['route']=='extra' else '仅 OLD',a['shore'] or '关闭',('开启' if a['complete'] else '关闭')+'   /   '+M(count(k))])):
        txt(x,y+30,s,20 if j==0 else 19,co if j==0 else I,j==0 or hi)
    ln(48,y+45,1552,y+45)
left(48,814,'主路参数单位为 M。每个检测边长均做四旋转。补全开启时使用 large_rim。所有档位都对主路结果做七项尺寸校准。',19,G)
finish()


start('scalenet','ScaleNet    /    四尺度特征与纹理门控','检测器    /    编码与融合',
      '以 800 × 800 单通道输入为例。各级特征对齐至步长 4，逐像素计算四个权重。不同输入边长 S 使用同一套层。',
      'scale_net.py · ScaleNet.forward   /   det_cnn.py · conv, Mix   /   scale101.py · build')
lab(48,185,'A    灰度复制为三通道，分别标准化',B,21)
right(1552,185,'ResNet-50 的残差块数为 3 / 4 / 6 / 3，ResNet-101 为 3 / 4 / 23 / 3',19,G)
box(48,243,138,100,'输入 x','1 × 800²',solid=True)
row(186,235,293,B)
box(235,233,200,120,'Stem','7×7 / 2，BN，ReLU','最大池化 / 2')
centers=[562,797,1032,1267]
for i,(x,f,s) in enumerate(zip(centers,[256,512,1024,2048],[200,100,50,25])):
    stack(x,276,82-i*12,82-i*12,B,i+2)
    txt(x,366,f'C{i+2}   {f} × {s}²',20,I,1)
    col(x,383,414,B)
    box(x-90,414,180,84,'1×1 → 3×3',('保持 200²' if not i else '双线性 ×'+str(2**i)),c=B,fs=20)
    col(x,498,546,B)
    txt(x+17,515,'Z'+str(i+2),16,B,1,'start')
    bar(x-73,546,146,38,'1×1 → 1',B,19)
    col(x,584,610,B)
for x,X in [(435,520),(615,762),(845,1003),(1076,1244)]:row(x,X,277,B)
right(1552,269,'通道 × 空间',18,G);right(1552,302,'各级独立投影',18,G)
right(1552,450,'统一为',19,G);right(1552,481,'96 × 200²',21,B,1)
col(117,343,419,T)
box(48,419,362,103,'六通道纹理','x，L，L−a，L−b，亮度，|a−b|','L = ln(1 + 8x)',c=T)
col(229,522,556,T)
box(48,556,362,122,'纹理分支   T  ·  48 × 200²','3×3 / 2 → 32，3×3 → 32','3×3 / 2 → 48，Mix',c=T,solid=True)
bar(489,610,851,41,'拼接四个尺度的响应  →  4 × 200²',B,19,1)
arr((410,627),(444,627),(444,682),(669,682),c=T)
bar(470,663,164,38,'1×1 → 4',T,18)
op(689,682,'+',I);col(689,651,663,B)
row(709,762,682,I);bar(762,663,311,38,'α = softmax（沿尺度维）',V,19,1)
col(917,701,724,V)
bar(735,724,364,48,'Σⱼ (0.8 αⱼ + 0.05) Zⱼ  →  96 通道',V,19,1)
arr((1340,521),(1410,521),(1410,666),(1123,666),(1123,712),(1078,712),(1078,724),c=B)
path([(562,521),(1340,521)],B,1.8)
for x in centers:dot(x,521,B,4)
txt(1426,602,'Z₂ … Z₅',18,B,1,'start')
arr((229,678),(229,748),(611,748),c=T)
op(631,748,'C',I);row(735,651,748,V)
arr((631,767),(631,785),(1160,785),(1160,748),(1201,748),c=I)
box(1201,702,351,82,'144 → 112 → Mix → 96','融合特征  Y  ·  96 × 200²',c=B,solid=True,fs=20)
left(48,820,'a / b 是 L 的 1×9 / 9×1 均值，亮度为 Avg₃[σ(2(L−1))]。Mix 先减半通道，再经 3×3 和 1×1 恢复通道，BN、Shuffle₂ 后残差相加并用 SiLU。',19,G,0,1504)
finish()

start('detection','前景回接、检测头与多视图框投票','检测器    /    预测与解码',
      '检测器只在步长 4 的网格输出中心和回归量。前景分支同时为检测提供特征，并在训练时接受独立监督。',
      'scale_net.py · fill, align   /   fast_detector.py · _lattice, boxes_for   /   det_cnn_predict.py · _invert, fuse   /   assemble.py · merge')
lab(48,186,'A    检测头    ·    以 S = 800 为例',B,22)
box(48,246,169,107,'融合特征 Y','96 × 200²',solid=True)
row(217,274,299,B)
box(274,246,200,107,'fill','3×3 → 64','1×1 → 4',c=T)
row(474,519,299,T)
box(519,246,169,107,'前景 F','4 × 200²',c=T)
row(688,729,299,T)
box(729,256,102,86,'σ(F)',c=T)
row(831,875,299,T);op(895,299,'C',B)
arr((131,246),(131,212),(895,212),(895,280),c=B)
txt(475,205,'Y 直接跳连',18,B,1)
row(914,958,299,B)
box(958,246,245,107,'align   ·   100 通道','3×3 → 96 → 3×3 → 80',c=B,fs=21)
path([(1203,299),(1241,299)],B);dot(1241,299,B)
for y,s,n in [(242,'centers   2 × 200²','中心 o，质量 q'),(356,'bounds   4 × 200²','偏移 δ，宽高对数 t')]:
    arr((1241,299),(1241,y),(1281,y),c=B)
    box(1281,y-45,271,90,s,n,c=B,fs=21)
arr((605,353),(605,408),(646,408),c=V,dash='7 5')
box(646,375,408,66,'PixelShuffle ×2  →  1 × 400²','训练监督，推理忽略此返回值',c=V,fs=19,ns=17,dash=True)
left(48,399,'C 表示按通道拼接。两个输出头均先用',18,G)
left(48,426,'3×3 得 64 通道，再用 1×1 输出。',18,G)
ln(48,467,1552,467)
lab(48,507,'B    从旋转视图还原到原图坐标',I,22)
for x,w,label,notes in [
    (48,263,'单视图峰值',['o 的 3×3 局部极大值','按 σ(2o) σ(q)','取前 192 个位置']),
    (348,279,'3×3 邻域投票',['中心 = 4 (格点 + 0.5 + δ)','宽高 = 28 exp(裁剪后的 t)','邻框 IoU ≥ 0.45']),
    (666,258,'原图还原',['分数 ≥ 0.005','逆缩放和逆旋转','框 NMS 0.52，≤ 100']),
    (963,272,'同检测器跨视图',['框 NMS 0.48 定锚','每视图每簇至多一票','按分数的 1.5 次方加权']),
    (1274,278,'汇总候选框',['右下角 +1，截到 800','分数 ≥ 0.02','N × 5，N ≤ 100'])]:
    box(x,539,w,159,label,*notes,c=I if x!=1274 else B,fs=22,solid=x==1274)
chain([(311,348),(627,666),(924,963),(1235,1274)],619)
band(48,724,1504,93)
left(69,759,'局部坐标权重',19,B,1)
left(233,759,'σ(o)³ σ(q)² IoU²，归一化后求坐标均值。宽高对数 t 截至 [−3, 3.5]，局部投票保留中心峰值分数。',19,I)
left(69,794,'pair 额外合框',19,B,1)
left(233,794,'按 IoU ≥ 0.53 聚类，每个检测器每簇最多一票。坐标按分数加权，得分为 0.8 × 均值 + 0.2 × 峰值，再筛至 0.02。',19,I)
finish()

start('query','CandidateQuery    /    局部图像与邻框注意力','主路    /    候选评分',
      '每个候选框产生一个查询向量。三个独立模型分别计算概率后取均值，结果 p 仅参与主掩膜评分，不裁减分割输入。',
      'query_data.py · features   /   query_net.py · CandidateQuery("11"), infer   /   network.py · extract')
lab(48,187,'A    从原图采样 2.8w × 2.8h 区域',B,22)
rect(48,224,160,160,'#EBF3F9',L)
rect(54,230,148,148,'#9DC8E5',B,1,2)
rect(85,261,86,86,'#EBF3F9',B,1,1)
rect(100,276,56,56,'none',I,1.8,0,'5 3');ship(128,304,58,14,B,-52)
txt(128,415,'方环背景示意',18,G)
row(208,244,304,B)
box(244,234,236,140,'3 × 32²','x，L = ln(1+8x)','(L−μ) / √(方差 + 0.04)','μ 和方差取自方环',c=B)
row(480,521,304,B)
for i,(ch,size) in enumerate(zip([16,24,32,40],[16,8,4,2])):
    x=572+109*i;stack(x,287,61-10*i,61-10*i,B,2+i)
    txt(x,366,f'{ch} × {size}²',18,I,1)
    if i<3:row(x+39,x+71,287,B)
txt(738,223,'4 层 3×3 / 2 + GN₄ + SiLU',20,B,1)
txt(738,407,'展平为 160 维，再拼接几何向量 g',19,G)
row(923,956,304,B);op(956,304,'C',I,15);row(971,983,304,I)
box(983,234,221,140,'查询向量 Q','163 → 64','LayerNorm + SiLU',c=B,solid=True)
row(1204,1252,304,B)
box(1252,234,300,140,'查询与上下文拼接','64 + 32 → 48 → 1','SiLU 后线性输出，取 σ',c=I,fs=21)
ln(48,448,407,448)
lab(48,491,'B    邻框与自身组成 7 个位置',T,22)
box(48,527,264,145,'几何向量 g  ·  3 维','ln(w/28)，ln(h/28)','logit(检测分数) / 3',c=T)
box(353,527,269,145,'7 × 9','几何 3 + 关系 6','自身关系置零','最多 6 个有效邻框',c=T)
row(312,353,599,T)
row(622,665,599,T)
box(665,527,194,145,'记忆映射','9 → 32 → 48','拆为 K 和 V',c=T)
arr((859,599),(889,599),(889,538),(924,538),c=T)
arr((889,599),(889,660),(924,660),c=T)
box(924,497,167,82,'K   7 × 16',c=T)
box(924,619,167,82,'V   7 × 32',c=T)
arr((1092,374),(1092,437),(1204,437),(1204,484),c=B)
txt(1198,427,'线性 64 → 16',18,B,1)
row(1091,1140,538,T)
box(1140,484,192,108,'注意力','Q 投影与 K 点积','÷ 4，掩码 softmax',c=T,fs=21,ns=17)
arr((1091,660),(1300,660),(1300,610),(1461,610),(1461,592),c=T)
row(1332,1370,538,T)
box(1370,484,182,108,'上下文','加权求和 V','32 维',c=T,solid=True,fs=21)
col(1461,484,374,T)
arr((180,527),(180,507),(434,507),(434,435),(956,435),(956,320),c=T)

right(1552,649,'9101 / 9102 / 9103',20,I,1);right(1552,684,'三组概率均值 → p',20,B,1)
band(48,735,1504,84)
left(68,769,'方环范围为 0.76 ≤ r∞ ≤ 1.30。邻框按归一化中心距排序，距离须小于 4。无效位置在 softmax 前屏蔽，自身始终保留。',19,I)
left(68,801,'关系向量包含横纵中心偏移绝对值、相对宽度和相对高度的对数、框 IoU 和分数差，共 6 维。每个模型有 40,817 个参数。',19,I)
finish()


start('dualgrid','DualGrid    /    框提示编码与五级跳连','实例掩膜    /    编解码',
      '在原灰度图上按候选框中心截取方窗，边长为 0.93 × max(80, 1.75L + 8)。双线性采样至 160²，L 为原图框长边。',
      'crops.py · width, rect   /   fields.py · examples   /   phase.py · features, DualGrid, Merge, Axial   /   fast_masks.py · _rotated_batch',T)
panel(48,159,1504,400,G,True)
lab(68,191,'A    独立 ResNet-50 编码器与提示纹理分支',I,22)
right(1534,191,'上排向右编码，下排向左解码。竖线表示同尺寸跳连。',19,G)
slab(151,285,147,74,'5 × 160²',T,9,21)
row(234,286,285,I)
bar(286,250,147,70,'raw  24 × 160²',T,18,1)
arr((151,248),(151,219),(572,219),(572,257),c=B)
txt(370,214,'灰度 g → 标准化 → 7×7 / 2',17,B)
row(433,551,285,T);txt(493,270,'context',17,T,1)
op(572,285,'+',I)
txt(572,339,'64 × 80²',19,I,1)
xx=[360,572,790,1002,1214,1426]
for i,(x,s,f) in enumerate(zip(xx[2:],['C₂','C₃','C₄','C₅'],['256 × 40²','512 × 20²','1024 × 10²','2048 × 5²'])):
    plate(x,282,123-i*15,s,B,20)
    txt(x,339,f,19,I,1)
    row(592 if i==0 else xx[i+1]+83,x-82+i*9,285,I)
txt(649,270,'池化',17,G)
for i,(x,s,ch) in enumerate(zip(xx,['U₅ · Y','U₄','U₃ · mid','U₂','U₁','seed'],[32,48,80,112,160,256])):
    slab(x,470,145,60,s,V if i in (2,3) else T,8,21)
    txt(x,536,f'{ch} × {[160,80,40,20,10,5][i]}²',19,I,1)
    col(x,[320,350,350,350,350,350][i],430,B if i<5 else I)
    if i in [1,5]:bar(x-44,373,88,32,'1×1',I,18)
    if i<5:row(xx[i+1]-74,x+81,470,T)
row(286,226,470,I)
bar(71,438,155,64,'双网格读出',T,20,1)
txt(149,535,'见图 09',17,G)
rule(926,502,750,583,V);rule(1085,502,1286,583,V)
panel(48,583,651,236,T)
lab(67,617,'B    Merge    /    主输入与跳连各做 1×1 投影',T,20)
bar(69,648,145,42,'主输入',T,18);bar(69,716,145,42,'跳连',B,18)
row(214,236,669);bar(236,648,133,42,'双线性上采样',I,17)
arr((369,669),(390,669),(390,704),(410,704),c=I)
arr((214,737),(390,737),(390,704),(410,704),c=B)
op(430,704,'C',I)
row(450,474,704,I);bar(474,681,203,46,'3×3 → [Axial] → 3×3',T,18,1)
left(69,796,'C 为通道拼接。仅 U₂、U₃ 启用 Axial，其余为恒等映射。',18,I)
panel(716,583,836,236,V)
lab(737,617,'C    Axial    /    两种方向响应按像素插值',V,20)
bar(741,680,119,53,'1×1 减半',V,18,1)
for i,s in enumerate(['1×7，组 2','1×1 → σ','7×1，组 2']):
    y=662+i*45
    arr((860,706),(887,706),(887,y),(918,y),c=I)
    bar(918,y-17,130,34,s,V,17)
    arr((1048,y),(1071,y),(1071,706),(1096,706),c=V)
bar(1096,680,97,53,'lerp',V,19,1)
row(1193,1213,706);bar(1213,680,218,53,'BN → SiLU → 1×1 → 洗牌',I,17)
row(1431,1471,706);op(1491,706,'+',I)
arr((727,706),(727,635),(1491,635),(1491,686),c=I);row(727,741,706,I)
left(739,796,'输入 5 通道为 g、软框、横纵边距和中心高斯。raw 另拼入对数、高通与软框乘 g。',18,I,0,792)
finish()

start('support','双网格读出与各向同性残差','实例掩膜    /    Support (iso)',
      '顶点格描述轮廓，面积格估计像素占据。Support 在两张原始输出上叠加残差，质量预测沿旁路保留。',
      'phase.py · DualGrid.forward   /   ship_head.py · Support.forward   /   fast_masks.py · _infer     ·     左上为采样位置示意',T)
panel(48,161,757,307,T);panel(824,161,728,307,B)
lab(68,196,'A    顶点格 V 与面积格 A',T,22)
for i in range(5):
    ln(85+i*33,254,85+i*33,386,T);ln(85,254+i*33,217,254+i*33,T)
for i in range(5):
    for j in range(5):
        dot(85+i*33,254+j*33,V,4.1)
        if i<4 and j<4:rect(96+i*33,265+j*33,11,11,'#E49443',r=1)
dot(90,426,V);left(103,432,'顶点',17,I);rect(156,420,11,11,'#E49443',r=0);left(176,432,'面积',17,I)
slab(336,282,137,56,'Y  32 × 160²',T,7,18)
row(411,445,282,I);bar(445,260,93,44,'1×1',T)
row(538,571,282,I);slab(616,282,90,48,'V',V)
row(668,698,282,I);bar(698,262,75,40,'σ',I,21)
arr((735,302),(735,332),(463,332),(463,374),c=V)
txt(593,359,'v = σ(V) 及均值、最小、最大池化',17,V)
arr((336,310),(336,394),(443,394),c=T);op(463,394,'C',I)
row(483,513,394,I);bar(513,376,155,36,'36 → 24 → 1',T,19,1)
row(668,701,394,I);slab(732,394,62,46,'A',O)
txt(544,447,'3×3 池化保持尺寸，A 与 V 均为 1 × 160²',17,G)
lab(844,196,'B    质量向量 q    /    11 维',B,22)
for i,(s,n) in enumerate([('seed  256','全局均值'),('mid  80','全局均值'),('Y  32','加权均值')]):
    yy=244+i*61
    bar(852,yy-19,134,38,s,B,18,1);row(986,1010,yy,I)
    bar(1010,yy-19,126,38,n,I,18)
    arr((1136,yy),(1157,yy),(1157,305),(1174,305),c=B)
op(1194,305,'C',I);row(1214,1242,305,I)
box(1242,238,282,134,'368 → 128 → 11','SiLU，线性输出','1 个存在性 + 10 个质量值',fs=21,c=B)
left(852,416,'加权池化采用 0.1 + 软框 + 4v(1−v)，权重停止梯度。',18,I)
left(852,446,'质量阈值为 0.50 至 0.95，步长 0.05。',18,I)
panel(48,490,1504,329,G,True);lab(68,524,'C    Support    /    双半径线响应与残差回接',I,22)
right(1530,524,'iso 先对四方向取均值，再复制到四通道，保留相同张量尺寸。',18,G)
slab(141,630,126,60,'[ A, V ]',T,8,20)
row(212,249,630,I)
box(249,576,212,108,'平均池化 / 2','对数灰度 + 两概率','Z  ·  3 × 80²',c=T,fs=20)
row(461,494,630,I)
box(494,576,252,108,'5 点线均值','间隔 1 / 2，四方向','各自减 Z，得 12 + 12 维',c=O,fs=20)
row(746,780,630,I);op(800,630,'C',I)
arr((356,684),(356,721),(800,721),(800,650),c=T)
txt(569,710,'Z 及池化后的软框、横纵边距，共 6 通道',17,T)
row(820,853,630,I)
box(853,576,220,108,'30 → 40 → 32','Shuffle₂ → 3×3 → 32','双线性上采样 ×2',c=B,fs=20)
row(1073,1101,630,I);op(1121,630,'C',I)
col(1121,721,650,T);txt(1121,747,'灰度、高通、两概率与两不确定度',17,T)
row(1141,1166,630,I);bar(1166,606,161,48,'38 → 24 → 2',O,19,1)
row(1327,1357,630,I);op(1377,630,'+',I)
arr((141,600),(141,550),(1377,550),(1377,610),c=I)
row(1397,1427,630,I);slab(1471,630,88,57,'2 通道',T,6,18)
left(69,789,'四旋转时奇数次 90° 交换横纵边距。先将概率逆旋转后取均值，再跨头平均。每框输出 2 × 160² 概率场和 11 维质量概率。',19,I)
finish()

start('boundary','Boundary    /    原图像素级边界校正','主路    /    64,900 个参数',
      '将两张概率场按不同偏移投影到框中心的 128² 原图窗口。网络预测两张法向位移和两张残差，分别调整面积场与顶点场。',
      'native.py · sample_fields   /   boundary.py · Boundary, CrossScale, predict   /   fast_masks.py · fields_for',T)
panel(48,159,1504,333,G,True)
lab(68,194,'A    同向梯度特征与双尺度编码',T,22)
right(1532,194,'每个候选框均计算校正结果。仅当原图框长边在 [4, 108] 像素内时，主解码才使用校正场。',18,G)
slab(146,303,137,69,'灰度 1 通道',B,8,18);slab(146,417,137,69,'投影 3 通道',T,8,18)
arr((223,303),(246,303),(246,331),(272,331),c=B)
arr((223,417),(246,417),(246,374),(272,374),c=T)
box(272,268,249,163,'特征 24 × 128²','灰度与掩膜相关量 12','两种径向均值共 4','同向差分乘积 8',c=T,fs=21)
row(521,561,350,I)
box(561,295,192,110,'entry','3×3 → 32','CrossScale',c=B)
row(753,790,350,I)
box(790,268,279,163,'context','反重排 ×2 → 128 × 64²','1×1 → 64，CrossScale ×2','1×1 → 128，重排 ×2',c=B)
arr((657,295),(657,237),(1120,237),(1120,330),c=V)
txt(889,228,'浅层跳连  32 × 128²',18,V,1)
row(1069,1100,350,I);op(1120,350,'C',I)
row(1140,1173,350,I)
box(1173,280,182,140,'decode','64 → 32','CrossScale','1×1 → 4',c=B)
row(1355,1391,350,I)
slab(1460,350,138,66,'4 × 128²',O,8,20)
txt(1115,468,'投影顺序   A(−0.5, −0.5)、A(0, 0)、V(0, 0)     ·     差分使用 4 方向 × 2 半径',19,G)
rule(561,405,514,521,B);rule(753,405,649,521,B)
panel(48,521,626,299,B);lab(68,557,'B    CrossScale    /    通道对半拆分',B,21)
bar(68,642,107,45,'输入',B,18,1)
for i in range(2):
    y=627+80*i
    arr((175,665),(202,665),(202,y),(232,y),c=B)
    bar(232,y-23,161,46,f'3×3，膨胀率 {i+1}',B,18)
    arr((393,y),(408,y),(408,665),(423,665),c=B)
op(443,665,'C',I);row(463,497,665,I)
bar(497,643,92,44,'洗牌',I,18);row(589,612,665,I);op(632,665,'+',I)
arr((121,642),(121,583),(632,583),(632,645),c=I)
txt(357,786,'两支均分 4 组卷积。拼接后 Shuffle₂、1×1，再残差相加。',18,I,maxw=589)
panel(694,521,858,299,T);lab(714,557,'C    位移采样与残差',T,21)
bar(718,602,179,48,'位移  2 × 128²',O,18,1)
bar(718,687,179,48,'锚点 A 与 V',T,18,1)
arr((897,626),(922,626),(922,642),(946,642),c=O)
arr((897,711),(922,711),(922,684),(946,684),c=T)
box(946,605,263,115,'沿局部法线采样','位移幅值 ≤ 1.35 px','双线性采样 logit',c=T,fs=20)
row(1209,1248,662,I);op(1268,662,'+',I)
col(1268,603,642,O);txt(1268,593,'残差 2 通道',18,O,1)
row(1288,1314,662,I);bar(1314,640,57,44,'σ',I,20,1)
row(1371,1407,662,I);slab(1463,662,112,60,'2 × 128²',T,7,19)
left(717,781,'锚点取第 1、3 个投影。平坦区域的位移随梯度衰减，边界外沿用最近像素。',18,I,0,805)
finish()


start('decode','主路解码、实例评分与尺寸校准','主路    /    推理规则',
      '几何解码决定掩膜形状，查询和质量概率决定排序。先在主掩膜之间去重，再加入低分备选，最后对保留行做尺寸校准。',
      'outline.py · restored   /   refined.py · build   /   ranking.py · generate   /   deploy.py · Inference   /   online.py · calibrate',T)
panel(48,161,1504,316,T)
lab(68,198,'A    逐框合成主掩膜',T,22)
right(1530,198,'A、V 为回投原图的面积场与顶点场。Cₜ(X) 表示提取 X > t 的外轮廓，再按 COCO 多边形栅格化。',18,I)
slab(146,318,143,67,'框长边 L',T,8,20)
arr((226,318),(254,318),(254,270),(289,270),c=T)
arr((254,318),(254,399),(289,399),c=I)
box(289,218,345,104,'4 ≤ L ≤ 108','A′ = 0.35 A + 0.65 A校','V′ = 0.30 V + 0.70 V校',c=T,fs=20)
row(634,673,270,T)
box(673,218,441,104,'轮廓投票与面积场混合','H = [C₀.₅₀(V′) + 2 C₀.₄₂(V′)] / 3','M = 0.55 A′ + 0.45 H',c=T,fs=20)
row(1114,1155,270,T)
box(1155,218,366,104,'adapt_diagonal','L < 20 取 0.42，其余取 0.52','plain 统一取 0.50',c=I,fs=20)
bar(289,369,345,60,'其余尺寸直接用 A、V',I,19,1)
row(634,673,399,I)
bar(673,369,441,60,'M = 0.4 A + 0.2 C₀.₅₀(V) + 0.4 C₀.₄₂(V)',I,20)
row(1114,1155,399,I)
bar(1155,369,366,60,'两种解码均取 M > 0.50',I,20,1)
lab(48,531,'B    候选评分与低分备选',I,22)
right(1552,531,'d 为检测分数，p 为查询概率，q₀ 为存在性，Q 为其余 10 项质量均值，U 为原面积场确定性。',18,G)
box(48,567,425,133,'主掩膜得分','s₀ = min(1, d^0.72 × q₀^0.5 × Q^0.15 × U²)','s = min(1, s₀ × (max(0.001,p) / d)^0.432)',c=B,fs=21,ns=19)
row(473,512,633,I)
box(512,567,238,133,'主掩膜去重','按 s 降序','IoU > 0.60 丢弃',c=I)
row(750,789,633,I)
box(789,567,353,133,'每例最多 6 个备选','d U ≥ 0.035 才启用','两阈值 × 0.05，四平移 × 0.014',c=V,fs=21)
row(1142,1181,633,I)
box(1181,567,371,133,'主备合排取前 100','七项逻辑校准后重新排序','保留低分行，输出原图 RLE',c=I,solid=True)
band(48,732,1504,86)
left(69,767,'adapt_diagonal 取 A′ 的 0.15 / 0.85 阈值与四个对角偏移，未校正时 A′ = A。plain 取 A 的 0.20 / 0.82 与四个轴向偏移。',18,I)
left(69,799,'校准向量为 [1, x, a, max(a,0), z, ax, zx]，其中 x = logit(行分数)，a = ln(√掩膜面积 / 24)，z = |ln(掩膜框宽 / 高)|。',18,I)
finish()

start('large','大船分支    /    整图检测与长框分割','独立权重    /    50.64 M',
      '从原图独立生成缩小视图。OLD 和 LOW 分两次调用同一对 wide、longmask 权重，各自投票并截取前 16 个合格长框。',
      'views.py · Scale.get   /   vessels.py · weights, decode   /   fast_masks.py · _rotated_batch, _infer     ·     船形和窗框为示意',O)
panel(48,159,1504,318,G,True)
lab(68,194,'A    每组两档尺度，每档旋转 0°、90°、180°、270°',O,22)
right(1530,194,'ref 仅用 OLD。其余六档均用 OLD 和 LOW。',19,G)
scene(72,266,133)
txt(138,437,'800 × 800',18,I)
for i,(groupname,scales) in enumerate([('OLD','384 / 512'),('LOW','256 / 320')]):
    y=278+i*121
    arr((205,332),(233,332),(233,y),(267,y),c=O)
    plate(327,y-20,84-i*10,groupname,O,17)
    txt(327,y+34,scales,19,O,1)
    row(381,426,y,I)
    funnel(426,y-44,137,88,'wide · R50',O)
    row(563,600,y,I)
    bar(600,y-26,169,52,'组内检测框投票',O,19,1)
    row(769,809,y,I)
    bar(809,y-26,177,52,'长框筛选 ≤ 16',I,19,1)
    row(986,1022,y,I)
    bar(1022,y-26,207,52,'原图裁片  5 × 160²',T,18,1)
    row(1229,1266,y,I)
    bar(1266,y-26,247,52,'longmask  ·  四旋转',O,19,1)
rule(494,315,494,361,O);rule(1389,304,1389,373,O)
txt(671,345,'框长边 ≥ 110 px，框面积 ≥ 5,500 px²',18,I)
txt(1131,345,'按原图坐标采样',18,T)
lab(48,528,'B    长框只解码面积场，汇总后送入跨分支融合',O,22)
right(1552,528,'独立分支不调用 CandidateQuery 和 Boundary。',19,G)
slab(155,634,184,74,'2 × 160²',T,9,22)
txt(155,719,'逆旋转后取均值',18,G)
row(256,295,634,I)
box(295,571,262,126,'面积场 A','回投偏移 (−0.5, −0.5)','计算确定性 U ≥ 0.12',c=O,fs=21)
path([(557,634),(583,634)],O)
for i,(t,n) in enumerate([('A > 0.28','主掩膜'),('A > 0.50','备选掩膜')]):
    y=591+i*88
    arr((583,634),(583,y),(618,y),c=O)
    bar(618,y-28,268,56,t+'    '+n,O,20,1)
    arr((886,y),(920,y),(920,634),(955,634),c=I)
box(955,565,283,138,'各层独立编码','各自至少 2,800 px','主掩膜须通过下一页筛选',c=I,fs=21)
row(1238,1274,634,I)
box(1274,565,278,138,'合入候选池','检测分数 d、U、框','q₀ 与质量均值 Q',c=O,solid=True,fs=21)
band(48,755,1504,63,O)
left(67,795,'确定性 U = Σ(A > 0.5 区域内的 A) / max(1, 该区域像素数 + Σ(其余区域的 A))。质量 q 为 11 维，两组候选在掩膜层面合并。',19,I)
finish()

start('fusion','跨分支融合    /    掩膜级去重','推理    /    route.merge',
      '主路已经完成内部去重。合并时，大船主掩膜与所有已保留项竞争，主路行只与已保留的大船主掩膜竞争。',
      'route.py · merge   /   fusion.py · combine(level=1, boost=0)     ·     船形仅示意比较对象，不代表观测结果',O)
panel(48,160,1504,255,O)
lab(68,195,'A    大船二次筛选与置信度',O,22)
right(1527,195,'B 为提示框与主掩膜外接框的 IoU。U 由原面积场计算，Q 为 10 项质量均值。',18,I)
rect(76,231,178,140,W,L,1.8,1)
ship(162,303,148,36,O,-38)
rect(96,248,129,109,'none',B,2.6,1,'6 4');rect(87,257,153,96,'none',O,2.5,1)
row(254,292,303,I)
box(292,235,301,136,'主掩膜有效','A > 0.28，面积 ≥ 4,200','外接框长边 ≥ 110，B ≥ 0.25',c=O,fs=21)
row(593,630,303,I)
box(630,235,600,136,'大船分数 sᴸ','d^0.58 × q₀^0.34 × U^1.25 × (0.35 + 0.65Q) × (0.5 + 0.5B)','上限 0.999，保留检测置信度 d',c=O,fs=22,ns=19)
row(1230,1268,303,I)
box(1268,235,259,136,'大船主掩膜','携带异形备选引用','不额外放大分数',c=O,solid=True,fs=21)
lab(48,467,'B    全部候选按分数降序逐行处理',I,22)
right(1552,467,'比较时使用普通掩膜 IoU。空比较集直接放行。',19,G)
for i,(name,what,c) in enumerate([('主路行','仅对已保留的大船主掩膜',B),('大船主掩膜','对全部已保留掩膜',O)]):
    y=538+i*105
    bar(48,y-30,190,60,name,c,21,1)
    row(238,281,y,c);bar(281,y-30,326,60,what,c,19)
    arr((607,y),(642,y),(642,591),(681,591),c=c)
poly([(682,591),(838,513),(994,591),(838,669)],'#F0EFF4',I)
txt(838,585,'最大掩膜 IoU',19,I,1);txt(838,615,'> 0.60 ？',20,I,1)
row(994,1090,591,I);txt(1042,578,'否',18,G,1)
bar(1090,557,183,68,'加入保留集',T,20,1)
col(838,669,701,I);left(855,691,'是',18,G,1)
bar(764,701,148,44,'丢弃当前行',I,18)
row(1273,1311,591,I)
box(1311,516,241,150,'完成遍历后','追加大船备选','全体重排','最多 100 条',c=I,solid=True)
band(48,765,1504,53)
left(68,799,'仅给保留的大船主掩膜追加备选。备选须非空且与主掩膜编码不同，分数为 0.07 × sᴸ。主路原有低分行随主路一起参与比较。',19,I)
finish()

start('shore','近岸抑制与轮廓补全','可选后处理    /    无新增权重',
      'speed、native、full 先执行 combined 再执行 large_rim。filtered 仅执行 combined，overlap 仅执行重叠抑制，extra 和 ref 均跳过。',
      'shore.py · adjust, _local   /   complete.py · adjust   /   predictor.py · Predictor.__call__     ·     网格仅演示局部形态学运算',V)
panel(48,160,1504,300,V)
lab(68,195,'A    combined    /    只改分数，不修改掩膜',V,22)
right(1528,195,'对整张图生效，不依赖海岸标签或陆地掩膜。',19,G)
box(70,236,229,128,'按分数降序','s ≥ 0.20 才处理','低分行仍保留',c=I,fs=21)
row(299,340,300,I)
box(340,236,330,128,'重叠抑制','覆盖率 r > 1/3 时','s ← s × max(0.15, 1−r)',c=V,fs=21)
row(670,711,300,I)
box(711,220,512,160,'局部灰度与形状检查','更新后 0.20 ≤ s < 0.50，框长边 < 110','背景标准差 > 60 且对比度 < 0.90  →  ×0.85','否则，小而近圆且灰度变化小的回波  →  ×0.80',c=V,fs=21)
row(1223,1263,300,I)
box(1263,236,264,128,'更新比较集','调整后 s ≥ 0.30 加入','遍历后重新排序',c=I,fs=21)
left(69,425,'r 取与比较集中各掩膜的交叠面积除以当前掩膜面积的最大值。局部对比度 = (前景均值 − 背景均值) / (背景标准差 + 8)。',19,I)
panel(48,488,1504,331,T)
lab(68,525,'B    large_rim    /    只改轮廓，分数与行序不变',T,22)
right(1530,525,'备选按重叠和面积检索，无需父实例编号。',19,G)
box(69,561,327,114,'当前掩膜 M','分数 ≥ 0.30','面积 a ≥ 4,200 px',c=T,fs=21)
row(396,434,618,I)
box(434,561,409,114,'低分备选 W','分数 < 0.30，掩膜 IoU ≥ 0.68','面积在 [0.76a, 1.45a]，取面积最大者',c=V,fs=21)
row(843,881,618,I)
box(881,561,650,114,'仅当 W 面积更大时扩展一圈','M′ = M ∪ [ W ∩ Dilate₃×₃(M) ]','只加入备选支持的相邻像素，保留原有低分行',c=T,solid=True,fs=21)
gridM={(i,2) for i in range(2,7)}|{(i,1) for i in range(3,7)}|{(5,3)}
gridW=gridM|{(1,2),(0,2),(6,3),(7,2)}
assert len(gridM)/len(gridW)>=.68 and 1<len(gridW)/len(gridM)<=1.45
gridD={(i+a,j+b) for i,j in gridM for a in [-1,0,1] for b in [-1,0,1]}
for k,(pts,lab0,co) in enumerate([(gridM,'原掩膜 M',T),(gridW,'更宽备选 W',V),(gridD,'3×3 膨胀',B),(gridM|(gridW&gridD),'结果，橙色为新增',T)]):
    x=[78,429,796,1151][k]
    for i in range(9):
        for j in range(5):rect(x+i*17,703+j*17,17,17,(O if k==3 and (i,j) not in gridM else co) if (i,j) in pts else W,'#ACBFCA',1,0)
    left(x+168,751,lab0,18,I,1)
finish()

start('training','分阶段训练与监督信号','训练专用    /    损失函数',
      '检测器、候选查询器、掩膜网络和边界头分别训练。新增大船分支从主路权重初始化后独立更新。以下损失均不在单图推理时计算。',
      'det_cnn.py · objective   /   query_net.py · train   /   phase.py · loss   /   boundary.py · objective   /   detector.py   /   completion.py',V)
panel(48,160,1504,371,G,True)
lab(68,195,'A    主路各模块的独立监督',I,22)
right(1528,195,'虚线箭头表示训练损失。BCE 为二元交叉熵，Dice 均指损失项。',18,G)
x0=[74,441,807,1173]
for x,l,t,words,c in zip(x0,['ScaleNet','CandidateQuery','Support · iso','Boundary'],['中心、框、质量、前景','候选框与真值框的最大 IoU','面积格、顶点格与质量','两张原图网格'],[
    ['中心损失 + 定位损失','+ 0.5 × 质量 BCE','+ 0.5 × (Dice + 5 BCE)'],
    ['BCE 软目标','clip((IoU − 0.40) / 0.50, 0, 1)','仅训练读取真值框'],
    ['0.58 L面积 + 0.42 L顶点','+ 0.12 × 质量 BCE','+ 0.12 × 存在性 BCE'],
    ['Dice + 5 BCE','+ 0.60 × 边带 BCE','+ 0.32 × 边缘距离']], [B,V,T,T]):
    bar(x,219,348,53,l,c,22,1)
    txt(x+174,308,t,19,I)
    arr((x+174,320),(x+174,356),c=V,dash='6 4')
    box(x,356,348,141,*words,c=c,fs=20,ns=18,white=True)
lab(48,582,'B    HRSID 大船分支的训练起点与新增监督',O,22)
right(1552,582,'步数按实际训练记录填写。两组模型各自保存指数移动平均权重。',18,G)
for i,(s,m,n,w) in enumerate([('d_base_8201','wide   /   1,600 步，批量 8','检测采样比例','大目标 23% + 长框 17% + 整图 20% + 常规 40%'),('m_iso_8113','longmask   /   1,000 步，批量 16','重复采样长框正例，附加正例监督','0.64 × 非对称 Tversky 损失 + 0.075 × 双轴投影损失')]):
    y=651+i*111
    slab(189,y,225,53,s,B if not i else T,9,20)
    row(312,367,y,I);bar(367,y-28,407,56,m,O,21,1)
    arr((774,y),(836,y),c=V,dash='6 4')
    box(836,y-45,716,90,n,w,c=O,fs=20,ns=19)
finish()
start('balance','同名配置的入口差异','补图    /    balance',
      'balance 固定大船分支与跨分支融合，关闭联合抑制和补全。主路的四种配方用于隔离检测视图和主路网络数量的影响。',
      'balance/settings.py · config   /   balance/online_cost.py · build   /   results/plan.json   /   fast_detector.py · PROFILES',B)
lab(48,191,'A    四种主路配方，每次只选一种',I,22)
panel(48,220,949,416,G,True)
for x,s in zip((146,313,525,722,903),('主路','检测器 / 掩膜头','检测边长','旋转数','几何解码')):
    txt(x,260,s,19,I,1)
times=read(P.parent/'balance'/'results'/'time.json')['results']
for i,k in enumerate(['pair','mono','dual2','native']):
    m=plan[k];f=times[k]['params'];assert f==params[k]+wide
    y=320+85*i
    bar(69,y-27,154,54,k,T if k=='pair' else B,20,1)
    for x,s in zip([313,525,722,903],['2 / 2' if k=='pair' else '1 / 1','仅 800' if k=='native' else '800 / 1024 / 1280 / 640','2' if k=='dual2' else '4',m['geometry']]):
        txt(x,y+7,s,18,I)
    if i!=3:ln(69,y+42,980,y+42)
    path([(997,y),(1023,y),(1023,438)],I,2)
row(1023,1060,438,I)
box(1060,385,215,106,'主路实例','各自校准',c=B,fs=21)
box(1060,221,468,104,'固定大船分支','OLD + LOW   /   wide 与 longmask',c=O)
arr((1428,325),(1428,385),c=O)
row(1275,1322,438,I)
box(1322,385,206,106,'掩膜融合','route = extra',c=I,fs=21)
col(1425,491,530,I)
box(1060,530,468,106,'直接输出，无联合抑制和补全','pair 为 171.11 M，其余三档均为 101.47 M',c=I,solid=True,fs=21)
lab(48,688,'B    与图 01、02、04 中 infer.py 的对应关系',I,21)
for x,w,head,desc,c in [(48,438,'balance / pair','与 extra 的路径一致',T),(507,507,'balance / mono 与 native','分别比 speed 与 native 少两项后处理',B),(1036,516,'balance / dual2','主路检测仅用 0°、90°，掩膜仍用四旋转',B)]:
    box(x,716,w,96,head,desc,c=c,fs=21,ns=19)
finish()

assert len(titles)==N
(D/'index.json').write_text(json.dumps(titles,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

