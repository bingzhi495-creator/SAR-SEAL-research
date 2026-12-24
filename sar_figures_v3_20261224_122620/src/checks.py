"""Post-export acceptance. Use coordinates recovered from SVG, not the authoring canvas."""
from render_svg import *
from layout import port,hit,math
from itertools import combinations
def parse_points(s):return [tuple(map(float,p.split(','))) for p in s.split()]
def overlap(a,b,pad=0):return all(min(a[i+2],b[i+2])-max(a[i],b[i])>pad for i in range(2))
def enlarged(b,d):return tuple(v-d if i<2 else v+d for i,v in enumerate(b))
def crossing(a,b,c,d):
    if a[1]==b[1] and c[0]==d[0]:
        x,y=c[0],a[1]
        if min(a[0],b[0])<x<max(a[0],b[0]) and min(c[1],d[1])<y<max(c[1],d[1]):return x,y
    elif a[0]==b[0] and c[1]==d[1]:return crossing(c,d,a,b)
def bbox_of(a):
    rects=[u[-1] for u in measure(a)]
    return tuple(fn(r[i] for r in rects) for i,fn in enumerate([min,min,max,max]))
def content(file):return ET.parse(str(file)).getroot()
def sheet(k):return content(OUT/'paper'/f'fig{k}.svg')
def geometry(k):
    doc=sheet(k);W,H=map(float,doc.get('viewBox').split()[2:])
    problems=[];cross=set();segs=[];texts=[];ports=[];boxes={};dots={}
    for g in doc.xpath('//*[@data-fit]'):problems.append((g.get('id'),g.get('data-fit')))
    for g in doc.xpath('//*[@data-box]'):
        key=g.get('id')[5:];shape=g.get('class').split('shape-')[-1];x,y=parse_points(g.get('data-center'))[0]
        (l,t),(r,b)=parse_points(g.get('data-box'))
        if shape=='dot':dots[key]=(x,y)
        if min(l,t)<0 or r>W or b>H:problems.append(('outside',key))
        boxes[key]=((l,t,r,b),dict(x=x,y=y,w=r-l,h=b-t,shape=shape))
    for a,b in combinations(boxes,2):
        if overlap(boxes[a][0],boxes[b][0]):problems.append(('nodes',a,b))
    for g in doc.xpath('//*[@data-from]'):
        eid=g.get('id')[5:];src=g.get('data-from');dst=g.get('data-to')
        shape=g.get('class').split('style-')[-1]
        line=g.xpath('./*[@data-wire]')[0];path=parse_points(line.get('points'))
        heads=g.xpath('./*[@data-head]')
        if len(heads)!=int(shape=='data'):problems.append(('head style',eid))
        if shape=='leader' and (not line.get('stroke-dasharray') or src not in ['Z1','Z2'] and k in ['01','02']):problems.append(('locator',eid))
        if heads:
            p,a,b=parse_points(heads[0].get('points'))
            if p!=path[-1] or math.dist(p,((a[0]+b[0])/2,(a[1]+b[1])/2))<1800*1.8/178:problems.append(('head',eid))
            if math.dist(path[-1],path[-2])<18.2:problems.append(('short end',eid,src,dst))
        for i,key in [(0,src),(-1,dst)]:
            p=path[i];ports.append(p);n=boxes[key][1]
            if min(math.dist(port(n,d,p),p) for d in 'NSEW')>1.5:problems.append(('port',eid,key,p))
        for a,b in zip(path,path[1:]):
            if a[0]!=b[0] and a[1]!=b[1]:problems.append(('diagonal',eid,a,b));continue
            for key,(r,n) in boxes.items():
                if key not in (src,dst) and hit(a,b,enlarged(r,4)):problems.append(('wire',src,dst,key))
            for edge,c,d in segs:
                xy=crossing(a,b,c,d)
                if xy and xy not in dots.values():cross.add(xy)
            segs.append((eid,a,b))
    if len(cross)>2:problems.append(('crossings',cross))
    for a in doc.xpath('//*[local-name()="text"]'):
        b=bbox_of(a);text=a.get('data-label');halo=a.get('data-halo')
        if min(b[:2])<0 or b[2]>W or b[3]>H:problems.append(('text outside',text,b))
        for z,t in texts:
            if overlap(b,z):problems.append(('texts',text,t))
        texts.append((b,text))
        if not halo:
            for eid,u,v in segs:
                if hit(u,v,enlarged(b,1.35)):problems.append(('wireText',eid,text))
        else:
            for key,(r,n) in boxes.items():
                if overlap(b,r):problems.append(('labelNode',text,key))
    return problems,dict(crossings=sorted(cross),boxes=boxes,ports=ports,dots=dots,texts=texts)
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]:
        k=n.zfill(2);p,q=geometry(k);print(k,p,q['crossings'])

def tokens(s):
    return set(re.findall(r'[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?',s))
def luminance(s):
    a=[int(s[i:i+2],16)/255 for i in (1,3,5)]
    return sum(w*(v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4) for w,v in zip((.2126,.7152,.0722),a))
def role_check(d):
    """Each role has a distinct representative shape + contour key, including the two families of copies."""
    from roles import MARKS
    codes={'main_det':('detector','dash'),'main_mask':('mask_net','pair'),'query':('stack3','square'),'boundary':('small_net','ring'),'large_det':('detector','double'),'large_mask':('mask_net','double'),'rule':('op','none'),'mask':('resample','pair'),'large':('resample','bar'),'data':('vector','open'),'input':('image_tile','input'),'output':('output_doc','fold')}
    assert len(set(codes.values()))==len(codes)
    for g in d.xpath('//*[@data-box]'):
        role=g.get('class').split()[1][5:]
        assert g.get('data-role-key')==MARKS[role]==codes[role][1]
    return min((luminance(STYLE[k])+.05)/(luminance(INK)+.05) for k in codes)
def semantic(k):
    o=read('fig'+k);validate(o)
    fig=sheet(k);decksvg=content(OUT/'deck'/f'fig{k}_16x9.svg')
    omit=STYLE['forbidden_text']+(['dual2'] if k!='16' else [])
    label_pool=json.dumps([o,FACTS,INDEX[k]],ensure_ascii=False)
    valid=tokens(label_pool)
    exact=list(FACTS['models'].values())+list(params().values())
    values={f'{v/1e6:.2f}' for v in exact}
    fonts=[];sizes=[];nlabels=0
    for doc in [fig,decksvg]:
        assert not doc.xpath('//*[local-name()="image" or local-name()="foreignObject"]')
        ids=doc.xpath('//*[@id]/@id')
        assert len(ids)==len(set(ids))
        assert set('node-'+n['id'] for n in o['nodes'])=={a for a in ids if a.startswith('node-')}
        assert set('edge-'+e['id'] for e in o['edges'])=={a for a in ids if a.startswith('edge-')}
        texts=doc.xpath('//*[local-name()="text"]')
        labels=norm(' '.join(x.get('data-label') for x in texts))
        assert not tokens(labels)-valid,(k,tokens(labels)-valid)
        for z in re.findall(r'(?<![\d.])(\d+\.\d{2}) M\b',labels):assert z in values,(k,z)
        for bad in omit:assert not re.search(r'(?<!\w)'+re.escape(bad)+r'(?!\w)',labels),(k,bad)
        req=o.get('required_text',[])
        if k in ('01','02'):
            req=[n['label'] for n in o['nodes']+o['groups'] if n.get('label')]+['Q₁','Q₂','Q₃','list concat','cross-branch,','IoU>0.60','≤100 / image','24.83 M','25.81 M','64.9 K','Mask NMS · alts','7-term calib.']
            assert ('shore' in [n['id'] for n in o['nodes']])==(k=='01')
        for lab in req:assert norm(lab) in labels,(k,'missing',lab)
        if doc is fig:
            assert not re.search('[一-鿿]',labels)
            nlabels=len(texts)
        else:
            for n in o['nodes']:
                for a in n.get('deck_ann',[]):assert a in labels
            assert k+' '+INDEX[k]['title'] in labels
        for a in texts:
            z=float(a.get('font-size'));s=a.get('data-label')
            assert [(t.get('data-face'),t.get('baseline-shift',''),t.text) for t in a]==chunks(s,any(t.get('data-face') in ('B','H') for t in a)),(k,s)
            for t in a:
                assert all(ord(c) in font(t.get('data-face'))[1] for c in t.text)
                if t.get('baseline-shift'):assert t.get('font-size')=='70%'
            if doc is fig:fonts.append(z/PT)
        if doc is not fig:
            other=[]
            for tag in ('title','keys'):
                for a in doc.xpath('//*[@id="group-deck-'+tag+'"]//*[local-name()="text"]'):
                    b=bbox_of(a);assert b[0]>=60 and b[1]>=60 and b[2]<=3140 and b[3]<=1740,(k,a.get('data-label'),b)
                    assert not any(overlap(b,r) for r in other),(k,a.get('data-label'))
                    other.append(b)
    st=min(float(a.get('stroke-width'))/PT for a in fig.xpath('//*[@stroke-width]') if a.get('stroke')!='none')
    primary=[z for z in fonts if z>=7.99]
    assert min(fonts)>=7 and st>=.5 and primary and min(primary)>=7.999,(k,st,min(fonts),primary)
    for g in fig.xpath('//*[@data-head]'):
        p,a,b=parse_points(g.get('points'))
        sizes.append(math.dist(p,((a[0]+b[0])/2,(a[1]+b[1])/2))*178/1800)
    if sizes:assert min(sizes)>=1.8
    ct=role_check(fig);assert ct>=7
    return {'labels':nlabels,'nodes':len(o['nodes']),'edges':len(o['edges']),'secondary':round(min(fonts),3),'primary':round(min(primary),3),'line':round(st,3),'contrast':round(ct,2),'head':round(min(sizes),3) if sizes else None}
def deck_fidelity(k):
    from export import reopen,Image,np
    with reopen(TMP/f'deck{k}.pdf') as d:
        pix=d[0].get_pixmap(dpi=300)
        im=Image.open(OUT/'deck'/f'fig{k}_16x9.png').convert('RGB')
        assert (pix.width,pix.height)==im.size
        a=np.frombuffer(pix.samples,dtype=np.uint8).reshape((pix.height,pix.width,3))
        b=np.asarray(im,dtype=np.int16)
        return float(np.abs(a-b).mean()*100/255)
def shared_positions():
    docs=[sheet(i) for i in ('01','02')]
    shared=[{g.get('id'):g.get('data-box') for g in doc.xpath('//*[@data-box]')} for doc in docs]
    diff={i for i in shared[0].keys()&shared[1].keys() if shared[0][i]!=shared[1][i]}
    assert diff=={'node-D1','node-vote1','node-M1'},diff
    return len(shared[0].keys()&shared[1].keys())-len(diff)

