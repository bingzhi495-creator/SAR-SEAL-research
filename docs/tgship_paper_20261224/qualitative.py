"""Original figure panels from existing COCO masks. Images and case data stay local."""
from pathlib import Path
from collections import defaultdict
import argparse,json,sys,hashlib
import cv2,numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
D=HERE.parent
sys.path.insert(0,str(D/'sar_priority_20261224'))
import route
from data import Archive
H=D/'sar_hull_20261224/results'
L=D/'sar_light_20261224/results'
C=D/'sar_compare_20261223/results'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
pins={}
def verify(f,h,key):
    assert sha(f)==h,key
    pins[key]=h
    return f
def lines(f):return map(json.loads,f.read_bytes().splitlines())
def rows(f):return {r['image_id']:r['coco'] for r in lines(f)}
def grouped(data):
    d=defaultdict(list)
    for r in data:d[r['image_id']].append(r)
    return d
def hrs(a):
    db=read(verify(a.root/'annotations/test2017.json',read(L/'test0.json')['labels'],'hrs'))
    table={}
    for k,src in [('maskrcnn','replay'),('solo','archive'),('cat','cat_index')]:
        r=read(C/(src+'.json'))
        h=(r if k=='cat' else r['results'])[k]['coco_sha256']
        table[k]=grouped(read(verify(a.bank/(k+'.json'),h,k)))
    R=D/'sar_rebuild_20261223/results'
    for k,rel,src,pin in [('gcba','third/gcba.json','gcba','pred_sha256'),
                           ('cfar','third/fast/cfar.json','dfss_a0','pred_sha256'),
                           ('unet','local/unet_clean.json','local_sar','coco_sha256')]:
        h=read(R/(src+'.json'))['systems']['unet_clean' if k=='unet' else k][pin]
        table[k]=grouped(read(verify(a.rebuild/rel,h,k)))
    rec=read(L/'test_pred.json')
    f=a.cache/'vtest';g=a.prior/'test0'
    u=read(f/'receipt.json');v=read(g/'receipt.json')
    assert u['gray']==v['gray']==rec['gray']
    old={r['image_id']:r['groups']['wide_longmask'] for r in lines(verify(f/'candidates.jsonl',u['sha256'],'old'))}
    low=dict(lines(verify(g/'low.jsonl',v['sha'],'low')))
    for k in ['half_trim','quick','dw','graph']:
        x=rows(verify(a.light/'test'/(k+'.jsonl'),rec['hashes'][k],k))
        if k=='half_trim':table['single']=x
        table[k]={i:route.merge(i,b,old[i],low[i],'extra') for i,b in x.items()}
    table['shared']=rows(verify(a.light/'shared_test.jsonl',read(L/'sharing.json')['record']['test']['pred'],'shared'))
    return db,table
def ssdd(a):
    ref=read(H/'ssdd_test.json')
    db=read(verify(a.data/'test.json',ref['labels'],'ssdd'))
    table={}
    for k in ['dacf','lfg']:
        table[k]=rows(verify(a.cache/(k+'_test')/(k+'.jsonl'),read(H/(k+'.json'))['receipt']['outputs'][k],k))
    for k in ['weak_base','weak_fill','clutter_base','both_base']:
        table[k]=rows(verify(a.cache/'stest'/(k+'.jsonl'),ref['hashes'][k],k))
    return db,table
def rle(r,h,w):
    d=r['segmentation']
    if isinstance(d,list):return mu.merge(mu.frPyObjects(d,h,w))
    assert d['size']==[h,w]
    return mu.frPyObjects(d,h,w) if isinstance(d['counts'],list) else d
def stat(dt,gt):
    iou=mu.iou(dt,gt,[0]*len(gt)) if dt and gt else np.zeros((len(dt),len(gt)))
    hits={}
    for j,r in enumerate(iou):
        best=max(((float(v),i) for i,v in enumerate(r) if v>=.50 and i not in hits),default=None)
        if best:hits[best[1]]=j
    g,p=map(lambda s: int(mu.area(mu.merge(s))) if s else 0,(gt,dt))
    c=int(mu.area(mu.merge([mu.merge(gt),mu.merge(dt)],intersect=True))) if p and g else 0
    return dict(tp=len(hits),fp=len(dt)-len(hits),fn=len(gt)-len(hits),
        iou=round(100*c/max(1,g+p-c),2),miss=round(100*(g-c)/max(1,g),2),
        spill=round(100*(p-c)/p,2) if p else None)
def assess(db,table):
    ann=grouped(db['annotations']);info={}
    for im in db['images']:
        i,h,w=im['id'],im['height'],im['width']
        gt=[rle(r,h,w) for r in ann[i]]
        dt={k:[rle(x,h,w) for x in sorted(t.get(i,[]),key=lambda r:-r['score'])[:100] if x['score']>=.30] for k,t in table.items()}
        assert all(len(m)<101 for m in dt.values())
        r=dict(n=len(gt),gt=gt,dt=dt,w=w,h=h,name=im['file_name'],id=i,
               large=any(x.get('area',0)>=96**2 for x in ann[i]),area=int(mu.area(mu.merge(gt))) if gt else 0)
        r.update({k:stat(dt[k],gt) for k in dt})
        info[i]=r
    return info
def parse():
    p=argparse.ArgumentParser()
    for k in ('root','data','bank','cache','prior','light','out','font','rebuild'):
        p.add_argument('--'+k,type=Path,required=True)
    return p.parse_args()
def run(a):
    for name,loader in [('hrs',hrs),('ssdd',ssdd)]:
        db,table=loader(a)
        z=assess(db,table)
        print(name,len(z),[(k,sum(r[k]['fp'] for r in z.values()),sum(r[k]['fn'] for r in z.values())) for k in table],flush=True)
        make(a,name,z)
panels={'general':['maskrcnn','solo','cat','half_trim'],'special':['cfar','unet','gcba','half_trim'],
        'ablate':['single','shared','dw','half_trim'],'ssdd':['dacf','lfg','both_base','weak_base']}
def window(r,ks):
    allm=r['gt']+sum([r['dt'][k] for k in ks],[])
    if not allm:return None
    bounds=mu.toBbox(allm)
    bounds=bounds[np.min(bounds[:,2:],axis=1)>0]
    if not len(bounds):return None
    lo=bounds[:,:2].min(0);hi=(bounds[:,:2]+bounds[:,2:]).max(0)
    side=int(max(64,round(max(hi-lo)*1.23+8)))
    if r['w']==r['h']:side=min(side,r['w'])
    xy=np.rint((lo+hi-side)/2).astype(int)
    for j,d in enumerate([r['w'],r['h']]):xy[j]=np.clip(xy[j],min(0,d-side),max(0,d-side))
    return [*xy.tolist(),side]
def choices(group,z):
    ks=panels[group]
    pool=[r for r in z.values() if r['area']>0 and all(int(mu.area(m)) for m in r['gt'])]
    for r in pool:
        r['win']=window(r,ks)
        r['density']=r['area']**.5/r['win'][2]
    selected=[]
    def add(label,cond):
        ok=[r for r in pool if r['id'] not in selected and cond(r,*[r[k] for k in ks])]
        if not ok:print('EMPTY',group,label);return
        ok.sort(key=lambda r:(-r['density'],r['id']))
        x=ok[0]
        print(group,label,len(ok),x['id'],x['n'],x['win'],*(str(list(x[k].values())) for k in ks))
        selected.append(x['id'])
    if group=='general':
        add('small',lambda r,m,s,c,o: r['n']==1 and r['area']<150 and o['tp']==1 and c['tp'] and m['tp'] and s['tp']==0)
        add('dense',lambda r,m,s,c,o: 4<=r['n']<=10 and o['fn']==0 and m['fn']>=1 and c['fn']>=1 and o['fp']==0)
        add('partial',lambda r,m,s,c,o: r['n']==1 and m['tp'] and c['tp'] and m['miss']>20 and o['miss']<9 and o['iou']>c['iou']+6)
        add('counter',lambda r,m,s,c,o: r['n']<4 and c['fn']==0 and c['fp']==0 and o['fn'] and c['iou']>o['iou']+15)
    elif group=='special':
        add('false',lambda r,f,u,g,o: 1<=r['n']<=4 and o['fp']==o['fn']==0 and g['fp']+u['fp']>=1 and f['fp'] and o['iou']>70)
        add('touch',lambda r,f,u,g,o: 2<=r['n']<=6 and o['fp']==o['fn']==0 and u['fn'] and g['tp'] and o['iou']>65)
        add('large',lambda r,f,u,g,o: r['large'] and o['tp'] and o['iou']>g['iou']+10 and o['iou']>50)
        add('counter',lambda r,f,u,g,o: 1<=r['n']<=8 and g['fn']==0 and o['fn'] and g['iou']>o['iou']+10)
    elif group=='ablate':
        add('specialist',lambda r,t,s,d,o:r['large'] and t['fn']>o['fn'] and s['fn']>o['fn'] and o['iou']>s['iou']+10)
        add('recover',lambda r,t,s,d,o:r['large'] and t['fn']>o['fn'] and o['iou']>t['iou']+15 and s['fn']==o['fn'])
        add('student',lambda r,t,s,d,o:2<=r['n']<=7 and d['fn'] and o['fn']==o['fp']==0 and o['iou']>d['iou']+10)
        add('counter',lambda r,t,s,d,o: t['fp']<o['fp'] and t['iou']>o['iou']+5)
    else:
        add('false',lambda r,d,l,b,w: r['n']<=3 and d['fp'] and l['fp'] and w['fn']==w['fp']==0 and w['iou']>=60)
        add('weak',lambda r,d,l,b,w:w['tp']>b['tp'] and w['iou']>b['iou']+5 and w['fp']==0)
        add('clutter',lambda r,d,l,b,w:w['fp']>b['fp'] and w['tp']==b['tp'])
        add('counter',lambda r,d,l,b,w:w['fn'] and d['fn']<w['fn'] and l['fn']<w['fn'] and w['iou']<l['iou'])
    return selected
names=dict(maskrcnn='Mask R-CNN',solo='SOLO',cat='CAT 增强版',half_trim='TG-ShipNet',unet='UNet++',cfar='DFSS-A0',gcba='GCBANet',single='TG-ShipNet-G',shared='共享 DGS',dw='逐通道学生',dacf='DACF-Net',lfg='LFG-Net',both_base='弱对比＋杂波',weak_base='弱对比采样')
GT=(86,195,255);HIT=(26,222,162);MISS=(255,60,107);OVER=(255,187,31)
def paint(gray,r,ks,a):
    x,y,side=r['win'];assert gray.shape==(r['h'],r['w'])
    def plane(ms):
        z=mu.decode(mu.merge(ms)) if ms else np.zeros_like(gray)
        assert np.sum(z)==np.sum(z[max(0,y):y+side,max(0,x):x+side])
        return z.astype(bool)
    gt=plane(r['gt'])
    for k in ['truth']+ks:
        rgb=np.repeat(gray[:,:,None],3,axis=2)
        if k=='truth':items=[(gt,GT)]
        else:
            dt=plane(r['dt'][k])
            items=[(gt&dt,HIT),(gt&~dt,MISS),(~gt&dt,OVER)]
        for z,col in items:rgb[z]=(.22*rgb[z]+.78*np.array(col)).round().astype('u1')
        raw=Image.fromarray(rgb)
        crop=raw.crop((x,y,x+side,y+side))
        yield crop.resize((496,496),Image.Resampling.LANCZOS if side>496 else Image.Resampling.NEAREST)
def make(a,name,z):
    if name=='hrs':arc=Archive(a.root)
    else:
        v=hashlib.sha256()
        for r in z.values():v.update(hashlib.sha256((a.data/'images'/r['name']).read_bytes()).digest())
        assert v.hexdigest()==read(D/'sar_domain_train_20261223/results/split_ssdd.json')['splits']['test']['jpg']
    for g in (('general','special','ablate') if name=='hrs' else ['ssdd']):
        ks=panels[g]
        ids=choices(g,z);assert len(ids)==4
        font=ImageFont.truetype(str(a.font),42)
        small=ImageFont.truetype(str(a.font),39)
        img=Image.new('RGB',(2544,2408),'white')
        draw=ImageDraw.Draw(img)
        def label(cx,cy,s,font=font):
            draw.text((cx,cy),s,font=font,anchor='mm',fill='black')
        for j,k in enumerate(['truth']+ks):
            label(248+j*512,35,'SAR 与标注' if not j else names[k])
        for j,(item,c) in enumerate([('真实前景',GT),('正确覆盖',HIT),('分割缺失',MISS),('预测外溢',OVER)]):
            x=28+400*j
            draw.rectangle((x,2342,x+50,2383),fill=c)
            label(x+180,2362,item,small)
        label(2055,2362,'图下数字依次为检出／虚警／漏警',small)
        checks=[]
        for ii,i in enumerate(ids):
            r=z[i];top=80+ii*562
            gray=arc.image(r['name']) if name=='hrs' else cv2.imdecode(np.fromfile(a.data/'images'/r['name'],'u1'),0)
            for j,tile in enumerate(paint(gray,r,ks,a)):
                img.paste(tile,(512*j,top))
                if j==0:s='ID %s  ·  %s 艘'%(i,r['n'])
                else:
                    t=r[ks[j-1]];s='%d  /  %d  /  %d'%(t['tp'],t['fp'],t['fn'])
                label(512*j+248,top+523,s,small)
            checks.append({k:r[k] for k in ['id','n','win','area']+ks})
        path=a.out/('qual_'+g+'.png');img.save(path,dpi=(414,414))
        audit[g]=dict(source=name,images=checks,png=sha(path))
        print(g,ids,flush=True)
    if name=='hrs':arc.close()
if __name__=='__main__':
    audit={};a=parse()
    a.out.mkdir(parents=True,exist_ok=True)
    run(a)
    audit.update(source=sha(Path(__file__)),pins=pins)
    (a.out/'figure_trace.json').write_text(json.dumps(audit,indent=2),encoding='utf8')

