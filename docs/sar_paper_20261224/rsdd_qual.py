"""Paired Instance-RSDD diagnostics. Restrict all inference records to the 166 common test images."""
from pathlib import Path
from hashlib import sha256
import json,sys,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import qualitative as q
from qualitative import Image,ImageFont,ImageDraw,np,cv2,read,sha,verify,rows,pins,assess,paint,window
R=HERE.parent/'sar_repeat_20261223/results'
O=HERE.parent/'sar_domain_train_20261223/results'
K=['cat','rsdd','equal','scene']
def prepare(a):
    p={};dbs={};pred={};metrics={}
    for k in ('rsdd','equal','scene'):
        ref=read((O if k=='rsdd' else R)/('split_'+k+'.json'))['splits']['test']
        dbs[k]=read(verify(a.local/k/'test.json',ref['sha256'],'annotations_'+k))
        x=read(R/'size_matched.json')['control'][0] if k=='equal' else read(R/('ours_'+k+'_0.json'))
        run=x['account' if k=='equal' else 'run']
        metrics[k]=(x if k=='equal' else x['paired166'])['metrics']
        t=run['inference']
        assert t['domain']==k and t['split']=='test' and t['profile']=='native'
        assert run['train']['det']['seed']==9201 and run['train']['mask']['seed']==9513
        assert t['jpg']==ref['jpg']
        pred[k]=rows(verify((a.base if k=='rsdd' else a.local)/(k+'_test_both')/'cal.jsonl',t['outputs']['cal'],k))
        assert set(pred[k])=={v['id'] for v in dbs[k]['images']}
    x=read(R/'cat_scene_0.json')
    pred['cat']=rows(verify(a.local/'cat_scene_test/cat4.jsonl',x['prediction']['outputs']['cat4'],'cat'))
    assert set(pred['cat'])==set(pred['scene'])
    db=dbs['equal'];ids={r['id'] for r in db['images']}
    assert ids==set(pred['scene'])&set(pred['rsdd']) and len(ids)==166 and len(db['annotations'])==193
    assert len({r['acquisition_group'] for r in db['images']})==25
    for k in ('rsdd','scene'):
        for key,idx in [('images','id'),('annotations','image_id')]:
            sort=lambda x:sorted(x,key=lambda l:l['id'])
            assert sort(db[key])==sort(r for r in dbs[k][key] if r[idx] in ids)
    hh=sha256()
    for im in db['images']:
        hh.update(sha256((a.local/'equal/images'/im['file_name']).read_bytes()).digest())
    assert hh.hexdigest()==read(R/'split_equal.json')['splits']['test']['jpg']
    z=assess(db,pred)
    for k in K:
        tt={key.upper():sum(v[k][key] for v in z.values()) for key in ('tp','fp','fn')}
        print(k,tt)
        if k!='cat':assert all(metrics[k][key]==val for key,val in tt.items())
    return z
def select(z):
    picked=[]
    for r in z.values():
        r['win']=window(r,K)
        r['density']=r['area']**.5/r['win'][2]
    ids=[25,192,116,109]
    assert z[25]['equal']['tp']>z[25]['scene']['tp']
    assert z[192]['rsdd']['fp']>z[192]['equal']['fp']
    assert z[116]['scene']['iou']<z[116]['equal']['iou'] and z[109]['scene']['iou']>z[109]['equal']['iou']
    return ids
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','base','font','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    z=prepare(a)
    ids=select(z)
    ks=K;names=dict(cat='CAT 隔离',rsdd='公开同景',equal='配平同景',scene='按景隔离')
    GT,HIT,MISS,OVER=q.GT,q.HIT,q.MISS,q.OVER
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
        gray=cv2.imdecode(np.fromfile(a.local/'equal'/'images'/r['name'],'u1'),0)
        for j,tile in enumerate(paint(gray,r,ks,a)):
            img.paste(tile,(512*j,top))
            if j==0:s='ID %s  ·  %s 艘'%(i,r['n'])
            else:
                t=r[ks[j-1]];s='%d  /  %d  /  %d'%(t['tp'],t['fp'],t['fn'])
            label(512*j+248,top+523,s,small)
        checks.append({k:r[k] for k in ['id','n','win','area']+ks})
    path=a.out/'qual_rsdd.png';img.save(path,dpi=(414,414))

    audit=dict(inputs=pins,source=sha(Path(__file__)),drawing=sha(HERE/'qualitative.py'),images=checks,png=sha(path))
    (a.out/'rsdd_trace.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(checks)
