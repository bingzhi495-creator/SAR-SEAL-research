"""Generate private pixels and original-image instance statistics. No illustrative predictions."""
from pathlib import Path
import argparse,sys,json
import numpy as np,cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import diagnostics as dx
from diagnostics import ev,read,digest,group,rle,mu
from cases import Archive,pack,crop_rle
RES=HERE/'results'
LABELS={'cfar':'OS-CFAR','dfss':'DFSS','gcba':'GCBANet','cat':'CAT 增强版','cat_base':'CAT 普通版',
    'unet_clean':'UNet++','unet_edge':'边界头','freq':'散射门控','freq_edge':'门控 + 边界','sbrf':'SBRF-UNet++',
    'deep_pair':'原自研组合','deep_opt':'原含 RF 扩展','query':'查询评分','discover':'新增检测分支',
    'joint':'检测 + 查询','query_size':'查询 + 尺度校准','joint_size':'自研完整组合'}
def select(db,coast,private):
    anns=group(db['annotations'])
    pics={r['id']:r['file_name'] for r in db['images']}
    old=read(private/'diag/deep_pair.json')
    now=read(private/'diag/joint_size.json')
    plans=[(1766,'微弱小目标'),(230,'狭长船体'),(935,'邻船粘连'),(446,'密集停泊'),
           (1794,'亮杂波虚警'),(1789,'弱散射漏警'),(1657,'候选差异'),(1644,'额外虚警')]
    near=[]
    for i,rows in anns.items():
        if pics[i] not in coast or not any(t['area']>=9216 for t in rows):continue
        if any(mu.area(rle(t))==0 for t in rows):continue
        a,b=old[str(i)],now[str(i)]
        near.append((i,len(rows),b['fg_omission']-a['fg_omission'],max(t['area'] for t in rows)))
    assert len(near)>10
    for title,fn in [('近岸大船',lambda z:(z[1],abs(z[3]-13500))),('近岸多船',lambda z:abs(z[1]-4)),
        ('大船覆盖改善',lambda z:z[2]),('大船持续漏警',lambda z:-z[2])]:
        hit=min([z for z in near if z[0] not in dict(plans)],key=lambda z:(fn(z),z[0]))
        plans.append((hit[0],title))
    return plans

def main(a):
    assert __debug__ and not a.out.exists()
    db,ids=ev.ground_truth(a.root/'annotations/test2017.json','test')
    ann=group(db['annotations'])
    files={v['id']:v['file_name'] for v in db['images']}
    coast={r['file_name'] for r in read(a.private/'third/shore/inshore.json')['images']}
    assert len(set(files.values())&coast)==369
    meta={};sources={}
    def add(tag,f,pin):
        if tag in LABELS:
            assert digest(f)==pin,tag
            sources[tag]=group(read(f))
            meta[tag]=LABELS[tag]
    a.cats=['cat','cat_base']
    for k,(_,p,h,_) in dx.inputs(a).items():add(k,p,h)
    for k,v in read(RES/'local_sar.json')['systems'].items():add(k,a.private/'local'/(k+'.json'),v['coco_sha256'])
    for k,v in read(RES/'system_exports.json')['systems'].items():add(k,a.private/'pred_test'/(k+'.json'),v['coco'])
    for k,f,p in [('gcba','gcba','gcba.json'),('cfar','dfss_a0','fast/cfar.json'),('dfss','dfss','out/dfss.json')]:
        if k=='dfss' and a.preview:continue
        add(k,a.private/'third'/p,read(RES/(f+'.json'))['systems'][k]['pred_sha256'])
    assert set(meta)==set(LABELS)-({'dfss'} if a.preview else set())
    panels=[]
    base=Archive(a.root)
    try:
        for iid,title in select(db,coast,a.private):
            g=[rle(r) for r in ann[iid]]
            gt=dx.truth(g)
            xywh=mu.toBbox(g)
            lo=xywh[:,:2].min(0);hi=(xywh[:,:2]+xywh[:,2:]).max(0)
            size=int(np.clip(np.ceil((1.34*(hi-lo).max()+14)/4)*4,64,800))
            pos=np.clip(np.rint((lo+hi-size)/2).astype(int),0,800-size)
            x,y=pos.tolist();win=[x,y,size]
            img=base.image(files[iid])
            truth=[crop_rle(v,win) for v in g]
            assert all(truth) and all(int(np.diff(np.array(m).reshape(-1,2)).sum())==int(mu.area(t)) for m,t in zip(truth,g))
            panel=dict(id=iid,title=title,truth=truth,n=len(g),shore='近岸' if files[iid] in coast else '离岸',
                size=size,window=win,image=pack(img[y:y+size,x:x+size]),
                thumb=pack(cv2.resize(img,(320,320),interpolation=cv2.INTER_AREA)),layers={},stats={})
            for k,d in sources.items():
                q=dx.match(gt,d[iid]);scores,pred=q[:2]
                rows=[]
                for j,v in enumerate(pred):
                    if scores[j]<.1:break
                    spans=crop_rle(v,win)
                    if spans:rows.append([float(scores[j]),spans,int(q[-2][j])])
                stat={}
                for cut in (.1,.3,.5,.76):
                    cnt=int((scores>=cut).sum())
                    rec,z=dx.scene(gt,q,cnt,details=True)
                    f=dx.describe(rec,cut)
                    stat[str(cut)]=[f[v] for v in ['tp','fp','fn','merged_pairs','split_gt','fp_bg','fp_localization','fp_duplicate','fg_omission','fg_commission','fg_iou']]
                panel['layers'][k]=rows;panel['stats'][k]=stat
            panels.append(panel)
            print(title,iid,panel['shore'],panel['n'],size,*[panel['stats'][v]['0.3'][:3] for v in ('deep_pair','joint_size','deep_opt')],flush=True)
    finally:base.close()
    with a.out.open('x',encoding='utf8') as f:
        json.dump(dict(panels=panels,models=meta),f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print('VERIFIED',len(meta),len(panels))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','bank','pred-root','private','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--preview',action='store_true')
    main(p.parse_args())
