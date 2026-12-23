"""Check independent validation detector and mask metrics. Lock one added branch."""
from pathlib import Path
import argparse,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_design_20261222'))
import box_eval,assemble
from crops import digest,save,read,roster

def run(a):
    import evaluate as ev
    gt,g=ev.ground_truth(a.root/'annotations/train2017.json','val')
    assert len(gt['annotations'])==1912 and len(g)==552
    report=read(a.report)
    assert report['split']=='val' and len(report['results'])==10
    results={}
    src=digest(HERE/'discovery.py')
    prog=digest(HERE/'discovery_masks.py')
    for arm in ['old','00','01','10','11']:
        inp=a.disco/(arm+'_val')
        meta=read(inp/'infer.json')
        assert meta['source']==src and meta['sha256']==digest(inp/'multi.json')
        history=None
        if arm!='old':
            history=read(a.disco/arm/'training.json')
            assert history['weights']==meta['weights']==digest(a.disco/arm/'ema.pt') and history['source']==src
        z=read(inp/'multi.json')
        pred=a.out/(arm+'_val')
        rec=read(pred/'receipt.json')
        assert rec['source']==prog and digest(pred/'boxes.json')==rec['boxes']
        both=read(pred/'boxes.json')
        assert both['meta']['sources'][-1]==meta['sha256'] and set(z)==set(both['data'])
        for k,v in rec['outputs'].items():
            assert report['results'][arm+'_'+k]['sha256']==v==digest(a.out/'pred'/(arm+'_'+k+'.jsonl'))
        row={}
        for name,data in [('single',z),('fused',both['data'])]:
            rows=[]
            for i,b in data.items():
                for x,y,u,v,s in b:
                    if name=='single':
                        u=min(800,u+1);v=min(800,v+1)
                    rows.append(dict(image_id=int(i),category_id=1,score=s,bbox=[x,y,u-x,v-y]))
            scores=box_eval.official(gt,rows)
            row[name]=dict(boxes=len(rows),metrics=scores[0])
        row['train']=history;row['infer']=meta;row['receipt']=rec
        for k in ('plain','joint'):row[k]=report['results'][arm+'_'+k]['metrics']
        results[arm]=row
        print(arm,row['single']['metrics'],row['plain']['AP'],row['joint']['AP'],flush=True)
    pick=max(['00','01','10','11'],key=lambda k:results[k]['plain']['AP'])
    save(a.lock,dict(arm=pick,weights=results[pick]['infer']['weights'],source=src,mask_program=prog,
        selector=digest(Path(__file__)),rule='highest mask AP with fixed original downstream scoring, excluding old',
        split='val',report=digest(a.report),arms=results))
    print('LOCKED',pick,digest(a.lock))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','report','out','disco','lock'):p.add_argument('--'+key,required=True,type=Path)
    run(p.parse_args())
