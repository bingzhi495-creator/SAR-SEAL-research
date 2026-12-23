"""Compare contour errors on the same GT ids; count recovered and newly lost targets."""
from pathlib import Path
import sys, argparse
import numpy as np
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_transfer_20261223'))
from assess import read,digest,save,predictions
from external_test import data,gt_table,instance,groups

def hits(gt,rows):
    out={}
    for i,g in gt.items():
        pred,match,_,_=instance(g,rows[i])
        for j,k in match.items():
            m=pred[j];t=g[k]
            out[i,k]=[int(mu.area(t)),int(mu.area(m)),int(mu.area(mu.merge([m,t],intersect=True)))]
    return out

def summary(db,source,fit):
    gt=gt_table(db)
    s=hits(gt,source);f=hits(gt,fit)
    common=s.keys()&f.keys()
    def stats(values):
        g,p,i=np.asarray([values[k] for k in sorted(common)]).T
        return dict(missing=100*(1-i.sum()/g.sum()),spill=100*(1-i.sum()/p.sum()),
                    pooled_iou=100*i.sum()/(g+p-i).sum(),mean_iou=100*np.mean(i/(g+p-i)))
    areas=[r['area'] for r in db['annotations']]
    return dict(shared=len(common),recovered=len(f.keys()-s.keys()),lost=len(s.keys()-f.keys()),
        missed_both=len(areas)-len(s.keys()|f.keys()),source=stats(s),fit=stats(f),
        counts=[sum(lo<=a<=hi for a in areas) for lo,hi in [(0,1024),(1024,9216),(9216,1e10)]])

def main(a):
    db,truth,receipt,systems=data(a.reference,a.domain,profiles=('native',))
    folder=a.local/(a.domain+'_test_both')
    ref=read(HERE/'results'/('test_'+a.domain+'.json'))
    assert read(folder/'receipt.json')==ref['inputs']['both']
    pred={k:r for k,_,r in predictions(folder,db)}['cal']
    out={}
    for k,sub in dict(all=db,**groups(a.reference/a.domain,a.domain,db)).items():
        t=summary(sub,systems['native_base'],pred)
        for name,key in [('source','lost'),('both','recovered')]:
            r=ref['systems'][name]
            assert (r['metrics'] if k=='all' else r['subgroups'][k])['TP']==t['shared']+t[key]
        out[k]=t
        print(k,t['recovered'],t['lost'],t['missed_both'])
    print(out['all'])
    save(a.out,dict(domain=a.domain,source=digest(Path(__file__)),truth=truth,
        outputs=[receipt['native']['outputs']['unit_cal'],ref['inputs']['both']['outputs']['cal']],tables=out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=['ssdd','rsdd'],required=True)
    main(p.parse_args())
