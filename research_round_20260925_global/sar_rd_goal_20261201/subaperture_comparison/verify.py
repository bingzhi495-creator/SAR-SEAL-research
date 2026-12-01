"""Independent pulse-domain reconstruction checks and rank-based validation of aggregate results."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import rankdata
from admit import CACHE,DAYS,HERE,ROOT,write


def pulse(device):
    import torch
    sys.path.insert(0,str(ROOT/'inverse_slc_pilot'))
    from operator_pair import LocalFocus
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    rows=json.loads((CACHE/'selection.json').read_text());maximum=0.;bound=0.;n=0
    with torch.inference_mode():
        for day in DAYS:
            allrows={int(r['key']):r for r in rows if r['day']==day}
            for ix in (min(allrows),max(allrows)):
                r=allrows[ix];raw=torch.as_tensor(np.load(r['rc']),device=device,dtype=torch.complex64)
                op=LocalFocus(ET.parse(r['xml']).getroot(),ROOT/'engineering_local/safe_annotations',len(raw),device)
                # Direct evaluation on 16 deterministic rows; no azimuth FFT is used by this check.
                rr=torch.arange(11,512,32,device=device);looks=torch.zeros((4,len(rr),512),dtype=torch.complex64,device=device)
                for j,(left,right,start,stop,w,lo,frac,valid) in enumerate(op.parts):
                    z=w[rr] @ raw[:,start:stop];lo=lo[rr];frac=frac[rr]
                    looks[j%4,:,left:right]=valid[rr]*((1-frac)*z.gather(1,lo)+frac*z.gather(1,lo+1))
                c=looks.sum(0).abs().square().cpu().numpy();i=looks.abs().square().sum(0).cpu().numpy()
                with np.load(CACHE/'views'/(r['key']+'.npz')) as f:
                    for name,d in (('coherent',c),('noncoherent',i)):
                        other=f[name][rr.cpu().numpy()];maximum=max(maximum,float(np.max(np.abs(d-other))/np.max(other)))
                    bound=max(bound,float(np.max(f['coherent']-4*f['noncoherent'])/np.max(f['noncoherent'])))
                n+=1
    assert n==10 and maximum<1e-5 and bound<1e-6
    write(HERE/'pulse_check.json',dict(charts=n,azimuth_rows_per_chart=16,checked_pixels_per_method=n*16*512,
        direct_pulse_domain_vs_complex_rd_relative_max=maximum,cauchy_schwarz_bound_violation_relative_max=bound))


def ranking(y,p):
    n=int(y.sum());m=len(y)-n
    if not m or not n:return None,None
    auc=(rankdata(p)[y==1].sum()-n*(n+1)/2)/(n*m)
    idx=np.argsort(-p,kind='stable');s=p[idx];correct=np.cumsum(y[idx]);ends=np.r_[np.where(np.diff(s)!=0)[0],len(s)-1]
    ap=np.sum(np.diff(np.r_[0,correct[ends]])*(correct[ends]/(ends+1)))/n
    return auc,ap


def training_physics(device):
    import tifffile
    import torch
    sys.path.insert(0,str(ROOT))
    from phase_projection import project,agreement
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    first={}
    for r in sorted(json.loads((CACHE/'selection.json').read_text()),key=lambda v:int(v['key'])):
        if r['day'] in DAYS[:3]:
            xml=ET.parse(r['xml']).getroot();first.setdefault((r['day'],xml.findtext('SARData/SLCSwath')),(r,xml))
    tests=[]
    for sign,migrate in ((1,True),(1,False),(-1,True),(-1,False)):
        values=[]
        for r,xml in first.values():
            focus=np.abs(tifffile.imread(ROOT/'slc_local/train'/f"DB_OPENSAR_VD_{r['key']}_SLC_VH.tiff"))
            data=np.load(r['rc'],allow_pickle=False)
            rebuilt=project(data,xml,ROOT/'engineering_local/safe_annotations',sign,migrate,device=device)
            v=agreement(rebuilt,focus)
            if v is not None:values.append(v)
        tests.append(dict(sign=sign,migrate=migrate,valid=len(values),median_log_power_correlation=float(np.median(values))))
    write(HERE/'training_optics_check.json',dict(dates=list(DAYS[:3]),first_source_chart_per_scene_swath=len(first),
        uses_later_dates=False,tests=tests,diagnostic_only_after_scoring=True))


def metrics():
    report=json.loads((HERE/'results.json').read_text());sources=json.loads((HERE/'admission.json').read_text())
    with np.load(CACHE/'windows.npz') as f:
        day,y,dist,original=[f[k] for k in ('day','y','nearest_training_m','base')]
    train=np.isin(day,DAYS[:3]);hold=~train
    subsets=dict(training_three=train,**{d:day==d for d in DAYS[3:]},held_two=hold,held_two_at_least_1km=hold&(dist>=1000))
    checks=0;err=0
    def verify(predicted,group):
        nonlocal checks,err
        for k,m in subsets.items():
            v=group[k];yy=y[m];p=predicted[m]
            for score,value in zip(('auroc','average_precision'),ranking(yy,p)):
                if value is None:assert v[score] is None
                else:err=max(err,abs(v[score]-value))
            calls=p>=.5
            assert v['tp']==np.sum(calls&yy.astype(bool)) and v['fp']==np.sum(calls&(yy==0))
            assert v['tn']==np.sum(~calls&(yy==0)) and v['fn']==np.sum(~calls&yy.astype(bool));checks+=1
    with np.load(CACHE/'scores.npz') as f:
        for model in ('coherent','noncoherent','prior_stft_power'):
            vals=[]
            for seed in (11,29,47):
                p=f[f'{model}_{seed}'];verify(p,report['by_seed'][str(seed)][model]);vals.append(p)
            verify(np.mean(vals,axis=0),report['ensemble'][model])
    verify(np.full(len(y),.5),report['ensemble']['constant']);verify(original,report['ensemble']['original_proposal'])
    assert sum(v['true_vh_count'] for v in sources.values())==377 and err<1e-12
    write(HERE/'score_check.json',dict(group_model_combinations=checks,paired_examples=len(y),manual_metric_absolute_max=err,
         independent_tie_aware_auc_ap_and_confusion=True,prior_references_complete=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('pulse','metrics','training-physics'));parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.stage=='pulse':pulse(args.device)
    elif args.stage=='training-physics':training_physics(args.device)
    else:metrics()
