"""Recompute actual local scores by direct indexing and replay aggregate denominator checks."""
from pathlib import Path
import sys

import numpy as np

from measure import HERE,ROOT,block_average,local_domain,peaks,read,scene_inputs,write
from affine import Affine


def check_day(day,filename):
    bands,origin,_,_,_,_=scene_inputs(day)
    report=read(HERE/filename)
    locked=read(HERE/'thresholds.json')
    shapes={60:(25,9),120:(13,5)}
    domains={s:local_domain(mask,*shapes[s]) for s,(_,mask) in bands.items()}
    common=domains[120][0] & (block_average(domains[60][0],2)==1)
    assert report['domain']['common_cells_120m']==int(np.count_nonzero(common))
    area=report['domain']['common_area_km2']
    assert np.isclose(area,int(common.sum())*.0144)
    ships=report['domain']['common_refs']['ship']
    results={}
    for scale,(chan,valid) in bands.items():
        width,guard=shapes[scale]
        half=width//2
        domain=common if scale==120 else common.repeat(2,0).repeat(2,1)
        for name,arr in chan.items():
            k=f'{name}_{scale}m'
            kept=peaks(arr,valid,domain,domains[scale][1],width,guard,origin*Affine.scale(scale//10))
            expected=report['methods'][k]
            assert len(kept)==expected['positive_peaks']
            sel=np.unique(np.r_[np.arange(min(32,len(kept))),np.linspace(0,len(kept)-1,64,dtype=int)])
            errors=[]
            for i in sel:
                _,z,_,_,r,c,_,_=kept[i]
                r0,r1=max(0,r-half),min(arr.shape[0],r+half+1)
                c0,c1=max(0,c-half),min(arr.shape[1],c+half+1)
                ry,cx=np.ogrid[r0:r1,c0:c1]
                use=valid[r0:r1,c0:c1] & ((abs(ry-r)>guard//2)|(abs(cx-c)>guard//2))
                bg=10*np.log10(arr[r0:r1,c0:c1][use])
                direct=(10*np.log10(arr[r,c])-bg.mean())/bg.std()
                errors.append(abs(z-direct))
            assert max(errors)<1e-4
            for name_op,op in expected['outcomes'].items():
                cutoff=locked[k][name_op]
                if cutoff is None:
                    assert op is None
                    continue
                n=sum(x[1]>=cutoff for x in kept)
                assert n==sum(op['breakdown'].values()) and op['tp']+op['fn']==ships
                assert np.isclose(op['fp_per_1000_km2'],1000*op['fp']/area)
            results[k]=dict(checked_direct_ring_scores=len(sel),max_absolute_score_error=max(errors))
    return results


if __name__=='__main__':
    checks={d:check_day(d,f) for d,f in [('20200719','calibration.json'),('20200724','development.json')]}
    external=read(HERE/'external.json'); src=read(ROOT/'denmark_rd_blind_search'/'results.json')
    for channel,methods in external['methods'].items():
        for radius in (120,240):
            current=methods['fixed_four'][str(radius)]
            previous=src['outcomes'][channel]['z4'][f'within_{radius}m']
            assert current['matched']==previous['reference_matches'] and current['unassociated']==previous['unassociated_alerts']
    write('verification.json',dict(july=checks,independent_pass_fixed_four_comparisons=4))
