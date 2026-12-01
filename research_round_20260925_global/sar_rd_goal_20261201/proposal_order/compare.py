"""Replace only the field used to select a local maximum, holding the July measurement pipeline fixed."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
sys.dont_write_bytecode=True

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent;PRIOR=HERE.parent/'physical_scale_workpoint'
sys.path.insert(0,str(PRIOR))
import measure

ORDERS=('score_peak','power_peak')


def write(path,record):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf8');temp.replace(path)


def score_field(array,valid,support,counts,width,guard):
    field=np.zeros(array.shape);values=array[valid];assert np.isfinite(values).all() and np.all(values>0)
    field[valid]=10*np.log10(values);field[valid]-=np.median(field[valid]);den=np.maximum(counts,1)
    mean=(measure.box_sum(field,width)-measure.box_sum(field,guard))/den
    sq=field*field;variance=(measure.box_sum(sq,width)-measure.box_sum(sq,guard))/den-mean*mean
    use=support&(variance>1e-12);z=np.full(array.shape,-np.inf);z[use]=(field[use]-mean[use])/np.sqrt(variance[use]);return z,use


def propose(z,comparison,usable,grid):
    above=usable&(z>0);field=np.where(usable,comparison,-np.inf)
    maxima=above&(field==ndimage.maximum_filter(field,3,mode='constant',cval=-np.inf));rr,cc=np.where(maxima)
    x,y=grid*(cc+.5,rr+.5)
    points=[('water',float(z[r,c]),0,0,int(r),int(c),float(e),float(n)) for r,c,e,n in zip(rr,cc,x,y)]
    chosen=measure.suppress(points)
    assert not cKDTree(np.array([p[-2:] for p in chosen]).reshape(-1,2)).query_pairs(240)
    return maxima,chosen


def ring_z(a,valid,r,c,width,guard):
    rad=width//2;r0=max(0,r-rad);r1=min(a.shape[0],r+rad+1);c0=max(0,c-rad);c1=min(a.shape[1],c+rad+1)
    rr,cc=np.ogrid[r0:r1,c0:c1];use=valid[r0:r1,c0:c1]&((abs(rr-r)>guard//2)|(abs(cc-c)>guard//2))
    bg=10*np.log10(a[r0:r1,c0:c1][use]);return (10*np.log10(a[r,c])-bg.mean())/bg.std()


def direct_checks(array,valid,chosen,field,usable,width,guard):
    sampled=np.unique(np.r_[np.arange(min(32,len(chosen))),np.linspace(0,len(chosen)-1,min(64,len(chosen)),dtype=int)]) if chosen else []
    err=0.
    for i in sampled:
        _,score,_,_,r,c,*_=chosen[i];v=ring_z(array,valid,r,c,width,guard);err=max(err,abs(v-score))
        sl=np.s_[max(r-1,0):r+2,max(c-1,0):c+2];assert float(field[r,c])==float(field[sl][usable[sl]].max())
    assert err<1e-5
    return dict(checked=len(sampled),direct_ring_score_max_abs_error=err,chosen_centers_are_local_maxima=True)


def compare_centers(a,b):
    out={}
    for name,threshold in [('positive',0.),('z4',4.)]:
        aa={(p[4],p[5]) for p in a if p[1]>=threshold};bb={(p[4],p[5]) for p in b if p[1]>=threshold}
        out[name]=dict(score_centers=len(aa),power_centers=len(bb),identical_centers=len(aa&bb),score_only=len(aa-bb),power_only=len(bb-aa))
    return out


def independent_association(events,calls,original_marks):
    # This experiment uses one mosaic per method, so cross-tile suppression cannot apply.
    assert {row[2] for row in calls}<={'mosaic'}
    refs=np.array([r[1] for r in events]);tree=cKDTree(refs);taken=set();ships=[];kinds=[]
    for score,p,_ in sorted(calls,key=lambda item:-item[0]):
        nearby=sorted(tree.query_ball_point(p,200),key=lambda i:np.linalg.norm(p-refs[i]))
        matching=[i for i in nearby if events[i][0]=='ship'];free=next((i for i in matching if i not in taken),None)
        roles={events[i][0] for i in nearby}
        if free is not None:
            taken.add(free);ships.append((score,free));role='tp'
        elif matching:role='duplicate'
        elif 'uncertain' in roles:role='ignored'
        elif 'nonship' in roles:role='explicit_nonship'
        else:role='unmatched'
        kinds.append((score,role))
    assert kinds==original_marks
    return ships


def run(day,fixed=None):
    # One read of each measured July grid serves both exact-spacing proposal strategies.
    bundle=measure.scene_inputs(day,'VH');bands=bundle[0];by_array={id(a):f'{name}_{scale}m' for scale,(data,_) in bands.items() for name,a in data.items()}
    original=measure.peaks;matcher=measure.mark_scene;cache={};diagnostics={};result={};working={};matched={};marked={};active=None
    def lookup(*args):return (*bundle[:-1],bundle[-1].copy())
    def get_peaks(array,valid,support,count,width,guard,grid):
        nonlocal active
        k=by_array[id(array)]
        active=k
        if k not in cache:
            z,use=score_field(array,valid,support,count,width,guard)
            score_mask,score=propose(z,z,use,grid);power_mask,power=propose(z,array,use,grid)
            reference=original(array,valid,support,count,width,guard,grid)
            assert score==reference
            cache[k]={'score_peak':score,'power_peak':power}
            diagnostics[k]=dict(common_interior_cells=int(support.sum()),nonzero_variance_cells=int(use.sum()),eligible_positive_centers=int((z>0).sum()),
                score_peak_before_240m=int(score_mask.sum()),power_peak_before_240m=int(power_mask.sum()),
                identical_centers_before_240m=int((score_mask&power_mask).sum()),after_dedup=compare_centers(score,power),
                old_route_all_ranked_positions_and_score_bits_equal=True,
                independent_checks={ORDERS[0]:direct_checks(array,valid,score,z,use,width,guard),ORDERS[1]:direct_checks(array,valid,power,array,use,width,guard)})
        return cache[k][order]
    def score_calls(events,calls):
        marks,merged=matcher(events,calls);assert merged==0
        matched[order,active]=independent_association(events,calls,marks)
        marked[order,active]=marks
        return marks,merged
    for order in ORDERS:
        with patch.object(measure,'scene_inputs',lookup),patch.object(measure,'peaks',get_peaks),patch.object(measure,'mark_scene',score_calls):
            record,ops=measure.run_day(day,None if fixed is None else fixed[order],'VH')
        result[order]=record;working[order]=ops
    assert result['power_peak']['domain']==result['score_peak']['domain']
    prev=measure.read(PRIOR/('calibration.json' if fixed is None else 'development.json'))
    assert json.loads(json.dumps(result['score_peak']))==prev
    assert working['score_peak']==measure.read(PRIOR/'thresholds.json')
    common=result['score_peak']['domain']
    for k in diagnostics:
        overlap={}
        for op in ('strict','recall_80','fixed_four','all_positive'):
            cut=[working[q][k].get(op,0.) for q in ORDERS]
            if None in cut:overlap[op]=None;continue
            a,b=[{ident for score,ident in matched[q,k] if score>=c} for q,c in zip(ORDERS,cut)]
            overlap[op]=dict(both=len(a&b),only_score_peak=len(a-b),only_power_peak=len(b-a))
            for q,count in zip(ORDERS,(len(a),len(b))):
                method=result[q]['methods'][k];stats=method['all_peaks'] if op=='all_positive' else method['outcomes'][op]
                assert count==stats['tp']
        diagnostics[k]['reference_ship_overlap']=overlap
        applied={}
        for name in ORDERS:
            c=working[name][k]['strict']
            applied[name]=None if c is None else {q:measure.metrics(Counter(t for s,t in marked[q,k] if s>=c),
                common['common_refs']['ship'],common['common_area_km2'],c) for q in ORDERS}
            if c is not None:assert applied[name][name]==result[name]['methods'][k]['outcomes']['strict']
        diagnostics[k]['same_calibration_strict_cutoff_applied_to_both_peak_rules']=applied
    return dict(date=day,domain=common,methods={o:v['methods'] for o,v in result.items()},proposal_diagnostics=diagnostics,
                old_public_result_exact=True,old_locked_thresholds_exact=True,operational_false_alert_density=None),working


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('calibration','development'));opt=p.parse_args()
    if opt.stage=='calibration':
        record,locks=run('20200719');write(HERE/'calibration.json',record)
        write(HERE/'thresholds.json',dict(calibration_day='20200719',later_labels_used=False,thresholds=locks))
    else:
        lock=HERE/'thresholds.json';v=measure.read(lock);assert v['calibration_day']=='20200719' and not v['later_labels_used']
        record,_=run('20200724',v['thresholds']);record['thresholds_sha256']=hashlib.sha256(lock.read_bytes()).hexdigest()
        write(HERE/'development.json',record)


if __name__=='__main__':main()
