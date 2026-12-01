"""Select nonnegative fusion strength and operating points on July; replay only locked strengths and endpoints."""
from collections import Counter,defaultdict
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'focused_identity_full_sea'
sys.path.insert(0,str(SOURCE))
import assessment as former
from assessment import get,EARLY,LATER,scan,adapt,split,retained,reference_sets,mark,perf,report

GRID=(0.,.125,.25,.5,1.)
ARMS=('labelled','permuted')
POLICIES={'strict':'cal_strict','recall80':'cal_recall80'}


def put(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def tag(arm,strength):
    return 'baseline' if strength==0 else f'{arm}_{strength:g}'


def fuse(bank,arm,strength):
    raw=bank['baseline']
    if strength==0:return raw
    complete=bank['complete']
    base=-np.logaddexp(0.,-raw)
    s=base.copy()
    s[complete]+=strength*(np.log(2.)+bank[arm+'_only'][complete])
    assert np.array_equal(s[~complete],base[~complete])
    if strength==1:
        assert np.array_equal(s,bank[arm+'_product'])
    return s


def rows_for(data,day,area_name,refs,aff,inverse,settings):
    with np.load(data/SOURCE.name/f'{day}_vh_{area_name}.npz') as f: bank=dict(f)
    missing=~bank['complete']
    assert np.array_equal(bank['labelled_product'][missing],bank['permuted_product'][missing])
    out={}
    for arm,strength in settings:
        key=tag(arm,strength)
        if key in out:continue
        s=fuse(bank,arm,strength)
        order=np.argsort(-s,kind='stable')
        calls=np.column_stack([s[order],bank['coords'][order]])
        classified=mark(calls,refs,aff,inverse)
        assert np.array_equal(s[order],[v for v,_ in classified])
        out[key]=[(v,k,bool(ok)) for (v,k),ok in zip(classified,bank['complete'][order])]
    return out


def compact(m):
    if m is None:return None
    return {k:m[k] for k in ('tp','fn','fp','precision','recall','fp_per_1000_km2','breakdown')}


def choose(grid):
    selected={}
    for arm in ARMS:
        selected[arm]={}
        for policy,measure in POLICIES.items():
            options=[]
            for strength in GRID:
                p=grid[tag(arm,strength)][measure]
                if p is None:continue
                priority=(-p['counts']['tp'],p['counts']['fp'],strength) if policy=='strict' else (p['counts']['fp'],strength)
                options.append((priority,strength,p))
            if not options:
                selected[arm][policy]=dict(strength=0.,threshold=None,counts=None)
            else:
                _,lam,p=min(options,key=lambda z:z[0])
                selected[arm][policy]=dict(strength=lam,**p)
    return selected


def grid_points(tables,n,extent):
    out={}
    for k,values in tables.items():
        pairs=sorted([(v,s) for v,s,_ in values],key=lambda z:-z[0])
        cuts,at,_=perf(pairs,n,extent)
        out[k]={t:(dict(threshold=cuts[t],counts=compact(at(cuts[t]))) if cuts[t] is not None else None) for t in POLICIES.values()}
    return out


def by_threshold(rows,n,area,cut):
    if cut is None:return None
    pairs=sorted([(v,k) for v,k,_ in rows],key=lambda z:-z[0])
    _,at,_=perf(pairs,n,area)
    return dict(**compact(at(cut)),window=former.status(rows,cut))


def calibrate(data):
    scan.geolibs()
    sets={};pooled=defaultdict(list);totals={};dates={};meta={}
    for day in EARLY:
        _,entries,aff,inv=adapt.read_truth(day,data)
        candidates=retained(entries,data/'dense_polar_channels'/day)
        refs=[(k,p) for k,p,r,c in candidates if split(day,r,c)=='cal' and adapt.inside(r,c)]
        roles=Counter(k for k,_ in refs)
        n=roles['ship'];area=get(SOURCE/f'thresholds_vh.json')['by_day'][day]['area_km2']
        sets[day]=rows_for(data,day,'full',refs,aff,inv,[(a,s) for a in ARMS for s in GRID])
        for k,r in sets[day].items():pooled[k].extend(r)
        totals[day]=(n,area)
        pg=grid_points(sets[day],n,area)
        dates[day]=dict(grid=pg,selected=choose(pg))
        base=sets[day]['baseline']
        meta[day]=dict(registered_references=roles,area_km2=area,candidates=len(base),complete_candidates=sum(ok for _,_,ok in base),
            baseline_assigned_ship_with_complete_window=sum(ok and k=='tp' for _,k,ok in base),
            baseline_assigned_ship_with_incomplete_window=sum(not ok and k=='tp' for _,k,ok in base))
    n=sum(v[0] for v in totals.values());area=sum(v[1] for v in totals.values())
    grid=grid_points(pooled,n,area)
    source=get(SOURCE/'thresholds_vh.json')['locks']
    for arm in ARMS:
        for lam,prior in [(0.,'baseline'),(1.,arm+'_product')]:
            for measure in POLICIES.values():
                point=grid[tag(arm,lam)][measure]
                assert (None if point is None else point['threshold'])==source[prior][measure]
    locks=choose(grid)
    for d in EARLY:
        other=next(k for k in EARLY if k!=d);n1,a1=totals[other]
        transfer={}
        for arm,sel in dates[d]['selected'].items():
            transfer[arm]={}
            for pol,s in sel.items():
                transfer[arm][pol]=by_threshold(sets[other][tag(arm,s['strength'])],n1,a1,s['threshold'])
        dates[d]['held_date']=other;dates[d]['held_result']=transfer
    put('calibration.json',dict(meta=meta,by_day=dates,combined_grid=grid,combined_ships=n,combined_area_km2=area))
    put('locks.json',dict(fixed_grid=GRID,by_arm=locks,combined_ships=n,combined_area_km2=area,
         endpoint_calibration_strict_and_recall80_exact=True))


def endpoint_key(arm,lam):
    return 'baseline' if lam==0 else arm+'_product'


def evaluate(data):
    saved=get(HERE/'locks.json')
    stamp=hashlib.sha256((HERE/'locks.json').read_bytes()).hexdigest()
    locks=saved['by_arm']
    settings={('labelled',0.),('labelled',1.),('permuted',1.)}
    for arm,ds in locks.items():
        settings.update((arm,r['strength']) for r in ds.values())
    endpoints=get(SOURCE/'thresholds_vh.json')['locks']
    by_model=defaultdict(dict)
    for arm,lam in sorted(settings):
        key=tag(arm,lam)
        if lam in (0.,1.):
            by_model[key].update(endpoints[endpoint_key(arm,lam)])
        for pol,s in locks[arm].items():
            if s['strength']==lam:
                by_model[key]['selected_'+arm+'_'+pol]=s['threshold']
    # lambda0 is shared by the true- and shuffled-label paths.
    for arm,ds in locks.items():
        for pol,s in ds.items():
            key=tag(arm,s['strength'])
            by_model[key]['selected_'+arm+'_'+pol]=s['threshold']
    collected=defaultdict(lambda:defaultdict(list));total=defaultdict(lambda:[0,0.]);endpoint_checks=0
    for day in LATER:
        scopes,aff,inv=reference_sets(day,data);out={}
        old=get(SOURCE/f'metrics_{day}_vh.json')
        for scope,(refs,area) in scopes.items():
            roles=Counter(k for k,_ in refs);n=roles['ship']
            total[scope][0]+=n;total[scope][1]+=area
            bank='external' if scope.startswith('external') else 'full'
            made=rows_for(data,day,bank,refs,aff,inv,sorted(settings));rec={}
            for k,rows in made.items():
                collected[scope][k].extend(rows)
                rec[k]=report(rows,n,area,by_model[k])
            for arm,lam in [('labelled',0.),('labelled',1.),('permuted',1.)]:
                k=tag(arm,lam);label=endpoint_key(arm,lam)
                assert_endpoint(rec[k],old[scope]['models'][label]);endpoint_checks+=1
            out[scope]=dict(roles=roles,area_km2=area,models=rec)
        put(f'metrics_{day}.json',out)
    old=get(SOURCE/'pooled_vh.json');out={}
    for scope,models in collected.items():
        n,area=total[scope]
        rec={k:report(r,n,area,by_model[k]) for k,r in models.items()}
        for arm,lam in [('labelled',0.),('labelled',1.),('permuted',1.)]:
            k=tag(arm,lam);label=endpoint_key(arm,lam)
            assert_endpoint(rec[k],old[scope]['models'][label]);endpoint_checks+=1
        out[scope]=dict(ships=n,area_km2=area,models=rec)
    put('pooled.json',out)
    assert stamp==hashlib.sha256((HERE/'locks.json').read_bytes()).hexdigest()
    put('verification.json',dict(exact_prior_endpoint_comparisons=endpoint_checks,coverage_scopes=4,
        source='strict VH full-window probabilities; fallback with missing window',
        new_late_scores_only_at_july_selected_strengths=True,locked_settings_sha256=stamp,
        all_selected_alarms_and_tied_groups_independently_checked=True))


def assert_endpoint(report,expected):
    assert report['ranking']==expected['ranking']
    for key,val in expected['locked'].items():assert val==report['locked'][key]
    for key,val in expected['complete_and_fallback'].items():assert val==report['complete_and_fallback'][key]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('calibrate','evaluate'));p.add_argument('data',type=Path)
    a=p.parse_args();(calibrate if a.stage=='calibrate' else evaluate)(a.data)
