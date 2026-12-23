"""Audit completed runs and the local report without copying any individual masks into the public record."""
import csv,sys,argparse,itertools
from pathlib import Path
import numpy as np
import fitz
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from records import D,KEYS,read,save,digest,inventory,tag

def check(data,out):
    root=HERE/'results'
    docs={k:read(root/('bench_'+k+'.json')) for k in (*D,'common')}
    allpins={}
    for d,x in docs.items():
        for name,pin in x['hashes'].items():
            f=root/name
            if name.startswith('test_'):f=HERE.parent/'sar_transfer_20261223'/'results'/name
            assert digest(f)==pin
            allpins[name]=pin
        assert x['source']==digest(HERE/'summary.py')
        for key,v in x['results'].items():
            expected=1 if key.startswith('maskrcnn') or key=='frozen' else 3
            assert v['n']==expected
            for k in KEYS:
                block=v['metrics'][k]
                if block is None:
                    assert k=='APl' and d in ('scene','common')
                    continue
                assert len(block['values'])==expected
                assert abs(np.mean(block['values'])-block['mean'])<1e-9
                if expected>1:assert abs(np.std(block['values'],ddof=1)-block['sd'])<1e-9
            for k in ['TP','FP','FN']:
                assert np.array_equal(np.sum([u[k]['values'] for u in v['subgroups'].values()],axis=0),v['metrics'][k]['values'])
            assert np.all(np.array(v['metrics']['TP']['values'])+v['metrics']['FN']['values']==x['instances'])
        for v in x['contrasts'].values():
            a,b=[np.asarray(x['results'][k]['metrics']['AP']['values']) for k in v['direction']]
            assert np.allclose(a[:v['n']]-b[:v['n']],v['difference']['values'])
    with fitz.open(str(data/'SAR_repeat.pdf')) as doc:
        assert doc.page_count==6 and len(doc.get_toc())==6
        assert all(len(doc[n].get_text())>200 for n in range(3))
        charts={}
        for j,d in enumerate(D,3):
            info=read(data/(d+'.json'))
            assert not info['layout_preview'] and info['first_training_pair']
            assert info['source']==digest(HERE/'examples.py') and info['ground_truth']==inventory(d)['test']['sha256']
            for kind in ['pdf','png']:assert info[kind]==digest(data/(d+'.'+kind))
            ours=read(root/('ours_'+d+'_0.json'))['run']
            cat=read(root/('cat_'+d+'_0.json'))
            assert ours['train']['det']['seed']==cat['training']['seed']==9201 and ours['train']['mask']['seed']==9513
            assert info['predictions']['external']==cat['prediction']['outputs']['cat4']
            assert info['predictions']['method']==ours['inference']['outputs']['cal']
            assert len(info['cases'])==4
            with fitz.open(str(data/(d+'.pdf'))) as page:
                assert doc[j].get_pixmap().samples==page[0].get_pixmap().samples
            charts[d]=dict(first_pair_verified=True,number_cases=len(info['cases']),replay_equal=True)
    table=list(csv.DictReader((data/'metrics.csv').open(encoding='utf-8-sig')))
    budgets=list(csv.DictReader((data/'budgets.csv').open(encoding='utf-8-sig')))
    assert len(budgets)==12
    assert len(table)==sum(3*v['n'] for x in docs.values() for v in x['results'].values())
    assert len({tuple(list(t.values())[:4]) for t in table})==len(table)
    p=0
    for x in docs.values():
        for v in x['results'].values():
            for k in [v['metrics'],*v['subgroups'].values()]:
                for n in range(v['n']):
                    t=table[p];p+=1
                    for item in ('AP','AP50','AP75','APs','APm','APl','AR100','FP','FN','recall','omission','spill','fgIoU'):
                        if k[item] is None:assert t[item]==''
                        else:assert float(t[item])==k[item]['values'][n]
    p=0
    for d in D:
        for h in ('det','mask'):
            assert len({read(root/('ours_'+d+'_'+str(i)+'.json'))['run']['train'][h]['weights'] for i in range(3)})==3
        for i in range(3):
            for m in (['cat','maskrcnn'] if i==0 else ['cat']):
                v=read(root/(m+'_'+d+'_'+str(i)+'.json'))
                assert v['budget']['actual']<=v['budget']['target'] and v['training']['seed']==9201+101*i
                assert v['prediction']['outputs'][m+'4']!=v['prediction']['outputs'][m]
                assert float(budgets[p]['外部秒数'])==v['budget']['actual']
                assert int(budgets[p]['外部步数'])==v['training']['steps']
                assert float(budgets[p]['外部四视图AP'])==v['views'][m+'4']['metrics']['AP']
                p+=1
    artifact=dict(charts=charts,record_count=len(table),budget_rows=len(budgets),sources=allpins,
                  summary_hashes={d:digest(root/('bench_'+d+'.json')) for d in docs},
                  scripts={name:digest(HERE/name) for name in ('tables.py','verify.py','examples.py')})
    save(out,artifact)
    print('CHECKED',len(table),len(budgets),charts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();check(a.data,a.out)
