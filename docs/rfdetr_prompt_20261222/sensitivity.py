"""Post-plan, image-only sensitivity. The full locked score is always primary."""
from pathlib import Path
import argparse,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import split_audit as audit

def save(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)

def select(a):
    files,allnames,_,_=audit.checked_rosters(a.work,a.published)
    jpeg,gray,_=audit.image_hashes(a.root,allnames)
    def choose(values):
        block={values[name] for name in files['train']|files['val']}
        seen=set()
        out=[]
        for name in sorted(files['test']):
            h=values[name]
            if h in block or h in seen:continue
            seen.add(h)
            out.append(name)
        return out
    names=choose(gray)
    assert names==choose(jpeg)
    note=dict(method='Exclude exact image matches to train or val. Keep lexically first test copy, COCO unchanged.',
              based_on='JPEG bytes and decoded gray values, independently identical selection',
              original=1962,kept=len(names),removed=1962-len(names),sorted_names_sha256=audit.ordered_digest(names))
    save(a.private,names)
    save(a.out,note)
    print(note)

def evaluate(a):
    import evaluate as ev
    from overlap import summarize
    note=json.loads(a.selection.read_bytes())
    keep=json.loads(a.private.read_bytes())
    assert len(keep)==len(set(keep))==note['kept'] and audit.ordered_digest(keep)==note['sorted_names_sha256']
    report=json.loads(a.report.read_bytes())
    assert report['split']=='test' and report['base']=='ref'
    db,groups=ev.ground_truth(a.gt,'test')
    names=set(keep)
    images=[i for i in db['images'] if i['file_name'] in names]
    ids={i['id'] for i in images}
    assert len(ids)==len(keep)
    anns=[t for t in db['annotations'] if t['image_id'] in ids]
    gt=dict(db,images=images,annotations=anns)
    results={}
    for name in ['ref','weak_q']:
        full=report['results'][name]
        pred,_,_=ev.read_detections(a.directory/(name+'.jsonl'),groups,full['sha256'])
        score=summarize(gt,pred)
        score['AP_change_from_full']=score['metrics']['AP']-full['metrics']['AP']
        results[name]=score
    out=dict(selection=note,scope='sensitivity only, full official result remains primary',
             full_sha256=ev.digest(a.report),annotations=len(anns),results=results,
             delta_AP=results['weak_q']['metrics']['AP']-results['ref']['metrics']['AP'])
    save(a.out,out)
    print(len(ids),len(anns),out['delta_AP'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    q=p.add_subparsers(dest='action',required=True)
    for action,fields in [('select',['root','work','published']),('score',['gt','directory','selection','report'])]:
        parser=q.add_parser(action)
        for k in fields+['private','out']:parser.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    (select if a.action=='select' else evaluate)(a)
