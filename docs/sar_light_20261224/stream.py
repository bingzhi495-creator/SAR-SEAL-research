"""A separately timed, texture-stratified, image-only historical check. No tuning."""
from pathlib import Path
import json,sys,hashlib,random,math
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from deployment import Deploy,v,np,read,save,digest,p,sync,torch,dispatch,R
from timing_base import args
from switch import texture,choose

def refs(a):
    # Input frames are checked byte-for-byte against the prior evaluation run.
    info=read(R/'test_pred.json')
    old=a.cache/'vtest';ext=a.prior/'test0'
    rec=read(old/'receipt.json');low=read(ext/'receipt.json')
    assert rec['gray']==low['gray']==info['gray']
    assert digest(old/'candidates.jsonl')==rec['sha256']
    assert digest(ext/'low.jsonl')==low['sha']
    large={r['image_id']:r['groups']['wide_longmask'] for r in map(json.loads,(old/'candidates.jsonl').read_bytes().splitlines())}
    small=dict(map(json.loads,(ext/'low.jsonl').read_bytes().splitlines()))
    main={}
    for k in ('graph','half_trim','quick'):
        f=a.private/'test'/(k+'.jsonl')
        assert digest(f)==info['hashes'][k]
        main[k]={r['image_id']:r['coco'] for r in map(json.loads,f.read_bytes().splitlines())}
    def replay(i,k):
        if k=='base':k='graph'
        return p.route.merge(i,main[k][i],large[i],small[i],'extra')
    return replay

def run(a):
    keys=['base','graph','half_trim','adaptive','quick']
    net=Deploy(a,keys)
    arc=v.Archive(a.root)
    listing=v.roster(a.root,a.work,'test',a.manifest)
    groups={'quick':[],'half_trim':[]};h=hashlib.sha256()
    for i,name in listing.items():
        g=arc.image(name);h.update(g.tobytes())
        groups[dispatch(g,net.spec)].append(i)
    assert len(listing)==1962 and h.hexdigest()==read(R/'test_pred.json')['gray']
    assert len(groups['quick'])==read(R/'route0.json')['quick']['quiet25']==319
    seed=10401;rng=random.Random(seed);n=192
    for items in groups.values():rng.shuffle(items)
    n1=round(n*len(groups['quick'])/len(listing))
    take=groups['quick'][:n1]+groups['half_trim'][:n-n1];rng.shuffle(take)
    remain=groups['quick'][n1:]+groups['half_trim'][n-n1:]
    warmup=rng.sample(remain,8)
    assert len(set(warmup+take))==n+8
    frames=[(i,arc.image(listing[i])) for i in warmup+take];arc.close()
    tic=sync();net.prime();setup=sync()-tic
    times={k:[] for k in keys};pairs=[]
    for j,(i,g) in enumerate(frames):
        rows={}
        for k in keys[j%len(keys):]+keys[:j%len(keys)]:
            t=sync();rows[k]=net.predict(g,i,k);elapsed=sync()-t
            if j>=8:times[k].append(elapsed)
        arm=dispatch(g,net.spec)
        assert rows[arm]==rows['adaptive']
        if j>=8:pairs.append((i,arm,rows))
        if (j+1)%25==0:print(j+1,{k:round(len(t)/sum(t),3) for k,t in times.items()},flush=True)
    replay=refs(a)
    matches={k:dict(same_images=0,live=0,replay=0,same_rle=0,max_score_delta=0.) for k in keys}
    for i,arm,rows in pairs:
        for k in keys:
            q=replay(i,arm if k=='adaptive' else k)
            r=rows[k];counts=matches[k]
            counts['same_images']+=int(q==r)
            counts['live']+=len(r);counts['replay']+=len(q)
            for x,y in zip(r,q):
                counts['same_rle']+=int(x['segmentation']==y['segmentation'])
                counts['max_score_delta']=max(counts['max_score_delta'],abs(x['score']-y['score']))
    results={k:dict(params=net.params(k),fps=n/sum(t),mean_ms=sum(t)*1000/n,
                   median_ms=1000*float(np.median(t)),p95_ms=1000*float(np.percentile(t,95))) for k,t in times.items()}
    save(a.out,dict(source=digest(Path(__file__)),deployment=digest(HERE/'deployment.py'),
        compare=digest(R/'compare.json'),test_pred=digest(R/'test_pred.json'),route=digest(R/'route0.json'),
        sample=hashlib.sha256(json.dumps(take).encode()).hexdigest(),seed=seed,
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),graph_init_all_seconds=setup,
        pool=len(listing),quiet_pool=len(groups['quick']),images=n,quick=n1,warmup=8,order='cyclic',
        matches=matches,results=results))
    print('DONE',matches)
if __name__=='__main__':run(args().parse_args())
