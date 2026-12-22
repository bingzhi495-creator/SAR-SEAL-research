"""Keep each detector's full native list. Borrow matched logits only from the two
horizontal views of each detector. Additional DEV-selected runs after anchor.py.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from anchor import (argparse, np, torch, json, sha, encode, read_native, read_view, pair_edges,
                    combine, write, RULES, raster, STOCK, QUERIES, Counter, perf_counter)


@torch.no_grad()
def run(work,output,seed):
    torch.set_num_threads(1)
    ref=work/str(seed)/"dev/last"
    assert json.loads((ref/"closed.json").read_bytes())["last_stock_exact"]==sha((ref/STOCK).read_bytes())
    sources=[work/str(s)/"views"/v for s in (seed,10405-seed) for v in ("id","h")]
    root=output/"mirror"/str(seed)
    # Factor the anchor weight from matching thresholds.
    RULES["equal"]=(.65,.60,.50,.50)
    RULES["light"]=(.65,.60,.50,.35)
    RULES["strong"]=(.65,.60,.50,.80)
    plans={"d4tight":(4,"tight"),"d4equal":(4,"equal"),"d4light":(4,"light"),
           "d4strong":(4,"strong"),"h2equal":(2,"equal"),"h2strong":(2,"strong"),
           "h2check":(2,"tight")}
    capture=["d4equal","d4tight"]
    stats={k:Counter() for k in plans}
    for k in plans:
        (root/k).mkdir(parents=True)
        if k in capture:
            (root/k/"RAW_LOGITS").mkdir()
    t=perf_counter()
    with (ref/QUERIES).open("rb") as f,(ref/STOCK).open("rb") as g:
        for i,(ql,sl) in enumerate(zip(f,g,strict=True),1):
            stock,q=json.loads(sl),json.loads(ql)
            inputs=[read_view(v,i,q["image_id"]) for v in sources]
            native,orig=read_native(ref,q,stock,inputs[0])
            edges=pair_edges(native,inputs[1:])
            maps={}
            for rule in ("tight","equal","strong","light"):
                ns=sorted(n for n,r in plans.values() if r==rule)
                maps[rule]=combine(native,edges,rule,ns)
            flat=[x for n,r in plans.values() for x in maps[r][n].values()]
            encoded=[]
            for start in range(0,len(flat),40):
                encoded.extend(raster(torch.from_numpy(np.stack(flat[start:start+40])).cuda(),(800,800)))
            pos=0
            for k,(n,r) in plans.items():
                planes=maps[r][n]
                end=pos+len(planes)
                write(root/k,i,q,stock,planes,encoded[pos:end],orig,k in capture,stats[k])
                pos=end
            assert pos==len(encoded)
            if i%200==0 or i==1:
                print(seed,i,round(perf_counter()-t,2),flush=True)
    assert i==705
    digests={k:sha((root/k/STOCK).read_bytes()) for k in plans}
    prior=json.loads((output/"anchor"/str(seed)/"anchor.json").read_bytes())
    assert prior["counts"]["a2tight"]["stock_sha256"]==digests["h2check"]
    (root/"export.json").write_bytes(encode(dict(seed=seed,images=i,plans=plans,
                   predictions=digests,captures=capture,stats=stats,rules=RULES)))
    print("closed",seed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=[5202,5203],required=True)
    a=p.parse_args()
    run(a.work,a.output,a.seed)
