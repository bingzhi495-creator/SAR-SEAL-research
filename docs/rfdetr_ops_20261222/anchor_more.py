"""Post-screen NORA captures. Reproduce scored masks, add a tight horizontal pair.

The five previous variants were chosen after looking at development scores.
The extra horizontal-pair variant is also a development experiment.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor import (QUERIES, STOCK, RULES, VIEWS, combine, encode, json, np, pair_edges,
                    raster, read_native, read_view, sha, torch, write)


@torch.no_grad()
def capture(work, output, seed):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1., 1.4*2**30/torch.cuda.mem_get_info()[1]))
    start = perf_counter()
    prev = json.loads((work/"anchor"/str(seed)/"anchor.json").read_bytes())
    base = work/str(seed)/"dev/last"
    assert prev["images"] == 705 and prev["seed"] == seed
    assert prev["native_stock_sha256"] == sha((base/STOCK).read_bytes())
    assert prev["rules"] == {k:list(v) for k,v in RULES.items()}
    seeds = (5202,5203) if seed == 5202 else (5203,)
    paths = [work/str(s)/"views"/v for s in seeds for v in VIEWS]
    for path in paths:
        meta = json.loads((path/"view.json").read_bytes())
        assert meta["images"] == 705 and meta["top"] == 24
        assert meta["seed"] == int(path.parents[1].name) and meta["view"] == path.name
    sizes = [2,8,16] if seed == 5202 else [2,8]
    tags = {"a2":(2,""), **{f"a{n}tight":(n,"tight") for n in sizes}}
    out = output/"anchor"/str(seed)
    out.mkdir(parents=True, exist_ok=False)
    stats = {k:Counter() for k in tags}
    for k in tags:
        (out/k/"RAW_LOGITS").mkdir(parents=True)
    with (base/QUERIES).open("rb") as f, (base/STOCK).open("rb") as g:
        for i, (line, raw) in enumerate(zip(f,g,strict=True),1):
            q, stock = json.loads(line), json.loads(raw)
            assert q["image_id"] == stock["image_id"]
            inputs = [read_view(path,i,q["image_id"]) for path in paths]
            native, orig = read_native(base, q, stock, inputs[0])
            pairs = pair_edges(native, inputs[1:])
            ops = {"a2":combine(native,pairs,"",[2])[2]}
            ops.update({f"a{n}tight":p for n,p in combine(native,pairs,"tight",sizes).items()})
            flat = [p for planes in ops.values() for p in planes.values()]
            rles = []
            for j in range(0,len(flat),48):
                rles.extend(raster(torch.from_numpy(np.stack(flat[j:j+48])).cuda(),(800,800)))
            pos = 0
            for k,planes in ops.items():
                end = pos+len(planes)
                write(out/k,i,q,stock,planes,rles[pos:end],orig,True,stats[k])
                pos = end
            assert pos == len(rles)
            if i in (1,10) or i%100 == 0:
                print(seed,i,round(perf_counter()-start,2),flush=True)
    assert i == 705
    for k in tags:
        s = stats[k]
        s["stock_sha256"] = sha((out/k/STOCK).read_bytes())
        s["queries_sha256"] = sha((out/k/QUERIES).read_bytes())
        assert s["native"] == prev["counts"]["a2"]["native"]
        if k != "a2tight":
            old = prev["counts"][k]
            assert all(s[field] == old[field] for field in
                       ("native","fused","mask_changes","anchor_fp32","stock_sha256")), k
            s["stock_exact"] = True
    report = dict(seed=seed,images=i,seconds=perf_counter()-start,
                  cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  native_stock_sha256=prev["native_stock_sha256"],counts=stats,
                  tags=tags,rules=RULES,capture=list(tags),post_screen=True)
    (out/"anchor.json").write_bytes(encode(report))
    print(report,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(5202,5203),required=True)
    a = p.parse_args()
    capture(a.work,a.output,a.seed)
