"""Evaluate an empirical persistent power gate inspired by double threshold CFAR."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COMPACT = PUBLIC/"west_parent_range_compactness"
UPSTREAM = PUBLIC/"west_existing_gate_stack"
PARENT = PUBLIC/"west_short_vh_parent_support"
COMMON = PUBLIC/"west_native_pulse_influence"
NAMES = ("excess_sum","peak_excess","exceedance_share","mean_power")
LIMITS = (.015625,.03125,.0625,.125,.25,.5)
FILES = ("lock.json","results.json")


def tail(signal):
    a = np.asarray(signal,dtype=np.complex128)
    count,width,cols = a.shape
    if cols!=5 or width not in (8,16,32,64) or not np.isfinite(a).all():
        raise ValueError("Expected measured 5 by 8/16/32/64 support")
    power = abs(a)**2
    sides = power[:,:,[0,4]].reshape(count,2*width)
    threshold = np.quantile(sides,.875,axis=1)
    trusted = threshold>0.
    out = np.full((count,len(NAMES)),np.nan)
    norm = power[trusted,:,1:4]/threshold[trusted,None,None]
    excess = np.maximum(norm-1.,0.)
    out[trusted] = np.column_stack((excess.mean(1).max(1),excess.max((1,2)),
             (norm>1.).mean(1).max(1),norm.mean(1).max(1)))
    return out


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def measure(parent, prior, shared,r,project,data,day,high):
    valid_quantile = []

    def compute(x):
        result = tail(x)
        flag = np.isfinite(result).all(1)
        valid_quantile.append((len(x),int((~flag).sum())))
        # The inherited reader asserts finite reads. Route invalid first-stage
        # thresholds back to missing after measuring real support.
        return np.where(flag[:,None],result,-1.)
    impl = prior["measure"]
    with patch.dict(impl.__globals__,{"contrast":compute}):
        values = impl(shared["reader"](),parent["parent_sample"],r,project,data,day,high)
    valid = np.isfinite(values).all(2)&(values>=0).all(2)
    found = valid.any(1)
    x = values[np.arange(len(values)),valid.argmax(1)]
    x[~found] = np.nan
    return values,valid,x,valid_quantile


def score_windows(folder,parent,compact,shared,project,data,phase,r,cfar,frames,cutoffs,n,area):
    early = phase=="calibration"
    threshold = cutoffs["stacked"]
    previous = read(COMPACT/FILES[not early])
    pool,initial,support = {},{},{}
    for day,(g,field,masks) in frames.items():
        a = field["stacked"]
        high = a[(a[:,0]>=threshold)&~masks["either"]]
        source,valid,design,flags = measure(parent,compact,shared,r,project,data,day,high)
        marks = g.mark(high)
        initial[day] = marks
        labels_by_id = {m[3]:m[1] for m in marks}
        labels = np.array([labels_by_id[g.order[tuple(c[1:])]] for c in high])
        present = valid.any(1)
        old = len(high)-sum(previous["support"][day]["missing"]["by_role"].values())
        if np.isfinite(source).all(2).any(1).sum()!=old:
            raise ValueError("Shared input support did not match parent compactness")
        stats = {}
        for j,width in enumerate(compact["N"]):
            picks = present&(valid.argmax(1)==j)
            known = picks&np.isin(labels,("tp","explicit_nonship"))
            stats[width] = dict(count=int(picks.sum()),auc_known_ship={
                name:shared["auc"](design[known,i],labels[known]=="tp") for i,name in enumerate(NAMES)})
        support[day] = dict(total=len(high),shared_source_support=int(old),valid_empirical_tail=int(present.sum()),
                            missing_zero_scale=int(old-present.sum()),by_width=stats,
                            zero_scale_measurements_including_replaced_windows=sum(v[1] for v in flags))
        pool[day] = g,high,design
        print(phase,day,support[day],flush=True)
    scoring=shared["score"]
    baseline = scoring(r,cfar,initial,initial,threshold,n,area)
    assert baseline==previous["baseline"]
    options = {}
    for j,arm in enumerate(NAMES):
        cases = []
        for cutoff in LIMITS:
            picked = {d:g.mark(x[~(v[:,j]<cutoff)]) for d,(g,x,v) in pool.items()}
            cases.append(dict(limit=cutoff,**scoring(r,cfar,picked,initial,threshold,n,area)))
        options[arm] = cases
    payload = dict(baseline=baseline,support=support,options=options,
                   protocol_sha256=sha(HERE/"PROTOCOL_ZH.md"),inherited_sha256=sha(COMPACT/FILES[not early]),
                   formal_confirmation_scored=False)
    if early:
        choice = {a:shared["choose"](v,baseline,"maximum_loss") for a,v in options.items()}
        payload.update(selected=choice,late_read_before_lock=False)
        print("July tail choices",choice,flush=True)
    else:
        lock = folder/FILES[0]
        choice = read(lock)["selected"]
        payload.update(lock_sha256=sha(lock),frozen={a:baseline if i is None else options[a][i] for a,i in choice.items()})
    r.engine.save(folder/FILES[not early],payload)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    p = parser.parse_args()
    if any((HERE/n).exists()!=p.verify for n in FILES):
        raise FileExistsError("Check ordinary experiment receipts")
    compact,parent,shared,upstream = (runpy.run_path(str(path/"study.py"))
                                      for path in (COMPACT,PARENT,COMMON,UPSTREAM))
    with TemporaryDirectory(prefix="west_empirical_tail_",dir=p.data) as temp:
        f = Path(temp)
        upstream["run"](p.project,p.data,f,observer=lambda *v:
            score_windows(f,parent,compact,shared,p.project,p.data,*v))
        for n in FILES:
            src = f/n
            if p.verify:
                assert src.read_bytes()==(HERE/n).read_bytes()
            else:
                src.replace(HERE/n)
        if p.verify:
            proof = dict(byte_exact={n:sha(f/n) for n in FILES},formal_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
