"""Fit early-only bounded phase corrections and compare them with strong real RD CFAR rankings."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from fusion_rules import BASES, FEATURES, fit_scales, measured, score_column

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"west_joshi_rd_cfar_baseline"))
import cfar

FUSIONS=tuple((base,feature) for base in BASES for feature in FEATURES)
ARMS=(("original",None),*((b,None) for b in BASES),*FUSIONS)
WIDTHS=(0.,.25,.5,1.)
RECALLS=(.6,.7,.8)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def key(arm):
    return arm[0] if arm[1] is None else "_".join(arm)


def phase_reader():
    spec=spec_from_file_location("actual_native_phase_confirmation",PUBLIC/"echo_focus_guard/confirm.py")
    phase=module_from_spec(spec)
    spec.loader.exec_module(phase)
    assert phase.ARMS==("phase64","phase256","reverse256","incoherent256")
    return phase


def phase_probe(phase,day,loc):
    # Historical stand-alone readers share flat research module names.
    roots=(PUBLIC,Path(sys.path[0]).parent)
    def research_module(mod):
        loc=getattr(mod,"__file__",None)
        return (loc is not None and not getattr(mod,"__package__",None)
                and any(Path(loc).is_relative_to(parent) for parent in roots))

    old_path=sys.path[:]
    local={name:mod for name,mod in sys.modules.copy().items() if name!="__main__" and research_module(mod)}
    for name in local:
        del sys.modules[name]
    try:
        return phase.probe_calls(day,loc)
    finally:
        sys.path[:]=old_path
        for name,mod in sys.modules.copy().items():
            if name!="__main__" and research_module(mod):
                del sys.modules[name]
        sys.modules.update(local)


def instrument(data,day,scopes,r,phase):
    prepared,classical_receipt=cfar.prepare(r,data,day,scopes)
    coords=np.vstack([pack[1][:,1:] for pack in prepared.values()]).astype(int)
    unique,indices=np.unique(coords,axis=0,return_inverse=True)
    if day==r.wind["EARLY"][0]:
        phase_values=np.full((len(unique),4),np.nan)
        phase_receipt=dict(common_single_chip_256=0)
    else:
        loc=np.column_stack((np.zeros(len(unique)),unique))
        _,phase_values,complete,nominal,_,phase_receipt=phase_probe(phase,day,loc)
        np.testing.assert_array_equal(np.isfinite(phase_values).all(1),complete)
        phase_receipt["measured_outside_nominal"]=int((complete&~nominal).sum())
    out={}
    index=0
    for scope,(original,high,cfar_values) in prepared.items():
        pick=indices[index:index+len(high)]
        np.testing.assert_array_equal(high[:,1:],unique[pick])
        phase_scope=phase_values[pick]
        out[scope]=(original,high,np.column_stack((cfar_values,phase_scope)))
        index+=len(high)
    assert index==len(indices)
    return out,dict(classical=classical_receipt,phase=phase_receipt)


def branch_scores(x,arm,w,norm):
    classic,phase=x[:,:len(cfar.ARMS)],x[:,len(cfar.ARMS):]
    return score_column(classic,phase,*arm,w,norm)


def rank(frames,r,arm,w,scales,gate=None,full=False):
    marked={}
    for day,(graph,high,vals) in frames.items():
        common=np.isfinite(vals).all(1)
        if arm[0]=="original":
            marked[day]=graph.mark(high if full else high[common])
            continue
        scores=branch_scores(vals,arm,w,scales)
        assert np.array_equal(np.isfinite(scores),common)
        if full:
            rel=~common if gate is not None else np.ones(len(high),bool)
            if gate is not None:
                rel |= scores>=gate
            marked[day]=graph.mark(high[rel])
        else:
            adopted=high[common].copy()
            adopted[:,0]=scores[common]
            marked[day]=graph.mark(adopted)
    return r.engine.rank_inputs(marked)


def met(r,marks,target,ships,area):
    api=r.engine.earlier_score
    _,cut=cfar.prefix_metrics(marks,target)
    return None if cut is None else api.snapshot(marks,cut,ships,area)


def full_gate(r,frames,arm,w,scales,full_base,n,area):
    if arm[0]=="original":
        return dict(threshold=None,point=full_base)
    api=r.engine.earlier_score
    all_scores=[branch_scores(x,arm,w,scales) for _,_,x in frames.values()]
    ready=np.concatenate([a[np.isfinite(a)] for a in all_scores])
    cuts=np.unique(np.quantile(ready,np.linspace(0.,1.,21)))
    best=dict(threshold=None,point=full_base)
    target={d:day["tp"] for d,day in full_base["days"].items()}
    for c in cuts:
        scored=rank(frames,r,arm,w,scales,gate=float(c),full=True)
        candidate=api.snapshot(scored,r.CUT,n,area)
        if all(candidate["days"][d].get("tp",0)>=must for d,must in target.items()):
            if candidate["fp"]<best["point"]["fp"]:
                best=dict(threshold=float(c),point=candidate)
    return best


def calibrate(r,frames,receipts,folder):
    api=r.engine.earlier_score
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    early_values=np.concatenate([x for _,_,x in frames.values()])
    scales=fit_scales(early_values[:,:len(cfar.ARMS)],early_values[:,len(cfar.ARMS):])
    control=rank(frames,r,("original",None),0.,scales)
    at_high=api.snapshot(control,r.CUT,n,area)
    target=ceil(.8*at_high["tp"])
    if target<=0:
        raise ValueError("No early independently scored positive on common local support")
    full=api.snapshot(rank(frames,r,("original",None),0.,scales,full=True),r.CUT,n,area)
    assert {d:p["tp"] for d,p in full["days"].items()}=={"20200719":22,"20200724":49}
    table={}
    for arm in ARMS:
        trials=[]
        for w in WIDTHS if arm[1] is not None else (0.,):
            rows=rank(frames,r,arm,w,scales)
            p=met(r,rows,target,n,area)
            if p is not None:
                trials.append(dict(strength=w,threshold=p["threshold"],point=p))
        best=min(trials,key=lambda s:(s["point"]["fp"],s["point"]["tp"],s["strength"]))
        table[key(arm)]=dict(selected=best,trials=trials,full=full_gate(r,frames,arm,best["strength"],scales,full,n,area))
    lock=dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),rule_sha256=digest(HERE/"fusion_rules.py"),
              early_measurement=receipts,scales=scales,common_target_hits=target,
              early_common_ship_pool=at_high["tp"], full_original=full,methods=table,
              late_labels_accessed_before_freeze=False,formal_confirmation_scored=False)
    r.engine.save(folder/"lock.json",lock)
    print("Locked July common hits",at_high["tp"],"target",target,flush=True)
    return lock


def eval_scope(r,frames,lock,ship_count,area):
    scales=lock["scales"]
    api=r.engine.earlier_score
    raw=rank(frames,r,("original",None),0.,scales)
    min_score=min(row[0] for a in raw.values() for row in a)
    pooled=api.snapshot(raw,min_score,ship_count,area)
    visible=pooled["tp"]
    fixed_base=api.snapshot(rank(frames,r,("original",None),0.,scales,full=True),r.CUT,ship_count,area)
    data={}
    focus_counts={str(x):ceil(visible*x) for x in RECALLS}
    focus_counts["original_early_lock_hit_count"]=api.snapshot(
        raw,lock["methods"]["original"]["selected"]["threshold"],ship_count,area)["tp"]
    for arm in ARMS:
        how=lock["methods"][key(arm)]
        row={"strength":how["selected"]["strength"]}
        for tag,w in (("early_selected",row["strength"]),("shared_strength_half",.5 if arm[1] else 0.)):
            cases=rank(frames,r,arm,w,scales)
            end=min(s[0] for v in cases.values() for s in v)
            counts=api.snapshot(cases,end,ship_count,area)
            result={"froc":{k:met(r,cases,value,ship_count,area) if value else None for k,value in focus_counts.items()},
                    "candidate_ap":cfar.prefix_metrics(cases,1)[0],"pool_matches":counts["tp"],
                    "hindsight_area":api.snapshot(cases,api.summarize(cases,ship_count,area)["area"],ship_count,area)}
            if tag=="early_selected":
                result["ordinary_july_locked"]=api.snapshot(cases,how["selected"]["threshold"],ship_count,area)
            row[tag]=result
        row["whole_scope_july_veto"]=api.snapshot(rank(frames,r,arm,row["strength"],scales,
            gate=how["full"]["threshold"],full=True),r.CUT,ship_count,area)
        data[key(arm)]=row
    return dict(reference_ships=ship_count,area_km2=area,shared_available_matches=visible,
                shared_counts={d:int(np.isfinite(x).all(1).sum()) for d,(_,_,x) in frames.items()},
                froc_hindsight_ship_targets=focus_counts,original_full_high=fixed_base,results=data)


def run(data,project,out):
    sys.path[:0]=[str(project/n) for n in ("tools_local","power_rd_projection","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    phase=phase_reader()
    early={};receipt={}
    for day in r.wind["EARLY"]:
        blocks,receipt[day]=instrument(data,day,("full",),r,phase)
        early[day]=cfar.attach(r,data,project,day,"full",blocks["full"],True)
    lock=calibrate(r,early,receipt,out)
    lock_digest=digest(out/"lock.json")
    late={};receipt={}
    for day in r.wind["LATE"]:
        late[day],receipt[day]=instrument(data,day,tuple(r.engine.SCOPES),r,phase)
    result={}
    for scope,(area,n) in r.engine.SCOPES.items():
        frames={d:cfar.attach(r,data,project,d,scope,pack[scope],False) for d,pack in late.items()}
        result[scope]=eval_scope(r,frames,lock,n,area)
        print("Late",scope,result[scope]["shared_counts"],result[scope]["shared_available_matches"],flush=True)
    base=result["full"]["original_full_high"]
    assert (base["tp"],base["fp"])==(136,631)
    r.engine.save(out/"results.json",dict(lock_sha256=lock_digest,late_measurement=receipt,scopes=result,
                                       comparison_is_development=True,formal_confirmation_scored=False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="verify_cfar_phase_") as stage:
            stage=Path(stage)
            run(a.data,a.project,stage)
            paths=("lock.json","results.json")
            assert all((stage/path).read_bytes()==(HERE/path).read_bytes() for path in paths)
            (HERE/"verification.json").write_text(json.dumps(dict(hashes={s:digest(HERE/s) for s in paths},
                reproduced_original_high_hits=136, reproduced_original_high_extra=631,
                late_numbers_byte_exact=True, shared_physical_support_replayed=True,
                formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
    else:
        assert not (HERE/"lock.json").exists()
        run(a.data,a.project,HERE)


if __name__=="__main__":
    main()

