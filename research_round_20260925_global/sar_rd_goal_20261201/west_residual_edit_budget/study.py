"""Calculate exact optimistic score-edit limits for fixed public RD candidates."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NAMES = ("lock.json", "results.json")
ACTIONS = {"two_sided": (1., 1.), "lower_only": (1., 0.), "raise_only": (0., 1.)}
WIDTHS = (0., .25, .5, .75, 1., 1.5, 2.)


class Chamber:
    def __init__(self, score, graph, role, support, high_cut=None, confirmed_only=False):
        self.score, self.graph, self.role = score, graph, role
        self.active = np.asarray(support,dtype=bool)
        self.ship_idx = np.asarray(graph.getnnz(axis=1)>0)
        self.ship_graph = graph[self.ship_idx]
        self.cost = (role == "explicit_nonship") | ((role == "unmatched") & (not confirmed_only))
        self.high_cut = high_cut

    def rank(self, use):
        assert len(use)==self.ship_graph.shape[0]
        return int(np.count_nonzero(maximum_bipartite_matching(self.ship_graph[use],perm_type="column")>=0))

    def masks(self, cutoff, minus, plus):
        return self.score-minus*self.active>=cutoff, self.score+plus*self.active>=cutoff

    def forced_charges(self, must):
        n = self.rank(must[self.ship_idx])
        repeated = int(must[self.ship_idx].sum())-n
        return repeated + int((must & self.cost).sum()), repeated, n

    def at(self, cutoff, minus, plus, target, budget):
        must, may = self.masks(cutoff,minus,plus)
        old = self.score>=(cutoff if self.high_cut is None else self.high_cut)
        forced_cost, repeated, n_force = self.forced_charges(must)
        use = may[self.ship_idx]
        n_may = self.rank(use)
        n_old = self.rank((must | (may & old))[self.ship_idx])
        value = dict(threshold=cutoff, maximum_matches=n_may, forced_extra=forced_cost,
                     forced_repeated_ship_alerts=repeated, forced_matched_ships=n_force,
                     forced_explicit_nonship=int((must & (self.role=="explicit_nonship")).sum()),
                     forced_unmatched=int((must & (self.role=="unmatched")).sum()),
                     matchable_without_optional_new_alerts=n_old,
                     feasible=forced_cost<=budget and n_may>=target)
        if value["feasible"]:
            free_old = int((may & old & ~must & ~self.ship_idx & ~self.cost).sum())
            old_matched = n_old-n_force
            extra_old = int((may & old & ~must).sum()) - free_old-old_matched
            restored_old = int((must & old).sum())+free_old+old_matched+min(budget-forced_cost,extra_old)
            value.update(minimum_new_alerts=int((must & ~old).sum())+max(0,target-n_old),
                         minimum_old_alerts_removed=int(old.sum())-restored_old,
                         unchanged_original_high_alerts=int(old.sum()))
        return value

    def free_threshold(self, minus, plus, target, budget):
        # Kth highest unavoidable nonship gives a lower search floor; only candidate
        # cells with ship edges can add forced duplicates. Raising the threshold
        # monotonically removes forced charges (including forced duplicates).
        lower = self.score-minus*self.active
        critical = np.union1d(lower[self.cost], lower[self.ship_idx])
        if len(critical)<1:
            return self.at(float(np.min(lower)),minus,plus,target,budget)
        thresholds = np.r_[critical[0], np.nextafter(critical,np.inf)]
        lo, hi = 0, len(thresholds)-1
        while lo<hi:
            mid = (lo+hi)//2
            if self.forced_charges(lower>=thresholds[mid])[0]<=budget:
                hi=mid
            else:
                lo=mid+1
        return self.at(float(thresholds[lo]),minus,plus,target,budget)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def scene_data(cfar,r,data,project,day,scope,calls):
    scene,_,_ = cfar.attach(r,data,project,day,scope,(calls,calls,None),day in r.wind["EARLY"])
    refs = {ref:k for k,ref in enumerate(sorted(scene.ship_ids))}
    rr, cc, role = [], [], []
    for idx,(ship,kind) in enumerate(scene.neighbors):
        rr.extend([idx]*len(ship))
        cc.extend(refs[x] for x in ship)
        role.append("ship" if ship else kind)
    j = coo_matrix((np.ones(len(rr),dtype=bool),(rr,cc)),shape=(len(calls),len(refs))).tocsr()
    return scene,j,np.array(role)


def merge(frames):
    offset = 0
    col, row, marks, scores, short, classic = [], [], [], [], [], []
    n = 0
    for calls,j,role,readable,older in frames:
        rr, cc = j.nonzero()
        row.extend(rr+n)
        col.extend(cc+offset)
        scores.append(calls[:,0])
        marks.append(role)
        short.append(readable)
        classic.append(older)
        n += len(calls)
        offset += j.shape[1]
    graph = coo_matrix((np.ones(len(row),dtype=bool),(row,col)),shape=(n,offset)).tocsr()
    return np.concatenate(scores),graph,np.concatenate(marks), {"short_vh":np.concatenate(short),
                                                                "classic_high":np.concatenate(classic),
                                                                "all_candidates":np.ones(n,dtype=bool)}


def minimum_amplitude(apply, down, up):
    if apply(0.,0.)["feasible"]:
        return dict(infimum=0.,feasible_witness=apply(0.,0.))
    if not apply(down*32,up*32)["feasible"]:
        return dict(impossible_through_amplitude_32=True, endpoint=apply(down*32,up*32))
    lo,hi=0.,32.
    for _ in range(21):
        mid=(lo+hi)/2.
        if apply(down*mid,up*mid)["feasible"]:
            hi=mid
        else:
            lo=mid
    return dict(infeasible_lower=lo, feasible_upper=hi, feasible_witness=apply(down*hi,up*hi))


def summarize(frames, cut, target, budget):
    score,graph,role,supports=merge(frames)
    receipts={}
    for name,mask in supports.items():
        receipts[name]={"supported":int(mask.sum()),"high_support":int((mask & (score>=cut)).sum()),"costs":{}}
        for cost in ("all_counted","known_and_repeat"):
            c=Chamber(score,graph,role,mask,cut,cost=="known_and_repeat")
            output={}
            for method,(d,u) in ACTIONS.items():
                modes={}
                for mode in ("fixed_high","shared_threshold"):
                    def apply(minus,plus):
                        return (c.at(cut,minus,plus,target,budget) if mode=="fixed_high"
                                else c.free_threshold(minus,plus,target,budget))
                    modes[mode]=dict(at_width={str(w):apply(d*w,u*w) for w in WIDTHS},
                                     amplitude_boundary=minimum_amplitude(apply,d,u))
                output[method]=modes
            receipts[name]["costs"][cost]=output
    return dict(candidates=len(score), reference_ships=graph.shape[1],
                full_graph_ship_capacity=int(np.count_nonzero(maximum_bipartite_matching(graph,perm_type="column")>=0)),
                target=target,budget=budget,support=receipts)


def run(project,data,destination):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path[:0]=[str(project/p) for p in ("tools_local","power_rd_projection","local_rd_input","")]
    p=PUBLIC/"west_original_halfwindow_rerank/study.py"
    core=SimpleNamespace(**runpy.run_path(str(p)))
    half=core.load_script("west_july_half_window_confirmation/study.py","edit_half")
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    e=r.engine
    early,late=r.wind["EARLY"],r.wind["LATE"]
    selected={"july":(early,"full",71,1),"late":(late,"full",132,3),"isolated":(late,"sub",26,0)}
    base=PUBLIC/"west_annotation_priority/lock.json"
    anchor=json.loads(base.read_bytes())
    cut=anchor["high_score_threshold"]
    lock=destination/"lock.json"
    r.engine.save(lock,dict(source_sha256=digest(base),protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                            analysis_scopes=selected,high_cut=cut,reference_read_before_lock=False,
                            formal_confirmation_scored=False))
    reports={}
    for scope,(days,key,target,budget) in selected.items():
        all_sets=[]
        for day in days:
            calls=e.original(data,day,key)
            fingerprint=sha256(np.asarray(calls,dtype="<f8").tobytes()).hexdigest()
            if fingerprint!=anchor["candidate_sha256"][f"{day}/{key}"]:
                raise ValueError(f"Ordinary candidate hash changed {scope}/{day}")
            graph,links,role=scene_data(cfar,r,data,project,day,key,calls)
            short=half.reader.support_only(r,project,data,day,calls[:,1:],pulses=64,columns=17)
            legacy=np.zeros(len(calls),dtype=bool)
            high=calls[:,0]>=cut
            view,_=cfar.measure(r,data,day,{key:calls[high]})
            legacy[high]=np.isfinite(view[key]).all(axis=1)
            all_sets.append((calls,links,role,short,legacy))
            print(scope,day,len(calls),"short",short.sum(),"original-high/classic",legacy.sum(),flush=True)
        reports[scope]=summarize(all_sets,cut,target,budget)
        print(scope, {k:v["costs"]["all_counted"]["two_sided"]["shared_threshold"]["amplitude_boundary"]
                      for k,v in reports[scope]["support"].items()},flush=True)
    r.engine.save(destination/"results.json",dict(scopes=reports,lock_sha256=digest(lock),
                                                   formal_confirmation_scored=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if not all((HERE/name).exists()==args.verify for name in NAMES):
        raise ValueError("Use --verify if both receipts exist")
    with TemporaryDirectory(prefix="west_residual_edits_",dir=args.data) as f:
        out=Path(f)
        run(args.project,args.data,out)
        if args.verify:
            for name in NAMES:
                assert (out/name).read_bytes()==(HERE/name).read_bytes(), name
            (HERE/"verification.json").write_text(json.dumps(
                dict(byte_exact_sha256={name:digest(HERE/name) for name in NAMES},
                     formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
        else:
            for name in NAMES:
                (out/name).replace(HERE/name)


if __name__=="__main__":
    main()
