"""Evaluate two genuinely below-cut May 14 returns in a matched training control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
factor=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_margin_factorial_control/study.py")))
replay=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_may14_hard_background_admission/study.py")))
control=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_may11_group_peak_training/study.py")))
ARMS=("old_center","near_both","may_14_below","july_below_control")
FILES=("lock.json","results.json")


def admit(project,data,output,cut,surface,loc,scale):
    original=replay.measure
    accepted=[]

    def measure(base,groups,model,geo,picks,tree,archived,fields,valid,scores,anchors,high):
        measured=[]
        check=base.well_supported

        def collect(model,feature,valid,row,col,center,dr,dc):
            okay=check(model,feature,valid,row,col,center,dr,dc)
            if okay:
                view=np.s_[row-base.RADIUS:row+base.RADIUS+1,col-base.RADIUS:col+base.RADIUS+1]
                rc=center+[dr,dc]
                grid=rc+base.offsets(base.RADIUS)
                mask=valid[view]&(grid//512==rc//512).all(axis=-1)
                vector,status=model.summarize(feature[:,view[0],view[1]].reshape(1,2,-1),mask.reshape(1,-1))
                assert status["valid"][0] and np.isfinite(vector).all()
                scene=next(i for i,item in enumerate(picks) if np.array_equal(item[1],center))
                measured.append((scene,dr,dc,vector[0],float(scores[scene,row,col])))
            return okay

        def bands(values,threshold):
            totals.append(list(values))
            return original_bands(values,threshold)

        totals=[]
        original_bands=original.__globals__["bands"]
        with patch.dict(original.__globals__,{"bands":bands}),patch.object(base,"well_supported",collect):
            summary=original(base,groups,model,geo,picks,tree,archived,fields,valid,scores,anchors,high)
        assert abs(high-cut)<2e-9 and [len(v) for v in totals]==[3,3,2,3]
        matched=[]
        cursor=0
        for i,(role,rc,_) in enumerate(picks):
            if cursor<len(measured) and measured[cursor][:3]==(i,0,0):
                # measure evaluates the reference center before any peak for this same scene.
                assert summary["actual_candidate_diagnostics"][role]["observed_center"]>0
                cursor+=1
            if cursor<len(measured) and measured[cursor][0]==i:
                _,_,_,vec,score=measured[cursor]
                cursor+=1
                matched.append((role,vec,score))
        assert cursor==len(measured) and len(matched)==5
        for role, observed in zip(("same_role_group","isolated_reference"),totals[2:],strict=True):
            assert [score for k,_,score in matched if k==role]==observed
        accepted.extend((role,vec,score-cut) for role,vec,score in matched if -.25<=score-high<0.)
        assert len(accepted)==2 and {name for name,_,_ in accepted}=={"same_role_group","isolated_reference"}
        return summary

    with TemporaryDirectory(prefix="may14_projection_",dir=output) as tmp:
        path=Path(tmp)
        with patch.dict(replay.run.__globals__,{"measure":measure}):
            replay.run(project,data,path)
        for file in FILES:
            assert (path/file).read_bytes()==(replay.HERE/file).read_bytes()
    z=np.array([v[2] for v in accepted])
    matrix=np.stack([v[1] for v in accepted])
    calls=np.column_stack((z+cut,np.zeros((2,2))))
    return surface.designs(calls,matrix,cut,loc,scale)["true_surface"],z


def train(learner,guard,x,z,y,views,raw,margin,strata,mx,mz):
    base=learner.base
    assert len(y)==190 and y.sum()==122 and base.BATCH==24
    budget=2375
    eligible={i:[item for bundle in rows for item in bundle[:2]] for i,rows in views.items()}
    replicas,gaps=control.controls(eligible,mz)
    replicas[:,0]=mx[:,0]
    xt,zt,truth=torch.from_numpy(x),torch.as_tensor(z,dtype=torch.float32),torch.as_tensor(y,dtype=torch.float32)
    ux,uz=torch.from_numpy(raw),torch.as_tensor(margin,dtype=torch.float32)
    mz=torch.as_tensor(mz,dtype=torch.float32)
    out={a:[] for a in ARMS}
    by_seed={}
    for seed in base.SEEDS:
        labels=base.balanced_batches(y,seed,budget,base.BATCH)
        unknown=guard.draw(strata,budget,seed,base.BATCH)
        rng=np.random.default_rng(np.random.SeedSequence([20261206,613,seed]))
        change=rng.random(labels.shape)<.5
        order=rng.integers(0,2,labels.shape)
        original_x,original_z=xt[labels],zt[labels]
        near_x,near_z=original_x.clone(),original_z.clone()
        for i,s in zip(*np.where(change),strict=True):
            key=labels[i,s]
            if key in views:
                feature,value=views[key][order[i,s]%len(views[key])][1]
                near_x[i,s],near_z[i,s]=torch.from_numpy(feature),value.item()
        rng=np.random.default_rng(np.random.SeedSequence([20261206,911,seed]))
        mask=(rng.random(labels.shape)<(2/70))&~y[labels]
        order=rng.integers(0,2,size=int(mask.sum()))
        a,b,both_z=near_x.clone(),near_x.clone(),near_z.clone()
        a[mask]=torch.from_numpy(mx[order]);b[mask]=torch.from_numpy(replicas[order]);both_z[mask]=mz[order]
        assert torch.equal(a[:,:,0],b[:,:,0])
        record=dict(known_hash=guard.hash_array(labels),anchor_hash=guard.hash_array(unknown),
                    actual_replacements_per_object=np.bincount(order,minlength=2).tolist(),last_losses={})
        by_seed[str(seed)]=record
        for arm,(bx,bz) in zip(ARMS,((original_x,original_z),(near_x,near_z),(a,both_z),(b,both_z)),strict=True):
            torch.manual_seed(seed)
            net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],16),torch.nn.Tanh(),torch.nn.Linear(16,1))
            torch.nn.init.zeros_(net[-1].bias)
            torch.nn.init.zeros_(net[-1].weight)
            init=sha256(b"".join(w.detach().numpy().astype("<f4").tobytes() for w in net.parameters())).hexdigest()
            assert init==record.setdefault("init_hash",init)
            opt=torch.optim.AdamW(net.parameters(),lr=base.LR,weight_decay=.01)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=budget-1,eta_min=base.LR*.01)
            for i,(k,u) in enumerate(zip(labels,unknown,strict=True)):
                opt.zero_grad(set_to_none=True)
                bce=learner.point_loss(bz[i]+torch.tanh(net(bx[i]).squeeze(1)),bz[i],truth[k])
                loss=bce+.5*guard.penalty("positive_anchor",uz[u],torch.tanh(net(ux[u]).squeeze(1)))
                loss.backward()
                opt.step()
                if i<budget-1: schedule.step()
            assert torch.isfinite(loss)
            record["last_losses"][arm]=dict(bce=float(bce.detach()),loss=float(loss.detach()))
            out[arm].append(net.eval())
            print(seed,arm,budget,flush=True)
    return out,dict(steps=budget,batch=base.BATCH,label_slots=budget*base.BATCH,
                    old_training_identities=190,new_negative_candidates=2,
                    match_original_max_abs_margin_diff=float(gaps.max()),seeds=by_seed)


def run(project,data,output):
    g=factor.run.__globals__
    prior=factor.grids.read(PUBLIC/"west_margin_factorial_control/lock.json")
    baseline=factor.grids.read(PUBLIC/"west_margin_factorial_control/results.json")["replay"]
    state={}
    def observations(r,surface,truth,packed,nets,project,data,cut,loc,scale):
        main=factor.observations(r,surface,truth,packed,nets,project,data,cut,loc,scale)
        state["data"]=admit(project,data,output,cut,surface,loc,scale)
        return main

    def training(learner,guard,x,z,y,views,raw,margin,strata):
        out,receipt=train(learner,guard,x,z,y,views,raw,margin,strata,*state["data"])
        for seed,s in receipt["seeds"].items():
            expected=prior["training"]["seeds"][seed]
            assert all(s[k]==expected[k] for k in ("known_hash","anchor_hash","init_hash"))
            for arm in ("old_center","near_both"):
                factor.prior.agreement(s["last_losses"][arm],expected["last_losses"][arm])
        return out,receipt
    with patch.dict(g,{"observations":observations,"training":training,"ARMS":ARMS,"HERE":HERE}):
        factor.run(project,data,output)
    now=factor.grids.read(output/"results.json")["replay"]
    for arm in ("old_center","near_both"):
        factor.prior.agreement(now[arm],baseline[arm])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    assert all((HERE/f).is_file()==args.verify for f in FILES)
    with TemporaryDirectory(prefix="west_may14_equal_fit_",dir=args.data) as tmp:
        output=Path(tmp)
        run(args.project,args.data,output)
        if args.verify:
            ledger={}
            for path in (HERE,output):
                assert factor.grids.read(path/"results.json")["lock_sha256"]==sha256((path/"lock.json").read_bytes()).hexdigest()
            for f in FILES:
                a,b=(HERE/f).read_bytes(),(output/f).read_bytes()
                ledger[f]=dict(absolute_float_delta=factor.prior.agreement(json.loads(a),json.loads(b)),
                               original_sha256=sha256(a).hexdigest(),replay_sha256=sha256(b).hexdigest(),byte_identical=a==b)
            (HERE/"verification.json").write_text(json.dumps(ledger,indent=2)+"\n",encoding="utf8")
        else:
            for f in FILES: (output/f).replace(HERE/f)


if __name__=="__main__":
    main()
