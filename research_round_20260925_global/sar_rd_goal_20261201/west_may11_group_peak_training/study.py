"""Train a measured nonship-group extension with score-matched July controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
factor = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_margin_factorial_control/study.py")))
wide = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_may11_nonship_group_wide/study.py")))
ARMS = ("old_center","near_both","three_groups","three_controls","four_groups","four_controls")
FILES = ("lock.json","results.json")


def may_peaks(project,data,out,surface,loc,scale,cut):
    history = wide.run.__globals__
    original = wide.context
    taken = []
    margins = []

    def capture(geometry):
        reader = original(geometry)
        summarize = reader.well_supported
        by_point = []
        batches = []
        def record(surface,feature,valid,row,col,center,dr,dc):
            accepted = summarize(surface,feature,valid,row,col,center,dr,dc)
            if accepted:
                view=np.s_[row-reader.RADIUS:row+reader.RADIUS+1,col-reader.RADIUS:col+reader.RADIUS+1]
                rc=center+(dr,dc)
                grid=rc+reader.offsets(reader.RADIUS)
                mask=valid[view]&(grid//512==rc//512).all(axis=-1)
                observed,extra=surface.summarize(feature[:,view[0],view[1]].reshape(1,2,-1),mask.reshape(1,-1))
                assert extra["valid"][0] and np.isfinite(observed).all()
                by_point.append(observed[0])
            return accepted
        def reduce(values,high):
            if len(batches)==3:
                seen=np.asarray(values,dtype=float)
                assert [*batches,len(seen)]==[6,0,6,4] and len(by_point)==16 and abs(high-cut)<2e-9
                taken.extend(by_point[-4:])
                margins.extend(seen-cut)
            batches.append(len(values))
            return reader_groups(values,high)
        reader_groups=reader.groups
        reader.well_supported=record
        reader.groups=reduce
        return reader

    with TemporaryDirectory(prefix="group_source_",dir=out) as temp:
        result=Path(temp)
        with patch.dict(history,{"context":capture}):
            wide.run(project,data,result)
        for file in FILES:
            assert (result/file).read_bytes()==(wide.HERE/file).read_bytes()
    z=np.asarray(margins)
    assert len(z)==4 and int((abs(z)<=1.).sum())==3 and int((z<0).sum())==2
    assert int(((z<0)&(z>=-.25)).sum())==1
    calls=np.column_stack((z+cut,np.zeros((4,2))))
    return surface.designs(calls,np.asarray(taken),cut,loc,scale)["true_surface"],z


def controls(choices,scores):
    keys=list(choices)
    slots=np.full((len(scores),len(keys)),-1,dtype=int)
    errors=np.full(slots.shape,np.inf)
    for i,score in enumerate(scores):
        for j,key in enumerate(keys):
            items=choices[key]
            allowed=[k for k,(_,m) in enumerate(items) if (score>=0)==(m>=0)]
            if not allowed:
                continue
            closest=min(allowed,key=lambda k:(abs(items[k][1]-score),k))
            slots[i,j]=closest
            errors[i,j]=abs(items[closest][1]-score)
    row,col=linear_sum_assignment(errors)
    np.testing.assert_array_equal(row,np.arange(len(scores)))
    selected=np.stack([choices[keys[j]][slots[i,j]][0] for i,j in zip(row,col,strict=True)])
    return selected,errors[row,col]


def fit(learner,guard,x,z,labels,views,raw,margin,strata,new_x,new_z):
    base=learner.base
    steps=2375
    assert len(labels)==190 and labels.sum()==122 and base.BATCH==24
    # Match from all previously measured near/far July readouts. Each identity may enter only once.
    eligible={key:[item for pair in pairs for item in pair[:2]] for key,pairs in views.items()}
    matched,errors=controls(eligible,new_z)
    matched[:,0]=new_x[:,0]
    new_x,matched=torch.from_numpy(new_x),torch.from_numpy(matched)
    new_z=torch.as_tensor(new_z,dtype=torch.float32)
    xt,zt=torch.from_numpy(x),torch.as_tensor(z,dtype=torch.float32)
    y=torch.as_tensor(labels,dtype=torch.float32)
    ux,uz=torch.from_numpy(raw),torch.as_tensor(margin,dtype=torch.float32)
    out={a:[] for a in ARMS}
    ledger={}
    for seed in base.SEEDS:
        same=base.balanced_batches(labels,seed,steps,base.BATCH)
        unknown=guard.draw(strata,steps,seed,base.BATCH)
        rng=np.random.default_rng(np.random.SeedSequence([20261206,613,seed]))
        mask=rng.random(same.shape)<.5
        number=rng.integers(0,2,same.shape)
        old_x,old_z=xt[same],zt[same]
        near_x,near_z=old_x.clone(),old_z.clone()
        for step,slot in zip(*np.where(mask),strict=True):
            key=same[step,slot]
            if key in views:
                vec,value=views[key][number[step,slot]%len(views[key])][1]
                near_x[step,slot],near_z[step,slot]=torch.from_numpy(vec),value.item()
        rng=np.random.default_rng(np.random.SeedSequence([20261206,887,seed]))
        replace=(rng.random(same.shape)<(4/72))&~labels[same]
        draw=rng.integers(0,4,size=same.shape)
        small=replace & (np.abs(new_z.numpy()[draw])<=1.)
        records=dict(known_hash=guard.hash_array(same),anchor_hash=guard.hash_array(unknown),last_losses={})
        records["counts_four_below_above"]=[int(np.count_nonzero(new_z.numpy()[draw[replace]]<0)),
              int(np.count_nonzero(new_z.numpy()[draw[replace]]>=0))]
        records["counts_three_below_above"]=[int(np.count_nonzero(new_z.numpy()[draw[small]]<0)),
              int(np.count_nonzero(new_z.numpy()[draw[small]]>=0))]
        ledger[str(seed)]=records

        def mix(mask,features):
            a,b=near_x.clone(),near_z.clone()
            a[mask],b[mask]=features[draw[mask]],new_z[draw[mask]]
            return a,b

        inputs=[(old_x,old_z),(near_x,near_z),mix(small,new_x),mix(small,matched),
                mix(replace,new_x),mix(replace,matched)]
        assert torch.equal(inputs[2][0][:,:,0],inputs[3][0][:,:,0])
        assert torch.equal(inputs[4][0][:,:,0],inputs[5][0][:,:,0])
        for arm,(bx,bz) in zip(ARMS,inputs,strict=True):
            torch.manual_seed(seed)
            net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],16),torch.nn.Tanh(),torch.nn.Linear(16,1))
            torch.nn.init.zeros_(net[-1].bias)
            torch.nn.init.zeros_(net[-1].weight)
            key=sha256(b"".join(a.detach().numpy().astype("<f4").tobytes() for a in net.parameters())).hexdigest()
            assert key==records.setdefault("init_hash",key)
            opt=torch.optim.AdamW(net.parameters(),lr=base.LR,weight_decay=.01)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps-1,eta_min=base.LR*.01)
            for i,(k,u) in enumerate(zip(same,unknown,strict=True)):
                opt.zero_grad(set_to_none=True)
                pred=bz[i]+torch.tanh(net(bx[i]).squeeze(1))
                bce=learner.point_loss(pred,bz[i],y[k])
                loss=bce+.5*guard.penalty("positive_anchor",uz[u],torch.tanh(net(ux[u]).squeeze(1)))
                loss.backward()
                opt.step()
                if i<steps-1:
                    sched.step()
            assert torch.isfinite(loss)
            records["last_losses"][arm]=dict(bce=float(bce.detach()),loss=float(loss.detach()))
            out[arm].append(net.eval())
            print(seed,arm,steps,flush=True)
    return out,dict(steps=steps,batch=base.BATCH,label_slots=steps*base.BATCH,old_identities=190,
                    group_additions=[3,4],match_absolute_difference_min_median_max=[
                        float(errors.min()),float(np.median(errors)),float(errors.max())],seeds=ledger)


def run(project,data,out):
    baseline=factor.grids.read(PUBLIC/"west_margin_factorial_control/lock.json")
    report=factor.grids.read(PUBLIC/"west_margin_factorial_control/results.json")["replay"]
    target=factor.run.__globals__
    staged={}
    def observations(r,surface,truth,packed,nets,project,data,cut,loc,scale):
        result=factor.observations(r,surface,truth,packed,nets,project,data,cut,loc,scale)
        staged["extra"]=may_peaks(project,data,out,surface,loc,scale,cut)
        return result

    def train(learner,guard,x,z,y,choices,raw,margin,strata):
        m,l=fit(learner,guard,x,z,y,choices,raw,margin,strata,*staged["extra"])
        for seed,summary in l["seeds"].items():
            parent=baseline["training"]["seeds"][seed]
            assert all(summary[k]==parent[k] for k in ("known_hash","anchor_hash","init_hash"))
            factor.prior.agreement(parent["last_losses"]["near_both"],summary["last_losses"]["near_both"])
        return m,l

    with patch.dict(target,{"observations":observations,"training":train,"ARMS":ARMS,"HERE":HERE}):
        factor.run(project,data,out)
    got=factor.grids.read(out/"results.json")["replay"]
    for arm in ("old_center","near_both"):
        factor.prior.agreement(report[arm],got[arm])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    assert all((HERE/f).exists()==a.verify for f in FILES)
    with TemporaryDirectory(prefix="west_group_identity_fit_",dir=a.data) as temp:
        folder=Path(temp)
        run(a.project,a.data,folder)
        if a.verify:
            for path in (HERE,folder):
                assert factor.grids.read(path/"results.json")["lock_sha256"]==sha256((path/"lock.json").read_bytes()).hexdigest()
            ledger={}
            for f in FILES:
                u,v=(HERE/f).read_bytes(),(folder/f).read_bytes()
                ledger[f]=dict(absolute_float_delta=factor.prior.agreement(json.loads(u),json.loads(v)),
                               original_sha256=sha256(u).hexdigest(),replay_sha256=sha256(v).hexdigest(),byte_identical=u==v)
            (HERE/"verification.json").write_text(json.dumps(ledger,indent=2)+"\n",encoding="utf8")
        else:
            for f in FILES:
                (folder/f).replace(HERE/f)


if __name__=="__main__":
    main()
