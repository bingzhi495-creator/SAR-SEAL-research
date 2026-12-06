"""Pair actual near-threshold vessels and nonships in the West training areas."""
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
from torch import nn
from torch.nn.functional import softplus

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
factor = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_margin_factorial_control/study.py")))
ARMS = ("old_center","near_both","pair_rank","joint_threshold","shifted_joint")
FILES = ("lock.json","results.json")
PAIRS_PER_STEP = 12
TEMPERATURE = .25


def pairing(ship_xyz, ship_z, ship_rows, neg_xyz, neg_z, neg_ids):
    ids = np.asarray(neg_ids)
    rows = []
    for dist,margin,ship in zip(np.linalg.norm(ship_xyz[:,None,:]-neg_xyz,axis=-1),
                                np.abs(ship_z[:,None]-neg_z),ship_rows,strict=True):
        valid = np.flatnonzero(margin<=.25)
        order = np.lexsort((valid,margin[valid],dist[valid]))
        seen = set()
        for i in valid[order]:
            if ids[i] in seen:
                continue
            rows.append((ship,int(i),float(dist[i])))
            seen.add(ids[i])
            if len(seen)==2:
                break
    return rows


def read_pairs(r,surface,truth,project,data,cut,choices):
    offset=0
    xt,zt,spots,positive,swap,details=[],[],[],[],[],{}
    for day in factor.grids.DAYS:
        bank = r.engine.open_bank(data,project,day,"train").calls
        indices,roles,_ = r.engine.labelled(data,project,day,bank)
        calls,roles = bank[indices[roles>0]],roles[roles>0]
        measured,_=surface.extract(r,data,day,calls,"train")
        ready=np.isfinite(measured).all(1)
        calls,roles=calls[ready],roles[ready]
        grid,_,_,_=truth.product_truth(data,project,day)
        lat=calls[:,1:].astype(int)
        ground=grid(*lat.T)
        margin=calls[:,0]-cut
        positive_idx=np.flatnonzero((roles==2)&(abs(margin)<=.25))
        candidates=[(offset+i,k,view[1]) for i in np.flatnonzero(roles==1)
                    for k,view in enumerate(choices.get(offset+i,()))]
        if not len(candidates):
            offset+=len(calls)
            continue
        neg_ids=np.asarray([p for p,_,_ in candidates])
        neg_x=np.stack([x for _,_,(x,_) in candidates])
        neg_z=np.asarray([z for _,_,(_,z) in candidates])
        neg_loc=ground[neg_ids-offset]
        alternate={}
        for n,(_,_,(_,m)) in enumerate(candidates):
            usable= np.flatnonzero((neg_ids!=neg_ids[n])&((neg_z>=0)==(m>=0)))
            if len(usable):
                dist=np.abs(neg_z[usable]-m)
                order=np.lexsort((neg_ids[usable],dist))
                alternate[n]=int(usable[order[0]])
        rows=pairing(ground[positive_idx],margin[positive_idx],positive_idx+offset,neg_loc,neg_z,neg_ids)
        final=[]
        for p,n,d in rows:
            if n not in alternate:
                continue
            k=alternate[n]
            controls=neg_x[k].copy()
            controls[0]=neg_x[n,0]
            xt.append(neg_x[n]); zt.append(neg_z[n]); positive.append(p); swap.append(controls)
            spots.append(day)
            final.append((p,n,d))
        distances=[d for _,_,d in final]
        details[day]=dict(eligible_ships=len(positive_idx),possible_pairs=len(rows),
                          admitted_pairs=len(final),unique_ships=len({p for p,_,_ in final}),
                          unique_nonships=len({int(neg_ids[n]) for _,n,_ in final}),
                          same_block=int(sum(np.all(lat[p-offset]//512==lat[neg_ids[n]-offset]//512)
                                             for p,n,_ in final)),
                          distances_m_min_median_max=[float(v) for v in (min(distances),np.median(distances),max(distances))]
                           if distances else [],
                          nonship_threshold_sides=[int(sum((neg_z[n]>=0)==side for _,n,_ in final))
                                                   for side in (False,True)])
        print(day,details[day],flush=True)
        offset+=len(calls)
    assert offset==190 and len(positive)>0
    return np.asarray(positive),np.stack(xt),np.asarray(zt),np.stack(swap),np.asarray(spots),details


def joint(positive,negative):
    return (softplus(-positive/TEMPERATURE)+softplus(negative/TEMPERATURE)).mean()/2


def fit(learner,guard,x,z,labels,choices,raw,margin,strata,paired):
    base=learner.base
    steps=2375
    assert len(labels)==190 and labels.sum()==122 and base.BATCH==24
    p,nx,nz,sx,dates,details=paired
    x=torch.from_numpy(x)
    z=torch.as_tensor(z,dtype=torch.float32)
    y=torch.as_tensor(labels,dtype=torch.float32)
    nx,sx,nz=torch.from_numpy(nx),torch.from_numpy(sx),torch.as_tensor(nz,dtype=torch.float32)
    assert (z[p].abs()<=.25).all() and (nz.abs()<=.25).all()
    assert torch.equal(nx[:,0],sx[:,0])
    ux,uz=torch.from_numpy(raw),torch.as_tensor(margin,dtype=torch.float32)
    fitted={arm:[] for arm in ARMS}
    ledger={}
    for seed in base.SEEDS:
        known=base.balanced_batches(labels,seed,steps,base.BATCH)
        unknown=guard.draw(strata,steps,seed,base.BATCH)
        rng=np.random.default_rng(np.random.SeedSequence([20261206,613,seed]))
        replace=rng.random(known.shape)<.5
        number=rng.integers(0,2,known.shape)
        center_x,center_z=x[known],z[known]
        near_x,near_z=center_x.clone(),center_z.clone()
        for a,b in zip(*np.where(replace),strict=True):
            row=known[a,b]
            if row in choices:
                obs,m=choices[row][number[a,b]%len(choices[row])][1]
                near_x[a,b],near_z[a,b]=torch.from_numpy(obs),m.item()
        drawn=np.random.default_rng(np.random.SeedSequence([20261206,812,seed])).integers(
                  0,len(p),size=(steps,PAIRS_PER_STEP))
        record=dict(known_hash=guard.hash_array(known),anchor_hash=guard.hash_array(unknown),
                    pair_hash=guard.hash_array(drawn),pair_slots=drawn.size,
                    slot_by_date={str(day):int((dates[drawn]==day).sum()) for day in np.unique(dates)},
                    last_losses={},true_pair_prediction={})
        ledger[str(seed)]=record
        for arm in ARMS:
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            init=sha256(b"".join(v.detach().numpy().astype("<f4").tobytes() for v in net.parameters())).hexdigest()
            assert init==record.setdefault("init_hash",init)
            opt=torch.optim.AdamW(net.parameters(),lr=base.LR,weight_decay=.01)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps-1,eta_min=base.LR*.01)
            bx,bz=(center_x,center_z) if arm=="old_center" else (near_x,near_z)
            target=sx if arm=="shifted_joint" else nx
            for i,(k,u,dt) in enumerate(zip(known,unknown,drawn,strict=True)):
                opt.zero_grad(set_to_none=True)
                residual=torch.tanh(net(bx[i]).squeeze(1))
                bce=learner.point_loss(bz[i]+residual,bz[i],y[k])
                loss=bce+.5*guard.penalty("positive_anchor",uz[u],torch.tanh(net(ux[u]).squeeze(1)))
                pos=z[p[dt]]+torch.tanh(net(x[p[dt]]).squeeze(1))
                neg=nz[dt]+torch.tanh(net(target[dt]).squeeze(1))
                pair=softplus((neg-pos)/TEMPERATURE).mean() if arm=="pair_rank" else joint(pos,neg)
                if arm not in ("old_center","near_both"):
                    loss=loss+.25*pair
                loss.backward()
                opt.step()
                if i<steps-1:
                    schedule.step()
            assert torch.isfinite(loss)
            record["last_losses"][arm]=dict(bce=float(bce.detach()),loss=float(loss.detach()))
            with torch.inference_mode():
                pos=z[p]+torch.tanh(net(x[p]).squeeze(1))
                neg=nz+torch.tanh(net(nx).squeeze(1))
                record["true_pair_prediction"][arm]=dict(ship_above=int((pos>=0).sum()),
                       nonship_below=int((neg<0).sum()),both=int(((pos>=0)&(neg<0)).sum()),
                       ship_outranks=int((pos>neg).sum()))
            fitted[arm].append(net.eval())
            print(seed,arm,steps,flush=True)
    return fitted,dict(steps=steps,batch=base.BATCH,identities=len(labels),label_slots=steps*base.BATCH,
                       paired_exposure_per_step=PAIRS_PER_STEP,paired_design=details,seeds=ledger)


def run(project,data,out):
    delegated=factor.run
    g=delegated.__globals__
    baseline=factor.grids.read(PUBLIC/"west_margin_factorial_control/lock.json")
    last=factor.grids.read(PUBLIC/"west_margin_factorial_control/results.json")["replay"]
    found={}
    def observations(r,surface,truth,packed,nets,project,data,cut,loc,scale):
        stable=factor.observations(r,surface,truth,packed,nets,project,data,cut,loc,scale)
        found["pairs"]=read_pairs(r,surface,truth,project,data,cut,stable[3])
        return stable
    def train(learner,guard,x,z,y,choices,raw,margin,strata):
        model,meta=fit(learner,guard,x,z,y,choices,raw,margin,strata,found["pairs"])
        for seed,note in meta["seeds"].items():
            old=baseline["training"]["seeds"][seed]
            for key in ("known_hash","anchor_hash","init_hash"):
                assert old[key]==note[key]
            assert old["last_losses"]["old_center"]==note["last_losses"]["old_center"]
            factor.prior.agreement(old["last_losses"]["near_both"],note["last_losses"]["near_both"])
        return model,meta
    with patch.dict(g,{"observations":observations,"training":train,"ARMS":ARMS,"HERE":HERE}):
        delegated(project,data,out)
    got=factor.grids.read(out/"results.json")["replay"]
    for arm in ("old_center","near_both"):
        factor.prior.agreement(last[arm],got[arm])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    assert all((HERE/f).exists()==a.verify for f in FILES)
    with TemporaryDirectory(prefix="west_margin_pair_crossing_",dir=a.data) as temp:
        folder=Path(temp)
        run(a.project,a.data,folder)
        if a.verify:
            ledger={}
            for parent in (HERE,folder):
                assert factor.grids.read(parent/"results.json")["lock_sha256"]==sha256((parent/"lock.json").read_bytes()).hexdigest()
            for f in FILES:
                old,new=(HERE/f).read_bytes(),(folder/f).read_bytes()
                ledger[f]=dict(absolute_float_delta=factor.prior.agreement(json.loads(old),json.loads(new)),
                               original_sha256=sha256(old).hexdigest(),replay_sha256=sha256(new).hexdigest(),
                               byte_identical=old==new)
            (HERE/"verification.json").write_text(json.dumps(ledger,indent=2)+"\n",encoding="utf8")
        else:
            for f in FILES:
                (folder/f).replace(HERE/f)


if __name__=="__main__":
    main()
