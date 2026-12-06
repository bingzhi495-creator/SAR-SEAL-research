"""Add two independently measured May nonships at identical update count."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
previous = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_margin_factorial_control/study.py")))
may = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_may11_surface_admission/study.py")))
ARMS = ("old_center","near_both","may_added","july_repetition")
FILES = ("lock.json","results.json")


def may_inputs(project,data,out,cut,surface,loc,scale):
    captured = {}
    original = may.summarize_surface

    def remember(model,windows,domain):
        report = original(model,windows,domain)
        values, status = model.summarize(windows.reshape(len(windows),2,-1),domain.reshape(len(windows),-1))
        assert len(values)==2 and status["valid"].all() and np.isfinite(values).all()
        captured["values"] = values
        return report

    with TemporaryDirectory(prefix="may_verified_inputs_",dir=out) as tmp:
        target = Path(tmp)
        with patch.dict(may.run.__globals__,{"summarize_surface":remember}):
            may.run(project,data,target)
        for f in FILES:
            assert (target/f).read_bytes()==(PUBLIC/"west_may11_surface_admission"/f).read_bytes()
    source = data/"early_native_candidate_pool/20200511_train.npz"
    r = previous.grids.load("west_early_extreme_rank/may_admission.py")
    with np.load(r.ordinary(source),allow_pickle=False) as src:
        calls, ship = src["calls"],src["is_ship"]
    high = may.load(may.BASE/"lock.json")["score_thresholds"]["high"]
    assert abs(high-cut)<1e-9
    select = ~ship & (calls[:,0]>=high) & (calls[:,0]<=high+.25)
    actual = calls[select]
    inputs = surface.designs(actual,captured["values"],cut,loc,scale)["true_surface"]
    assert len(inputs)==2
    return inputs,actual[:,0]-cut


def controls(choices,new_z):
    available = [(i,rows[n][1]) for i,rows in choices.items() for n in range(len(rows))
                 if rows[n][1][1]>=0.]
    (row_a,(xa,za)),(row_b,(xb,zb)) = min(
        (combo for combo in itertools.permutations(available,2) if combo[0][0]!=combo[1][0]),
        key=lambda combo: (sum(abs(item[1][1]-m) for item,m in zip(combo,new_z,strict=True)),
                           combo[0][0],combo[1][0]))
    assert row_a!=row_b
    return np.stack((xa,xb)), np.asarray((za,zb))-new_z


def train(learner,guard,x,z,labels,choices,raw,margin,strata,may_x,may_z):
    base = learner.base
    steps = 2375
    assert len(labels)==190 and int(labels.sum())==122 and base.BATCH==24
    check_x,margin_diff = controls(choices,may_z)
    check_x[:,0] = may_x[:,0]
    records = {}
    xt,zt,y = torch.from_numpy(x),torch.as_tensor(z,dtype=torch.float32),torch.as_tensor(labels,dtype=torch.float32)
    uxt,uzt = torch.from_numpy(raw),torch.as_tensor(margin,dtype=torch.float32)
    models = {name:[] for name in ARMS}
    for seed in base.SEEDS:
        known = base.balanced_batches(labels,seed,steps,base.BATCH)
        unknown = guard.draw(strata,steps,seed,base.BATCH)
        rng = np.random.default_rng(np.random.SeedSequence([20261206,613,seed]))
        substitute = rng.random(known.shape)<.5
        number = rng.integers(0,2,known.shape)
        orig_x,orig_z = xt[known],zt[known]
        near_x,near_z = orig_x.clone(),orig_z.clone()
        for a,b in zip(*np.where(substitute),strict=True):
            row = known[a,b]
            if row in choices:
                obs,m = choices[row][number[a,b]%len(choices[row])][1]
                near_x[a,b],near_z[a,b] = torch.from_numpy(obs),m.item()
        rng_may = np.random.default_rng(np.random.SeedSequence([20261206,711,seed]))
        replaced = (rng_may.random(known.shape)<(2/70)) & ~labels[known]
        picked = rng_may.integers(0,2,size=int(replaced.sum()))
        with_may,repeated,both_z = near_x.clone(),near_x.clone(),near_z.clone()
        with_may[replaced] = torch.from_numpy(may_x[picked])
        repeated[replaced] = torch.from_numpy(check_x[picked])
        both_z[replaced] = torch.as_tensor(may_z[picked],dtype=torch.float32)
        assert torch.equal(with_may[:,:,0],repeated[:,:,0])
        record = dict(known_hash=guard.hash_array(known),anchor_hash=guard.hash_array(unknown),
                      both_arms_new_negative_slots=int(replaced.sum()),replacement_by_object=np.bincount(picked,minlength=2).tolist(),
                      last_losses={})
        records[str(seed)] = record
        arrays = ((orig_x,orig_z),(near_x,near_z),(with_may,both_z),(repeated,both_z))
        for arm,(bx,bz) in zip(ARMS,arrays,strict=True):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            init = sha256(b"".join(p.detach().numpy().astype("<f4").tobytes() for p in net.parameters())).hexdigest()
            assert init==record.setdefault("init_hash",init)
            opt = torch.optim.AdamW(net.parameters(),lr=base.LR,weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps-1,eta_min=base.LR*.01)
            for i,(k,u) in enumerate(zip(known,unknown,strict=True)):
                opt.zero_grad(set_to_none=True)
                bce = learner.point_loss(bz[i]+torch.tanh(net(bx[i]).squeeze(1)),bz[i],y[k])
                loss = bce+.5*guard.penalty("positive_anchor",uzt[u],torch.tanh(net(uxt[u]).squeeze(1)))
                loss.backward()
                opt.step()
                if i<steps-1:
                    scheduler.step()
            assert torch.isfinite(loss)
            record["last_losses"][arm] = dict(bce=float(bce.detach()),loss=float(loss.detach()))
            models[arm].append(net.eval())
            print(seed,arm,steps,flush=True)
    return models,dict(steps=steps,batch=base.BATCH,label_slots=steps*base.BATCH,legacy_objects=len(labels),
                       score_match_absolute_difference_max=float(abs(margin_diff).max()),
                       early_objects_added=2,seeds=records)


def run(project,data,out):
    executed = previous.run
    g = executed.__globals__
    fold = g["grids"]
    baseline = fold.read(PUBLIC/"west_margin_factorial_control/lock.json")
    reference_eval = fold.read(PUBLIC/"west_margin_factorial_control/results.json")["replay"]
    inputs = {}

    def training(learner,guard,x,z,y,choices,raw,margin,strata):
        models,fit = train(learner,guard,x,z,y,choices,raw,margin,strata,*inputs["may"])
        for seed,source in fit["seeds"].items():
            target = baseline["training"]["seeds"][seed]["last_losses"]
            previous.prior.agreement(target["near_both"],source["last_losses"]["near_both"])
        return models,fit

    def observations(r,surface,truth,packed,nets,project,data,cut,loc,scale):
        stable = previous.observations(r,surface,truth,packed,nets,project,data,cut,loc,scale)
        inputs["may"] = may_inputs(project,data,out,cut,surface,loc,scale)
        return stable

    with patch.dict(g,{"observations":observations,"training":training,"ARMS":ARMS,"HERE":HERE}):
        executed(project,data,out)
    output = fold.read(out/"results.json")["replay"]
    for arm in ("old_center","near_both"):
        previous.prior.agreement(reference_eval[arm],output[arm])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    assert all((HERE/f).exists()==a.verify for f in FILES)
    with TemporaryDirectory(prefix="west_may_identity_fit_",dir=a.data) as name:
        folder = Path(name)
        run(a.project,a.data,folder)
        if a.verify:
            for path in (folder,HERE):
                receipt = may.load(path/"results.json")
                assert receipt["lock_sha256"]==may.digest(path/"lock.json")
            result = {}
            for f in FILES:
                old,new = (HERE/f).read_bytes(),(folder/f).read_bytes()
                result[f] = dict(absolute_float_delta=previous.prior.agreement(json.loads(old),json.loads(new)),
                                 original_sha256=sha256(old).hexdigest(),replay_sha256=sha256(new).hexdigest(),
                                 byte_identical=old==new)
            may.write(HERE/"verification.json",result)
        else:
            for f in FILES:
                (folder/f).replace(HERE/f)


if __name__=="__main__":
    main()
