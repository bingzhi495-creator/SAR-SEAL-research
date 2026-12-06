"""Learn RD candidate corrections with a penalty specifically on score crossings."""
import argparse
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("bce", "positive_anchor", "crossing_anchor")
GUARDS = (-.5, 0., .5, 1.)
BINS = (-1.5, -1., -.5, 0., .5, 1.)
WIDTHS = (0., .25, .5, 1.)
FILES = ("lock.json", "results.json")


def read(p):
    return json.loads(p.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hash_array(a):
    return sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def load(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC/relative)))


def penalty(arm, score, delta):
    if arm == "bce":
        return (delta*0.).mean()
    if arm == "positive_anchor":
        return delta.clamp_min(0.).square().mean()
    cut = delta.new_tensor(GUARDS)
    exceedance = (score[:,None]+delta[:,None]-cut).clamp_min(0.)
    return (exceedance.square()*(score[:,None]<cut)).mean()


def draw(strata, steps, seed, batch):
    rng=np.random.default_rng(np.random.SeedSequence([seed,20261206,791]))
    groups=np.unique(strata)
    schedule=np.resize(rng.permutation(groups),steps*batch)
    rng.shuffle(schedule)
    assigned=np.empty(schedule.size,dtype=int)
    for key in groups:
        m=schedule==key
        assigned[m]=rng.choice(np.flatnonzero(strata==key),m.sum(),replace=True)
    counts=np.unique(strata[assigned],return_counts=True)[1]
    assert max(counts)-min(counts)<=1
    return assigned.reshape(steps,batch)


def fit(learner, x, z, labels, raw, margin, strata):
    bx=torch.from_numpy(x)
    bz=torch.as_tensor(z,dtype=torch.float32)
    y=torch.as_tensor(labels,dtype=torch.float32)
    ux=torch.from_numpy(raw)
    uz=torch.as_tensor(margin,dtype=torch.float32)
    b=learner.base
    steps=ceil(300*len(labels)/b.BATCH)
    models={name:[] for name in ARMS}
    logs={}
    for seed in b.SEEDS:
        known=b.balanced_batches(labels,seed,steps,b.BATCH)
        unknown=draw(strata,steps,seed,b.BATCH)
        row=logs[str(seed)]=dict(known_hash=hash_array(known),anchor_hash=hash_array(unknown),
                                anchor_unique=int(len(np.unique(unknown))),objectives={})
        for arm in ARMS:
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            key=sha256(b"".join(v.detach().numpy().astype("<f4").tobytes()
                                for v in net.parameters())).hexdigest()
            assert row.setdefault("init_hash",key)==key
            optimizer=torch.optim.AdamW(net.parameters(),lr=b.LR,weight_decay=.01)
            cycle=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps-1,eta_min=b.LR*.01)
            for step,(k,u) in enumerate(zip(known,unknown,strict=True),1):
                optimizer.zero_grad(set_to_none=True)
                residual=torch.tanh(net(bx[k]).squeeze(1))
                bce=learner.point_loss(bz[k]+residual,bz[k],y[k])
                loss=bce+.5*penalty(arm,uz[u],torch.tanh(net(ux[u]).squeeze(1)))
                loss.backward()
                optimizer.step()
                if step<steps:
                    cycle.step()
            assert torch.isfinite(loss)
            models[arm].append(net.eval())
            row["objectives"][arm]=dict(bce=float(bce.detach()),loss=float(loss.detach()))
            print("Train",arm,seed,steps,flush=True)
    return models,dict(labeled_fit=int(len(labels)),positive=int(labels.sum()),steps=steps,
                       batch=b.BATCH,labeled_exposure=steps*b.BATCH,
                       anchoring_exposure=steps*b.BATCH,parameters=sum(x.numel() for x in net.parameters()),
                       final_lr=optimizer.param_groups[0]["lr"],seed=logs)


def backgrounds(surface,r,truth,project,data,cut,loc,scale):
    xx,margins,strata,accounts=[],[],[],{}
    for i,day in enumerate(r.wind["EARLY"]):
        calls=r.engine.open_bank(data,project,day,"train").calls
        grid,events,_,_=truth.product_truth(data,project,day)
        dist=cKDTree(events).query(truth.sphere(calls,grid))[0]
        eligible=calls[dist>600.]
        del dist
        observed,_=surface.extract(r,data,day,eligible,"train")
        keep=np.isfinite(observed).all(axis=1)
        xx.append(surface.designs(eligible[keep],observed[keep],cut,loc,scale)["true_surface"])
        margin=eligible[keep,0]-cut
        code=np.digitize(margin,BINS)+i*(len(BINS)+1)
        margins.append(margin)
        strata.append(code)
        accounts[day]=dict(all_candidates=len(calls),far_count=len(eligible),anchors=int(keep.sum()),
                           margin_bins=np.bincount(code-i*(len(BINS)+1),minlength=len(BINS)+1).tolist())
        print("Anchor support",day,accounts[day],flush=True)
    return np.vstack(xx),np.concatenate(margins),np.concatenate(strata),accounts


def run(project,data,output):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path[:0]=[str(project/n) for n in ("tools_local","power_rd_projection","local_rd_input","")]
    core=load("west_original_halfwindow_rerank/study.py")
    surface=load("west_ground_background_surface/study.py")
    learner=core.load_script("west_rd_signed_union/study.py","ground_guard_learner")
    learner.configure_cpu()
    r=load("rd_native_spectral_filter/rd_filter.py")
    cfar=load("west_joshi_rd_cfar_baseline/cfar.py")
    truth=load("west_object_identity_factorization/inputs.py")
    old_path=PUBLIC/"west_ground_background_surface/lock.json"
    prior=read(old_path)
    old=prior["training"]
    anchors=read(PUBLIC/"west_original_halfwindow_rerank/lock.json")["anchors"]
    cut=anchors["high"]
    captured={}
    def capture(designs,margin,labels):
        captured.update(x=designs["true_surface"],z=margin,y=labels)
        return {},{}
    _,loc,scale,_=surface.train(r,SimpleNamespace(fit=capture),project,data,cut)
    assert loc.tolist()==old["location"] and scale.tolist()==old["scale"]
    bg,margin,strata,accounts=backgrounds(surface,r,truth,project,data,cut,loc,scale)
    models,fitted=fit(learner,captured["x"],captured["z"],captured["y"],bg,margin,strata)
    assert fitted["positive"]==old["fit_ships"] and fitted["labeled_fit"]==190
    for seed,row in fitted["seed"].items():
        k=list(fitted["seed"]).index(seed)
        assert row["known_hash"]==old["exposure"][seed]["batch_indices_sha256"]
        assert row["init_hash"]==old["initial_parameters_sha256"][seed]
        assert abs(row["objectives"]["bce"]["bce"]-old["last_batch_losses"]["true_surface"][k])<1e-7
    original_designs=surface.designs
    def expanded(calls,x,cutoff,loc,scale):
        common=original_designs(calls,x,cutoff,loc,scale)["true_surface"]
        return {name:common for name in ARMS}
    args=(r,cfar,learner,models,loc,scale,project,data)
    def frames(days):
        with patch.dict(surface.grouped.__globals__,{"designs":expanded}):
            return surface.grouped(*args,days,cut)
    early,support=frames(r.wind["EARLY"])
    assert support==prior["early_support"]
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    api=r.engine.earlier_score
    with patch.dict(core.select.__globals__,{"ARMS":ARMS,"WIDTHS":WIDTHS}):
        original,choices=core.select(api,r,early,n,area,anchors)
    assert choices["bce"]["picked"]==prior["choices"]["true_surface"]["picked"]
    lock=output/"lock.json"
    r.engine.save(lock,dict(training=fitted,early=support,anchor_sampling=accounts,choices=choices,
                            original=original,protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                            prior_sha256=digest(old_path),late_read_before_lock=False,
                            formal_confirmation_scored=False))
    print("July thresholds locked",digest(lock),flush=True)
    late,support=frames(r.wind["LATE"])
    area,n=r.engine.SCOPES["full"]
    replay=core.late_report(r,api,cfar,late,n,area,anchors,choices)
    previous=read(PUBLIC/"west_ground_background_surface/results.json")
    assert support==previous["late_support"] and replay["bce"]==previous["replay"]["true_surface"]
    changes={}
    for arm in ARMS:
        by_cut={}
        for offset in GUARDS:
            by_day=core.identity_changes(late,arm,1.,cut+offset)
            for day,(_,calls,delta) in late.items():
                old,new=calls[:,0]>=cut+offset,calls[:,0]+delta[arm]>=cut+offset
                by_day[day].update(added_alerts=int((new&~old).sum()),removed_alerts=int((old&~new).sum()))
            by_cut[str(offset)]=by_day
        changes[arm]=by_cut
    r.engine.save(output/"results.json",dict(late=support,replay=replay,guard_crossings=changes,
                                             exact_old_map_bce_reproduced=True,lock_sha256=digest(lock),
                                             formal_confirmation_scored=False,weights_written=False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    p=cli.parse_args()
    if not all((HERE/name).exists()==p.verify for name in FILES):
        raise FileExistsError("Use --verify only when both canonical receipts exist")
    with TemporaryDirectory(prefix="west_rd_upcross_",dir=p.data) as temp:
        output=Path(temp)
        run(p.project,p.data,output)
        if p.verify:
            for name in FILES:
                assert (HERE/name).read_bytes()==(output/name).read_bytes(),name
            (HERE/"verification.json").write_text(json.dumps(
                dict(byte_exact_sha256={name:digest(HERE/name) for name in FILES},
                     formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
        else:
            for name in FILES:
                (output/name).replace(HERE/name)


if __name__=="__main__":
    main()
