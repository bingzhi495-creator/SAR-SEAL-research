"""Hold the margin side fixed while separating the old score and measured features."""
from argparse import ArgumentParser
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
prior = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_margin_observation_training/train.py")))
grids = prior.grids
ARMS = ("old_center", "far_both", "near_both", "near_score_far_physics", "far_score_near_physics")
FILES = ("lock.json", "results.json")


def same_side_pairs(rc, ids, margin, distances, identity):
    matched = {}
    stats = dict(near_reference_sides=[0, 0], paired_reference_sides=[0, 0],
                 paired_identities=0, identities_both_sides=0)
    for event, row in identity.items():
        known = ids == event
        for side, mask in enumerate((margin < 0, margin >= 0)):
            local = known & mask
            near = np.flatnonzero(local & (abs(margin) <= .25))
            if not len(near):
                continue
            stats["near_reference_sides"][side] += 1
            key = np.lexsort((rc[near, 1], rc[near, 0], distances[near], abs(margin[near])))
            i = near[key[0]]
            gap = abs(distances-distances[i])
            far = np.flatnonzero(local & (abs(margin) >= .5) & (gap <= 10.))
            if not len(far):
                continue
            key = np.lexsort((rc[far, 1], rc[far, 0], gap[far]))
            matched.setdefault(row, []).append((int(far[key[0]]), int(i)))
            stats["paired_reference_sides"][side] += 1
    stats["paired_identities"] = len(matched)
    stats["identities_both_sides"] = sum(len(v)==2 for v in matched.values())
    return matched, stats


def make_readouts(far_x, far_z, near_x, near_z):
    if (near_z >= 0) != (far_z >= 0):
        raise ValueError("Near and far score must be from the same side")
    near_score = far_x.copy()
    near_score[0] = near_x[0]
    far_score = near_x.copy()
    far_score[0] = far_x[0]
    return ((far_x,far_z),(near_x,near_z),(near_score,near_z),(far_score,far_z))


def observations(r, surface, truth, packed, nets, project, data, cut, loc, scale):
    frames, comparisons, details = [], {}, {}
    offset = 0
    for day in grids.DAYS:
        bank = r.engine.open_bank(data, project, day, "train").calls
        indices, roles, _ = r.engine.labelled(data, project, day, bank)
        calls, roles = bank[indices[roles>0]], roles[roles>0]
        values, _ = surface.extract(r, data, day, calls, "train")
        usable = np.isfinite(values).all(1)
        calls, roles, values = calls[usable], roles[usable], values[usable]
        known_inputs = surface.designs(calls, values, cut, loc, scale)["true_surface"]
        frames.append((known_inputs,calls[:,0]-cut,roles==2))
        grid, events, labels, admitted = truth.product_truth(data, project, day)
        idx = np.flatnonzero(roles==1)
        dist, ref = cKDTree(events).query(grid(*calls[idx,1:].T), k=2)
        assert ((dist[:,0]<=200.) & (dist[:,1]>200.)).all()
        assert (admitted[ref[:,0]] & (labels[ref[:,0]]==1)).all()
        identity = dict(zip(ref[:,0],idx+offset,strict=True))
        assert len(identity)==len(idx)
        offset += len(values)

        rc, targets, distance, _ = grids.short_grid(truth,grid,events,labels,admitted)
        folder = data/"dense_polar_channels"/day
        old = set(map(tuple,bank[:,1:]))
        take = (np.isin(targets,list(identity)) &
                np.asarray([tuple(p) not in old for p in rc],bool) &
                grids.visible_cells(rc,folder,grids.tile_file,r,day,truth))
        rc, targets, distance = rc[take], targets[take], distance[take]
        z = grids.measure_day(rc,folder,grids.tile_file,r,packed,nets)-cut
        new_calls = np.column_stack((z+cut,rc))
        fields, _ = surface.extract(r,data,day,new_calls,"train")
        ready = np.isfinite(fields).all(1)
        new_x = surface.designs(new_calls[ready],fields[ready],cut,loc,scale)["true_surface"]
        z, rc, targets, distance = z[ready], rc[ready], targets[ready], distance[ready]
        chosen, stats = same_side_pairs(rc,targets,z,distance,identity)
        for row,pairs in chosen.items():
            comparisons[row] = [make_readouts(new_x[j],z[j],new_x[i],z[i]) for j,i in pairs]
        details[day] = stats | dict(ship=int(np.count_nonzero(roles==2)),nonship=len(idx),physical_views=len(z))
        print(day, details[day],flush=True)
    return (*[np.concatenate(t) for t in zip(*frames,strict=True)], comparisons, details)


def training(learner, guard, x, z, labels, choices, raw, margin, strata):
    base = learner.base
    steps = ceil(300*len(labels)/base.BATCH)
    models = {name: [] for name in ARMS}
    records = {}
    xt, zt, y = torch.from_numpy(x), torch.as_tensor(z,dtype=torch.float32), torch.as_tensor(labels,dtype=torch.float32)
    uxt, uzt = torch.from_numpy(raw), torch.as_tensor(margin,dtype=torch.float32)
    for seed in base.SEEDS:
        known = base.balanced_batches(labels,seed,steps,base.BATCH)
        unknown = guard.draw(strata,steps,seed,base.BATCH)
        rng = np.random.default_rng(np.random.SeedSequence([20261206,613,seed]))
        substitute = rng.random(known.shape)<.5
        number = rng.integers(0,2,known.shape)
        og_x, og_z = xt[known],zt[known]
        fit_data = [(og_x.clone(),og_z.clone()) for _ in ARMS[1:]]
        updated = set()
        sides = [0,0]
        for a,b in zip(*np.where(substitute),strict=True):
            key = known[a,b]
            if key not in choices:
                continue
            variants = choices[key]
            pair = variants[number[a,b]%len(variants)]
            updated.add(int(key))
            signs = [(m>=0) for _,m in pair]
            assert signs.count(signs[0])==4 and not labels[key]
            sides[int(signs[0])] += 1
            for (current_x,current_z),(readout,value) in zip(fit_data,pair,strict=True):
                current_x[a,b] = torch.from_numpy(readout)
                current_z[a,b] = value.item()
        record = dict(known_hash=guard.hash_array(known),anchor_hash=guard.hash_array(unknown),
                      replacements_by_same_side=sides,exposed_identities=len(updated),last_losses={})
        records[str(seed)] = record
        for arm,(bx,bz) in zip(ARMS,[(og_x,og_z),*fit_data],strict=True):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            init = sha256(b"".join(p.detach().numpy().astype("<f4").tobytes() for p in net.parameters())).hexdigest()
            assert init==record.setdefault("init_hash",init)
            opt = torch.optim.AdamW(net.parameters(),lr=base.LR,weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps-1,eta_min=base.LR*.01)
            for i,(k,u) in enumerate(zip(known,unknown,strict=True)):
                opt.zero_grad(set_to_none=True)
                bce = learner.point_loss(bz[i]+torch.tanh(net(bx[i]).squeeze(1)),bz[i],y[k])
                loss = bce+.5*guard.penalty("positive_anchor",uzt[u],torch.tanh(net(uxt[u]).squeeze(1)))
                loss.backward()
                opt.step()
                if i<steps-1:
                    schedule.step()
            assert torch.isfinite(loss)
            record["last_losses"][arm] = dict(bce=float(bce.detach()),loss=float(loss.detach()))
            models[arm].append(net.eval())
            print(seed,arm,steps,flush=True)
    return models,dict(steps=steps,batch=base.BATCH,fit_identities=len(labels),label_slots=steps*base.BATCH,seeds=records)


def run(project,data,out):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local","power_rd_projection","local_rd_input","")]
    core = grids.load("west_original_halfwindow_rerank/study.py")
    guard = grids.load("west_ground_one_sided_guard/study.py")
    surface = grids.load("west_ground_background_surface/study.py")
    r = grids.load("rd_native_spectral_filter/rd_filter.py")
    cfar = grids.load("west_joshi_rd_cfar_baseline/cfar.py")
    truth = grids.load("west_object_identity_factorization/inputs.py")
    packed = grids.load("west_crowded_second_peak/deblend.py")
    learner = core.load_script("west_rd_signed_union/study.py","matched_side_learner")
    learner.configure_cpu()
    official = grids.read(PUBLIC/"west_ground_one_sided_guard/lock.json")
    previous = grids.read(PUBLIC/"west_margin_observation_training/lock.json")
    norm = grids.read(PUBLIC/"west_ground_background_surface/lock.json")["training"]
    loc,scale = np.asarray(norm["location"]),np.asarray(norm["scale"])
    anchors = grids.read(PUBLIC/"west_original_halfwindow_rerank/lock.json")["anchors"]
    cut = anchors["high"]
    x,z,y,choices,intake = observations(r,surface,truth,packed,packed.models(r,project,data),project,data,cut,loc,scale)
    assert len(y)==190 and y.sum()==122 and choices
    raw,margin,strata,accounts = guard.backgrounds(surface,r,truth,project,data,cut,loc,scale)
    assert accounts==official["anchor_sampling"]
    models,fit = training(learner,guard,x,z,y,choices,raw,margin,strata)
    for seed, note in fit["seeds"].items():
        original = previous["training"]["near_views_by_seed"][seed]
        for key in ("known_hash","anchor_hash","init_hash"):
            assert note[key]==original[key]
        assert note["last_losses"]["old_center"]==original["last_losses"]["old_center"]

    def expanded(calls,fields,cut,loc,scale):
        x = surface.designs(calls,fields,cut,loc,scale)["true_surface"]
        return {arm:x for arm in ARMS}

    def frames(days):
        with patch.dict(surface.grouped.__globals__,{"designs":expanded}):
            return surface.grouped(r,cfar,learner,models,loc,scale,project,data,days,cut)

    early,support = frames(r.wind["EARLY"])
    assert support==official["early"]
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    api = r.engine.earlier_score
    with patch.dict(core.select.__globals__,{"ARMS":ARMS,"WIDTHS":guard.WIDTHS}):
        fixed,picked = core.select(api,r,early,n,area,anchors)
    assert picked["old_center"]==previous["choices"]["old_center"]
    lock = out/"lock.json"
    r.engine.save(lock,dict(early=fixed,training=fit,intake=intake,choices=picked,late_read_before_lock=False,
                           protocol_sha256=guard.digest(HERE/"PROTOCOL_ZH.md")))
    print("July locked",guard.digest(lock),flush=True)
    late,support = frames(r.wind["LATE"])
    area,n = r.engine.SCOPES["full"]
    results = core.late_report(r,api,cfar,late,n,area,anchors,picked)
    old = grids.read(PUBLIC/"west_margin_observation_training/results.json")
    assert results["old_center"]==old["replay"]["old_center"]
    r.engine.save(out/"results.json",dict(replay=results,late_support=support,lock_sha256=guard.digest(lock),
                                         exact_baseline=True,formal_confirmation_scored=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    assert all((HERE/f).exists()==args.verify for f in FILES)
    with TemporaryDirectory(prefix="west_margin_same_side_",dir=args.data) as root:
        tmp = Path(root)
        run(args.project,args.data,tmp)
        if args.verify:
            for folder in (HERE,tmp):
                assert grids.read(folder/"results.json")["lock_sha256"]==sha256((folder/"lock.json").read_bytes()).hexdigest()
            ledger = {}
            for f in FILES:
                a,b = (HERE/f).read_bytes(),(tmp/f).read_bytes()
                ledger[f] = dict(absolute_float_delta=prior.agreement(json.loads(a),json.loads(b)),
                                 reference_sha256=sha256(a).hexdigest(),verify_sha256=sha256(b).hexdigest(),byte_match=a==b)
            (HERE/"verification.json").write_text(json.dumps(ledger,indent=2)+"\n",encoding="utf8")
        else:
            for f in FILES:
                (tmp/f).replace(HERE/f)


if __name__=="__main__":
    main()
