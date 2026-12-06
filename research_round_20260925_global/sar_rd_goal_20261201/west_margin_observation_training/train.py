"""Measure the effect of adding real near-threshold views of known nonships."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ceil, isclose
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import runpy
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
grids = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_closegrid_nonship_supervision/study.py")))

ARMS = ("old_center", "matched_control", "near_threshold")
FILES = ("lock.json", "results.json")


def known_observations(r, surface, truth, packed, nets, project, data, cut, loc, scale):
    all_calls, all_x, all_y, comparisons, details = [], [], [], {}, {}
    total_known = 0
    for day in grids.DAYS:
        bank = r.engine.open_bank(data, project, day, "train").calls
        rows, roles, _ = r.engine.labelled(data, project, day, bank)
        ref_calls, roles = bank[rows[roles > 0]], roles[roles > 0]
        vals, _ = surface.extract(r, data, day, ref_calls, "train")
        valid = np.isfinite(vals).all(1)
        ref_calls, roles, vals = ref_calls[valid], roles[valid], vals[valid]
        all_x.append(surface.designs(ref_calls, vals, cut, loc, scale)["true_surface"])
        all_calls.append(ref_calls)
        all_y.append(roles == 2)
        grid, events, label, admitted = truth.product_truth(data, project, day)
        idx = np.flatnonzero(roles == 1)
        d, assigned = cKDTree(events).query(grid(*ref_calls[idx, 1:].T), k=2)
        assert ((d[:, 0] <= 200.) & (d[:, 1] > 200.)).all()
        identity = dict(zip(assigned[:, 0], idx + total_known, strict=True))
        assert len(identity) == len(idx) and np.all(admitted[assigned[:, 0]] & (label[assigned[:, 0]] == 1))
        total_known += len(vals)
        rc, ids, distances, _ = grids.short_grid(truth, grid, events, label, admitted)
        folder = data/"dense_polar_channels"/day
        old = set(map(tuple, bank[:, 1:]))
        good = (np.isin(ids, list(identity)) &
                np.asarray([tuple(p) not in old for p in rc], bool) &
                grids.visible_cells(rc, folder, grids.tile_file, r, day, truth))
        rc, ids, distances = rc[good], ids[good], distances[good]
        margin = grids.measure_day(rc, folder, grids.tile_file, r, packed, nets)-cut
        candidates = np.column_stack((margin+cut, rc))
        fields, _ = surface.extract(r, data, day, candidates, "train")
        usable = np.isfinite(fields).all(1)
        selected = surface.designs(candidates[usable], fields[usable], cut, loc, scale)["true_surface"]
        margin, ids, distances, rc = margin[usable], ids[usable], distances[usable], rc[usable]
        stats = dict(known_ships=int((roles == 2).sum()), known_nonship=len(idx),
                     candidate_observations=len(ids), near_views=[0, 0],
                     matched_views=[0, 0], opposite_side_control=0, paired_identities=0)
        for ident, row in identity.items():
            in_id = ids == ident
            for side, is_side in enumerate((margin < 0, margin >= 0)):
                near = np.flatnonzero(in_id & (abs(margin) <= .25) & is_side)
                if not len(near):
                    continue
                stats["near_views"][side] += 1
                i = near[np.lexsort((rc[near, 1], rc[near, 0], distances[near], abs(margin[near])))[0]]
                distance_gap = abs(distances-distances[i])
                controls = np.flatnonzero(in_id & (abs(margin) >= .5) & (distance_gap <= 10.))
                if not len(controls):
                    continue
                priorities = np.lexsort((rc[controls, 1], rc[controls, 0],
                                         distance_gap[controls], ~is_side[controls]))
                j = controls[priorities[0]]
                stats["matched_views"][side] += 1
                stats["opposite_side_control"] += int(not is_side[j])
                comparisons.setdefault(row, []).append((selected[j], margin[j], selected[i], margin[i]))
        stats["paired_identities"] = sum(row in comparisons for row in identity.values())
        details[day] = stats
        print(day, stats, flush=True)
    return (np.concatenate(all_x), np.concatenate(all_calls)[:, 0]-cut, np.concatenate(all_y),
            comparisons, details)


def fit(base, learner, guard, x, z, labels, choices, raw, margin, strata):
    steps = ceil(300*len(labels)/base.BATCH)
    models = {a: [] for a in ARMS}
    notes = {}
    source_x, source_z = torch.from_numpy(x), torch.as_tensor(z, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    ux, uz = torch.from_numpy(raw), torch.as_tensor(margin, dtype=torch.float32)
    for seed in base.SEEDS:
        known = base.balanced_batches(labels, seed, steps, base.BATCH)
        unknown = guard.draw(strata, steps, seed, base.BATCH)
        rng = np.random.default_rng(np.random.SeedSequence([20261206, 613, seed]))
        substitute = rng.random(known.shape) < .5
        number = rng.integers(0, 2, known.shape)
        payload = (source_x[known].numpy().copy(), source_z[known].numpy().copy(),
                   source_x[known].numpy().copy(), source_z[known].numpy().copy())
        altered_ids = set()
        sides = [0, 0]
        control_sides = [0, 0]
        for a, b in zip(*np.where(substitute), strict=True):
            row = known[a, b]
            if row not in choices:
                continue
            record = choices[row]
            matched_x, matched_z, actual_x, actual_z = record[number[a,b] % len(record)]
            payload[0][a,b], payload[1][a,b] = matched_x, matched_z
            payload[2][a,b], payload[3][a,b] = actual_x, actual_z
            altered_ids.add(int(row))
            sides[int(actual_z >= 0)] += 1
            control_sides[int(matched_z >= 0)] += 1
        record = dict(known_hash=guard.hash_array(known), anchor_hash=guard.hash_array(unknown),
                      changed_identities=len(altered_ids), replacement_near_sides=sides,
                      replacement_matched_sides=control_sides, last_losses={})
        notes[str(seed)] = record
        data_sets = [(source_x[known], source_z[known])]
        data_sets += [(torch.from_numpy(payload[i]), torch.from_numpy(payload[i+1])) for i in (0, 2)]
        for arm, (bx, bz) in zip(ARMS, data_sets, strict=True):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            key = sha256(b"".join(p.detach().numpy().astype("<f4").tobytes() for p in net.parameters())).hexdigest()
            assert key == record.setdefault("init_hash", key)
            opt = torch.optim.AdamW(net.parameters(), lr=base.LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps-1, eta_min=base.LR*.01)
            for step, (k, u) in enumerate(zip(known, unknown, strict=True)):
                opt.zero_grad(set_to_none=True)
                residual = torch.tanh(net(bx[step]).squeeze(1))
                bce = learner.point_loss(bz[step]+residual, bz[step], y[k])
                loss = bce+.5*guard.penalty("positive_anchor", uz[u], torch.tanh(net(ux[u]).squeeze(1)))
                loss.backward()
                opt.step()
                if step < steps-1:
                    schedule.step()
            assert torch.isfinite(loss)
            record["last_losses"][arm] = dict(bce=float(bce.detach()),loss=float(loss.detach()))
            models[arm].append(net.eval())
            print(seed, arm, steps, flush=True)
    return models, dict(steps=steps, batch=base.BATCH, labeled_objects=len(labels),
                        labeled_slots_per_seed=steps*base.BATCH, near_views_by_seed=notes)


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    guard = grids.load("west_ground_one_sided_guard/study.py")
    core = grids.load("west_original_halfwindow_rerank/study.py")
    surface = grids.load("west_ground_background_surface/study.py")
    learner = core.load_script("west_rd_signed_union/study.py", "margin_view_learner")
    learner.configure_cpu()
    r = grids.load("rd_native_spectral_filter/rd_filter.py")
    cfar = grids.load("west_joshi_rd_cfar_baseline/cfar.py")
    truth = grids.load("west_object_identity_factorization/inputs.py")
    packed = grids.load("west_crowded_second_peak/deblend.py")
    archives = grids.read(PUBLIC/"west_ground_background_surface/lock.json")["training"]
    prior = grids.read(PUBLIC/"west_ground_one_sided_guard/lock.json")
    anchors = grids.read(PUBLIC/"west_original_halfwindow_rerank/lock.json")["anchors"]
    cut = anchors["high"]
    loc, scale = np.asarray(archives["location"]), np.asarray(archives["scale"])
    x, z, labels, choices, intake = known_observations(
        r,surface,truth,packed,packed.models(r,project,data),project,data,cut,loc,scale)
    assert len(labels) == 190 and labels.sum() == 122 and len(choices) > 0
    raw, margin, strata, accounts = guard.backgrounds(surface,r,truth,project,data,cut,loc,scale)
    assert accounts == prior["anchor_sampling"]
    models, training = fit(learner.base,learner,guard,x,z,labels,choices,raw,margin,strata)
    for seed, notes in training["near_views_by_seed"].items():
        old = prior["training"]["seed"][seed]
        for item in ("known_hash", "anchor_hash", "init_hash"):
            assert notes[item] == old[item]
        assert notes["last_losses"]["old_center"] == old["objectives"]["positive_anchor"]

    def design(calls, fields, score, center, spread):
        x = surface.designs(calls,fields,score,center,spread)["true_surface"]
        return {arm: x for arm in ARMS}

    def frames(days):
        with patch.dict(surface.grouped.__globals__, {"designs": design}):
            return surface.grouped(r,cfar,learner,models,loc,scale,project,data,days,cut)

    early, support = frames(r.wind["EARLY"])
    assert support == prior["early"]
    api = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    with patch.dict(core.select.__globals__,{"ARMS":ARMS,"WIDTHS":guard.WIDTHS}):
        original, choices = core.select(api,r,early,n,area,anchors)
    assert choices["old_center"] == prior["choices"]["positive_anchor"]
    lock = output/"lock.json"
    r.engine.save(lock, dict(intake=intake,training=training,early=original,choices=choices,
                            protocol_sha256=guard.digest(HERE/"PROTOCOL_ZH.md"), late_read_before_lock=False))
    print("July locked", guard.digest(lock), flush=True)
    late, support = frames(r.wind["LATE"])
    area, n = r.engine.SCOPES["full"]
    results = core.late_report(r,api,cfar,late,n,area,anchors,choices)
    last = grids.read(PUBLIC/"west_ground_one_sided_guard/results.json")
    assert results["old_center"] == last["replay"]["positive_anchor"]
    r.engine.save(output/"results.json", dict(late_support=support, replay=results,
                    old_center_exact=True, lock_sha256=guard.digest(lock), formal_confirmation_scored=False))


def agreement(expected, actual, field=""):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or list(expected) != list(actual):
            raise ValueError("Replay changed fields or field order")
        shifts = [agreement(value, actual[key], key) for key, value in expected.items()
                  if key != "lock_sha256"]
        return max(shifts, default=0.)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError("Replay changed list shape")
        return max((agreement(a,b,field) for a,b in zip(expected,actual,strict=True)), default=0.)
    if expected == actual:
        return 0.
    if field in ("loss","bce","threshold") and isinstance(expected,float) and isinstance(actual,float):
        if isclose(expected,actual,rel_tol=0.,abs_tol=2e-7):
            return abs(expected-actual)
    raise ValueError(f"Unexpected replay difference at {field}: {expected!r} vs {actual!r}")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    a = cli.parse_args()
    assert all((HERE/f).exists() == a.verify for f in FILES)
    with TemporaryDirectory(prefix="west_margin_views_",dir=a.data) as tmp:
        output = Path(tmp)
        run(a.project,a.data,output)
        if a.verify:
            for folder in (HERE, output):
                receipt = grids.read(folder/"results.json")
                assert receipt["lock_sha256"] == sha256((folder/"lock.json").read_bytes()).hexdigest()
            summary = {}
            for f in FILES:
                original, rerun = (HERE/f).read_bytes(), (output/f).read_bytes()
                delta = agreement(json.loads(original),json.loads(rerun))
                summary[f] = dict(original_sha256=sha256(original).hexdigest(),
                                  verify_sha256=sha256(rerun).hexdigest(),
                                  byte_identity=(original==rerun), max_allowed_field_abs_drift=delta)
            (HERE/"verification.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
        else:
            for f in FILES:
                (output/f).replace(HERE/f)
