"""Freeze July peer-correction heads and replay the canonical late-development workpoints."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from peer import HERE, MODES as HEADS, RADIUS_DIAGNOSTICS, corrections, fit, load, paired_rows
from study_budget import (
    BASELINES, EARLY, EDGE, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, ORIGINAL_HIGH, SCOPES,
    audit, choose, evaluate_one, move, original, points, references, save, scene_for,
    sphere, track_alerts, two_dates,
)

WIDTH = (0., .25, .5, 1., 2.)
ARMS = (*BASELINES, *HEADS, *("catalogue_" + h for h in HEADS))


def widths(arm):
    return (0.,) if arm in BASELINES else WIDTH


def coverage(bank):
    high = bank.calls[:, 0] >= ORIGINAL_HIGH
    ok = bank.supported
    return dict(all=len(high), measured=int(bank.measured.sum()), local=int((bank.peer_count >= 3).sum()),
                shared=int(ok.sum()), high=int(high.sum()), high_shared=int((high & ok).sum()),
                shared_donor_distance_median=(float(np.median(bank.donor_distance[ok])) if ok.any() else None),
                shared_median_neighbor_count=(float(np.median(bank.peer_count[ok])) if ok.any() else None))


def calibrate(data, project, dest):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    model, fit_receipt = fit(data, project)
    n, area = EXPECTED_TRAIN_AND_LOCK
    scores = {arm: {w: {} for w in widths(arm)} for arm in ARMS}
    detail = {}
    for day in EARLY:
        bank = load(data, project, day, "full")
        truth, grid = references(project, data, day)
        geo = sphere(bank.calls, grid)
        values = corrections(bank, model)
        hist = two_dates(project, geo)
        by_location = dict(zip(map(tuple, bank.calls[:, 1:]), geo, strict=True))
        for arm in ARMS:
            for w in widths(arm):
                adjusted = move(bank.calls, values, hist, arm, w)
                events = [(float(z), by_location[r,c], 0) for z, r, c in adjusted]
                rows, removed = mark_scene(truth, events)
                assert removed == 0 and len(rows) == len(adjusted)
                scores[arm][w][day] = rows
        detail[day] = dict(**coverage(bank), roles=dict(Counter(role for role, _ in truth)))

    assert sum(x["roles"]["ship"] for x in detail.values()) == n
    trials = {arm: [dict(strength=w, **points(by_day, n, area, MODES))
                    for w, by_day in ws.items()] for arm, ws in scores.items()}
    lock = {arm: {m: choose(trials[arm], m) for m in MODES} for arm in ARMS}
    former = audit.read(EDGE / "lock.json")["locked"]
    for arm in BASELINES:
        assert lock[arm] == former[arm]
    save(dest, dict(locked=lock, training=fit_receipt, calibration=detail,
                    reference_ships=n, area_km2=area, trials=trials,
                    late_labels_before_lock=False, formal_confirmation_scored=False))


def pair_receipt(scene, bank, change):
    truth = [r for r,_ in scene.events]
    nearest = cKDTree(np.array([pt for _,pt in scene.events])).query(scene.positions, k=2)
    dist, ref = nearest
    use = bank.supported & (dist[:, 0] <= 200.) & (dist[:, 1] > 200.)
    once = {}
    for i in np.argsort(-bank.calls[:,0],kind="stable"):
        k = int(ref[i,0])
        if use[i] and truth[k] in ("ship","nonship"):
            once.setdefault(k, i)
    ids = np.array(list(once.values()), dtype=int)
    y = np.array([1. if truth[k] == "ship" else -1. for k in once])
    final = {}
    for d in RADIUS_DIAGNOSTICS:
        u,v = paired_rows(bank.xy[ids],bank.calls[ids,0],y,d)
        a,b = ids[u],ids[v]
        final[str(int(d))] = dict(edges=len(a), unique_ship=len(np.unique(a)), unique_nonship=len(np.unique(b)),
            correct={name:{str(w):int(((bank.calls[a,0]+w*step[a])>(bank.calls[b,0]+w*step[b])).sum())
                            for w in (.5,1.)} for name,step in change.items()})
    return final


def replay(data, project, lock_path, dest):
    lock = audit.read(lock_path)
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    model, training = fit(data, project)
    assert training == lock["training"]
    former = audit.read(EDGE / "results.json")["scopes"]
    report = {}
    for scope, (area, n) in SCOPES.items():
        by_day, scenes, before, info = {}, {}, {}, {}
        for d in LATE:
            bank = load(data, project, d, scope)
            np.testing.assert_array_equal(bank.calls, original(data, d, scope))
            origin = audit.origin(data, d, original(data, d, "full"))
            events = audit.references(project, data, d, origin)[scope]
            scene = scene_for(bank.calls, events, origin)
            scenes[d] = scene
            step = corrections(bank, model)
            by_day[d] = bank.calls, step, two_dates(project, scene.positions)
            before[d] = scene.mark(bank.calls)
            info[d] = dict(**coverage(bank), known_near_pairs=pair_receipt(scene, bank, step))
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        _, old_hits = track_alerts(before, scenes, ORIGINAL_HIGH)
        results = {arm: evaluate_one(arm, lock["locked"][arm], by_day, scenes, n, area, old_hits)
                   for arm in ARMS}
        for arm in BASELINES:
            base = former[scope]["methods"][arm]
            for k in ("locked", "retrospective"):
                assert results[arm][k] == base[k]
        report[scope] = dict(ship_references=n, area_km2=area, extra_budget=int(area//1000),
                             days=info, methods=results)
    save(dest, dict(july_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(), scopes=report,
                    formal_confirmation_scored=False, no_new_payload_written=True))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_peer_replay_") as scratch:
        lock, result = (Path(scratch) / x for x in ("lock.json", "results.json"))
        calibrate(data, project, lock)
        replay(data, project, lock, result)
        for p in (lock, result):
            assert p.read_bytes() == (HERE / p.name).read_bytes()
        save(HERE / "verification.json", dict(identical_fit_locks_and_replay=True,
             exact_original_and_catalogue=True, formal_confirmation_scored=False,
             sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (lock,result)}))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("mode", choices=("calibrate", "replay", "verify"))
    cmd.add_argument("data", type=Path)
    cmd.add_argument("project", type=Path)
    a = cmd.parse_args()
    lock = HERE / "lock.json"
    if a.mode == "calibrate":
        calibrate(a.data, a.project, lock)
    elif a.mode == "replay":
        replay(a.data, a.project, lock, HERE / "results.json")
    else:
        verify(a.data, a.project)