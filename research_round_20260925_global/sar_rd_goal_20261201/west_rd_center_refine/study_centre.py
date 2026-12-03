"""Train and freeze centre-only corrections without scoring official confirmations."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from centre import HEADS, HERE, OFFSETS, STRENGTHS, fit, predictions, read_bank, snap
from study_budget import (
    BASELINES, EARLY, EDGE, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, RETRO, SCOPES,
    audit, earlier_score, original, points, references, save, sphere, two_dates,
)

ARMS = (*BASELINES, *HEADS, *("catalogue_" + a for a in HEADS))


class Association:
    def __init__(self, events, initial):
        self.events = events
        self.roles = np.array([role for role,_ in events])
        self.tree = cKDTree(np.array([pos for _,pos in events]))
        d, i = self.tree.query(initial,k=2)
        self.ids = i[:,0]
        self.unique = (d[:,0] <= 200.) & (d[:,1] > 200.) & (self.roles[self.ids] == "ship")

    def same_unique(self, new, indices):
        d, i = self.tree.query(new,k=2)
        ok = self.unique[indices] & (d[:,0] <= 120.) & (d[:,1] > 200.) & (i[:,0] == self.ids[indices])
        return self.ids[indices][ok]

    def marks(self, z, xyz, keep):
        from score_ground import mark_scene

        rows, dropped = mark_scene(self.events, [(float(s),p,0) for s,p in zip(z[keep],xyz[keep],strict=True)])
        assert not dropped and len(rows) == int(keep.sum())
        return rows

    def summarize(self, z, xyz, keep, limit):
        ok = np.flatnonzero(keep & (z >= limit))
        out = len(np.unique(self.same_unique(xyz[ok],ok)))
        return int(out)


def configuration(arm):
    return ("catalogue" if arm.startswith("catalogue") else "original", arm.removeprefix("catalogue_"))


def candidate_geometry(bank, model, arm, width, to_xyz, start):
    if not width:
        return start, np.zeros((len(bank.calls),2),dtype=int)
    predicted = predictions(bank,model,arm)
    delta = snap(width*predicted,bank.permitted)
    moved = np.any(delta,axis=1)
    xyz = start.copy()
    if moved.any():
        xyz[moved] = to_xyz(bank.calls[moved,1:] + delta[moved])
    return xyz, delta


def choices(arm):
    return (0.,) if arm in BASELINES else STRENGTHS


def calibrate(data, project, output):
    sys.path.insert(0,str(project))
    model, training = fit(data,project)
    past = audit.read(EDGE/"lock.json")["locked"]
    bounds = {a:{k:past[a][k]["point"]["threshold"] for k in MODES} for a in BASELINES}
    candidates = {a:{w:{} for w in choices(a)} for a in ARMS}
    reports = {}
    for day in EARLY:
        bank = read_bank(data,day,"full")
        np.testing.assert_array_equal(bank.calls, original(data,day,"full"))
        truth, grid = references(project,data,day)
        to_xyz = lambda rc: grid(*rc.T)
        start = sphere(bank.calls,grid)
        assoc = Association(truth,start)
        hist = two_dates(project,start)
        for name, slots in candidates.items():
            base, arm = configuration(name)
            cut = bounds[base]["cal_recall80"]
            kept = ((~hist) if base == "catalogue" else np.ones(len(hist),bool)) & (bank.calls[:,0] >= cut)
            for width in slots:
                xyz, delta = candidate_geometry(bank,model,arm,width,to_xyz,start)
                observations = assoc.marks(bank.calls[:,0],xyz,kept)
                slots[width][day] = dict(roles=dict(Counter(k for _,k in observations)),
                      unique_120=assoc.summarize(bank.calls[:,0],xyz,kept,cut),
                      moved_at_cutoff=int((kept & np.any(delta,axis=1)).sum()))
        reports[day] = dict(ships=int((assoc.roles == "ship").sum()), candidates=len(start))
    n,area = EXPECTED_TRAIN_AND_LOCK
    assert sum(x["ships"] for x in reports.values()) == n

    trials, selected = {}, {}
    for name, menus in candidates.items():
        trials[name] = []
        for width, days in menus.items():
            labels = Counter()
            for result in days.values():
                labels.update(result["roles"])
            trials[name].append(dict(width=width, tp=labels["tp"],
                   fp=sum(labels[k] for k in ("explicit_nonship","unmatched","duplicate")),
                   unique_120=sum(p["unique_120"] for p in days.values()), days=days))
        base, _ = configuration(name)
        known = past[base]["cal_recall80"]["point"]
        zero = trials[name][0]
        assert zero["tp"] == known["tp"] and zero["fp"] == known["fp"]
        options = [t for t in trials[name] if t["tp"] >= zero["tp"] and t["fp"] <= zero["fp"]]
        selected[name] = min(options,key=lambda t:(-t["unique_120"],-t["tp"],t["fp"],t["width"]))
    save(output,dict(selected=selected,trials=trials,frozen_score_thresholds=bounds,training=training,
              early=reports, area_km2=area,calibration_ships=n, late_reference_before_lock=False,
              formal_confirmation_scored=False))


def available_capacity(bank, assoc, to_xyz, retain):
    selected = np.flatnonzero(assoc.unique & retain)
    out = {}
    for name in ("symmetric","all_observed"):
        active = bank.permitted if name == "symmetric" else bank.physical
        candidate, offset = np.nonzero(active[selected])
        i = selected[candidate]
        pts = to_xyz(bank.calls[i,1:] + OFFSETS[offset])
        out[name] = int(len(np.unique(assoc.same_unique(pts,i))))
    return out


def replay(data, project, source, output):
    sys.path.insert(0,str(project))
    lock = audit.read(source)
    assert not lock["late_reference_before_lock"] and not lock["formal_confirmation_scored"]
    model, training = fit(data,project)
    assert training == lock["training"]
    former = audit.read(EDGE / "results.json")["scopes"]
    result = {}
    for scope,(area,n) in SCOPES.items():
        scopes = {name:{"locked":{},"fixed_1":{}} for name in ARMS}
        theoretical = {a:{} for a in BASELINES}
        notes = {}
        for day in LATE:
            bank = read_bank(data,day,scope)
            np.testing.assert_array_equal(bank.calls,original(data,day,scope))
            origin = audit.origin(data,day,original(data,day,"full"))
            def to_xyz(rc):
                return audit.inverse_utm(origin + 20*np.column_stack((rc[:,1]+.5,-rc[:,0]-.5)))
            p0 = to_xyz(bank.calls[:,1:])
            truth = audit.references(project,data,day,origin)[scope]
            assoc = Association(truth,p0)
            hist = two_dates(project,p0)
            keep = {"original":np.ones(len(hist),bool),"catalogue":~hist}
            scores = bank.calls[:,0]
            for base in BASELINES:
                threshold = lock["frozen_score_thresholds"][base]["cal_recall80"]
                theoretical[base][day] = available_capacity(bank,assoc,to_xyz,keep[base]&(scores >= threshold))
            for arm,cases in scopes.items():
                base,m = configuration(arm)
                best = lock["selected"][arm]["width"]
                fixed = 0. if arm in BASELINES else 1.
                cached = {}
                for key,width in (("locked",best),("fixed_1",fixed)):
                    if width not in cached:
                        xyz, shift = candidate_geometry(bank,model,m,width,to_xyz,p0)
                        marked = assoc.marks(scores,xyz,keep[base])
                        uniq = {kind:assoc.summarize(scores,xyz,keep[base],limit)
                                for kind,limit in lock["frozen_score_thresholds"][base].items()}
                        cut = lock["frozen_score_thresholds"][base]["cal_recall80"]
                        above = keep[base] & (scores >= cut)
                        cached[width] = marked, uniq, dict(moved=int((above & np.any(shift,axis=1)).sum()),
                                                             alerts=int(above.sum()))
                    cases[key][day] = cached[width]
            notes[day] = dict(ref_ships=int((assoc.roles=="ship").sum()), candidates=len(scores))
        assert sum(x["ref_ships"] for x in notes.values()) == n
        arms = {}
        for arm,cases in scopes.items():
            base,_ = configuration(arm)
            arms[arm] = {}
            for key,by_day in cases.items():
                mark = {k:p[0] for k,p in by_day.items()}
                fixed = {m:earlier_score.snapshot(mark,level,n,area)
                         for m,level in lock["frozen_score_thresholds"][base].items()}
                retro = points(mark,n,area,RETRO)
                arms[arm][key] = dict(locked=fixed,retrospective=retro,
                    unique_120={m:sum(p[1][m] for p in by_day.values()) for m in MODES},
                    position_updates={k:v[2] for k,v in by_day.items()})
            if arm in BASELINES:
                expected = former[scope]["methods"][arm]
                assert all(arms[arm]["locked"][k] == expected[k] for k in ("locked","retrospective"))
        result[scope] = dict(reference_ships=n,area_km2=area,days=notes,methods=arms, optimistic_unique120=theoretical)
    save(output,dict(scopes=result, july_lock_sha256=sha256(source.read_bytes()).hexdigest(),
         old_thresholds_and_original_scores_unchanged=True, formal_confirmation_scored=False))


def verify(data,project):
    with TemporaryDirectory(prefix="rd_centre_replay_") as t:
        a,b = (Path(t)/k for k in ("lock.json","results.json"))
        calibrate(data,project,a)
        replay(data,project,a,b)
        for f in (a,b):
            assert f.read_bytes()==(HERE/f.name).read_bytes()
        save(HERE/"verification.json",dict(byte_identical=True, old_working_points_exact=True,
             sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in (a,b)}, formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","replay","verify"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    if a.phase=="calibrate":
        calibrate(a.data,a.project,HERE/"lock.json")
    elif a.phase=="replay":
        replay(a.data,a.project,HERE/"lock.json",HERE/"results.json")
    else:
        verify(a.data,a.project)