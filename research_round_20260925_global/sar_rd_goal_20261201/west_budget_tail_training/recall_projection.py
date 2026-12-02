"""At the fixed old threshold, choose only early-calibrated downward corrections."""

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np

from train_tail import ARMS, HERE, model
from score_ground import metrics

GAINS = (0., .125, .25, .5, .75, 1.)


def at_fixed(pool, cutoff):
    return Counter(kind for value,kind in pool if value >= cutoff)


def rank_projection(original, adjusted, gain):
    ix = np.lexsort((original[:,2], original[:,1]))
    row = np.lexsort((adjusted[:,2], adjusted[:,1]))
    np.testing.assert_array_equal(adjusted[row,1:],original[ix,1:])
    aligned = adjusted[row,0][np.argsort(ix)]
    score = original[:,0] + gain*np.minimum(aligned-original[:,0],0.)
    assert np.all(score <= original[:,0])
    ordered = np.argsort(-score,kind="stable")
    return np.column_stack((score[ordered],original[ordered,1:]))


def early_ref(data, day):
    _,entries,aff,inv = model.SCORE.adapt.read_truth(day,data)
    admitted = model.SCORE.retained(entries,data/"dense_polar_channels"/day)
    refs = [(kind,p) for kind,p,r,c in admitted
            if model.SCORE.split(day,r,c) == "cal" and model.SCORE.adapt.inside(r,c)]
    return refs,aff,inv


def area_endpoints(rows, ships, area):
    scores = np.array([s for s,_ in rows])
    roles = np.array([k for _,k in rows])
    last = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(rows)-1]
    hits = np.cumsum(roles == "tp")[last]
    extra = np.cumsum(np.isin(roles, ("explicit_nonship","unmatched","duplicate")))[last]
    found = np.flatnonzero(hits >= math.ceil(.80*ships))
    first = None
    if len(found):
        end = last[found[0]]
        first = metrics(Counter(roles[:end+1]),ships,area,float(scores[end]))
    return dict(first_group_at_recall80=first,
                max_tp_at_area_budget=int(hits[extra<=math.floor(area/1000)].max(initial=0)))

def project(data):
    model.SCORE.scan.geolibs()
    lock = (HERE/"thresholds.json").read_bytes()
    cache = data/HERE.name
    cutoff = model.prior.get(HERE/"common_cutoff.json")["old_cutoff"]
    calibration = defaultdict(Counter)
    n = 0
    area = 0.
    for day in model.prior.EARLY:
        refs,aff,inv = early_ref(data,day)
        n += sum(k == "ship" for k,_ in refs)
        area += model.prior.get(HERE/f"scan_{day}.json")["area_km2"]
        with np.load(cache/f"{day}_calls.npz",allow_pickle=False) as z:
            base = z["ordinary"]
            for arm in ARMS:
                for gain in GAINS:
                    current = rank_projection(base,z[arm],gain)
                    rows = model.SCORE.mark(current,refs,aff,inv)
                    calibration[arm,gain].update(at_fixed(rows,cutoff))
    assert n == 88
    needed = math.ceil(.8*n)
    chosen = {arm:max(g for g in GAINS if calibration[arm,g]["tp"] >= needed) for arm in ARMS}
    cases = {arm:{str(g):metrics(calibration[arm,g],n,area,cutoff)
                  for g in GAINS} for arm in ARMS}
    extent = defaultdict(float)
    vessels = Counter()
    holdout = defaultdict(list)
    by_day = {}
    for day in model.prior.LATER:
        sets,aff,inv = model.SCORE.reference_sets(day,data)
        by_day[day] = {}
        for scope,suffix in (("full_supported",""),("external_supported","_sub")):
            refs,measured_area = sets[scope]
            n_ref = sum(k == "ship" for k,_ in refs)
            extent[scope] += measured_area
            vessels[scope] += n_ref
            with np.load(cache/f"{day}{suffix}_calls.npz",allow_pickle=False) as z:
                rows = {"ordinary":z["ordinary"]}
                rows.update({arm:rank_projection(rows["ordinary"],z[arm],gain)
                             for arm,gain in chosen.items()})
                one = {}
                for arm,current in rows.items():
                    result = model.SCORE.mark(current,refs,aff,inv)
                    holdout[scope,arm].extend(result)
                    one[arm] = metrics(at_fixed(result,cutoff),n_ref,measured_area,cutoff)
            by_day[day][scope] = one
    report = defaultdict(dict)
    for (scope,arm),rows in holdout.items():
        rows.sort(key=lambda v:-v[0])
        _,_,diag = model.SCORE.perf(rows,vessels[scope],extent[scope])
        diag.update(area_endpoints(rows,vessels[scope],extent[scope]))
        report[scope][arm] = dict(fixed=metrics(at_fixed(rows,cutoff),vessels[scope],extent[scope],cutoff),
                                 ranking=diag)
    assert (HERE/"thresholds.json").read_bytes() == lock
    model.prior.HERE = HERE
    model.prior.put("recall_projection.json",dict(candidate_gains=GAINS,old_cutoff=cutoff,
        early_positive_targets=needed,early_known_vessels=n,early_chosen_gain=chosen,
        calibrate_fixed_recall=cases,late=report,late_by_day=by_day,
        old_thresholds_sha256=hashlib.sha256(lock).hexdigest()))
    print("Gain",chosen,"late",{arm:(v["fixed"]["tp"],v["fixed"]["fp"]) for arm,v in
                               report["full_supported"].items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    project(parser.parse_args().data)


