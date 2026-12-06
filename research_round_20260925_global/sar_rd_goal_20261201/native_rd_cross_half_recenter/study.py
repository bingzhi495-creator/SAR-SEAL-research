"""Score cross-half slant-range recentering on ordinary native-RD proposals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


OFFSETS = np.arange(-12,13,4)
PERTURB = (-16,-8,0,8,16)
WINDOWS = ("full_fixed","fixed","cross","reflected","self_max","shared_peak")
KEY = ("nearest","largest_original_score")
RANGE_RADIUS = 28
PULSE_RADIUS = 64


def methods(scores):
    if scores.shape != (2,len(OFFSETS)) or not np.isfinite(scores).all():
        raise ValueError("Expected two complete score curves on the registered distance shifts")
    candidates = sorted(range(len(OFFSETS)),key=lambda j:(abs(OFFSETS[j]),OFFSETS[j]))
    a,b = (max(candidates,key=lambda i:row[i]) for row in scores)
    inv = lambda j:len(OFFSETS)-1-j
    center = len(OFFSETS)//2
    return {
        "fixed":float(scores[:,center].min()),
        "self_max":float(min(scores[0,a],scores[1,b])),
        "cross":float(min(scores[1,a],scores[0,b])),
        "reflected":float(min(scores[1,inv(a)],scores[0,inv(b)])),
        "shared_peak":float(np.minimum(scores[0],scores[1]).max()),
    }, (int(OFFSETS[a]),int(OFFSETS[b]))


def power(samples):
    window = np.hanning(len(samples))
    return abs(np.fft.fft(samples.astype(np.complex128)*window[:,None],axis=0,norm="ortho"))**2


def guard_at_bins(values, offset):
    i = int(offset)+12
    local = values[:,i:i+33]
    flanks = np.concatenate((local[:,:11],local[:,22:]),axis=1)
    spectrum = np.pad(local[:,13:20],((1,1),(0,0)),mode="wrap")
    peak = sliding_window_view(spectrum,(3,3)).mean(axis=(-1,-2)).max()
    background = np.quantile(flanks,.75)
    tiny = max(1e-12*float(local.mean()),1e-300)
    return 10*np.log10((peak+tiny)/(background+tiny))


def observe(source, geom, row, col):
    pulse = int(np.floor(geom.pulse(row)+.5))
    column = int(np.floor(col+.5))
    time = np.arange(pulse-PULSE_RADIUS,pulse+PULSE_RADIUS)
    distance = np.arange(column-RANGE_RADIUS,column+RANGE_RADIUS+1)
    if not geom.valid(time[:,None],distance[None,:]).all():
        return None
    field = source[time[0]:time[-1]+1,distance[0]:distance[-1]+1]
    if field.shape!=(128,57) or not np.isfinite(field).all() or not np.any(field):
        raise ValueError("Invalid field samples on the registered common support")
    halves = field.reshape(2,64,57)
    spectra = [power(x) for x in halves]
    curve = np.asarray([[guard_at_bins(x,j) for j in OFFSETS] for x in spectra])
    result, shifts = methods(curve)
    result["full_fixed"] = float(guard_at_bins(power(field),0))
    return result, shifts


def measure_train(rows):
    thresholds = {}
    scores = []
    skipped = Counter()
    for item in rows:
        geo, row, col, path, _ = item["anchor"]
        source = np.load(path,mmap_mode="r",allow_pickle=False)
        vals = [observe(source,geo,row,col+d) for d in PERTURB]
        if any(value is None for value in vals):
            skipped[str(item["label"])] += 1
            continue
        scores.append((item["day"],item["iw"],item["label"],
                       {m:float(np.median([value[0][m] for value in vals])) for m in WINDOWS}))
    train_confirmed = [row for row in scores if row[2]==1]
    for m in WINDOWS:
        values = sorted(row[3][m] for row in train_confirmed)
        limit = len(values) - int(np.ceil(.8*len(values)))
        thresholds[m] = float(values[limit])
    return thresholds,dict(
        supplied_training_objects=len(rows), excluded_incomplete_offset_support_by_role=dict(skipped),
        fitted_roles=dict(Counter(str(row[2]) for row in scores)),
        by_day_role={name:dict(Counter(str(r[2]) for r in scores if r[0]==name)) for name in sorted({r[0] for r in scores})},
        achieved_training_cut={m:summarize_rule(scores,m,thresholds[m]) for m in WINDOWS})


def summarize_rule(rows, mode, cut):
    y = np.array([r[2] for r in rows],dtype=np.int8)
    values = np.array([r[3][mode] for r in rows])
    positive = np.sort(values[y==1])
    n_positive = int(len(positive))
    n_negative = int((y==0).sum())

    def tally(threshold):
        return dict(ships=int((values[y==1]>=threshold).sum()), nonships=int((values[y==0]>=threshold).sum()))

    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row[:2]].append(i)
    pair_count=0
    pair_wins=0.0
    for indexes in groups.values():
        val,y_local = values[indexes],y[indexes]
        delta=val[y_local==1,None]-val[y_local==0]
        pair_count+=delta.size
        pair_wins+=np.count_nonzero(delta>0)+.5*np.count_nonzero(delta==0)
    return dict(total_ship=n_positive,total_nonship=n_negative, locked=tally(cut),
                rank_within_day_beam=dict(pairs=pair_count,auc=pair_wins/pair_count if pair_count else None),
                posthoc_at_least_80_recall=tally(positive[n_positive-int(np.ceil(.8*n_positive))]) if n_positive else None)


def positives_retained(rows, thresholds):
    base = thresholds["fixed"]
    books = {}
    for mode in WINDOWS:
        y_and_base = Counter()
        for day, iw, role, values in rows:
            was = "fixed_pass" if values["fixed"]>=base else "fixed_reject"
            now = "retained" if values[mode]>=thresholds[mode] else "removed"
            y_and_base[f"{role}_{was}_{now}"] += 1
        books[mode] = dict(y_and_base)
    return books


def measure_held(rows, project, offsets_api, thresholds):
    by_role = defaultdict(Counter)
    scores = defaultdict(list)
    distance_pairs = defaultdict(list)
    proposals = {}
    for item in rows:
        day = item["day"]
        role = item["label"]
        if day not in proposals:
            proposals[day] = json.loads(offsets_api.proposal_file(project,day).read_bytes())
        status, offsets = offsets_api.ordinary_proposal_offsets(item,proposals[day])
        by_role["common"][f"{status}_{role}"]+=1
        geo, row, col, path, _ = item["anchor"]
        source = np.load(path,mmap_mode="r",allow_pickle=False)
        for key, (_, dx, dt) in offsets.items():
            data = observe(source,geo,row+dt/geo.slope,col+dx)
            if data is None:
                by_role[key][f"missing_common_support_{role}"]+=1
                continue
            values, shifts = data
            scores[key].append((day,item["iw"],role,values))
            by_role[key][f"supported_{role}"]+=1
            if any(shifts):
                distance_pairs[key,role].append((abs(dx),np.mean(abs(dx+np.array(shifts)))))
    figures = {}
    for key in KEY:
        observations = scores[key]
        parents = sorted({r[0] for r in observations})
        figures[key] = dict(
            arms={m:summarize_rule(observations,m,thresholds[m]) for m in WINDOWS},
            by_day={day:{m:summarize_rule([r for r in observations if r[0]==day],m,thresholds[m])
                        for m in WINDOWS} for day in parents},
            fixed_threshold_transitions=positives_retained(observations,thresholds),
            nominal_range_error_among_nonzero_adjustments={
                str(role):dict(objects=len(arr),abs_distance_before_columns=float(np.median(np.asarray(arr)[:,0])),
                               mean_abs_distance_of_two_estimates_columns=float(np.median(np.asarray(arr)[:,1])))
                for (branch,role),arr in distance_pairs.items() if branch==key})
    return dict(support={k:dict(v) for k,v in by_role.items()},results=figures)


def json_output(path, value):
    path.write_bytes((json.dumps(value,indent=2,allow_nan=False,sort_keys=True)+"\n").encode("utf8"))


def main(project,data,output,lock):
    home = Path(__file__).resolve().parents[1]
    for name in ("native_rd_guard_center_sensitivity","native_rd_parent_teacher"):
        sys.path.insert(0,str(home/name))
    import sensitivity
    from materialize import ordinary_selected
    from admit import GROUPS

    rows,_ = ordinary_selected(project,data)
    early = [item for item in rows if item["day"] in GROUPS["fit"]]
    thresholds, initial = measure_train(early)
    json_output(lock,dict(offsets=OFFSETS.tolist(),training_offsets=PERTURB,thresholds=thresholds,**initial))
    held = [item for item in rows if item["day"] in GROUPS["acquisition_held_out"]]
    observed = measure_held(held,project,sensitivity,thresholds)
    json_output(output,dict(frozen_held_labels_accessed=False,added_formally_scored_km2=0,
                            held_ordinary_parents=len({row["parent"] for row in held}),**observed))


if __name__=="__main__":
    args = ArgumentParser(description=__doc__)
    for name in ("project","data","output","lock"):
        args.add_argument(name,type=Path)
    values = args.parse_args()
    main(values.project,values.data,values.output,values.lock)
