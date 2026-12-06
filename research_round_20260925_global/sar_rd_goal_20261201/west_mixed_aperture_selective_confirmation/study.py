"""Freeze and test agreement-based vetoes on same-source nested RD apertures."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
WIDTHS = (16,32,64)
ARMS = ("power","closure","rolled")
POLICIES = ("short","long","both")
RETENTION = (95,98,99,100)
QUOTAS = (.02,.05,.10)


def percent(score, fitted_ships):
    return np.searchsorted(fitted_ships, score, side="right") / len(fitted_ships)


def policy_scores(short, long):
    return dict(short=short, long=long, both=np.maximum(short,long))


def lock_model(project, data, source, read):
    raw = runpy.run_path(str(PUBLIC/"west_mixed_short_spectral/model.py"))
    iso = runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/model.py"))
    api = runpy.run_path(str(PUBLIC/"rd_disjoint_spectral_rank/study.py"))
    model, model_receipt = source["fit_models"](project,data,read)
    assert model_receipt == read(PUBLIC/"west_mixed_aperture_phase_transport/fit.json")
    examples, _ = raw["training"](project,data,iso)
    groups = {n:{} for n in (8,*WIDTHS)}
    for mother, rows in examples.items():
        for product, swath, label, wave in rows:
            rows_by_width = {n:source["feature_sets"](source["central"](wave[:,12:21],n)) for n in groups}
            if all(x is not None for x in rows_by_width.values()):
                for n, values in rows_by_width.items():
                    groups[n].setdefault(mother,[]).append((product,swath,label,values))
    labels = np.array([r[2] for rows in groups[8].values() for r in rows])
    assert (int((labels==1).sum()),int((labels==0).sum())) == (221,67)
    thresholds, known = {}, {}
    for arm in ARMS:
        oof = {}
        for n, by_mother in groups.items():
            values = []
            for held, validation in by_mother.items():
                train = [r for parent,rows in by_mother.items() if parent!=held for r in rows]
                _, predict = api["fit"](train,arm)
                values.extend(api["score"](validation,arm,predict))
            values = np.asarray(values)
            ref = model[n][arm][2]
            assert np.array_equal(np.sort(values[labels==1]),ref)
            oof[n] = percent(values,ref)
        thresholds[arm], known[arm] = {}, {}
        for n in WIDTHS:
            thresholds[arm][n], known[arm][str(n)] = {}, {}
            for key, risk in policy_scores(oof[8],oof[n]).items():
                ship = np.sort(risk[labels==1])
                control, record = {}, {}
                for r in RETENTION:
                    allowed = len(ship)*(100-r)//100
                    cut = float(ship[allowed])
                    control[r] = cut
                    record[str(r)] = dict(cut=cut, retained_ship=int(((labels==1)&(risk>=cut)).sum()),
                                          retained_nonship=int(((labels==0)&(risk>=cut)).sum()))
                thresholds[arm][n][key], known[arm][str(n)][key] = control, record
    lock = dict(early_held_count=8, train_ship=221, train_nonship=67, early_points=known,
                source_fit_sha256=sha256((PUBLIC/"west_mixed_aperture_phase_transport/fit.json").read_bytes()).hexdigest(),
                protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                main_ship_retention_percent=99, late_labels_used_in_lock=False)
    return model, thresholds, lock


def points(scene, history, model, thresholds, common, prior, source, compare):
    rank, original_cut, ship_count, area = scene["scoring"]
    result, coverage = {}, {}
    for day, entries in common.items():
        f = scene[day]
        sized = np.zeros(len(f["calls"]),dtype=int)
        for i,(width,_) in entries.items():
            sized[i] = width
        coverage[day] = dict(all=prior["count"](f["role"],sized>=16), by_pulses={
            str(n):prior["count"](f["role"],sized==n) for n in WIDTHS})
    for arm in ARMS:
        scores = {}
        for day, entries in common.items():
            f = scene[day]
            size = len(f["calls"])
            a,_,n = source["scores"](entries,8,arm,model,size)
            b,_,len_input = source["scores"](entries,"adaptive",arm,model,size)
            assert np.array_equal(n>0,len_input>=16)
            scores[day] = (len_input,policy_scores(a,b))
        result[arm] = {}
        for key in POLICIES:
            runs = {str(r):{} for r in RETENTION}
            runs.update({str(q):{} for q in QUOTAS})
            for day,(sizes,all_scores) in scores.items():
                vals=all_scores[key]
                order=np.flatnonzero(sizes>=16)
                ordered=order[np.argsort(vals[order],kind="stable")]
                for r in RETENTION:
                    choice=np.zeros(len(vals),bool)
                    for n in WIDTHS:
                        choice |= (sizes==n)&(vals<thresholds[arm][n][key][r])
                    runs[str(r)][day]=choice
                for q in QUOTAS:
                    choice=np.zeros(len(vals),bool)
                    choice[ordered[:int(q*len(ordered))]]=True
                    runs[str(q)][day]=choice
            result[arm][key] = {}
            for level, folds in runs.items():
                revised = {d:scene[d]["graph"].mark(scene[d]["calls"][~mask]) for d,mask in folds.items()}
                out=rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(revised),original_cut,ship_count,area)
                result[arm][key][level]=dict(point=out,
                    removed_by_role={d:prior["count"](scene[d]["role"],m) for d,m in folds.items()},
                    identities={d:compare(scene[d]["marks"],revised[d]) for d in DAYS})
    return dict(baseline=history["baseline"],historical_only=True,comparison=result,by_day_support=coverage,
                formal_confirmation_scored=False)


def main(project,data,output):
    source=runpy.run_path(str(PUBLIC/"west_mixed_aperture_phase_transport/study.py"))
    relative=runpy.run_path(str(PUBLIC/"west_mixed_relative_doppler/study.py"))
    prior=runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/study.py"))
    oracle=runpy.run_path(str(PUBLIC/"west_mixed_nested_window_oracle/study.py"))
    parent=runpy.run_path(str(PUBLIC/"west_short_vh_parent_support/study.py"))["parent_sample"]
    compare=runpy.run_path(str(PUBLIC/"west_residual_coherence/study.py"))["compare"]
    model,thresholds,lock=lock_model(project,data,source,prior["read"])
    prior["save"](output/"lock.json",lock)
    history,scene,native,api=relative["prepare"](project,data)
    for day in DAYS:
        scene[day]["windows"]={n:[None]*len(scene[day]["calls"]) for n in (8,*WIDTHS)}
    with patch.dict(relative["stream"].__globals__,{"process_chip":source["measure_chip"](oracle,parent)}):
        receipt=relative["stream"](project,data,scene,native,api)
    common={}
    expected=prior["read"](PUBLIC/"west_mixed_nested_window_oracle/results.json")["observed_by_day"]
    reference=prior["read"](PUBLIC/"west_mixed_aperture_phase_transport/results.json")
    for day in DAYS:
        _,routes=source["prepare_features"](scene[day],expected[day],prior["count"])
        common[day]={i:item for i,item in routes["longest"].items() if item[0]>=16}
        n=reference["domains"]["longest"]["adaptive"]["closure"]["by_day"][day]["by_input_pulses"]
        assert len(common[day])==sum(sum(n[str(width)].values()) for width in WIDTHS)
        print(day,"common measured pairs",len(common[day]),flush=True)
    result=points(scene,history,model,thresholds,common,prior,source,compare)
    result["public_waveform_read"]=receipt
    result["lock_sha256"]=sha256((output/"lock.json").read_bytes()).hexdigest()
    prior["save"](output/"results.json",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("project","data","output"):
        p.add_argument(n,type=Path)
    args=p.parse_args()
    main(args.project.resolve(),args.data.resolve(),args.output.resolve())
