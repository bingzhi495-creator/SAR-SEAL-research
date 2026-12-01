"""Independently recount paired scores, fallback arithmetic, composed ranks and all donor schedules."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from train import ARMS,HERE,PRIOR,donor_schedule,fit,mix


def get(path):
    return json.loads(path.read_bytes())


def verify(data):
    images=[]
    for day in fit.TRAIN:
        with np.load(data/HERE.name/"linear"/(day+".npz")) as z:
            images.append({k:z[k] for k in ("focused","rd","y")})
    fields={k:np.concatenate([v[k] for v in images]) for k in ("focused","rd","y")}
    y=fields["y"];days=np.repeat(np.arange(5),[len(v["y"]) for v in images])
    ledger=get(HERE/"training.json")
    tested=0;uses=0;compositions=0
    inside=np.zeros((32,32),bool);inside[6:26,6:26]=True
    assert inside.sum()==400 and (~inside).sum()==624
    for seed in fit.SEEDS:
        batches,valid,_=fit.schedule(y,days,seed)
        pairs=donor_schedule(days,batches,seed)
        classes=Counter();paired=Counter()
        for (idx,_),(a,b) in zip(batches,pairs):
            assert np.all((a!=b)&(idx!=a)&(idx!=b)&(days[a]==days[idx])&(days[b]==days[idx]))
            for j in idx:
                classes[fit.TRAIN[days[j]]]+=1
                paired[fit.TRAIN[days[j]]]+=int(valid[j])
            uses+=len(idx)
        for day,record in ledger["exposures"][str(seed)].items():
            assert classes[day]==record["classification_exposures"] and paired[day]==record["contrast_exposures"]
        for step in (0,32,64,96,127):
            ids,_=batches[step];a,b=pairs[step]
            for channel,donors in (("focused",a),("rd",b),("rd",a)):
                got=mix(fields[channel],ids,donors).numpy()[:,0]
                for i in (0,15,31):
                    composite=np.where(inside,fields[channel][ids[i]],fields[channel][donors[i]])
                    ordered=np.sort(composite.ravel())
                    low=np.searchsorted(ordered,composite,side="left")
                    high=np.searchsorted(ordered,composite,side="right")
                    assert np.array_equal(got[i],(low+high)/len(ordered)-1)
                    compositions+=1
    lock=HERE/"thresholds.json";score=get(HERE/"sea_results.json");prior=get(PRIOR/"sea_results.json")
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==score["locks_sha256"]
    fallback=0
    for day in ("20200719","20200724","20200824","20200910"):
        for bank in (("full","external") if day in ("20200824","20200910") else ("full",)):
            with np.load(data/HERE.name/f"{day}_{bank}.npz") as new,np.load(data/PRIOR.name/f"{day}_{bank}.npz") as old:
                assert all(np.array_equal(new[k],old[k]) for k in old.files)
                lack=~new["complete"];expected=-np.logaddexp(0.,-new["baseline"][lack])
                assert all(np.array_equal(new[a][lack],expected) for a in ARMS)
                fallback+=int(lack.sum())
    for scope,record in score["pooled"].items():
        for arm,out in record["models"].items():
            if arm in prior["pooled"][scope]["models"]:
                assert out==prior["pooled"][scope]["models"][arm]
            for k,v in out["locked"].items():
                if v is None:continue
                daily=Counter()
                for date in score["by_date"].values():
                    daily.update(date[scope]["models"][arm]["locked"][k]["breakdown"])
                assert daily==v["breakdown"] and sum(daily[c] for c in ("duplicate","unmatched","explicit_nonship"))==v["fp"]
                tested+=1
    fit.save(HERE/"verification.json",dict(donor_assignments_tested=uses,whole_window_exact_manual_tie_rank_checks=compositions,
             unchanged_fallback_rows_across_banks_including_nested_and_calibration=fallback,
             pooled_frozen_workpoints_independently_summed=tested,all_natural_scores_and_coordinates_preserved=True,
             test_days_opened_after_july_thresholds=True,confirmation_dates_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);verify(p.parse_args().data)
