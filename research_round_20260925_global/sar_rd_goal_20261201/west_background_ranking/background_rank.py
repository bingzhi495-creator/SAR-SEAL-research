"""Compare real native outer-ring evidence with support and shuffled controls."""
import argparse
from pathlib import Path
import sys

import numpy as np

from context_bank import HERE, PUBLIC, PHASE, INCOHERENT, dump, packed
sys.path.insert(0,str(PUBLIC/"west_soft_focus_ranking"))
import rank_study as stage

ARMS=("rd_trim","native_only","coverage_only","incoherent_ring","true_ring","shuffled_ring")


def design(rec, arm, day):
    valid=rec["fit_avail"]
    x=rec["x"][valid][:,[PHASE,INCOHERENT]]
    # Contrast in two modes, true outer-minus-near level, coverage, two background levels.
    extent=rec["features"][valid]
    result=np.column_stack((x,np.zeros((len(x),4))))
    if arm=="native_only":
        return result
    result[:,2]=extent[:,3]
    if arm=="coverage_only":
        return result
    if arm=="incoherent_ring":
        result[:,4]=extent[:,1]
        return result
    result[:,3:]=extent[:,:3]
    if arm=="shuffled_ring":
        generator=np.random.default_rng([181,int(day)])
        prior=extent[:,4:]
        shuffled=prior.copy()
        beams=rec["beams"][valid]
        rank=rec["calls"][valid,0]
        for beam in np.unique(beams):
            points=np.flatnonzero(beams==beam)
            order=points[np.argsort(rank[points],kind="stable")]
            for group in np.array_split(order,min(3,max(1,len(order)//5))):
                shuffled[group]=prior[generator.permutation(group)]
        result[:,3:5]+=prior-shuffled
        result[:,5]+=shuffled[:,0]-prior[:,0]
    return result


def positive_score(rec, arm, day, model, gain):
    value=rec["calls"][:,0].copy()
    good=rec["fit_avail"]
    if model is not None and good.any():
        value[good]+=gain*np.clip(stage.predict(design(rec,arm,day),model),-1.,1.)
    np.testing.assert_array_equal(value[~good],rec["calls"][~good,0])
    return value


def extra_receipt(rows):
    old=rows[stage.JULY[1]][0]
    median=float(np.median(old["features"][old["fit_avail"],0]))
    return dict(feature0_july_median_db=median, observed_ring_receipts={k:v[0]["receipt"] for k,v in rows.items()})


def conditional_pairs(data, project):
    scorer, _, _, _ = stage.native.prepare(data, project)
    reports = {}
    for day in stage.native.DAYS:
        _, (_, refs, _, aff, inv) = next(stage.native.mask_banks(day, data))
        with np.load(data / HERE.name / f"{day}_rows.npz",allow_pickle=False) as saved:
            rec = {name:saved[name][saved["tight"]] for name in saved.files}
        values = rec["calls"]
        roles = np.asarray([role for _,role in scorer.mark(values,refs,aff,inv)])
        valid = rec["fit_avail"] & np.isin(roles,stage.native.phase.KNOWN)
        pairs = stage.native.phase.pairs(roles, valid, rec["beams"], values[:,0])
        ordered = np.flatnonzero(rec["fit_avail"])
        compact = np.searchsorted(ordered,pairs)
        assert np.array_equal(ordered[compact],pairs)
        true = design(rec,"true_ring",day)
        wrong = design(rec,"shuffled_ring",day)
        columns = dict(near_coherent=true[:,0], support_fraction=true[:,2],
                       outer_coherent=true[:,3], outer_incoherent=true[:,4], swapped_coherent=wrong[:,3])
        scores = {}
        for name, vector in columns.items():
            diff = vector[compact[:,0]] - vector[compact[:,1]]
            scores[name] = dict(ship_higher=int((diff>0).sum()), ties=int((diff==0).sum()))
        reports[day] = dict(total=len(pairs), scores=scores)
    dump(HERE/"conditional_pairs.json", dict(dates=reports, same_beam=True,
           absolute_original_score_difference_max=.15, formal_confirmation_scored=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate","pairs"))
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    if args.stage=="calibrate":
        stage.calibrate(args.data,args.project,directory=HERE,build=packed,arms=ARMS,
                        design_builder=design,score_builder=positive_score,extra_receipt=extra_receipt)
    elif args.stage=="evaluate":
        stage.evaluate(args.data,args.project,directory=HERE,score_builder=positive_score)
    else:
        conditional_pairs(args.data,args.project)
