"""Measure opposite-pass acceptance only where one of two existing short-window rules rejects."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
DAYS=("20200824","20200910")
ROLES=("tp","explicit_nonship","unmatched","duplicate","ignored")
BILLED=ROLES[1:4]
SHAPES={"spectral_equal_5":("common_32_and_64x33","zero","0.05"),
        "average_fixed":("32_without_64x33","average","fixed")}


def count(role, mask):
    total=Counter(role[mask])
    return {r:total[r] for r in ROLES}


def combine_counts(a,b,both):
    if any(both[k]>min(a[k],b[k]) for k in ROLES):
        raise ValueError("Measured overlap exceeds one of the published margins")
    return {k:a[k]+b[k]-both[k] for k in ROLES}


def short_reject(scene, spectral, model, fitted, short_receipt):
    masks={day:{} for day in DAYS}
    for day in DAYS:
        frame=scene[day]
        scope=spectral["scopes"](frame)
        for short_name,(domain,arm,rule) in SHAPES.items():
            i=np.flatnonzero(scope[domain])
            vec=np.stack([model["feature_sets"](wave)[arm] for wave in frame["central32"][i]])
            predict,threshold=fitted["short_32"][arm]
            scores=predict(vec)
            outside=np.zeros(len(frame["calls"]),dtype=bool)
            if rule=="fixed":
                outside[i]=scores<threshold
            else:
                outside[i[np.argsort(scores,kind="stable")[:int(float(rule)*len(i))]]]=True
            expected=short_receipt["policies"][domain]["results"][arm]["by_day"][day]
            assert count(frame["role"],outside)==expected["removed_by_original_role"][rule]
            masks[day][short_name]=outside
    return masks


def evaluate(scene, masks, sampled, originals, prior, compare):
    rank,cut,n,area=scene["scoring"]
    snapshot=rank.engine.earlier_score.snapshot
    past=prior["read"](PUBLIC/"west_mixed_exact_cross_track_replay/results.json")
    by_trial={}
    for spectral in SHAPES:
        day_result={d:{} for d in DAYS}
        checks={}
        for cross in ("opposite","opposite_rotated"):
            combined={}
            for day in DAYS:
                frame=scene[day]
                role=frame["role"]
                short=masks[day][spectral]
                ready, different=sampled[day]
                cross_test=short & different[cross]
                both=count(role,cross_test)
                a=count(role,short)
                b=past["by_day"][day]["arms"][cross]["original_roles_below_cut_after_demotion"]
                joined=combine_counts(a,b,both)
                day_result[day][cross]=dict(short_removed=a,cross_removed_in_published_full_run=b,
                            both_removed=both,union_original_roles=joined,
                            short_rejected_without_common= count(role,short&~ready))
                combined[day]=frame["graph"].mark(frame["calls"][~cross_test])
            point=snapshot(rank.engine.rank_inputs(combined),cut,n,area)
            checks[cross]=dict(replayed_intersection=point,ship_identities={
                d:compare(scene[d]["marks"],marks) for d,marks in combined.items()},
                union_original_roles={r:sum(v[cross]["union_original_roles"][r] for v in day_result.values())
                                      for r in ROLES})
        the_short={d:scene[d]["graph"].mark(scene[d]["calls"][~masks[d][spectral]]) for d in DAYS}
        solo=snapshot(rank.engine.rank_inputs(the_short),cut,n,area)
        assert solo==originals[spectral]
        by_trial[spectral]=dict(short_alone=solo, intersections=checks, by_day=day_result)
    return by_trial


def main(project,data,archive,output):
    prior=runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/study.py"))
    relative=runpy.run_path(str(PUBLIC/"west_mixed_relative_doppler/study.py"))
    spectral=runpy.run_path(str(PUBLIC/"west_mixed_32x17_spectral/study.py"))
    model=runpy.run_path(str(PUBLIC/"west_mixed_32x17_spectral/model.py"))
    track=runpy.run_path(str(PUBLIC/"west_mixed_exact_cross_track_replay/measure_replay.py"))
    compare=runpy.run_path(str(PUBLIC/"west_residual_coherence/study.py"))["compare"]
    short_receipt=prior["read"](PUBLIC/"west_mixed_32x17_spectral/results.json")
    originals={k:short_receipt["policies"][s]["results"][arm]["branches"][rule]["point"]
               for k,(s,arm,rule) in SHAPES.items()}
    upstream_replay=runpy.run_path(str(PUBLIC/"west_mixed_exact_cross_track_replay/study.py"))["replay"]
    diagnosed={}
    original=runpy.run_path

    def load(path):
        loaded=original(path)
        file=Path(path)
        if file==PUBLIC/"west_mixed_exact_cross_track_replay/study.py":
            def capture(*args):
                parts=upstream_replay(*args)
                diagnosed["api"]=parts[2]
                return parts
            return {**loaded,"replay":capture}
        return loaded

    with patch.object(runpy,"run_path",load):
        history,scene,native,api=relative["prepare"](project,data)
    diag=diagnosed["api"]
    fitted,training=model["predictions"](project,data)
    assert training==prior["read"](PUBLIC/"west_mixed_32x17_spectral/training.json")
    with patch.dict(relative["stream"].__globals__,{"process_chip":spectral["process_chip"]}):
        wave_read=relative["stream"](project,data,scene,native,api)
    assert wave_read==short_receipt["public_waveform_read"]
    short_masks=short_reject(scene,spectral,model,fitted,short_receipt)
    subset={}
    indices={}
    for d in DAYS:
        f=scene[d]
        keep=np.flatnonzero(short_masks[d]["spectral_equal_5"]|short_masks[d]["average_fixed"])
        indices[d]=keep
        subset[d]=dict(points=f["points"][keep],old_values=None,zone=f["zone"])
        print(d,"known raw-window rejections queued for public repeat imagery",len(keep),flush=True)
    cls=track["BoundedRead"]
    cls.report=lambda self,stage: prior["save"](output/"read_budget.json",dict(status=stage,
          total_cap_bytes=300*(1<<20),accounted_public_bytes=self.spent,
          inherited_public_coherence_bytes=self.prior_bytes,reader_plans_and_receipts=self.records,
          caches_written=False,formal_confirmation_scored=False))
    with patch.dict(cls.measure.__globals__,{"SCIENTIFIC_CAP":300*(1<<20)}):
        reader=cls(track["import_sampler"](),archive,history["coherence_public_bytes"])
        profiles,coverage=track["acquire"](subset,diag,reader)
    mask_results={}
    _,cut,_,_=scene["scoring"]
    for d in DAYS:
        active=indices[d]
        size=len(scene[d]["calls"])
        ready,operator=diag["measure"](profiles[d])
        shared=np.zeros(size,dtype=bool)
        shared[active]=ready
        flags={}
        for k in ("opposite","opposite_rotated"):
            confidence,gate,_=operator[k].T
            penalty=np.nan_to_num(np.clip((confidence-8.)/8.,0.,1.)*gate,nan=0.)
            cleared=scene[d]["calls"][active,0]-penalty<cut
            assert not np.any(cleared&~ready)
            value=np.zeros(size,dtype=bool)
            value[active]=cleared
            flags[k]=value
        mask_results[d]=shared,flags
    outcomes=evaluate(scene,short_masks,mask_results,originals,prior,compare)
    prior["save"](output/"results.json",dict(baseline=history["baseline"],trials=outcomes,
        subset_by_day={d:dict(population=count(scene[d]["role"],np.isin(np.arange(len(scene[d]["role"])),indices[d])),
                             common=count(scene[d]["role"],mask_results[d][0])) for d in DAYS},
        optical_input=False,public_vh_waveform_read=wave_read,public_repeat_coverage=coverage,
        published_demotion_count_used_for_union=True,union_rematched=False,
        read_budget_sha256=sha256((output/"read_budget.json").read_bytes()).hexdigest(),
        protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        formal_confirmation_scored=False))
    print("Exact intersections saved.",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("project","data","ordinary_public_vh","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    main(a.project.resolve(),a.data.resolve(),a.ordinary_public_vh.resolve(),a.output.resolve())
