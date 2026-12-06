"""Read the complementary five-view measurements only for short-waveform missing alarms."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
DAYS=("20200824","20200910")
ROLES=("tp","explicit_nonship","unmatched","duplicate","ignored")
ARMS=("same","opposite","opposite_rotated","same_or_opposite","same_or_opposite_rotated")
CAP=330*(1<<20)


def local_masks(measurements, ready, calls, cut):
    fields={}
    for name in ARMS[:3]:
        confidence,limit,_=measurements[name].T
        active=ready & (confidence>=8) & (limit>0)
        penalty=np.nan_to_num(np.clip((confidence-8)/8,0,1)*limit,nan=0.)
        fields[name]=active,penalty
    for name, alternate in zip(ARMS[3:],ARMS[1:3],strict=True):
        a,p=fields["same"]
        b,q=fields[alternate]
        fields[name]=a|b,np.maximum(p,q)
    assert all(not np.any((calls[:,0]-v[1]<cut)&~v[0]) for v in fields.values())
    return fields


def expand(values, idx, size, dtype):
    b=np.zeros(size,dtype=dtype)
    b[idx]=values
    return b


def replay_existing(relative, project, data):
    path=PUBLIC/"west_mixed_exact_cross_track_replay/study.py"
    loader=runpy.run_path
    upstream=loader(str(path))["replay"]
    captured={}

    def capture(*args):
        res=upstream(*args)
        captured["diagnose"]=res[2]
        return res

    def load(name):
        result=loader(name)
        return {**result,"replay":capture} if Path(name)==path else result

    with patch.object(runpy,"run_path",load):
        history,scene,native,api=relative["prepare"](project,data)
    return history,scene,native,api,captured["diagnose"]


def score_missing(scene, idx, profiles, original, diag, prior, compare, short_flags):
    rank,cut,n,area=scene["scoring"]
    known=prior["read"](PUBLIC/"west_mixed_existing_complement_bounds/bounds.json")
    compare_ref=prior["read"](PUBLIC/"west_mixed_exact_cross_track_replay/results.json")
    roles={}
    scenarios={}
    for day in DAYS:
        frame=scene[day]
        j=idx[day]
        short_domain=frame["role"][j]
        view=profiles[day]
        ready, measurements=diag["measure"](view)
        fields=local_masks(measurements,ready,frame["calls"][j],cut)
        full=np.ones(len(j),dtype=bool)
        counts=prior["count"]
        scoped=dict(total_missing=counts(short_domain,full),five_view_common=counts(short_domain,ready))
        assert scoped["total_missing"]==known["by_day"][day]["unsupported_short"]
        ranges=known["by_day"][day]["joint_available_ranges"]
        assert all(ranges[k][0]<=v<=ranges[k][1] for k,v in scoped["five_view_common"].items())
        for arm,z in fields.items():
            hard,penalty=z
            raw=frame["calls"][j,0]
            soft=raw-penalty<cut
            scoped[arm]=dict(hard=counts(short_domain,hard),soft=counts(short_domain,soft))
            maximum=compare_ref["by_day"][day]["arms"][arm]
            for mode,key in (("hard","hard_candidate_by_original_role"),("soft","original_roles_below_cut_after_demotion")):
                assert all(v<=maximum[key][r] for r,v in scoped[arm][mode].items())
        h0,h1=fields["opposite"][0],fields["opposite_rotated"][0]
        scoped["hard_overlap"]=dict(both=counts(short_domain,h0&h1),
            only_opposite=counts(short_domain,h0&~h1),only_rotated=counts(short_domain,h1&~h0))
        roles[day]=scoped
        scenarios[day]=fields
        print(day,"five-view",int(ready.sum()),"/",len(j),flush=True)

    output={}
    snapshot=rank.engine.earlier_score.snapshot
    for arm in ARMS:
        output[arm]={}
        for mode in ("hard","soft"):
            output[arm][mode]={}
            for short in ("none",*next(iter(short_flags.values()))):
                marks={}
                for day in DAYS:
                    frame=scene[day]
                    j=idx[day]
                    hard,penalty=scenarios[day][arm]
                    calls=frame["calls"].copy()
                    assert len(j)==len(penalty)
                    remove=np.zeros(len(calls),dtype=bool)
                    if mode=="hard":
                        remove=expand(hard,j,len(calls),bool)
                    else:
                        calls[j,0]-=penalty
                        remove=calls[:,0]<cut
                    if short!="none":
                        short_selected=short_flags[day][short]
                        assert not np.any(short_selected[j])
                        remove|=short_selected
                    marks[day]=frame["graph"].mark(calls[~remove])
                point=snapshot(rank.engine.rank_inputs(marks),cut,n,area)
                output[arm][mode][short]=dict(point=point,identity={d:compare(scene[d]["marks"],m) for d,m in marks.items()})
    return dict(parent=original["baseline"],by_day=roles,scored=output,
                total_candidates=359,historical_only=True,formal_confirmation_scored=False)


def main(project,data,archive,output):
    prior=runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/study.py"))
    rel=runpy.run_path(str(PUBLIC/"west_mixed_relative_doppler/study.py"))
    short=runpy.run_path(str(PUBLIC/"west_mixed_32x17_spectral/study.py"))
    model=runpy.run_path(str(PUBLIC/"west_mixed_32x17_spectral/model.py"))
    overlap=runpy.run_path(str(PUBLIC/"west_mixed_cross_track_short_overlap/study.py"))
    track=runpy.run_path(str(PUBLIC/"west_mixed_exact_cross_track_replay/measure_replay.py"))
    compare=runpy.run_path(str(PUBLIC/"west_residual_coherence/study.py"))["compare"]
    old=prior["read"](PUBLIC/"west_mixed_32x17_spectral/results.json")
    history,scene,native,api,diag=replay_existing(rel,project,data)
    models,fit=model["predictions"](project,data)
    assert fit==prior["read"](PUBLIC/"west_mixed_32x17_spectral/training.json")
    with patch.dict(rel["stream"].__globals__,{"process_chip":short["process_chip"]}):
        waves=rel["stream"](project,data,scene,native,api)
    assert waves==old["public_waveform_read"]
    flags=overlap["short_reject"](scene,short,model,models,old)
    indices,subset={},{}
    for day in DAYS:
        frame=scene[day]
        mask=~short["scopes"](frame)["all_32"]
        indices[day]=np.flatnonzero(mask)
        assert len(indices[day])==(7 if day==DAYS[0] else 32)
        subset[day]=dict(points=frame["points"][mask],zone=frame["zone"],old_values=None)
        print(day,"reading registered 32-pulse-missing candidates",int(mask.sum()),flush=True)

    cls=track["BoundedRead"]

    def report(self,stage):
        prior["save"](output/"read_budget.json",dict(status=stage,total_cap_bytes=CAP,
            accounted_public_bytes=self.spent,inherited_public_coherence_bytes=self.prior_bytes,
            reader_plans_and_receipts=self.records,caches_written=False,formal_confirmation_scored=False))

    with patch.object(cls,"report",report),patch.dict(cls.measure.__globals__,{"SCIENTIFIC_CAP":CAP}):
        reader=cls(track["import_sampler"](),archive,history["coherence_public_bytes"])
        profiles,coverage=track["acquire"](subset,diag,reader)
    result=score_missing(scene,indices,profiles,old,diag,prior,compare,flags)
    result.update(public_vh_archive=waves,public_repeat=coverage,
                  protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                  read_budget_sha256=sha256((output/"read_budget.json").read_bytes()).hexdigest())
    prior["save"](output/"results.json",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("project","data","public_vh_archive","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.project.resolve(),a.data.resolve(),a.public_vh_archive.resolve(),a.output.resolve())
