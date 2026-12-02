"""Apply all four registered samplings in April with the unchanged source classifiers."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely import covers,from_wkb,points,prepare

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("october_same_cnn",HERE.parent/"october_staggered_cnn/experiment.py")
october=importlib.util.module_from_spec(spec)
spec.loader.exec_module(october)
ex=october.ex
DAY="20240403"
CACHE=ex.DATA/HERE.name
PHASES=october.PHASES


def freeze():
    meta,archive=ex.domain(DAY)
    net,relative,scores,_,_,_,_=october.bind(ex.PROJECT)
    nets,registry=october.checkpoints(ex.PROJECT,net)
    assert json.loads(json.dumps(registry))==ex.read(ex.PROJECT/"october_model_transfer/registration.json")
    assert registry["thresholds"]["sea_background"]==october.SOURCE_THRESHOLD
    october.torch.set_num_threads(2)
    october.torch.use_deterministic_algorithms(True)
    rows={phase:[] for phase in PHASES}
    details,physics=[],[]
    for group,entry in zip(meta["groups"],meta["parts"]):
        geom=from_wkb((ex.PROJECT/f"denmark_rd_blind_search/private/new/domain_{group}.wkb").read_bytes())
        prepare(geom)
        physics.append(ex.read(CACHE/str(group)/"status.json"))
        for pi,part in enumerate(entry["parts"]):
            suffix=part["part"]
            with np.load(archive/str(group)/f"sea_{group}_12_{suffix}.npz",allow_pickle=False) as ar:
                mask,old,focus,oldxy=(ar[k] for k in ("mask","power","reference","xy"))
            native=mask & (old>0) & np.isfinite(old) & (focus>0) & np.isfinite(focus)
            core00=october.center_mask(native,mask)
            assert core00.sum()==part["searched_cells"]
            with np.load(CACHE/str(group)/f"means_{suffix}.npz",allow_pickle=False) as ar:
                p,valid,eligible,xy=(ar[k] for k in ("power","valid","eligible","xy"))
            np.testing.assert_array_equal(valid[::2,::2],native)
            np.testing.assert_array_equal(eligible[::2,::2],core00)
            assert np.max(np.abs(p[::2,::2][mask]/old[mask]-1))<1e-11
            assert np.max(np.linalg.norm(xy[::2,::2][mask]-oldxy,axis=1))<2e-7
            report={"phase":{}}
            for phase in PHASES:
                i,j=map(int,phase)
                field,good,allowed,centers=(a[i::2,j::2] for a in (p,valid,eligible,xy))
                core=october.center_mask(good,allowed)
                pre=int(core.sum())
                r,c=np.nonzero(core)
                core[r,c]=covers(geom,points(centers[r,c]))
                score=october.surface(field,core,relative,scores,nets["sea_background"])
                if phase=="00":
                    np.testing.assert_array_equal(core,core00)
                    original=october.surface(old,core00,relative,scores,nets["sea_background"])
                    diff=np.abs(original[core]-score[core])
                    report.update(old_score_abs_error_max=float(diff.max()),old_score_not_identical=int((diff>0).sum()))
                    assert diff.max()<1e-6
                    score=original
                    centers=np.full((*mask.shape,2),np.nan)
                    centers[mask]=oldxy
                r,c=np.nonzero(core & (score==ndimage.maximum_filter(score,3,mode="constant",cval=-np.inf)))
                rows[phase].append(np.column_stack((np.full(len(r),group),np.full(len(r),pi),2*r+i,2*c+j,centers[r,c],score[r,c])))
                steps=[np.linalg.norm(np.diff(centers,axis=axis),axis=2) for axis in (0,1)]
                report["phase"][phase]=dict(searched=int(core.sum()),outside_original_boundary=pre-int(core.sum()),
                        raw_peaks=len(r),median_grid_steps_m=[float(np.median(q[np.isfinite(q)])) for q in steps])
            details.append(report)
    all_peaks={k:np.concatenate(v) for k,v in rows.items()}
    all_peaks["union"]=np.concatenate(list(all_peaks.values()))
    models,counts={},{}
    for key,a in all_peaks.items():
        ids=ex.suppress(a,a[:,-1],240)
        models[key]=ex.loc_score(a,ids,a[:,-1])
        counts[key]=dict(raw_peaks=len(a),kept=len(ids),above_source_score=int((models[key][:,3]>=october.SOURCE_THRESHOLD).sum()))
    prior=ex.read(HERE.parent/"scandinavia_candidate_context/blind.json")["dates"][DAY]
    with np.load(ex.DATA/"scandinavia_candidate_context"/f"pool_{DAY}.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(models["00"][:,:3],z["locations"])
        np.testing.assert_array_equal(models["00"][:,3],z["scores"][:,0])
    assert counts["00"]["above_source_score"]==prior["caps"]["source_count"]
    path=CACHE/"ranked.npz"
    np.savez_compressed(path,**models)
    totals={k:sum(d["phase"][k]["searched"] for d in details) for k in PHASES}
    assert totals["00"]==meta["summed_searched_native_cells"]
    ex.save(HERE/"blind.json",dict(sha256=ex.sha(path),uses_broadcast=False,actual_area_km2=meta["combined_exposure_km2"],
               source_score=october.SOURCE_THRESHOLD,source_and_test_polarization="VH",complete_original_cnn_exact=True,
               area_caps={"low":96,"medium":483},physics=physics,parts=details,centers=totals,candidates=counts))


def score():
    lock=ex.read(HERE/"blind.json")
    path=CACHE/"ranked.npz"
    assert ex.sha(path)==lock["sha256"] and not lock["uses_broadcast"]
    refs=ex.ordinary_references(DAY)
    out,identities={},{}
    with np.load(path,allow_pickle=False) as archive:
        for key,a in archive.items():
            edges,nearest=october.matching_graph(a[:,:3],refs)
            sizes=dict(**lock["area_caps"],source_threshold=int((a[:,3]>=october.SOURCE_THRESHOLD).sum()),full=len(a))
            out[key],identities[key]={},{}
            for mode,n in sizes.items():
                small={e:d for e,d in edges.items() if e[1]<n}
                out[key][mode]=dict(alarms=n,by_radius_m={})
                identities[key][mode]={}
                for rad in ex.GATES:
                    stats,ids=october.assign(a[:n,:3],small,len(refs),rad,False)
                    out[key][mode]["by_radius_m"][str(rad)]=stats
                    identities[key][mode][rad]=ids
            out[key]["full"]["nearest_bins_120_200_240_360_higher"]=np.bincount(
                            np.searchsorted([120,200,240,360],nearest),minlength=5).tolist()
    overlaps={}
    for mode in sizes:
        overlaps[mode]={}
        for rad in ex.GATES:
            a,b=(identities[k][mode][rad] for k in ("00","union"))
            uq=all(out[k][mode]["by_radius_m"][str(rad)]["ambiguous_matched_identity_count"]==0 for k in ("00","union"))
            overlaps[mode][str(rad)]=dict(common=len(a&b),original_only=len(a-b),union_only=len(b-a),neither=len(refs)-len(a|b),
                                          matched_reference_sets_unique=uq)
    earlier=ex.read(HERE.parent/"scandinavia_candidate_union"/f"results_{DAY}.json")["scores"]
    for rad in map(str,ex.GATES):
        for mode,arm in (("low","cnn_low"),("full","cnn_after")):
            assert out["00"][mode]["by_radius_m"][rad]["matches"]==earlier[arm][rad]["matches"]
    ex.save(HERE/"results.json",dict(blind_sha256=ex.sha(HERE/"blind.json"),reference_count=len(refs),
            methods=out,reference_overlap=overlaps,whole_sea_precision=None,false_alarm_density=None))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["freeze","score"])
    (freeze if p.parse_args().stage=="freeze" else score)()
