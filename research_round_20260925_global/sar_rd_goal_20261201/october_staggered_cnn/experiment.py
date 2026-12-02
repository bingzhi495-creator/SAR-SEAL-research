"""Compare identical historical SAR classifiers on four offset grids of measured RD power."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely import covers, from_wkb, points, prepare
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "candidate_suppression_scale"))
import external as ex
sys.path.insert(0,str(ex.PROJECT / "october_model_transfer"))
from evaluate_blind import bind, checkpoints
from score_stage import matching_graph, assign

DAY = "20241026"
PHASES = ("00","01","10","11")
CACHE = ex.DATA / HERE.name
SOURCE_THRESHOLD = 0.5868316292762756


def surface(power, core, relative, scores, nets):
    values = np.full(core.shape, -np.inf)
    rr,cc = np.nonzero(core)
    views = np.lib.stride_tricks.sliding_window_view(power, (3,3))
    for start in range(0,rr.size,16384):
        r,c = rr[start:start+16384],cc[start:start+16384]
        patches = relative(views[r-1,c-1])
        values[r,c] = np.mean([scores(net,patches) for net in nets],axis=0)
    return values


def center_mask(valid, eligible):
    return eligible & ndimage.binary_erosion(valid,structure=np.ones((3,3))) & (ex.ring_sum(valid.astype(np.int32))>=100)


def part_peaks(group, pi, suffix, reported_cells, geometry, previous, nets, relative, scores):
    with np.load(previous/str(group)/f"sea_{suffix}.npz",allow_pickle=False) as inp:
        mask,old,focused,coordinates = (inp[k] for k in ("mask","power","reference","xy"))
    native_valid = mask & np.isfinite(old)&(old>0)&np.isfinite(focused)&(focused>0)
    oldcore = center_mask(native_valid,mask)
    assert oldcore.sum()==reported_cells
    oldxy = np.full((*mask.shape,2),np.nan)
    oldxy[mask] = coordinates
    with np.load(ex.DATA/"october_subcell_sampling"/str(group)/f"means_{suffix}.npz",allow_pickle=False) as inp:
        power,valid,eligible,xy = (inp[k] for k in ("power","valid","eligible","xy"))
    assert power.shape == valid.shape == eligible.shape == (2*mask.shape[0]-1,2*mask.shape[1]-1)
    assert np.array_equal(valid[::2,::2],native_valid)
    assert np.array_equal(eligible[::2,::2],oldcore)
    relative_err = float(np.max(np.abs(power[::2,::2][mask]/old[mask]-1)))
    xy_err = float(np.max(np.linalg.norm(xy[::2,::2][mask]-oldxy[mask],axis=1)))
    assert relative_err<1e-11 and xy_err<2e-7
    report = dict(max_relative_p00_power_error=relative_err,max_p00_xy_error_m=xy_err,phase={})
    output = {}
    for phase in PHASES:
        i,j = map(int,phase)
        field, good, allowed, centers = (a[i::2,j::2] for a in (power,valid,eligible,xy))
        core = center_mask(good,allowed)
        pre = int(core.sum())
        r,c = np.nonzero(core)
        core[r,c] = covers(geometry,points(centers[r,c]))
        assert np.all(np.isfinite(field[good])) and np.all(field[good]>0)
        rebuilt = surface(field,core,relative,scores,nets)
        if phase == "00":
            np.testing.assert_array_equal(core,oldcore)
            original = surface(old,oldcore,relative,scores,nets)
            error = np.abs(original[core]-rebuilt[core])
            report.update(recomputed_p00_float_score_max_error=float(error.max()),
                          recomputed_p00_nonidentical_floats=int(np.count_nonzero(error)))
            assert np.max(error)<1e-6
            s, centers = original,oldxy
        else:
            s = rebuilt
        peaks = core & (s==ndimage.maximum_filter(s,3,mode="constant",cval=-np.inf))
        r,c = np.nonzero(peaks)
        output[phase] = np.column_stack((np.full(r.size,group),np.full(r.size,pi),
                                         2*r+i,2*c+j,centers[r,c],s[r,c]))
        steps = []
        for dim in (0,1):
            delta = np.linalg.norm(np.diff(centers,axis=dim),axis=-1)
            steps.append(float(np.median(delta[np.isfinite(delta)])))
        report["phase"][phase]=dict(eligible_before_boundary=pre,in_original_area=int(core.sum()),
                                    original_3x3_peaks=len(r),row_col_median_step_m=steps)
    return output,report


def freeze():
    CACHE.mkdir(exist_ok=True,parents=True)
    meta, old_folder = ex.domain(DAY)
    net,relative,scores,_,_,_,_ = bind(ex.PROJECT)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    nets,reg = checkpoints(ex.PROJECT,net)
    assert json.loads(json.dumps(reg)) == ex.read(ex.PROJECT/"october_model_transfer/registration.json")
    assert reg["thresholds"]["sea_background"] == SOURCE_THRESHOLD
    raw = defaultdict(list)
    details = []
    for group,entry in zip(meta["groups"],meta["parts"]):
        geom = from_wkb((old_folder/f"domain_{group}.wkb").read_bytes())
        prepare(geom)
        for pi,part in enumerate(entry["parts"]):
            batches,stats = part_peaks(group,pi,part["suffix"],part["searched_cells"],geom,
                                       old_folder,nets["sea_background"],relative,scores)
            for key,arr in batches.items():
                raw[key].append(arr)
            details.append(stats)
    raw = {k:np.concatenate(v) for k,v in raw.items()}
    raw["union"] = np.concatenate([raw[k] for k in PHASES])
    models,summary={},{}
    for key,arr in raw.items():
        ids = ex.suppress(arr,arr[:,-1],240)
        models[key]=ex.loc_score(arr,ids,arr[:,-1])
        summary[key]=dict(raw_peaks=len(arr),kept=len(ids),above_fixed_source_score=int((arr[ids,-1]>=SOURCE_THRESHOLD).sum()))
    with np.load(ex.DATA/"scandinavia_candidate_context"/f"pool_{DAY}.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(models["00"][:,:3],z["locations"])
        np.testing.assert_array_equal(models["00"][:,3],z["scores"][:,0])
    context = ex.read(HERE.parent/"scandinavia_candidate_context/blind.json")["dates"][DAY]
    assert context["caps"]["source_count"]==summary["00"]["above_fixed_source_score"]
    path=CACHE/"ranked.npz"
    np.savez_compressed(path,**models)
    counts={k:sum(d["phase"][k]["in_original_area"] for d in details) for k in PHASES}
    assert counts["00"]==meta["summed_searched_native_cells"]
    ex.save(HERE/"blind.json",dict(sha256=ex.sha(path),uses_broadcast=False,parts=details,model_sets=summary,
            original_order_coordinates_and_scores_exact=True,source_fitted_score=SOURCE_THRESHOLD,
            scored_centers_by_phase=counts,source_polarization="VH",test_polarization="VV",
            area_km2=meta["combined_exposure_km2"],capped_counts=dict(low=56,medium=280)))


def score():
    reg = ex.read(HERE/"blind.json")
    path = CACHE/"ranked.npz"
    assert ex.sha(path)==reg["sha256"] and not reg["uses_broadcast"]
    refs = ex.ordinary_references(DAY)
    rows,identities = {},{}
    with np.load(path,allow_pickle=False) as z:
        for key in (*PHASES,"union"):
            arr=z[key]
            edges,nearest = matching_graph(arr[:,:3],refs)
            rows[key],identities[key] = {},{}
            settings={"low":reg["capped_counts"]["low"],"medium":reg["capped_counts"]["medium"],
                      "source_threshold":int((arr[:,3]>=SOURCE_THRESHOLD).sum()),"full":len(arr)}
            for setting,n in settings.items():
                small={k:d for k,d in edges.items() if k[1]<n}
                rows[key][setting]=dict(alarms=n,by_radius_m={})
                identities[key][setting]={}
                for gate in ex.GATES:
                    stats,ids = assign(arr[:n,:3],small,len(refs),gate,False)
                    rows[key][setting]["by_radius_m"][str(gate)]=stats
                    identities[key][setting][gate]=ids
            rows[key]["full"]["nearest_bins_120_200_240_360_higher"]=np.bincount(
                    np.searchsorted([120,200,240,360],nearest),minlength=5).tolist()
        overlap={}
        for setting in ("low","medium","source_threshold","full"):
            overlap[setting]={}
            for gate in ex.GATES:
                a,b=(identities[k][setting][gate] for k in ("00","union"))
                unique=all(rows[k][setting]["by_radius_m"][str(gate)]["ambiguous_matched_identity_count"]==0 for k in ("00","union"))
                overlap[setting][str(gate)]=dict(both=len(a&b),original_only=len(a-b),union_only=len(b-a),
                                                 neither=len(refs)-len(a|b),matched_ref_sets_unique=unique)
    history=ex.read(HERE.parent/"scandinavia_candidate_union"/f"results_{DAY}.json")["scores"]
    for gate in map(str,ex.GATES):
        assert rows["00"]["full"]["by_radius_m"][gate]["matches"]==history["cnn_after"][gate]["matches"]
        assert rows["00"]["low"]["by_radius_m"][gate]["matches"]==history["cnn_low"][gate]["matches"]
    ex.save(HERE/"results.json",dict(eligible_references=len(refs),area_km2=reg["area_km2"],
            blind_sha256=ex.sha(HERE/"blind.json"),models=rows,reference_overlap=overlap,
            true_complete_ocean_precision=None,true_false_alarm_density=None))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["freeze","score"])
    args=parser.parse_args()
    (freeze if args.stage=="freeze" else score)()
