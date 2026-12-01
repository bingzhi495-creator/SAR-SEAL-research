"""Held-out, anonymous chart and range-band correspondence audit in source feature coordinates."""
import argparse
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
import torch

import alignment as model

DAYS = ("20200724", "20200824", "20200910")
SEEDS = (23, 47, 89)
ARMS = ("source", "matched_moments", "coral", "paired", "wrong_chart", "reflected_fit")
CENTERS = ("original", "within_chart", "early_swath_edge_removed", "date_swath_edge_removed")


def holdout(project, data):
    rfile = data / "native_rd_crop_classification/derived/cohort.npz"
    ffile = data / "native_rd_bag_sar_transfer/derived/source.npz"
    with np.load(rfile) as r, np.load(ffile) as f:
        for k in ("day", "key"):
            assert np.array_equal(r[k], f[k])
        keep = np.isin(r["day"], DAYS)
        keys, day, sw, s, x = [r[k][keep] for k in ("key","day","swath")] + [f["x"][keep], r["x"][keep]]
    assert len(set(keys)) == len(keys) == 154 and s.shape == x.shape == (154,64,64)
    assert np.isfinite(s).all() and np.isfinite(x).all()
    for key,d,w in zip(keys,day,sw):
        root = ElementTree.parse(project/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml")
        assert root.findtext("SARData/SARProduct").split("_")[5][:8] == d
        assert root.findtext("SARData/SLCSwath") == w
    return day, sw, s, x


def np_pool_check(images, net, ref):
    # Independent slice/reduction order on the frozen convolution tensors.
    with torch.inference_mode():
        h = net.layers(torch.from_numpy(images[:3,None])).numpy().astype("float64")
    assert h.shape == (3,24,16,16)
    expected = np.empty((3,13,48))
    for j in range(13):
        block = h[:,:,:,j:j+4]
        expected[:,j,:24] = block.sum((2,3))/64
        expected[:,j,24:] = block.max((2,3))
    err = float(np.max(np.abs(expected-ref[:3])))
    assert err < 1e-5
    return err


def check_labels(keys, project):
    labels, weights = model.band_classes(keys, project)
    err = []
    for k, frac in ((0,.25),(1,.25),(2,.5)):
        ii = (labels == k)
        counts = ii.sum(1)
        used = counts > 0
        by_image = (weights*ii).sum(1)
        goal = frac * len(labels)/used.sum()
        err.append(float(np.max(abs(by_image[used]-goal))))
        assert np.all(by_image[~used] == 0)
        ranked = np.repeat(goal / counts[used], counts[used])
        assert np.allclose(weights[ii], ranked,rtol=0,atol=1e-12)
    assert np.all(weights[labels==3]==0) and max(err)<1e-12
    return dict(total_by_code=[int((labels==i).sum()) for i in range(4)],
                mass_by_code=[float(weights[labels==i].sum()) for i in range(4)],
                max_class_mass_per_image_discrepancy=max(err))


def source_fits(fs, fr, day, sw, params):
    # Augment the unregularized design with sqrt(0.1*N)*I, and solve by SVD.
    r = fr.reshape(-1,48)
    des = np.vstack((r, np.sqrt(.1*len(r))*np.eye(48)))
    changed = np.arange(len(day))
    gen = np.random.default_rng(3011)
    for pair in sorted(set(zip(day,sw))):
        within = gen.permutation(np.flatnonzero((day==pair[0]) & (sw==pair[1])))
        changed[within] = np.roll(within,1)
    assert np.all(changed!=np.arange(len(day)))
    errors = {}
    for arm, target in (("paired",fs),("wrong_chart",fs[changed]),("reflected_fit",fs[:,::-1])):
        rhs = np.vstack((target.reshape(-1,48),np.zeros((48,48))))
        alternative = np.linalg.lstsq(des,rhs,rcond=None)[0]
        error = float(np.max(np.abs(alternative-params[arm])))
        assert error < 1e-7, (arm,error)
        errors[arm] = error
    return errors


def predict_features(f, state, arm):
    if arm=="source":
        return (f-state["mu_s"])/state["sd_s"]
    r=(f-state["mu_r"])/state["sd_r"]
    return r@state[arm]


def center(v):
    return v-v.mean(1,keepdims=True)


def remove_edge(test,early,sw,train_sw,mode):
    if mode=="original": return test
    test=center(test)
    if mode=="within_chart": return test
    out=test.copy()
    for s in np.unique(sw):
        same=sw==s
        if mode=="early_swath_edge_removed":
            pattern=center(early[train_sw==s]).mean(0)
        else:
            assert mode=="date_swath_edge_removed"
            pattern=test[same].mean(0)
        out[same]-=pattern
    return out


def errors(pred, obs, sw, active):
    # For wrong charts, average every other eligible target with each chart weighted equally.
    p, f = pred[:,active], obs[:,active]
    reverse = obs[:,12-active]
    correct_each = np.mean((p-f)**2,axis=(1,2))
    wrong_each = np.full(len(p),np.nan)
    wrong_band = np.stack([np.mean((p[:,j,None]-f[:,np.arange(len(active))!=j])**2,
                                   axis=(1,2)) for j in range(len(active))],axis=1)
    for group in np.unique(sw):
        inds=np.flatnonzero(sw==group)
        if len(inds)<2: continue
        for i in inds:
            others=inds[inds!=i]
            wrong_each[i]=np.mean((p[i]-f[others])**2)
    eligible=np.isfinite(wrong_each)
    total=float(np.mean(f*f))
    pred_energy=float(np.mean(p*p))
    mse=float(correct_each.mean())
    refl=float(np.mean((p-reverse)**2))
    assert total>0 and pred_energy>0
    dot=float(np.mean(p*f))
    assert np.isclose(mse,total+pred_energy-2*dot,rtol=1e-8,atol=1e-12)
    return dict(charts=len(p),wrong_eligible=int(eligible.sum()),active_bands=len(active),
                correct_mse=mse,wrong_chart_mse=float(wrong_each[eligible].mean()) if eligible.any() else None,
                correct_mse_on_wrong_eligible=float(correct_each[eligible].mean()) if eligible.any() else None,
                reflected_mse=refl,other_band_same_chart_mse=float(wrong_band.mean()),
                zero_prediction_mse=total,
                r2_vs_zero=float(1-mse/total),pred_to_observed_energy=pred_energy/total,
                directional_cosine=dot/np.sqrt(total*pred_energy),
                charts_correct_better_than_mean_wrong=int(np.sum(correct_each[eligible] < wrong_each[eligible])),
                charts_correct_better_than_reflected=int(np.sum(correct_each < np.mean((p-reverse)**2,axis=(1,2)))))


def run(project,data):
    torch.set_num_threads(2)
    keys,td,ts,early_s,early_r=model.early(data)
    day,sw,held_s,held_r=holdout(project,data)
    assert np.all(np.isin(td,model.HISTORY)) and not set(td)&set(day)
    sources=check_labels(keys,project)
    checks,score={},{}
    for seed,net in zip(SEEDS,model.load_weights(data/"native_rd_empty_training","empty")):
        with np.load(data/"native_rd_band_alignment"/f"seed_{seed}.npz") as z:
            state={k:z[k] for k in z.files}
        ef,er,hf,hr=[model.features(x,net) for x in (early_s,early_r,held_s,held_r)]
        pooling = max(np_pool_check(held_s,net,hf),np_pool_check(held_r,net,hr))
        for raw,d in ((ef,"s"),(er,"r")):
            assert np.allclose(raw.mean((0,1)),state["mu_"+d],rtol=0,atol=1e-7)
            scale=raw.std((0,1))
            assert np.allclose(np.where(scale>1e-6,scale,1),state["sd_"+d],rtol=0,atol=1e-7)
        early_f=(ef-state["mu_s"])/state["sd_s"]
        held_f=(hf-state["mu_s"])/state["sd_s"]
        early_rd=(er-state["mu_r"])/state["sd_r"]
        checks[seed]=dict(independent_svd_max_abs=source_fits(early_f,early_rd,td,ts,state),
                          independent_band_pool_max_abs=pooling)
        score[seed]={}
        for d in DAYS:
            take=day==d
            score[seed][d]={}
            for arm in ARMS:
                p,q=predict_features(hr[take],state,arm),predict_features(er,state,arm)
                assert np.allclose(p,model.projection(hr[take],state,arm),rtol=0,atol=1e-10)
                levels={}
                for mode in CENTERS:
                    pp=remove_edge(p,q,sw[take],ts,mode)
                    ff=remove_edge(held_f[take],early_f,sw[take],ts,mode)
                    if mode=="date_swath_edge_removed":
                        for field in (pp,ff):
                            assert np.max(np.abs(field.mean(1)))<1e-8
                            for group in np.unique(sw[take]):
                                assert np.max(np.abs(field[sw[take]==group].mean(0)))<1e-8
                    levels[mode]=dict(all=errors(pp,ff,sw[take],np.arange(13)),
                                      interior_without_center=errors(pp,ff,sw[take],np.array([2,3,4,5,7,8,9,10])))
                score[seed][d][arm]=levels
        print("complete",seed,flush=True)
    coverage={d:{str(s):int(np.count_nonzero((day==d)&(sw==s))) for s in np.unique(sw[day==d])} for d in DAYS}
    model.write(Path(__file__).with_name("pair_check.json"),dict(chart_counts_by_swath=coverage,
        early_unique_charts=len(keys),labels=sources,seed_checks=checks,values=score,
        target_normalized_unmapped_coordinate_is_matched_moments=True,
        formal_confirmation_scored=False,head_retraining=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path);parser.add_argument("data",type=Path)
    args=parser.parse_args();run(args.project,args.data)
