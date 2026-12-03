"""Read independent water quadrants from two public West development mosaics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import uniform_filter

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_background_feature_audit"))
from evaluate_coast import audit, EXTRA, pair_up, ROLES, scene_for, shape_for
from shore_shape import coast_distance

SIZE = 31
NFFT = 64
GUARD_M = 600
DISP = ((-25, -25), (-25, 25), (25, -25), (25, 25))
HALF_SIZE = SIZE//2
CAPS = [.25, 1., 1., 1000.]
SCALE_LOW, SCALE_HIGH = 80., 240.
SPECTRAL_TINY = 1.e-10
TEST_SPLITS = (((0, 3), (1, 2)), ((1, 2), (0, 3)))
row, col = np.mgrid[-HALF_SIZE:HALF_SIZE+1,-HALF_SIZE:HALF_SIZE+1]
AXIS = np.stack((row, col)).astype(float)
DESIGN = np.column_stack((np.ones(SIZE**2), AXIS.reshape(2,-1).T))
HANN = np.outer(np.hanning(SIZE), np.hanning(SIZE))
f = np.fft.fftfreq(NFFT, d=10.)
fr, fc = np.meshgrid(f, f, indexing="ij")
radius = np.hypot(fr, fc)
RING = (radius >= 1/SCALE_HIGH) & (radius <= 1/SCALE_LOW)
HALF_RING = RING & ((fr > 0) | ((fr == 0) & (fc > 0)))


def patches(array, center, min_fraction):
    values, support = [], []
    for dy, dx in DISP:
        y, x = center + [dy, dx]
        if y < HALF_SIZE or x < HALF_SIZE or y+HALF_SIZE >= array.shape[0] or x+HALF_SIZE >= array.shape[1]:
            return
        patch = array[y-HALF_SIZE:y+HALF_SIZE+1,x-HALF_SIZE:x+HALF_SIZE+1]
        mask = patch[...,0] > 0
        if mask.mean() < min_fraction:
            return
        support.append(mask)
        values.append(np.moveaxis(patch[...,1:3], -1, 0))
    return np.asarray(values, dtype=float), np.asarray(support, dtype=bool)


def spectrum(values, support):
    residual = np.zeros_like(values)
    for i,(pixel, support_window) in enumerate(zip(values, support, strict=True)):
        observed = pixel[:,support_window].T
        limits = np.quantile(observed, [.05,.95], axis=0)
        clipped = np.clip(observed, limits[0], limits[1])
        predictors = DESIGN[support_window.ravel()]
        fitted = predictors @ np.linalg.lstsq(predictors, clipped, rcond=None)[0]
        residual[i][:,support_window] = (clipped-fitted).T * HANN[support_window]
    power = np.abs(np.fft.fft2(residual, s=(NFFT,NFFT),axes=(-2,-1)))**2
    if (power[...,RING].sum(axis=-1) <= 1.e-6).any():
        return
    total = power[...,RING].sum(axis=-1,keepdims=True)[...,None]
    normalized = power / total
    return uniform_filter(normalized,size=(1,1,3,3),mode="wrap")


def holdout(power):
    outcomes = []
    for train, test in TEST_SPLITS:
        training = power[list(train),1].mean(axis=0)
        i,j = np.unravel_index(np.where(HALF_RING, training, -1.).argmax(), training.shape)
        through = power[list(test)].mean(axis=0)
        rot = (-j) % NFFT, i
        log_ratios = np.log((through[:,i,j]+SPECTRAL_TINY)/(through[:,rot[0],rot[1]]+SPECTRAL_TINY))
        outcomes.append([*log_ratios,log_ratios.min()])
    return np.array(outcomes)


def spatial_shuffle(values, support, generator):
    out = values.copy()
    # A shared permutation of observed cell pairs preserves the radiometric joint marginal.
    for i,mask in enumerate(support):
        observed = values[i][:,mask]
        out[i][:,mask] = observed[:,generator.permutation(observed.shape[1])]
    return out


def extract(array, calls, distance, day, min_fraction):
    spectrum_out = np.full((len(calls),2,2,3),np.nan)
    observed = np.zeros(len(calls),dtype=bool)
    for index in np.flatnonzero(distance > GUARD_M):
        result = patches(array, calls[index,1:].astype(int)*2, min_fraction)
        if result is None:
            continue
        values, masks = result
        observed[index] = True
        current = spectrum(values, masks)
        shuffle = spatial_shuffle(values, masks, np.random.default_rng([int(day), index]))
        control = spectrum(shuffle, masks)
        if current is not None and control is not None:
            spectrum_out[index,0] = holdout(current)
            spectrum_out[index,1] = holdout(control)
    return spectrum_out, observed


def summaries(s, mask):
    part = s[mask]
    use = np.isfinite(part).all(axis=(1,2,3))
    q = part[use]
    return dict(scored=len(q), candidates=len(part),
                median_if_available=np.median(q,axis=0).tolist() if len(q) else None,
                direction_beats_rotation=(q > 1.e-10).sum(axis=0).tolist(),
                joint_positive_both_splits=(q[:,:,:,2] > 1.e-10).all(axis=2).sum(axis=0).tolist())


def matched(s, roles, eligible, x):
    selection = eligible & np.isin(roles, ("tp", "explicit_nonship"))
    a,b = pair_up(np.where(roles[selection]=="tp",2,1),
                  np.zeros(int(selection.sum())),x[selection],np.asarray(CAPS)).T
    data = s[selection]
    dif = data[a]-data[b]
    return dict(pairs=len(a), ship_nonship_median=np.median(dif,axis=0).tolist() if len(a) else None,
                ship_greater=(dif>1.e-10).sum(axis=0).tolist(),
                ship_lower=(dif< -1.e-10).sum(axis=0).tolist())


def evaluate(data, project, min_fraction=1.):
    puts = {}
    calibration = PUBLIC/"west_seed_consensus/calibration_reconstructed.json"
    strict_cut = audit.read(calibration)["models"]["published_accounting"]["mean"]["cal_strict"]["threshold"]
    for day in audit.DAYS:
        p = audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz")
        with np.load(p,allow_pickle=False) as z:
            calls, near, contrasts_known = (z[f"full_{x}"] for x in ("calls","features","valid"))
        with np.load(audit.ordinary(data/"paired_dense_teacher"/f"{day}_calls.npz"),allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ordinary"], calls)
        origin = audit.origin(data,day,calls)
        high = calls[:,0] >= audit.ORIG_CUT
        xy = audit.points(calls[high],origin)
        source = project/"engineering_local/gshhg-shp-2.3.7.zip"
        land, _ = shape_for(source,xy)
        distance = coast_distance(land, xy)
        p = audit.ordinary(data/"dense_later_replay"/day/"cells10.npy")
        array = np.load(p,mmap_mode="r",allow_pickle=False)
        if array.dtype != np.int16 or array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("Expected ordinary pre-mask mosaic: mask, int16 RD and focused dB fields")
        fields, measured = extract(array,calls[high],distance,day,min_fraction)
        del array
        refs = audit.references(project,data,day,origin)["full"]
        scene = scene_for(calls[high],refs,origin)
        marks = scene.mark(calls[high])
        roles = np.empty(len(xy),dtype="U16")
        for _,label,_,index in marks:
            roles[index] = label
        strict = calls[high,0] >= strict_cut
        strict_reference = scene.mark(calls[high][strict])
        assert [x[1] for x in strict_reference] == [m[1] for m in marks if strict[m[-1]]]
        fixed = np.ones(len(xy),dtype=bool)
        views = {}
        ready = np.isfinite(fields).all(axis=(1,2,3))
        score_cov = np.column_stack((calls[high,0],near[high][:,(2,4)],distance))
        for name,mask in (("fixed_recall80",fixed),("fixed_strict",strict)):
            kinds = {}
            for role in ROLES:
                same = mask & (roles==role)
                kinds[role] = dict(offshore=int((same & (distance>GUARD_M)).sum()),
                                   raw_quadrants_at_required_coverage=int((same & measured).sum()), **summaries(fields,same))
            views[name] = dict(roles=kinds, known_pairs=matched(fields,roles,mask & ready & contrasts_known[high],score_cov),
                               outside_supported_lower_bound=int((mask & ~ready & np.isin(roles,EXTRA[:2])).sum()))
        puts[day] = views
    for name,(known,extra) in (("fixed_recall80",(136,631)),("fixed_strict",(5,4))):
        assert sum(day[name]["roles"]["tp"]["candidates"] for day in puts.values()) == known
        assert sum(day[name]["roles"][role]["candidates"] for day in puts.values() for role in EXTRA) == extra
    return dict(cut_high=audit.ORIG_CUT,cut_strict=strict_cut,coast_guard_m=GUARD_M,
                min_quadrant_observed_fraction=min_fraction, wavelengths_m=[SCALE_LOW,SCALE_HIGH],quadrant_shape=[SIZE,SIZE],date_results=puts,
                field_axes=["real, shuffled","split 1, split 2","RD, focused, both minimum"],
                training=False,formal_confirmation=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--allow-observed-90",action="store_true")
    args=p.parse_args()
    valid_fraction = .90 if args.allow_observed_90 else 1.
    receipt = json.dumps(evaluate(args.data,args.project,valid_fraction), indent=2, allow_nan=False)+"\n"
    output=HERE/("results_observed_90.json" if args.allow_observed_90 else "results.json")
    if args.check:
        assert output.read_text(encoding="utf8")==receipt
    else:
        output.write_text(receipt,encoding="utf8")

