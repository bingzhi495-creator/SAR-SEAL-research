"""Fit a genuine 32×17 spectral classifier with the previous ordinary train/test split."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SMALL = "short_32"


def feature_sets(wave):
    if wave.shape != (32,17) or not np.iscomplexobj(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected an actual finite 32×17 complex array")
    fft = abs(np.fft.fft(wave * np.hanning(32)[:, None], axis=0, norm="ortho")) ** 2
    power_inner = np.quantile(fft[:,4:13], .95)
    power_outer = np.median(np.column_stack((fft[:,:4], fft[:,13:])))
    floor = max(float(fft.max()) * 1e-12, 1e-300)
    brightness = 10*np.log10((power_inner+floor)/(power_outer+floor))
    subwindows = wave[1:-1].reshape(3,10,17).astype(np.complex128)
    frames = abs(np.fft.fft(subwindows*np.hanning(10)[None,:,None], axis=1, norm="ortho")) ** 2

    def describe(spectrograms):
        core = spectrograms[:,:,4:13].mean(axis=2)
        outside = np.concatenate((spectrograms[:,:,:4],spectrograms[:,:,13:]), axis=2).mean(axis=2)
        excess = np.maximum(core-outside,0.)
        norm = excess.sum(axis=1,keepdims=True)
        unit = np.divide(excess,norm,out=np.full_like(excess,.1),where=norm>0)
        density = [float(np.sum(q*q)) for q in unit]
        agree = [float(np.sqrt(unit[a]*unit[b]).sum()) for a,b in ((0,1),(1,2),(0,2))]
        sums = core.sum(axis=1)
        floor = max(float(sums.max()) * 1e-12, 1e-300)
        relative = [float(np.log((sums[i]+floor)/(sums[1]+floor))) for i in (0,2)]
        return np.array([brightness,*density,*agree,*relative])

    return dict(brightness=np.array([brightness]), zero=describe(frames),
                average=describe(np.broadcast_to(frames.mean(axis=0),frames.shape)))


def predictions(project, data):
    original = runpy.run_path(str(PUBLIC/"west_mixed_short_spectral/model.py"))
    isolation = runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/model.py"))
    api = runpy.run_path(str(PUBLIC/"rd_disjoint_spectral_rank/study.py"))
    raw, training = original["training"](project,data,isolation)
    small = {}
    for key, rows in raw.items():
        keep = []
        for product,swath,label,signal in rows:
            center = signal[48:80,8:25]
            nz = center != 0
            if nz.any(axis=0).all() and nz.any(axis=1).all():
                keep.append((product,swath,label,signal[:,8:25]))
        small[key] = keep
    before = [r for rows in raw.values() for r in rows]
    current = [r for rows in small.values() for r in rows]
    if len(small)!=8 or any(not rows for rows in small.values()):
        raise ValueError("Author training acquisitions changed")
    fit = original["fit_width"]
    with patch.dict(fit.__globals__, {"feature_sets":feature_sets}):
        model,result = fit(small,32,api,isolation)
    return {SMALL:model}, dict(models={SMALL:result}, training_by_acquisition=isolation["product_receipt"](small),
                             before_32_training_counts=isolation["populations"](before),
                             after_32_training_counts=isolation["populations"](current),
                             original_long_training_cohort=training, formal_confirmation_scored=False)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("project","data","output"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    _,out=predictions(args.project,args.data)
    args.output.write_bytes((json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
