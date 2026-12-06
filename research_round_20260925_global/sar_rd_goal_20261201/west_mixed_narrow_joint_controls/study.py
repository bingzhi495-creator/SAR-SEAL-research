"""Compare prelocked local VH scores on the existing West reserve, using public ordinary input."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GUARD = PUBLIC / 'west_mixed_narrow_guard'
CAPACITY = PUBLIC / 'west_mixed_canonical_recall_capacity'
SPECTRAL = PUBLIC / 'west_mixed_short_spectral'
DAYS = ('20200824', '20200910')
MODES = ('brightness', 'zero', 'average')
GUARD_API = runpy.run_path(str(GUARD / 'study.py'))
GUARD_CUT = GUARD_API['FROZEN_CUT']


def load(path):
    return json.loads(path.read_bytes())


def wrong_frequency(wave, original):
    pieces = wave[2:-2].reshape(3, 20, 33).astype(np.complex128)
    raw = abs(np.fft.fft(pieces*np.hanning(20)[None,:,None], axis=1, norm='ortho'))**2
    core = raw[:,:,8:25].mean(axis=2)
    edges = np.concatenate((raw[:,:,:8],raw[:,:,25:]),axis=2).mean(axis=2)
    excess = np.maximum(core-edges, 0.)
    norm = excess.sum(axis=1, keepdims=True)
    spec = np.divide(excess, norm, out=np.full_like(excess, .05), where=norm>0.)
    shifted = (np.roll(spec[0], 5), spec[1], np.roll(spec[2], -5))
    result = original.copy()
    result[4:7] = [np.sqrt(shifted[a]*shifted[b]).sum() for a,b in ((0,1),(1,2),(0,2))]
    return result


def shifted_guard(wave):
    api = GUARD_API['BASERUN']
    p = api['packed_power'](wave)
    floor = max(float(p.mean())*1e-12,np.finfo(float).tiny)
    outside = max(float(np.quantile(p[:,np.r_[0:11,22:33]], .75)),floor)
    def offset(delta):
        neighborhoods = sliding_window_view(p[:,13+delta:20+delta],3,axis=1).mean(axis=-1)
        peak = max(float(api['spectral_average'](neighborhoods,3).max()),floor)
        return 10*np.log10(peak/outside)
    return (offset(-10)+offset(10))/2


def transfer(model, waves):
    centers = np.full(len(waves), np.nan)
    offset = centers.copy()
    ok = np.zeros(len(waves), bool)
    records = {k: [] for k in (*MODES, 'zero_wrong_frequency')}
    for i,w in enumerate(waves):
        candidate = GUARD_API['power_readout'](w)
        if not np.isfinite(candidate):
            continue
        features = model['feature_sets'](w)
        for mode in MODES:
            records[mode].append(features[mode])
        records['zero_wrong_frequency'].append(wrong_frequency(w, features['zero']))
        centers[i] = candidate
        offset[i] = shifted_guard(w)
        ok[i] = True
    return ok, dict(guard=centers[ok], guard_shifted=offset[ok], **{k:np.asarray(v) for k,v in records.items()})


def local_waveforms(reader, radar, project, data, day, positions):
    observe = reader['observe']
    old = observe.__globals__['rd_window']
    payload = []
    def raw_selection(crop):
        have = np.isfinite(crop).all((1,2)) & np.any(crop[:,1:-1,:]!=0,axis=(1,2))
        pointer = np.full(crop.shape, np.nan, dtype=np.float32)
        for i in np.flatnonzero(have):
            pointer[i,0,0] = len(payload)
            payload.append(crop[i,32:96].copy())
        return pointer, have
    observe.__globals__['rd_window'] = raw_selection
    try:
        bank = observe(radar, project, data, day, positions, 128, 33, True)
    finally:
        observe.__globals__['rd_window'] = old
    ptr = bank[:,0,0]
    ok = np.isfinite(ptr)
    return ok, [payload[int(i)] for i in ptr[ok]]


def matched_selection(calls, margins, amount):
    original, row, col = calls.T
    order = np.lexsort((col,row,-original,-margins))
    return order[:amount]


def robust_margin(values):
    center = np.median(values)
    scale = np.median(np.abs(values-center))
    return values / (scale if scale > 0 else 1.)


def day_routes(calls, model, arrays):
    transformed = {'original_score': calls[:,0]}
    for arm in ('guard','guard_shifted'):
        transformed[arm] = arrays[arm] - GUARD_CUT
    for arm in (*MODES,'zero_wrong_frequency'):
        name = arm if arm != 'zero_wrong_frequency' else 'zero'
        apply, threshold = model[name]
        transformed[arm] = apply(arrays[arm]) - threshold
    guard, spectrum = (robust_margin(transformed[a]) for a in ('guard','zero'))
    transformed['guard_and_zero'] = np.minimum(guard,spectrum)
    transformed['guard_or_zero'] = np.maximum(guard,spectrum)
    fixed = {a:np.flatnonzero(values >= 0.) for a,values in transformed.items() if a != 'original_score'}
    amount = len(fixed['guard'])
    equal = {a:matched_selection(calls,values,amount) for a,values in transformed.items()}
    return fixed, equal


def run(project, data):
    model = runpy.run_path(str(SPECTRAL/'model.py'))
    histories, info = model['predictions'](project,data)
    if info != load(SPECTRAL/'training.json'):
        raise ValueError('Restored early eight-acquisition model and thresholds differ')
    ready_model = histories['short_64']
    capacity = runpy.run_path(str(CAPACITY/'study.py'))
    base, frames = capacity['capture'](project,data)
    radar, cut, n, area = frames['scoring']
    vh = runpy.run_path(str(PUBLIC/'west_short_cnn_scene/vh_reader.py'))
    previous = load(GUARD/'results.json')
    branches = {'fixed':{}, 'same_count':{}}
    wave_checks = {}
    for day in DAYS:
        frame = frames[day]
        frame['locked_cut'] = cut
        a = frame['all_sorted_candidates']
        scope = np.flatnonzero((a[:,0] >= cut-.25) & (a[:,0] < cut) & frame['before_coherence'])
        have, wave = local_waveforms(vh,radar,project,data,day,a[scope,1:])
        accepted, features = transfer(model,wave)
        keep = scope[have][accepted]
        if len(keep) != previous['support'][day]['real_64x33_full']:
            raise ValueError('The previous physical short-wave support did not reproduce')
        fixed, equal = day_routes(a[keep], ready_model,features)
        for name, output in (('fixed',fixed),('same_count',equal)):
            branches[name].setdefault('whole_310',{})[day] = keep
            for key,selection in output.items():
                branches[name].setdefault(key,{})[day] = keep[selection]
        wave_checks[day] = dict(eligible_before_wave=len(scope),real_common_64x33=len(keep),
                                preregistered_equal_quota=len(fixed['guard']))
        print(day,wave_checks[day],{key:len(ids) for key,ids in fixed.items()},flush=True)
    output = {branch:{name:GUARD_API['evaluate'](capacity,radar,frames,base,by_day,cut,n,area)
                      for name,by_day in policies.items()} for branch,policies in branches.items()}
    targets = [('fixed','whole_310','full_310'),('fixed','guard','fixed_guard'),
               ('same_count','original_score','equal_count_original_scores')]
    for branch, name, old in targets:
        if output[branch][name] != previous['arms'][old]:
            raise ValueError('Prior narrow guard branch aggregate did not reproduce: '+old)
    return dict(baseline=base['baseline'], branches=output, support=wave_checks,
                source_sha256={key:sha256(path.read_bytes()).hexdigest() for key,path in
                  dict(protocol=HERE/'PROTOCOL_ZH.md',old_guard=GUARD/'results.json',early_fitting=SPECTRAL/'training.json').items()},
                restored_early_models=info['models']['short_64'], fitting_updates_on_late_acquisitions=0,
                formal_confirmation_scored=False, historical_only=True, novel_image_or_waveform_download_bytes=0,
                prior_public_coherence_response_bytes=base['coherence_public_bytes'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('data',type=Path)
    args=parser.parse_args()
    result=run(args.project.resolve(),args.data.resolve())
    (HERE/'results.json').write_bytes((json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
