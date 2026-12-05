"""Test whether side-specific same-frequency RD clutter persists on held pulses."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("directional_frequency_replay",
                              HERE.parent/"west_rd_far_range_carrier_probe/study.py")
replay = module_from_spec(spec)
spec.loader.exec_module(replay)

NAMES = ("same_frequency_selected", "opposite_side", "wrong_frequency_selected",
         "symmetric_background")
COLUMNS = np.r_[np.arange(-1,2), np.arange(-16,-5), np.arange(6,17)]
BANDS = (slice(3,14), slice(14,25))
WRONG = 32
MIN_SIDE = np.log(1.25)
MAX_CENTER = 3.
measure_raw = replay.measure


def physical(values):
    """Return four gates, selection/persistence evidence and four continuous risks."""
    halves = values.reshape(-1,2,replay.HALF,len(COLUMNS))
    spectrum = np.abs(np.fft.fft(halves*replay.HANN[None,None,:,None],
                                 n=replay.FFT,axis=2))**2
    peak = spectrum[...,:3].sum(axis=3).argmax(axis=2)
    smoothed = (spectrum+np.roll(spectrum,1,axis=2)+np.roll(spectrum,-1,axis=2))/3
    center = smoothed[...,:3].mean(axis=3)
    guard = np.stack([np.quantile(smoothed[...,band],.75,axis=3) for band in BANDS],axis=3)
    log_guard = np.log(np.maximum(guard,1e-300))
    log_center = np.log(np.maximum(center,1e-300))
    row = np.arange(len(values))
    asymmetry, persistence, risk = [], [], []
    for learn, held in ((0,1),(1,0)):
        freq = peak[:,learn]
        train_guard = log_guard[row,learn,freq]
        side_gap = train_guard[:,1]-train_guard[:,0]
        side = (side_gap>0).astype(int)
        same = log_guard[row,held,freq,side]
        opposite = log_guard[row,held,freq,1-side]
        wrong = log_guard[row,held,(freq+WRONG)%replay.FFT,side]
        symmetric = np.log(np.maximum(guard[row,held,freq].mean(axis=1),1e-300))
        kept_center = log_center[row,held,freq]
        asymmetry.append(abs(side_gap))
        persistence.append(same-opposite)
        risk.append(np.column_stack((same,opposite,wrong,symmetric))-kept_center[:,None])
    asymmetry = np.minimum(*asymmetry)
    persistence = np.minimum(*persistence)
    risk = np.minimum(*risk)
    gates = (asymmetry[:,None]>=MIN_SIDE) & (risk>=-np.log(MAX_CENTER))
    return np.column_stack((gates,asymmetry,persistence,risk))


def check():
    tone = np.exp(2j*np.pi*np.arange(replay.SAMPLES)*16/replay.FFT)
    values = np.broadcast_to(tone[None,:,None],(1,replay.SAMPLES,len(COLUMNS))).copy()
    values[...,:3] *= 2.25
    values[...,BANDS[1]] *= 2
    expected = physical(values)
    np.testing.assert_array_equal(expected[0,:4],[1,0,0,1])
    assert expected[0,5]>0
    reversed_ranges = np.concatenate((values[...,:3],values[...,BANDS[1]],
                                       values[...,BANDS[0]]),axis=2)
    reversed_pulses = np.roll(values,replay.HALF,axis=1)
    for equivalent in (reversed_ranges,reversed_pulses,2*values):
        np.testing.assert_allclose(physical(equivalent),expected,atol=1e-10)
    changed_side = values.copy()
    changed_side[:,replay.HALF:,BANDS[0]] *= 2
    changed_side[:,replay.HALF:,BANDS[1]] /= 2
    actual = physical(changed_side)
    np.testing.assert_array_equal(actual[0,:4],[0,1,0,1])
    assert actual[0,5]<0
    flat = values.copy()
    flat[...,BANDS[1]] /= 2
    np.testing.assert_array_equal(physical(flat)[0,:4],[0,0,0,0])


def assess_side(values, eligible):
    asymmetric = eligible & (values[:,4]>=MIN_SIDE)
    return dict(asymmetric=int(asymmetric.sum()),
                both_held_same_side=int((asymmetric & (values[:,5]>0)).sum()),
                one_or_more_held_ties=int((asymmetric & (values[:,5]==0)).sum()))


def measure(r, project, data, day, calls, cut, scope):
    values, details = measure_raw(r,project,data,day,calls,cut,scope)
    ready = np.isfinite(values).all(axis=1)
    details["side_repeat"] = dict(all_measured=assess_side(values,ready),
                                  original_high=assess_side(values,ready & (calls[:,0]>=cut)))
    print(day, "held-side reproducibility", details["side_repeat"], flush=True)
    return values,details


def paired_check(frames,cut):
    output = {}
    for day,(graph,calls,values) in frames.items():
        measured = np.isfinite(values).all(axis=1)
        scores = calls[:,0]
        rows = graph.mark(calls)
        ship = np.array([a[3] for a in rows if a[0]>=cut and a[1]=="tp" and measured[a[3]]],
                        dtype=int)
        nonship = np.array([a[3] for a in rows if a[0]>=cut and a[1]=="explicit_nonship" and measured[a[3]]],
                            dtype=int)
        gaps = abs(scores[ship,None]-scores[None,nonship])
        fits = gaps<=.15
        ii,jj = replay.linear_sum_assignment(np.where(fits,gaps,1000.))
        keep = fits[ii,jj]
        delta = values[nonship[jj[keep]],6:10]-values[ship[ii[keep]],6:10]
        comparisons = np.column_stack((delta,delta[:,:1]-delta[:,1:]))
        names = (*NAMES,*(f"same_minus_{control}" for control in NAMES[1:]))
        output[day] = dict(pairs=len(delta), directions={
            name:dict(nonship_higher=int((axis>0).sum()), ship_higher=int((axis<0).sum()),
                      median_nonship_minus_ship=float(np.median(axis)) if len(axis) else None)
            for name,axis in zip(names,comparisons.T,strict=True)
        })
    return output


if __name__ == "__main__":
    replay.HERE = HERE
    replay.ARMS = ("original",*NAMES)
    replay.COLUMNS = COLUMNS
    replay.BANDS = BANDS
    replay.physical = physical
    replay.check = check
    replay.measure = measure
    replay.paired_check = paired_check
    replay.main()
