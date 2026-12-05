"""Test a mixed-axis complex phase readout that cancels separable phase."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_matched_waveform_heads", PUBLIC/"west_rd_dpss_residual_transfer"/"study.py")
shared = module_from_spec(spec)
spec.loader.exec_module(shared)
run_matched = shared.run
ARMS = ("common_hann", "swapped_range_edges_in_window", "matched_score_donor", "actual_mixed_phase")
CENTRAL_EDGES = np.arange(5,11)
GUARD_EDGES = np.r_[0:4,12:16]
GROUPS = (CENTRAL_EDGES, GUARD_EDGES)
LAGS = (1, 2)
HALF = 32
RANGE = 17


def unit(samples):
    amplitude = abs(samples)
    return np.divide(samples, amplitude, out=np.zeros_like(samples), where=amplitude>0.)


def signed_means(half, lag):
    earlier, later = half[:,:, :-lag,:], half[:,:, lag:,:]
    along_range_earlier = earlier[...,1:]*earlier[...,:-1].conj()
    along_range_later = later[...,1:]*later[...,:-1].conj()
    rectangles = along_range_later*along_range_earlier.conj()
    signed_sum = rectangles.imag.sum(axis=2)
    valid = np.count_nonzero(rectangles, axis=2)
    return np.divide(signed_sum, valid, out=np.zeros_like(signed_sum), where=valid>0)


def phase_transfer(window):
    x = unit(np.asarray(window,dtype=np.complex128)).reshape(-1,2,HALF,RANGE)
    proper, permuted = [], []
    for lag in LAGS:
        signed = signed_means(x,lag)
        for edge in GROUPS:
            train, held = signed[:,0,edge], signed[:,1,edge]
            proper.append((train*held).mean(axis=1))
            permuted.append((train*np.roll(held,len(edge)//2,axis=1)).mean(axis=1))
    return np.column_stack(proper),np.column_stack(permuted)


def measure(window):
    x = np.asarray(window,dtype=np.complex128)
    common = shared.periodogram(x,shared.HANN)
    anchor = np.argmax(common[:,:,shared.CORE].sum(axis=2),axis=1)
    base = shared.features(common,anchor)
    paired, control = phase_transfer(x)
    output = np.column_stack((base,control,paired,paired))
    if not np.isfinite(output).all() or np.any(np.abs(output[:,4:])>1.+1e-12):
        raise ValueError("Unexpected non-finite or out-of-bounds phase")
    return output


def design(data, arm):
    common = data[:,:-12]
    if arm == "common_hann":
        add = np.zeros((len(data),4),dtype=data.dtype)
    elif arm == "swapped_range_edges_in_window":
        add = data[:,-12:-8]
    elif arm == "matched_score_donor":
        add = data[:,-4:]
    elif arm == "actual_mixed_phase":
        add = data[:,-8:-4]
    else:
        raise ValueError(arm)
    return np.column_stack((common,add))


def check():
    t = np.arange(64)
    r = np.arange(RANGE)
    separable = np.exp(1j*(.024*t[:,None]**2 + .17*r[None,:]**2))[None]
    q, n = phase_transfer(separable)
    np.testing.assert_allclose(q,0.,atol=1e-14)
    np.testing.assert_allclose(n,0.,atol=1e-14)
    edge_phase = np.zeros(RANGE-1)
    for group in GROUPS:
        first,second = np.split(group,2)
        edge_phase[first] = .24
        edge_phase[second] = -.24
    f = np.r_[0,np.cumsum(edge_phase)]
    mixed = np.exp(1j*t[:,None]*f[None,:])[None]
    actual, shuffled = phase_transfer(mixed)
    expected = np.repeat(np.sin(np.array(LAGS)*.24)**2,2)
    np.testing.assert_allclose(actual[0],expected,atol=1e-14)
    np.testing.assert_allclose(shuffled[0],-expected,atol=1e-14)
    with_nuisance = mixed*separable*(.5+abs(np.sin(t[:,None]+.13*r))[None])
    for changed in (with_nuisance,np.roll(mixed,32,axis=1)):
        u,v=phase_transfer(changed)
        np.testing.assert_allclose(u,actual,atol=1e-14)
        np.testing.assert_allclose(v,shuffled,atol=1e-14)
    silent = phase_transfer(np.zeros_like(mixed))
    np.testing.assert_array_equal(silent,np.zeros((2,1,4)))
    values = np.arange(80,dtype=float).reshape(5,16)
    exchanged, receipt = shared.swap(values,np.array([.015,.066,.17,.21,.35]))
    assert receipt["usable"] == receipt["changed"] == 4
    np.testing.assert_array_equal(np.sort(exchanged[:4,-4:],axis=0),np.sort(values[:4,-4:],axis=0))
    assert not np.isfinite(exchanged[-1]).any()


def run(project,data,output):
    with patch.multiple(shared, ARMS=ARMS, measure=measure, design=design, check_measurement=check):
        run_matched(project,data,output)
    result = output/"results.json"
    payload = shared.shared.json.loads(result.read_bytes())
    payload["rectangle_phase"] = dict(separable_phase_invariant=True, non_power_weighted=True,
                                      central_edges=CENTRAL_EDGES.tolist(), guard_edges=GUARD_EDGES.tolist(),
                                      pulse_lags=LAGS, half_timing=HALF, raw_range_bins=RANGE)
    shared.shared.write(result,payload)


if __name__ == "__main__":
    with patch.multiple(shared.shared,HERE=HERE,run=run):
        shared.shared.main()
