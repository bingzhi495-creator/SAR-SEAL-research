"""Probe synchronized dual-pol phase innovations from checked ordinary lag readouts."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
mod = spec_from_file_location("ordinary_rd_replay", PUBLIC/"west_rd_far_range_carrier_probe"/"study.py")
base = module_from_spec(mod)
mod.loader.exec_module(base)

ARMS = ("original","same_pulse","wrong_plus5","wrong_minus5","per_pol_stability")
FIELDS = ("vv_db", "vh_db", "same_pulse_covariance", "plus5_covariance", "minus5_covariance", "stability",
          "minimum_residual_rms")
WIDTH = 32
MIN_RMS = .05
COVARIANCE = .35
STABILITY = .55


def ratio(num, den):
    return np.divide(num,den,out=np.zeros_like(num),where=den>0.)


def physical(sequence):
    x = sequence.astype(np.float64)
    signal = (x[..., (1,4)] + 1j*x[..., (2,5)]).reshape(-1,2,16,2)
    z = ratio(signal,abs(signal))
    carrier = z.mean(axis=2)
    centered = (z*ratio(carrier.conj(),abs(carrier))[:,:,None,:]).imag
    centered -= centered.mean(axis=2,keepdims=True)
    magnitudes = (centered**2).mean(axis=2)**.5
    min_rms = magnitudes.min(axis=(1,2))
    stability = abs(carrier).min(axis=(1,2))
    enough = min_rms >= MIN_RMS
    vv, vh = centered[...,0], centered[...,1]
    scale = np.linalg.norm(vv,axis=2)*np.linalg.norm(vh,axis=2)
    scores = [ratio((vv*np.roll(vh,k,axis=2)).sum(axis=2),scale).min(axis=1) for k in (0,5,-5)]
    tests = np.column_stack(tuple(enough & (value>=COVARIANCE) for value in scores)+
                            (enough & (stability>=STABILITY),))
    power = 10*x[..., (0,3)].mean(axis=1)
    result = np.column_stack((tests,power,*scores,stability,min_rms))
    if not np.isfinite(result).all():
        raise ValueError("Unexpected non-finite phase innovation")
    return result


def check():
    t = np.arange(WIDTH)
    profile = .35*np.sin(2*np.pi*t/16)
    sig = np.exp(1j*profile)
    x = np.zeros((1,WIDTH,6))
    x[0,:,1], x[0,:,2] = sig.real,sig.imag
    x[0,:,4], x[0,:,5] = sig.real,sig.imag
    y = physical(x)
    np.testing.assert_array_equal(y[0,:3],[1,0,0])
    np.testing.assert_allclose(y[0,6],1.,atol=1e-15)
    changed = sig*np.exp(1j*.78)*7
    x[0,:,4],x[0,:,5] = changed.real,changed.imag
    np.testing.assert_allclose(physical(x),y,atol=1e-14)
    x[0,:,4],x[0,:,5] = 1.,0.
    assert not physical(x)[0,:4].any()
    assert physical(x)[0,-1] < MIN_RMS


def read_features(r,project,data,day,calls,cut,scope):
    admitted = calls[:,0] >= cut-.5
    output = np.full((len(calls),4+len(FIELDS)),np.nan)
    metrics = dict(candidates=len(calls), requested=int(admitted.sum()), cached_common=0,
                   valid_complex_phase=0, fully_measured=0, active_variation=0, in_original_high=0,
                   scope=scope, source_reopened=False)
    if day != "20200719":
        name = r.engine.audit.ordinary(data/"west_pulse_mamba"/f"{day}_features.npz")
        with np.load(name,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["full_calls"],calls)
            old = z["full_measured"]
            cached = z["full_features"][admitted & old]
        if cached.shape != (int((admitted & old).sum()),WIDTH,6):
            raise ValueError("Existing dual-pol lag cache schema changed")
        tracks = cached[..., (1,4)] + 1j*cached[..., (2,5)]
        valid = np.isfinite(cached).all(axis=(1,2)) & (abs(tracks)>0).all(axis=(1,2))
        ids = np.flatnonzero(admitted & old)[valid]
        output[ids] = physical(cached[valid])
        metrics.update(cached_common=int((admitted & old).sum()),valid_complex_phase=len(ids),
                       old_whole_scene_supported=int(old.sum()), fully_measured=len(ids),
                       active_variation=int((output[:,-1]>=MIN_RMS).sum()),
                       in_original_high=int(np.count_nonzero(calls[ids,0]>=cut)),
                       source_sha256=base.digest(name))
    else:
        earlier = base.json.loads((PUBLIC/"west_copolar_phase_contrast/scan_20200719.json").read_bytes())
        if earlier["same_width_support"]["full"]["measured"] != 0:
            raise ValueError("Published July 19 dual-pol missingness changed")
    metrics["triggers"] = {name:int(np.count_nonzero(output[:,k]==1.)) for k,name in enumerate(ARMS[1:])}
    print(day, metrics, flush=True)
    return output,metrics


def known_comparison(frames,cut):
    result = {}
    for day,(graph,calls,values) in frames.items():
        phases = np.isfinite(values).all(axis=1)
        marks = graph.mark(calls)
        a=np.array([row[3] for row in marks if row[0]>=cut and row[1]=="tp" and phases[row[3]]],dtype=int)
        b=np.array([row[3] for row in marks if row[0]>=cut and row[1]=="explicit_nonship" and phases[row[3]]],dtype=int)
        gaps = abs(calls[a,0,None]-calls[None,b,0])
        brightness = abs(values[a,None,4:6]-values[None,b,4:6])
        ok = (gaps<=.15) & (brightness<=3.).all(axis=-1)
        costs = np.where(ok,gaps/.15 + (brightness/3.).sum(axis=-1),10000.)
        i,j=base.linear_sum_assignment(costs)
        i,j = i[ok[i,j]], j[ok[i,j]]
        difference = values[a[i],6:10]-values[b[j],6:10]
        comparisons = {name:difference[:,k] for k,name in enumerate(FIELDS[2:6])}
        comparisons["same_minus_time_controls"] = difference[:,0]-difference[:,1:3].mean(axis=1)
        result[day] = dict(pairs=len(difference),known_ships=len(a),explicit_nonships=len(b),
                           ship_minus_nonship={name:dict(median=float(np.median(v)) if len(v) else None,
                               positive=int((v>0).sum()),negative=int((v<0).sum()),ties=int((v==0).sum()))
                                          for name,v in comparisons.items()})
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    a = cli.parse_args()
    names = ("lock.json","results.json")
    if not a.verify and any((HERE/name).exists() for name in names):
        raise FileExistsError("Preserve the first innovation probe.")
    with TemporaryDirectory(prefix="phase_innovation_",dir=HERE) as work:
        tmp=Path(work)
        with patch.multiple(base,HERE=HERE,ARMS=ARMS,check=check,measure=read_features,
                            paired_check=known_comparison):
            base.run(a.project,a.data,tmp)
        path = tmp/"results.json"
        result=base.json.loads(path.read_bytes())
        result["field_order_without_flags"]=FIELDS
        base.write(path,result)
        if a.verify:
            hashes={}
            for name in names:
                if (tmp/name).read_bytes() != (HERE/name).read_bytes():
                    raise ValueError(f"Independent phase innovation result differs in {name}")
                hashes[name]=base.digest(HERE/name)
            base.write(HERE/"verification.json",dict(byte_exact=hashes,formal_confirmation_scored=False))
        else:
            for name in names:
                (tmp/name).replace(HERE/name)


if __name__ == "__main__":
    main()
