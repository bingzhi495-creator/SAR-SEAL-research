"""Test joint structure of a real short-aperture VH spectrum."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
REFERENCE = runpy.run_path(str(PUBLIC / "west_coherence_teacher_rd" / "distill.py"))
SHORT = REFERENCE["SHORT"]
DATES = SHORT.DATES
ARMS = ("original", "marginal", "joint", "equal_marginal_control")
REFERENCE["choose"].__globals__["ARMS"] = ARMS


def homogenize_opposite_blocks(x):
    blocks = x[:, :, :16].reshape(len(x), 2, 8, 2, 8)
    frequencies = blocks.sum(axis=3, keepdims=True)
    ranges = blocks.sum(axis=1, keepdims=True)
    total = frequencies.sum(axis=1, keepdims=True)
    blocks[:] = frequencies * ranges / total


def randomized_blocks(x):
    first = x.copy()
    homogenize_opposite_blocks(first)
    rolled = np.roll(first, (1, 1), axis=(1, 2))
    homogenize_opposite_blocks(rolled)
    return np.roll(rolled, (-1, -1), axis=(1, 2))


def distribution(power):
    p = power / power.sum(axis=(1, 2), keepdims=True)
    return p, p.sum(axis=2, keepdims=True), p.sum(axis=1, keepdims=True)


def information(power):
    p, f, r = distribution(power)
    return xlogy(p, p / (f * r)).sum(axis=(1, 2))


def summary(samples):
    assert samples.shape[1:] == (64, 17)
    power = abs(np.fft.fft(samples * np.hanning(64)[None, :, None], axis=1)) ** 2
    mean = power.mean(axis=(1, 2), keepdims=True)
    power = np.clip(power / mean, 10. ** -2.4, 10. ** 2.4)
    power = power.reshape(len(power), 16, 4, 17).sum(axis=2)
    _, f, r = distribution(power)
    return np.column_stack((
        -xlogy(f, f).sum(axis=(1, 2)) / np.log(16),
        -xlogy(r, r).sum(axis=(1, 2)) / np.log(17),
        information(power),
        information(randomized_blocks(power)),
    ))


def design(calls, signal, arm):
    if arm == "marginal":
        j = np.zeros(len(calls))
    else:
        j = signal[:, ("joint", "equal_marginal_control").index(arm)+2]
    return np.column_stack((calls[:, 0], signal[:, :2], j))


def fit(r, project, data):
    day = DATES[1]
    bank = r.engine.open_bank(data, project, day, "train")
    cal = r.engine.original(data, day, "full")
    assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
    selected, classes, _ = r.engine.labelled(data, project, day, bank.calls)
    known = classes > 0
    y = (classes[known] == 2).astype(int)
    calls = bank.calls[selected[known]]
    sig = SHORT.instrument(r, project, data, day, calls[:, 1:].astype(int))[:, 0]
    ready = np.isfinite(sig).all(axis=1)
    y, calls, sig = y[ready], calls[ready], sig[ready]
    heads, record = {}, {}
    for arm in ARMS[1:]:
        x = design(calls, sig, arm)
        mu, sd = x.mean(axis=0), np.maximum(x.std(axis=0), .005)
        params, steps = REFERENCE["fitted_model"]((x-mu)/sd, y, y)
        heads[arm] = params, mu, sd
        record[arm] = {"iterations": steps, "coefficient_sha256": sha256(params.astype("<f8").tobytes()).hexdigest()}
    return heads, {"ships": int(y.sum()), "explicit_nonship": int((y==0).sum()), "models": record}


def readouts(frames, heads):
    out={}
    for day, (_, calls, sig) in frames.items():
        ok = np.isfinite(sig).all(axis=1)
        out[day]={}
        for arm,(params,mu,sd) in heads.items():
            f = np.zeros(len(calls))
            f[ok] = np.tanh((design(calls[ok],sig[ok],arm)-mu)/sd @ params[1:] + params[0])
            out[day][arm]=f
    return out


def run(project, data, output):
    sys.path[:0]=[str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    # Restrict the existing geometry reader to the single prespecified aperture.
    namespace = SHORT.instrument.__globals__
    namespace["LAYOUTS"] = ((64,17),)
    namespace["aperture_features"] = summary

    def stage(day, scopes):
        return {s:(g,c,z[:,0]) for s,(g,c,z) in SHORT.prepare(r,cfar,project,data,day,scopes).items()}

    heads, fit_receipt = fit(r, project, data)
    early={d:stage(d,("full",))["full"] for d in DATES[:2]}
    policy=REFERENCE["choose"](r,cfar,early,readouts(early,heads))
    r.engine.save(output/"lock.json",dict(protocol_sha256=SHORT.digest(HERE/"PROTOCOL_ZH.md"),
                    training=fit_receipt, rules=policy, late_read_before_freeze=False, formal_confirmation_scored=False))
    print("Locked early-only. Training", fit_receipt["ships"], fit_receipt["explicit_nonship"], flush=True)
    late={d:stage(d,tuple(r.engine.SCOPES)) for d in DATES[2:]}
    scores={}
    for scope,(area,ship) in r.engine.SCOPES.items():
        frames={d:f[scope] for d,f in late.items()}
        scores[scope]=REFERENCE["report"](r,cfar,data,scope,frames,readouts(frames,heads),policy,ship,area)
    assert (scores["full"]["methods"]["original"]["high"]["frozen"]["tp"],
            scores["full"]["methods"]["original"]["high"]["frozen"]["fp"]) == (136,631)
    short=scores["full"]["known_at_original_high"]["short_only"]
    assert (short["ship"],short["nonship"]) == (21,15)
    r.engine.save(output/"results.json",dict(lock_sha256=SHORT.digest(output/"lock.json"),scopes=scores,
                                             formal_confirmation_scored=False))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="short_rd_shape_verify_") as tmp:
            output=Path(tmp)
            run(a.project,a.data,output)
            filenames=("lock.json","results.json")
            assert all((HERE/f).read_bytes()==(output/f).read_bytes() for f in filenames)
        (HERE/"verification.json").write_text(json.dumps(
            dict(byte_exact={f:SHORT.digest(HERE/f) for f in filenames},formal_confirmation_scored=False),
            indent=2)+"\n",encoding="utf-8")
    else:
        assert not (HERE/"lock.json").exists()
        run(a.project,a.data,HERE)

