"""Compare all continuous delay checks on the same already reported role pairs."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("cross_band_diagnostic", HERE/"study.py")
delay = module_from_spec(spec)
spec.loader.exec_module(delay)
base = delay.base
original = base.paired_check
MEASURES = ("actual", "zero", "reversed", "wrong_doppler")


def summarize(frames, cut):
    earlier = original(frames,cut)
    report = {}
    for day,(graph,calls,x) in frames.items():
        rank = graph.mark(calls)
        support = np.isfinite(x).all(axis=1)
        score = calls[:,0]
        p = np.array([r[3] for r in rank if r[0]>=cut and r[1]=="tp" and support[r[3]]],dtype=int)
        n = np.array([r[3] for r in rank if r[0]>=cut and r[1]=="explicit_nonship" and support[r[3]]],dtype=int)
        delta = abs(score[p,None]-score[None,n])
        i,j = base.linear_sum_assignment(np.where(delta<=.15,delta,1000.))
        good = delta[i,j]<=.15
        d = x[p[i[good]],6:] - x[n[j[good]],6:]
        assert len(d) == earlier[day]["pairs"]
        assert (d[:,0] > 0).sum() == earlier[day]["ship_higher_true_phase"]
        columns = {key:d[:,k] for k,key in enumerate(MEASURES)}
        columns.update({f"actual_minus_{key}": d[:,0]-d[:,k] for k,key in enumerate(MEASURES) if k})
        columns["actual_minus_mean_controls"] = d[:,0]-d[:,1:].mean(axis=1)
        report[day] = dict(pairs=len(d), ship_minus_nonship={
            key:dict(positive=int((value>0).sum()),negative=int((value<0).sum()),tied=int((value==0).sum()),
                     median=float(np.median(value)) if len(value) else None)
            for key,value in columns.items()})
    return earlier,report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    a = cli.parse_args()
    result = HERE/"paired_controls.json"
    if result.exists() != a.verify:
        raise FileExistsError("Preserve the original paired check.")
    diagnostic = {}

    def tap(frames, cut):
        earlier, summary = summarize(frames,cut)
        diagnostic.update(summary)
        return earlier

    with TemporaryDirectory(prefix="delay_control_",dir=HERE) as work:
        scratch = Path(work)
        with patch.object(base,"paired_check",tap):
            delay.run(a.project,a.data,scratch)
        hashes = {}
        for name in ("lock.json","results.json"):
            if (scratch/name).read_bytes() != (HERE/name).read_bytes():
                raise ValueError(f"Primary study changed in {name}")
            hashes[name] = base.digest(HERE/name)
        temp = scratch/result.name
        base.write(temp,dict(unchanged_primary=hashes, controls=diagnostic,
                            protocol_sha256=base.digest(HERE/"PAIRED_CONTROL_PROTOCOL_ZH.md"),
                            late_development_diagnostic=True,formal_confirmation_scored=False))
        if a.verify:
            if temp.read_bytes() != result.read_bytes():
                raise ValueError("Supplementary pair replay changed")
            base.write(HERE/"paired_controls_verification.json",dict(byte_exact_sha256=base.digest(result)))
        else:
            temp.replace(result)


if __name__ == "__main__":
    main()
