"""Supplement the same known-role pairs with both unchanged continuous controls."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location('parity_primary_source', HERE / 'study.py')
parity = module_from_spec(spec)
spec.loader.exec_module(parity)
prior = parity.prior
original_pairing = prior.paired_check
ARM_METRICS = ("parity_image", "positive_quarter", "negative_quarter")


def paired(frames, cut):
    baseline = original_pairing(frames, cut)
    unfolded = {}
    for day, (graph, calls, readings) in frames.items():
        marks = graph.mark(calls)
        measured = np.isfinite(readings).all(axis=1)
        scores = calls[:,0]
        pos = [a[3] for a in marks if a[0]>=cut and a[1]=="tp" and measured[a[3]]]
        neg = [a[3] for a in marks if a[0]>=cut and a[1]=="explicit_nonship" and measured[a[3]]]
        gaps = abs(scores[pos,None]-scores[None,neg])
        ia, ib = linear_sum_assignment(np.where(gaps<=.15,gaps,1000.))
        pairs = [(pos[i],neg[j]) for i,j in zip(ia,ib,strict=True) if gaps[i,j]<=.15]
        pair_diffs = np.asarray([readings[j,6:9]-readings[i,6:9] for i,j in pairs]).reshape(-1,3)
        true = pair_diffs[:,0]
        assert len(true) == baseline[day]["pairs"]
        assert (true > 0).sum() == baseline[day]["nonship_higher_true_phase"]
        views = {name: pair_diffs[:,i] for i,name in enumerate(ARM_METRICS)}
        views["parity_minus_positive"] = true-pair_diffs[:,1]
        views["parity_minus_negative"] = true-pair_diffs[:,2]
        views["parity_minus_two_control_mean"] = true-pair_diffs[:,1:].mean(axis=1)
        unfolded[day] = dict(pairs=len(pairs), deltas={
            name: dict(positive=int(np.count_nonzero(v>0)), negative=int(np.count_nonzero(v<0)),
                       tied=int(np.count_nonzero(v==0)), median=float(np.median(v)) if len(v) else None)
            for name,v in views.items()
        })
    return baseline, unfolded


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    target = HERE/"paired_controls.json"
    if target.exists() != args.verify:
        raise FileExistsError("Preserve the first paired-control diagnostic")
    captured = {}

    def recover(frames, cut):
        baseline, summary = paired(frames, cut)
        captured.update(summary)
        return baseline

    with TemporaryDirectory(prefix="pair_control_",dir=HERE) as work:
        temporary = Path(work)
        with patch.multiple(prior, HERE=HERE, BANDS=parity.GUARDS, COLUMNS=parity.COLUMNS,
                            ARMS=parity.ARMS, check=parity.check, physical=parity.physical,
                            paired_check=recover):
            prior.run(args.project,args.data,temporary)
        primary = {}
        for name in ("lock.json","results.json"):
            if (temporary/name).read_bytes() != (HERE/name).read_bytes():
                raise ValueError(f"Supplement altered the original {name}")
            primary[name] = prior.digest(HERE/name)

        report = temporary/target.name
        prior.write(report,dict(protocol_sha256=prior.digest(HERE/"PAIRED_CONTROL_PROTOCOL_ZH.md"),
                                unchanged_primary=primary, paired_day_controls=captured,
                                formal_confirmation_scored=False))
        if args.verify:
            if report.read_bytes() != target.read_bytes():
                raise ValueError("Supplementary paired controls changed")
            prior.write(HERE/"paired_controls_verification.json",
                        dict(byte_exact_paired_controls_sha256=prior.digest(target)))
        else:
            report.replace(target)


if __name__ == "__main__":
    main()
