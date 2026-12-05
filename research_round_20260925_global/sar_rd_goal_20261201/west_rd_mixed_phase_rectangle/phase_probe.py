"""Measure phase-only matched role differences without training or altering a score."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("rectangle_transfer_experiment",HERE/"study.py")
phase = module_from_spec(spec)
spec.loader.exec_module(phase)
native = phase.shared.shared
EARLY = ("20200719","20200724")
LATE = ("20200824","20200910")
FILES = ("phase_probe_lock.json","phase_probe.json")
METRICS = ("center_actual","guard_actual","center_sham","guard_sham","center_actual_minus_sham",
           "guard_actual_minus_sham")


def phase_values(window):
    actual, wrong = phase.phase_transfer(window)
    center = (0,2)
    guard = (1,3)
    arrays = [v[:,g].mean(axis=1) for v in (actual,wrong) for g in (center,guard)]
    return np.column_stack((*arrays, arrays[0]-arrays[2], arrays[1]-arrays[3]))


def matched(scores, data, roles):
    good = np.isfinite(data).all(axis=1)
    a = np.flatnonzero(good & (roles == "tp"))
    b = np.flatnonzero(good & (roles == "explicit_nonship"))
    delta = abs(scores[a,None]-scores[None,b])
    i,j = linear_sum_assignment(np.where(delta <= .15, delta, 1000.))
    use = delta[i,j] <= .15
    difference = data[a[i[use]]] - data[b[j[use]]]
    return dict(measured=int(good.sum()), known_ships_measured=len(a), explicit_nonships_measured=len(b),
                pairs=len(difference), readings={
                    key: dict(median=float(np.median(y)) if len(y) else None,
                              positive=int((y>0).sum()),negative=int((y<0).sum()),tied=int((y==0).sum()))
                    for key,y in zip(METRICS,difference.T,strict=True)
                })


def run(project,data,out):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/name) for name in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    raw_cut = r.CUT

    def measure(days):
        mapped = {}
        for day in days:
            calls = r.engine.original(data,day,"full")
            mask = calls[:,0]>=raw_cut
            with patch.multiple(native, NEW_FEATURES=len(METRICS),measure=phase_values):
                values = native.read_observations(r,project,data,day,calls[mask])
            graph,_,_ = cfar.attach(r,data,project,day,"full",(calls,calls,None),day in EARLY)
            marked = graph.mark(calls)
            lookup = {row[3]:row[1] for row in marked}
            roles = np.asarray([lookup[k] for k in np.flatnonzero(mask)])
            mapped[day] = dict(original_high=int(mask.sum()),**matched(calls[mask,0],values,roles))
            print(day,mapped[day],flush=True)
        return mapped

    early = measure(EARLY)
    lock = out/FILES[0]
    native.write(lock,dict(protocol_sha256=native.sha256((HERE/"PHASE_PROBE_PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                           frozen_score=raw_cut, early=early, maximum_original_score_difference=.15,
                           formal_confirmation_scored=False))
    late = measure(LATE)
    native.write(out/FILES[1],dict(late=late,lock_sha256=native.sha256(lock.read_bytes()).hexdigest(),
                                    formal_confirmation_scored=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    if any((HERE/name).exists() != a.verify for name in FILES):
        raise FileExistsError("Preserve initial phase-only probe results")
    with TemporaryDirectory(prefix="phase_role_",dir=HERE) as work:
        temp=Path(work)
        run(a.project,a.data,temp)
        if a.verify:
            digests={}
            for name in FILES:
                content=(temp/name).read_bytes()
                if content!=(HERE/name).read_bytes():
                    raise ValueError(f"Independent role probe changed: {name}")
                digests[name]=native.sha256(content).hexdigest()
            native.write(HERE/"phase_probe_verification.json",dict(byte_exact=digests))
        else:
            for name in FILES:
                (temp/name).replace(HERE/name)


if __name__ == "__main__":
    main()
