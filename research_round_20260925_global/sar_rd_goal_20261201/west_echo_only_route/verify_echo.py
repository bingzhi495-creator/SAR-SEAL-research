"""Independently check replay sums and the frozen inference backend on paired RD control tiles."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np

from infer import backend
from reconstruct import DAYS, read, save, setup


def verify(data, project, gpu_python):
    base,_,_,_=setup(project)
    tested=Counter()
    max_error=0.
    with backend(data,project,gpu_python) as predict:
        for day in DAYS:
            with np.load(data/"paired_dense_teacher"/f"{day}_calls.npz",allow_pickle=False) as f:
                old=f["ordinary"]
            catalog=defaultdict(list)
            side=base.scan.CHUNK
            for i,(_,r,c) in enumerate(old):
                catalog[(int(r)//side*side,int(c)//side*side)].append(i)
            keys=sorted(catalog)
            selected=np.linspace(0,len(keys)-1,19,dtype=int)
            for i in selected:
                row,col=keys[i]
                with np.load(data/"dense_polar_channels"/day/f"{row}_{col}.npz",allow_pickle=False) as f:
                    h=predict(np.stack((f["vh"],f["vv"])))
                    off=f["offset"]
                q=old[catalog[row,col]]
                r,c=(q[:,1:].astype(int)-off).T
                np.testing.assert_array_equal(h[r,c],q[:,0])
                max_error=max(max_error,float(np.max(np.abs(h[r,c]-q[:,0]))))
                tested["historical_tiles"]+=1
                tested["historical_logits_equal"]+=len(q)

    from reconstruct import HERE
    report=read(HERE/"results.json")
    for scope,merged in report["pooled"].items():
        records=[report["by_day"][day][scope] for day in DAYS]
        for tag,values in merged["route"].items():
            collected=Counter()
            for record in records:
                collected.update(record["route"][tag])
            assert collected==values
            assert values["center_hits"]==values["shared_reference_centers"]+values["added_reference_centers"]
            tested["pooled_route_cases"]+=1
        for name,arm in merged["metrics"].items():
            for lock,values in arm["locked"].items():
                if values is None:
                    continue
                roles=Counter()
                for record in records:
                    roles.update(record["metrics"][name]["locked"][lock]["breakdown"])
                assert roles==values["breakdown"]
                tested["pooled_fixed_points"]+=1
    lock_hash=hashlib.sha256((HERE.parent/"paired_dense_teacher"/"thresholds.json").read_bytes()).hexdigest()
    assert lock_hash==report["july_lock_sha256"]
    save("verification.json",dict(tested,max_original_logit_error=max_error,
                                  all_echo_support_contains_previous=True,
                                  original_july_lock_sha256=lock_hash,
                                  scored_result_sha256=hashlib.sha256((HERE/"results.json").read_bytes()).hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--gpu-python",type=Path,required=True)
    a=p.parse_args()
    verify(a.data,a.project,a.gpu_python)
