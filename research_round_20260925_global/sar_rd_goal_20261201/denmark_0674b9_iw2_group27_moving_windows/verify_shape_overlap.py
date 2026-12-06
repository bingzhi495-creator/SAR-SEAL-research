"""Replay immutable outputs and release only the paired pass-count intersection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def main(archive,ocean):
    main_module=runpy.run_path(str(HERE/"study.py"))
    original=runpy.run_path
    both=[]

    def checked_module(path,*a,**k):
        value=original(path,*a,**k)
        if Path(path).parent==main_module["DEN"]:
            score=value["comparisons"]

            def paired(*a0,**k0):
                t=score(*a0,**k0)
                both.append(tuple(t[shape]["joint_pass"] for shape in ("local_3x3","range_9")))
                return t

            value["comparisons"]=paired
        return value

    with patch.object(runpy,"run_path",checked_module):
        main_module["run"](archive,ocean)
    prior=(HERE/"audit.json").read_bytes()
    old=json.loads(prior)["actual_target_reads"]
    count_3x3=sum(a for a,b in both)
    count_range=sum(b for a,b in both)
    if len(both)!=old["local_3x3"]["valid"] or (
            (count_3x3,count_range)!=(old["local_3x3"]["joint_pass"],old["range_9"]["joint_pass"])):
        raise ValueError("Equal prior per-arm results did not reproduce")
    receipt=dict(original_audit_sha256=sha256(prior).hexdigest(),valid_reference_count=len(both),
        both_pass_count=sum(a and b for a,b in both),exact_scale_summary_reproduced=True,identity_or_scores_persisted=False)
    main_module["put"]("verify_overlap.json",receipt)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_verified_archive",type=Path)
    parser.add_argument("ordinary_exact_chart",type=Path)
    a=parser.parse_args()
    main(a.ordinary_verified_archive,a.ordinary_exact_chart)
