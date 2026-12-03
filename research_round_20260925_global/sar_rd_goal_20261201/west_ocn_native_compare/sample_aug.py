"""Read the official August ocean product at fixed candidate positions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"west_repeat_pass_coherence"))
sys.path.insert(0,str(HERE.parent))
from west_ocn_radial_background.audit_rvl import center_xy, ORIGINAL_HIGH, PRODUCTS, read_calls, sample_products

DAY="20200824"


def get(data,project):
    calls,zone,origin=read_calls(data,project,DAY,"full")
    selected=calls[calls[:,0]>=ORIGINAL_HIGH]
    locations=center_xy(selected,origin)
    records,receipt=sample_products(PRODUCTS[DAY],zone,{"full":locations})
    return selected,locations,records["full"],receipt


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--scratch",type=Path,required=True)
    arg=cli.parse_args()
    selected,locations,record,receipt=get(arg.data,arg.project)
    record["receipt"]=np.array(json.dumps(receipt))
    record["candidate_digest"]=np.array(sha256(selected.tobytes()).hexdigest())
    with arg.scratch.open("xb") as target:
        np.savez_compressed(target,**record)
    print("August anonymous native ocean fields measured",record["ready"].sum(0).tolist(),flush=True)


if __name__=="__main__":
    main()
