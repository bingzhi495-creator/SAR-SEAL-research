"""Apply the same exhaustive tied-threshold check to the expanded public experiments."""
import argparse
import json
from pathlib import Path
import numpy as np
from envelope import HERE, LATE, envelope


def main(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        day,y=z["day"],z["y"].astype(int)
    take=np.isin(day,LATE)
    assert len(y)==531 and take.sum()==154 and y[take].sum()==102
    sources=json.loads((HERE/"extended_sources.json").read_bytes())
    out={}
    for source,fields in sources.items():
        with np.load(data/source) as z:
            for key in fields:
                vals=z[key]
                assert vals.shape==y.shape
                out[source+":"+key]=envelope(y[take],vals[take])
    (HERE/"extended_results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
