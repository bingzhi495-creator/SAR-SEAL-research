"""Check fixed same-crop orientation against displaced crop identities and 180-degree rotation."""
import json
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.ndimage import uniform_filter

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent


def feature(p):
    amp=np.load(p,allow_pickle=False)
    assert amp.shape==(512,512) and np.isfinite(amp).all() and np.all(amp>=0)
    energy=uniform_filter(amp.astype("float32")**2,9)[4::8,4::8]
    # The centered crop and subsampling match the published local energy comparison.
    y=np.log(np.maximum(energy,max(float(np.median(energy))*1e-5,1e-12)))[3:-3,3:-3]
    if y.std()<=1e-5:
        return None
    y=y.astype("float64")
    y-=y.mean()
    return y/np.linalg.norm(y)


def describe(vals):
    a=np.array(vals)
    return dict(n=len(a),median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75)))


def run():
    out={}
    for date in ("20200706","20200719"):
        evidence=ROOT/"third_development_footprint/additional"/date/"private"
        roster=json.loads((evidence/"selection.json").read_text())
        ids=sorted(roster["chart_ids"],key=int)
        signal=ROOT/"third_development_signal/additional"/date/"private"
        focused,rd,groups={},{},defaultdict(list)
        for k in ids:
            meta=ET.parse(signal/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot()
            assert meta.findtext("SARData/SARProduct")==roster["product"]
            swath=meta.findtext(".//SLCSwath")
            assert swath in ("1","2","3")
            focused[k]=feature(OUT/"private"/date/"slc"/(k+".npy"))
            rd[k]=feature(signal/"images"/(k+".npy"))
            if focused[k] is not None and rd[k] is not None:
                groups[swath].append(k)
        correct,permuted,rotated=[],[],[]
        for group in groups.values():
            assert len(group)>1
            # A half-group cyclic shift avoids matching a crop with itself.
            for n,k in enumerate(group):
                q=group[(n+len(group)//2)%len(group)]
                correct.append(float(np.sum(rd[k]*focused[k])))
                permuted.append(float(np.sum(rd[k]*focused[q])))
                rotated.append(float(np.sum(rd[k]*focused[k][::-1,::-1])))
        out[date]=dict(registered=len(ids),valid_same_pairs=len(correct),constant_either=len(ids)-len(correct),
            aligned=describe(correct),same_swath_cyclic_shift=describe(permuted),
            rotate_descriptor_180=describe(rotated),aligned_higher_than_shuffled=int(np.sum(np.greater(correct,permuted))))
    (OUT/"registration.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out))


if __name__=="__main__":
    run()
