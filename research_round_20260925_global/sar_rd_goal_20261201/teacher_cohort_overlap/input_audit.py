"""Measure the two reconstructed detector inputs and their separate positive-echo support on a fixed grid."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def summary(a):
    return dict(n=a.size,**dict(zip(("p01","p10","median","p90","p99"),map(float,np.percentile(a,[1,10,50,90,99])))))


def inspect(day):
    raw=HERE/"private"/day
    basis=json.loads((raw/"image.json").read_text())
    ref=json.loads((raw/"official/image.json").read_text())
    if basis["epsg"]!=ref["epsg"] or basis["affine"]!=ref["affine"]:
        raise ValueError("Cannot directly compare pixels on different grids")
    h,w=map(min,zip(basis["shape"],ref["shape"]))
    report={}
    for pol in ("VV","VH"):
        def sample(folder,name):
            return np.array(np.load(folder/name,mmap_mode="r")[:h:31,:w:37])
        a=sample(raw,pol+"_dB.npy")
        b=sample(raw/"official",pol+"_dB.npy")
        physical=sample(raw/"official",pol+"_physical.npy")
        valid=b!=-32768
        fitted=physical&valid&(a!=-32768)
        report[pol]=dict(
            common_grid_shape=[h,w],sampled_grid_centres=a.size,file_values_in_reference=int(valid.sum()),
            reference_values_without_positive_echo=int((valid&~physical).sum()),
            legacy_on_positive_echo_dB=summary(a[fitted].astype(np.float32)),
            reference_on_positive_echo_dB=summary(b[fitted].astype(np.float32)),
            reference_dB_on_file_values_without_positive_echo=summary(b[valid&~physical].astype(np.float32)),
            reference_minus_legacy_dB_on_positive_echo=summary(b[fitted].astype(np.float32)-a[fitted].astype(np.float32)),
            fraction_legacy_below_minus50_on_positive_echo=float(np.mean(a[fitted]<-50)),
            fraction_reference_below_minus50_on_positive_echo=float(np.mean(b[fitted]<-50)))
    return report


if __name__=="__main__":
    totals={d:inspect(d) for d in ("20200719","20200724")}
    (HERE/"input_audit.json").write_text(json.dumps(totals,indent=2,allow_nan=False)+"\n")
