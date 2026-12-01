"""Build a paired negative control that preserves VV values throughout each 10.24 km block."""
import argparse
from pathlib import Path
import numpy as np
from grids import HERE,EARLY,LATER,get,put


def run(day,data):
    src=data/HERE.name/day
    names=get(src/"grid.json")["files"]
    dims=np.load(src/"shift20.npy",mmap_mode="r").shape
    full=np.lib.format.open_memmap(src/"far20.npy",mode="w+",dtype="f4",shape=dims)
    full[:]=np.nan
    distances=[]
    for name in names:
        with np.load(src/name) as z:
            sr,sc,h,w=z["core"];r0,c0=z["offset"]
            r,c=sr+r0,sc+c0
            core=np.s_[sr:sr+h,sc:sc+w]
            mask=z["domain"][core]
            rr,cc=np.nonzero(mask)
            shift=len(rr)//2
            a=z["vv"][core][mask]
            b=np.roll(a,shift)
            full[r:r+h,c:c+w][mask]=b
            distance=np.hypot(rr-np.roll(rr,shift),cc-np.roll(cc,shift))
            distances.append(distance.astype("f4"))
    full.flush()
    for name in names:
        with np.load(src/name) as z:
            r,c=z["offset"];h,w=z["domain"].shape
            a=np.asarray(full[r:r+h,c:c+w])
            np.save(src/(name[:-4]+"_far.npy"),np.where(np.isfinite(a),a,z["vv"]))
    d=np.concatenate(distances)*20
    admission=dict(cells=len(d),distance_m_p05_p50_p95=np.percentile(d,[5,50,95]).tolist(),
        fraction_at_most_200m=float((d<=200).mean()),fraction_fixed=float((d==0).mean()))
    put(HERE/f"shift_{day}.json",admission)
    print(day,admission)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    a=p.parse_args()
    for day in (*EARLY,*LATER):run(day,a.data)
