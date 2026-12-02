"""Independently recalculate selected April peaks and compare the matched October experiment."""
from pathlib import Path
import importlib.util
import sys
import numpy as np
from scipy.spatial import cKDTree

import inference as exp


def main():
    folder=Path(__file__).resolve().parent
    prior=folder.parent/"october_staggered_cnn"
    sys.path.insert(0,str(prior))
    loader=importlib.util.spec_from_file_location("october_probability_check",prior/"verify.py")
    formulas=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(formulas)
    reg=exp.ex.read(folder/"blind.json")
    res=exp.ex.read(folder/"results.json")
    original=exp.ex.read(folder.parent/"scandinavia_candidate_context"/f"results_{exp.DAY}.json")
    meta,_=exp.ex.domain(exp.DAY)
    nets,_=exp.october.checkpoints(exp.ex.PROJECT,exp.october.bind(exp.ex.PROJECT)[0])
    path=exp.CACHE/"ranked.npz"
    assert exp.ex.sha(path)==reg["sha256"] and exp.ex.sha(folder/"blind.json")==res["blind_sha256"]
    checks={}
    with np.load(path,allow_pickle=False) as archive:
        for k in archive.files:
            ranked=archive[k]
            assert np.all(np.diff(ranked[:,-1])<=0) and not cKDTree(ranked[:,1:3]).query_pairs(240)
            for setting in ("low","medium","source_threshold","full"):
                row=res["methods"][k][setting]
                for gate,m in row["by_radius_m"].items():
                    assert m["matches"]+m["misses"]==34 and m["matches"]+m["unassociated"]==row["alarms"]
                    if k=="00" and gate!="200" and setting!="full":
                        prev="source_count" if setting=="source_threshold" else setting
                        assert m["matches"]==original["working_points"][prev]["measures"]["cnn"][gate]["hits"]
            if k=="union":
                continue
            dy,dx=map(int,k)
            sample=ranked[np.linspace(0,len(ranked)-1,48,dtype=int)]
            error=np.full(len(sample),np.inf)
            for g,entry in zip(meta["groups"],meta["parts"]):
                ids=np.flatnonzero(sample[:,0]==g)
                if not ids.size:
                    continue
                for part in entry["parts"]:
                    fp=exp.CACHE/str(g)/f"means_{part['part']}.npz"
                    with np.load(fp,allow_pickle=False) as z:
                        xy,p,mask=(z[name][dy::2,dx::2] for name in ("xy","power","eligible"))
                    r,c=np.nonzero(mask)
                    d,ix=cKDTree(xy[r,c]).query(sample[ids,1:3])
                    ok=d<1e-7
                    if ok.any():
                        rows,cols=r[ix[ok]],c[ix[ok]]
                        windows=np.lib.stride_tricks.sliding_window_view(p,(3,3))[rows-1,cols-1]
                        f=formulas.direct(windows,nets["sea_background"])
                        error[ids[ok]]=np.minimum(error[ids[ok]],abs(f-sample[ids[ok],3]))
            assert error.max()<1e-6
            checks[k]=dict(count=len(sample),direct_abs_probability_difference_max=float(error.max()))
    joint={}
    other=exp.ex.read(prior/"results.json")
    for date,col,n in ((exp.DAY,res["methods"],34),("20241026",other["models"],14)):
        joint[date]={}
        for mode in ("low","medium","source_threshold","full"):
            joint[date][mode]={gate:{k:col[k][mode]["by_radius_m"][gate]["matches"] for k in ("00","union")}
                               for gate in ("120","200","240")}
            joint[date][mode]["reference"]=n
    exp.ex.save(folder/"verification.json",dict(no_collisions_after_240m=True,sorted_scores=True,
           denominators_and_fixed_old_budgets_reproduced=True,independent_formula=checks,registered_two_dates=joint))


if __name__=="__main__":
    main()
