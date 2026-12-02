"""Check interpolation donors separately from sampling-grid masks, then evaluate a wider center exclusion."""
import json
import numpy as np
from geometry import HERE,DATA,DAYS,CPI,OFF,READ,source_files,rowcols
from retrieval import MASKS,features,matrix,metrics,collapse

def test():
    out={};K=READ(HERE/"support.json")["K"]
    rim=(np.abs(OFF).max(axis=1)>=96)
    with np.load(DATA/"paired.npz") as z:
        xy=z["xy"]
        for d in DAYS:
            with np.load(source_files(d,64)[1]) as w:
                ids,_,_,_=rowcols((xy[:,None]+OFF).reshape(-1,2),w["center_x"],w["center_y"],w["scoreable"])
            ids=ids.reshape(-1,81,4)
            origin=set();between=0;old=0;old_n=0
            for g in ids:
                all_ids=set(g.ravel())
                between+=len(origin&all_ids);origin.update(all_ids)
                c=set(g[MASKS["center"]].ravel());ex=set(g[MASKS["outer"]].ravel())
                old+=len(c&ex);old_n+=bool(c&ex)
                assert not c&set(g[rim].ravel())
            assert between==0
            out[d]=dict(between_window_shared_source_donors=between,old_outer_and_central_blocks_sharing_donors=old_n,
                old_outer_and_central_shared_donors_total=old,strict_outer_and_central_windows_sharing_donors=0,
                strict_outer_sample_count=int(rim.sum()),full_center_and_strict_outer_disjoint=True,raw_true={})
            ang=z[d+"_range_dir"];f=features(z[d+"_64_focused"],ang,rim,"raw")
            for n in CPI:
                b=features(z[f"{d}_{n}_rd"],ang,rim,"raw")
                out[d]["raw_true"][n]=collapse(metrics(matrix(f,b,K)))
    (HERE/"donor_check.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":test()
