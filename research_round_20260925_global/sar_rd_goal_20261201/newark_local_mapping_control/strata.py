"""Only after blind retrieval is frozen, stratify that same set of queries using the historic day archive."""
from hashlib import sha256
import json
import numpy as np
from geometry import HERE,DATA,DAYS,READ
from retrieval import collapse
from eval_sources import day_info,source_refs,GEOD,FROM

def inspect():
    sealed=READ(HERE/"retrieval.json")
    assert sha256((DATA/"retrieval_per_query.npz").read_bytes()).hexdigest()==sealed["per_query_receipt"]
    out={}
    with np.load(DATA/"paired.npz") as z:ll=np.column_stack(FROM.transform(*z["xy"].T))
    with np.load(DATA/"retrieval_per_query.npz") as archive:
        for day in DAYS:
            groups=source_refs(day_info(day));out[day]={}
            for label in ("bracket60","bracket120"):
                ships=groups[label];nn=np.min(np.stack([GEOD.inv(*ll.T,np.full(len(ll),p[0]),np.full(len(ll),p[1]))[2] for p in ships]),axis=0)
                near=nn<=108;far=nn>250;mid=~(near|far)
                cells={}
                for zone,sel in (("near",near),("transition",mid),("beyond250",far)):
                    keys={};n=int(sel.sum())
                    if n>=5:
                        for mask in ("full","center","outer","swap_center","corners_equal9"):
                            q=archive[f"{day}_64_rd_raw_{mask}"]
                            keys[mask]=collapse(q,sel)
                    cells[zone]=dict(queries=n,descriptive_retrieval=keys if n>=5 else None)
                out[day][label]=dict(eligible_historical_references=len(ships),strata=cells,
                    note="Distance to available bracketed AIS reports only. Unobserved vessels may occur in any stratum.")
    (HERE/"reference_strata.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
if __name__=="__main__":inspect()
