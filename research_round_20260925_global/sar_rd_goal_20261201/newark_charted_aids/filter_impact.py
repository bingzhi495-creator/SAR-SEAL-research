"""Retrospective consequence of dropping already-frozen alerts close to chart records."""
import json
import numpy as np
from match import HERE,FROM,TO,SHIFT,day_info,source_refs,reference_pool,maximum,distance,fits

def run():
    kinds,ll=reference_pool()
    xy=np.column_stack(TO.transform(*ll.T))
    zones={k:ll if not dx else np.column_stack(FROM.transform(xy[:,0]+dx,xy[:,1])) for k,dx in SHIFT.items()}
    result={}
    for day in ("23","28"):
        ctx=day_info(day);ships=source_refs(ctx)
        support={k:fits(ctx,pts) for k,pts in zones.items()}
        common=np.logical_and.reduce(list(support.values()))
        scores={}
        for arm in ("rd__cap20","focused__cap20"):
            raw=ctx["fields"][arm]
            ds={k:distance(ships[k],raw) for k in ("bracket60","bracket120","direct_whole_aperture")}
            entry={"raw_candidate_count":len(raw),"raw_hits":{k:maximum(d,120) for k,d in ds.items()},"policies":{}}
            for policy,use in (("all_at_real_position",support["real"]),("common_three_positions",common)):
                table={}
                for loc in (("real",) if policy=="all_at_real_position" else tuple(zones)):
                    table[loc]={}
                    for t,cat in (("fixed_only",kinds=="fixed"),("all_aids",np.ones(len(ll),bool))):
                        excluded=np.any(distance(zones[loc][use&cat],raw)<=120,axis=0)
                        hit={k:maximum(d[:,~excluded],120) for k,d in ds.items()}
                        assert all(h<=entry["raw_hits"][k] for k,h in hit.items())
                        table[loc][t]=dict(removed=int(excluded.sum()),remaining=len(raw)-int(excluded.sum()),remaining_hits=hit)
                entry["policies"][policy]=table
            scores[arm]=entry
        result[day]=scores
    (HERE/"filter_impact.json").write_text(json.dumps({"radius_m":120,"refill":False,"retrospective":True,"days":result},indent=2)+"\n",encoding="utf8")
if __name__=="__main__":run()

