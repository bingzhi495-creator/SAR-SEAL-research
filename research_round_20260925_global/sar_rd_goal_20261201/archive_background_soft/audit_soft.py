"""Verify that local fallbacks, benchmark AP and fixed operating-point pooling all reproduce."""
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score

from soft import NAMES,DAYS,NEW,HERE,CACHE,dataset,rerank,read,save,curve,mark_scene,at
from score_ground import metrics


def run():
    locked=read(HERE/"locked.json")
    all_marks={k:[] for k in NAMES}
    joined={k:{"strict":Counter(),"first60":Counter()} for k in NAMES}
    count=0
    exposure=0.
    audit={}
    for day in DAYS:
        area,points,truth,scores,feats,support,coverage=dataset(day)
        saved=read(HERE/("score_"+day+".json"))
        audit[day]={}
        ships=sum(role=="ship" for role,_ in truth)
        if day in NEW:
            count+=ships
            exposure+=area
        for k in NAMES:
            p=rerank(points,scores,feats[k],locked["fit"][k]["deployed_penalty_strength"])
            pred=np.array([v for v,_,_ in p])
            assert np.array_equal(pred[~support],scores[~support]) and len(p)==len(points)
            marks,_=mark_scene(truth,p)
            rows=[(s,kind=="tp") for s,kind in marks if kind!="ignored"]
            rank,labels=np.asarray(rows).T
            checked=float(average_precision_score(labels,rank)*labels.sum()/ships)
            assert abs(checked-saved["models"][k]["AP"])<1e-12
            audit[day][k]=dict(independent_geographic_AP=checked,unsupported_score_exact_fallback=int((~support).sum()),
                                retained_original_water_candidates=len(p))
            if day in NEW:
                all_marks[k].extend(marks)
                for tier,c in locked["cuts"][k].items():
                    if c is not None:joined[k][tier].update(kind for score,kind in marks if score>=c)
    pooled={}
    for k in NAMES:
        rank,labels=np.asarray([(s,kind=="tp") for s,kind in all_marks[k] if kind!="ignored"]).T
        ap=float(average_precision_score(labels,rank)*labels.sum()/count)
        info={tier:metrics(c,count,exposure,locked["cuts"][k][tier]) for tier,c in joined[k].items()}
        series=curve(all_marks[k],count,exposure)
        pooled[k]=dict(AP=ap,source_frozen_tiers=info,posthoc_first80=next((r for r in series if r["recall"]>=.8),None))
    cache=dict(actual_COGlike_blocks_decompressed_or_prefetched=0,cached_compressed_bytes=0)
    for path in CACHE.glob("*/*.deflate"):
        cache["actual_COGlike_blocks_decompressed_or_prefetched"]+=1
        cache["cached_compressed_bytes"]+=path.stat().st_size
    save(HERE/"audit.json",dict(checked=audit,new_two_passes=NEW,new_two_passes_ships=count,new_two_passes_area_km2=exposure,
                                pooled_new_dates=pooled,ordinary_new_archive_cache=cache))


if __name__=="__main__":
    run()
