"""Check per-chart source predictions, control perturbations, and frozen score ledgers independently."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from replay import HERE,DAYS,SOURCES,SEEDS,derange,write


def official_subset(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        choose=np.isin(z["day"],DAYS[1:]);ks=[z["key"][choose]];ds=[z["day"][choose]]
    with np.load(data/"native_rd_multiref_transfer/cohort.npz") as z:
        ks.append(z["key"]);ds.append(z["day"])
    with np.load(data/"native_rd_empty_chips/empty.npz") as z:
        choose=(z["sea"]=="all_sea_both")&z["represented"]
        ks.append(z["key"][choose]);ds.append(z["day"][choose])
    keys=np.concatenate(ks).astype(int);days=np.concatenate(ds)
    assert len(keys)==len(np.unique(keys))==461
    return keys,days


def main(data,cache):
    keys,days=official_subset(data)
    with np.load(data/"native_rd_empty_training/held_scores.npz") as gold:
        assert np.array_equal(gold["day"],days)
        original={k:gold[k] for arm in SOURCES for k in (arm,*(f"{arm}_{s}" for s in SEEDS))}
    errors={k:0. for k in original}
    spread={};used={}
    for day in DAYS:
        with np.load(cache/f"{day}_chart_scores.npz") as z:
            ids=z["id"];sw=z["swath"];v=z["valid"]
            sc={s:z[s] for s in SOURCES}
        choose=(days==day)
        if choose.any():
            lookup=np.searchsorted(ids,keys[choose])
            assert np.array_equal(ids[lookup],keys[choose]) and v[lookup].all()
            for arm,mat in sc.items():
                sample=mat[lookup]
                for k,score in [(arm,sample.mean(1)),*[(f"{arm}_{s}",sample[:,i]) for i,s in enumerate(SEEDS)]]:
                    errors[k]=max(errors[k],float(np.max(abs(original[k][choose]-score))))
        perm=derange(v,sw,day)
        assert np.array_equal(sw,sw[perm]) and np.all(np.flatnonzero(v)!=perm[v])
        if day not in DAYS[2:]:continue
        with np.load(data/"native_rd_chart_rerank/derived"/f"{day}_full_association.npz") as z:
            active=np.unique(z["selected"])
        assert np.all(active>=0)
        used[day]=len(active)
        spread[day]={}
        for arm,mat in sc.items():
            p=mat[active].mean(1)
            log=np.log(p)-np.log1p(-p)
            q=np.quantile(log,[.25,.5,.75,.95,.99])
            spread[day][arm]={"median":float(q[1]),"iqr":float(q[2]-q[0]),
                              "p95":float(q[3]),"p99":float(q[4]),"count_above_1":int((log>1.).sum())}
    assert max(errors.values())<1e-6
    cal=HERE/"thresholds.json";late=json.loads((HERE/"results.json").read_text())
    assert hashlib.sha256(cal.read_bytes()).hexdigest()==late["calibration_sha256"]
    for scn,obj in late["pooled"].items():
        n=obj["ships"]
        for arm,m in obj["models"].items():
            rank=m["ranking"];q=rank["first_group_at_recall80"]
            assert q["tp"]==int(np.ceil(n*.8))
            assert sum(q["breakdown"].get(k,0) for k in ("explicit_nonship","unmatched","duplicate"))==q["fp"]
            for l in m["locked"].values():
                if l is None:continue
                assert abs(l["recall"]-l["tp"]/n)<1e-12
    write(HERE/"verification.json",dict(held_known_single=154,held_known_multi=133,held_reference_empty=174,
         exact_subset_comparisons=len(keys)*len(original),previous_source_prediction_max_error=errors,
         later_full_distinct_assigned_charts=used,posthoc_distributions_of_chart_logits=spread,
         july_threshold_digest_checked=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["data","cache"]:p.add_argument("--"+n,type=Path,required=True)
    main(**vars(p.parse_args()))
