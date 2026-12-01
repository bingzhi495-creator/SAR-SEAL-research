"""Independent fixed-coordinate score, fallback, matching-count and threshold-integrity checks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from fit_source import HERE, features
from reorder import DAYS


def main(data):
    read=lambda p: json.loads(p.read_text(encoding="utf8"))
    cache=data/HERE.name
    rng=np.random.default_rng(2865)
    checks=Counter()
    max_error=0.
    for tag,size in (("",32),("_8",8),("_physical",8),("_physical32",32)):
        coverage=read(HERE/f"coverage{tag}.json")
        late=read(HERE/f"late{tag}.json")
        lock=HERE/f"thresholds{tag}.json"
        assert sha256(lock.read_bytes()).hexdigest()==late["threshold_sha256"]
        checks["published_threshold_hashes"]+=1
        weights_tag="" if size==32 else "_8"
        with np.load(cache/f"weights{weights_tag}.npz") as wi:
            w=dict(wi)
        test=rng.integers(0,7,(3,2,size,size))
        # Two independent enumeration orders, many ties, and source band exchange/quarter-turn.
        independently=np.array([[rankdata(channel,method="average").reshape(size,size)
                                 for channel in patch] for patch in test])
        norm=(2*(independently-.5)/(size*size)-1).astype("f4")
        assert np.allclose(features(test),features(norm,already_ranked=True),rtol=0,atol=1e-7)
        assert np.allclose(features(test),features(test[:,::-1,::-1,:].swapaxes(-1,-2)),rtol=0,atol=1e-7)
        checks["tied_rank_channel_orientation_tests"]+=1
        for day in DAYS:
            with np.load(cache/f"{day}_features{tag}.npz") as f:
                x=f["features"]; covered=f["supported"]
            with np.load(cache/f"{day}_scores{tag}.npz") as s:
                base=s["base"]
                permutation=np.lexsort((base[:,2],base[:,1]))
                assert len(np.unique(base[:,1:],axis=0))==len(base)
                assert covered.sum()==coverage[day]["complete_windows"]
                for arm in ("noise","facility"):
                    arr=s[arm]
                    perm=np.lexsort((arr[:,2],arr[:,1]))
                    assert np.array_equal(base[permutation,1:],arr[perm,1:])
                    ranked=np.empty(len(base))
                    ranked[permutation]=arr[perm,0]
                    assert np.array_equal(ranked[~covered],base[~covered,0])
                    out=np.full(len(x),float(w[arm][-1]))
                    for j in range(14):
                        out+=((x[:,j]-w["mean"][j])/w["scale"][j])*w[arm][j]
                    expected=base[covered,0]+.25*np.minimum(3,np.maximum(-3,out[covered]))
                    error=np.max(abs(expected-ranked[covered]),initial=0)
                    max_error=max(float(error),max_error)
                    assert error<1e-12
                    checks["all_scored_coordinates_equal"]+=len(base)
                    checks["uncovered_scores_exactly_equal"]+=int((~covered).sum())
        for scope,summary in late["pooled"].items():
            for arm,model in summary["models"].items():
                for name,point in model["locked"].items():
                    if point is None:continue
                    pieces=[day[scope]["models"][arm]["locked"][name] for day in late["dates"].values()]
                    assert all(sum(part[field] for part in pieces)==point[field] for field in ("tp","fp","fn"))
                    counts=Counter()
                    for part in pieces:counts.update(part["breakdown"])
                    assert counts==point["breakdown"]
                    checks["pooled_locked_counts_from_dates"]+=1
    report={"checks":checks,"largest_independent_score_error":max_error}
    (HERE/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
