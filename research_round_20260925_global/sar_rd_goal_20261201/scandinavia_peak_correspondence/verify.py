"""Independently re-evaluate within-window midranks, donor averaging, tied peaks and date summaries."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import measure

original_save=measure.save
checked=0

def independently(windows):
    global checked
    max_rd=[];max_fo=[];ranks=[]
    for i,(rd,fo,xy) in enumerate(windows):
        def pick(a):
            options=np.flatnonzero(a==max(a))
            return min(options,key=lambda j:(sum(measure.CELLS[j]**2),*measure.CELLS[j]))
        max_rd.append(pick(rd))
        max_fo.append(pick(fo))
        ranks.append((rankdata(rd,method="average")-1)/24)
    all_values=[]
    for i,(rd,fo,xy) in enumerate(windows):
        a,b=max_rd[i],max_fo[i]
        right=ranks[i][b]
        wrong=[ranks[i][max_fo[j]] for j in range(1,len(windows)) if j!=i]
        distance=cdist(xy[[a]],xy[[b]])[0,0]
        all_values.append([right,np.mean(wrong),right-np.mean(wrong),float(a==b),distance,
                           float(np.count_nonzero(rd==rd[a])>1),float(np.count_nonzero(fo==fo[b])>1)])
    checked+=len(windows)
    computed=np.array([all_values[0],np.mean(all_values[1:],axis=0)])
    actual=original_observe(windows)
    np.testing.assert_allclose(computed,actual,rtol=1e-13,atol=1e-12)
    return actual

def reproduce(path,result):
    expected=measure.read(path)
    import json
    assert json.loads(json.dumps(result))==expected

if __name__=="__main__":
    original_observe=measure.observe
    measure.observe=independently
    measure.save=reproduce
    rng=np.random.default_rng(26541)
    xy=measure.CELLS.astype(float)*120
    panels=[(rng.integers(0,3,25),rng.integers(0,3,25),xy) for _ in range(5)]
    independently(panels)
    ties=np.ones(25)
    assert measure.max_cell(ties)==12 and measure.rank(ties,12)==.5
    checked=0
    per_date={}
    for day in measure.DATES:
        measure.run(day)
        per_date[day]=checked
        checked=0
    original_save(measure.HERE/"verification.json",dict(date_replay_ranked_object_and_background_windows=per_date,
        independent_scipy_average_rank_and_exhaustive_peak_tie_handling=True,
        vector_distance_recomputed=True,all_aggregate_fields_identical=True,rank_tolerance=1e-12))

