"""Post-hoc reranking on exactly one existing proposal set, to separate scoring from proposals."""
import numpy as np

from replay import OLD, FULL, HERE, WORK, read, write, sha, tiles


def main():
    scope = "with_partial"
    lock = read(HERE/"blind_diagnostic.json")["scopes"][scope]
    assessed = read(HERE/"results.json")["scopes"][scope]
    assert assessed["same_first_grid_point"]
    case = assessed["local_trace"]["240"]["methods"][OLD[1]]["after"]["first_rank"]-1
    archive = WORK / f"peaks_{scope}.npz"
    assert sha(archive) == lock["local_commitment"]
    with np.load(archive) as z:
        pool = z[OLD[1]+"__after"]
    names = ("sea_background_rd", "within_z", "within_db", "classical_rd", "ring_cnn")
    values = {nm:np.full(len(pool),np.nan) for nm in names}
    for group in read(FULL/"blind.json")["cohorts"][scope]["groups"]:
        for part,_,_ in tiles(group):
            idx = np.flatnonzero((pool[:,1]==group) & (pool[:,2]==part))
            if not len(idx):
                continue
            r,c = pool[idx,3:5].T.astype(int)
            with np.load(WORK/f"map_{group}_{part}.npz") as field:
                for name in names:
                    values[name][idx] = (field["within_z"][r,c]*field["sigma_db"][r,c] if name=="within_db"
                                         else field[name][r,c])
    assert np.array_equal(values[OLD[1]],pool[:,0])
    table={}
    for name,v in values.items():
        assert np.isfinite(v).all()
        rank=1+int(np.count_nonzero(v>v[case]))
        table[name]=dict(value=float(v[case]),rank=rank,largest_tied_rank=int(np.sum(v>=v[case])))
    write(HERE/"fixed_pool.json", dict(posthoc=True,retained_original_cnn_peaks=len(pool),
                                      unique_common_anchor=True,same_proposal_set=table))


if __name__=="__main__":
    main()
