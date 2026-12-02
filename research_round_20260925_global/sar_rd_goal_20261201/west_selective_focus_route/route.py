"""First-paint accounting for water cells and unique nominal ground cells."""
import numpy as np


class Footprint:
    def __init__(self, valid, origin, rectangles):
        self.valid = valid
        self.origin = np.array(origin, dtype=int)
        self.first = np.zeros(valid.shape, dtype=np.int32)
        self.water = np.zeros(len(rectangles)+1, dtype=np.int64)
        self.nominal = np.zeros_like(self.water)
        offsets = np.repeat(self.origin, 2)
        for rank, coords in enumerate(np.asarray(rectangles) - offsets, 1):
            a, b, c, d = coords
            assert 0 <= a < b <= valid.shape[0] and 0 <= c < d <= valid.shape[1]
            local = self.first[a:b, c:d]
            new = local == 0
            self.nominal[rank] = new.sum()
            self.water[rank] = np.count_nonzero(new & valid[a:b, c:d])
            local[new] = rank
        np.cumsum(self.water, out=self.water)
        np.cumsum(self.nominal, out=self.nominal)

    def rank_at(self, cells):
        cells = np.asarray(cells, dtype=int).reshape(-1, 2) - self.origin
        ok = ((cells >= 0) & (cells < self.valid.shape)).all(axis=1)
        result = np.zeros(len(cells), dtype=np.int32)
        r, c = cells[ok].T
        result[ok] = np.where(self.valid[r,c], self.first[r,c], 0)
        return result

    def inside(self, cells, prefix):
        rank = self.rank_at(cells)
        return (rank != 0) & (rank <= prefix)

    def workload(self, prefix):
        return int(self.water[prefix]), int(self.nominal[prefix])


def group_ends(score):
    score = np.asarray(score)
    assert len(score) and np.all(score[:-1] >= score[1:])
    return np.flatnonzero(np.r_[score[:-1] > score[1:], True])+1


def area_prefix(water, groups, budget):
    allowed = groups[np.asarray(water)[groups] <= budget]
    return int(allowed[-1]) if len(allowed) else 0


def covered_targets(ranks, prefix):
    return int(np.count_nonzero((ranks > 0) & (ranks <= prefix)))


def first_covered(values):
    valid = values[values>0]
    return int(valid.min()) if len(valid) else 0


def plans(calls):
    r, c = calls[:,1:].astype(int).T
    score = calls[:,0]
    for half in (10,16,32):
        rect = np.column_stack((r-half, r+half+1, c-half, c+half+1))
        yield f"window{half}", score, rect
    block = np.column_stack((r//32, c//32))
    _, indices = np.unique(block, axis=0, return_index=True)
    indices.sort()
    r0,c0 = (block[indices]*32).T
    rect = np.column_stack((r0, r0+32, c0, c0+32))
    yield "block32", score[indices], rect


def verify_prefix(footprint, rectangles, prefix):
    # Independent union of flattened integer indices for a short prefix.
    linear = set()
    width = footprint.valid.shape[1]
    top,left = footprint.origin
    for a,b,c,d in rectangles[:prefix]:
        for r in range(a,b):
            at = (r-top)*width-left
            linear.update(range(at+c,at+d))
    loc = np.fromiter(linear, dtype=np.int64)
    assert footprint.workload(prefix) == (int(footprint.valid.ravel()[loc].sum()), len(loc))
