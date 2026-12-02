"""Verify actual old RD geometry and selected scores by outside-path coordinate math."""

import argparse
from pathlib import Path

import numpy as np
from pyproj import Transformer

from replay import HERE, ARCHIVE, CAL, DATES, SHIFTS, archive, calls, get, grid, save


def fast_support(x, y, origin, tiles):
    c = np.floor((x-origin.c)/origin.a).astype(int)
    r = np.floor((y-origin.f)/origin.e).astype(int)
    mask = np.zeros(len(r), dtype=bool)
    for j, (row, col) in enumerate(zip(r, c)):
        rr, cc = row % 512, col % 512
        tile = tiles.get((row - rr, col - cc))
        if tile is not None and rr < tile.shape[0] and cc < tile.shape[1]:
            mask[j] = tile[rr, cc]
    return mask


def reference_map(candidates, day, past, period):
    affine,source=grid(day)
    archive_rows,archive_tree,support,prior_grid,prior_inv=past
    assert affine.b==affine.d==prior_grid.b==prior_grid.d==0
    x=affine.c+affine.a*(candidates[:,2]+.5)
    y=affine.f+affine.e*(candidates[:,1]+.5)
    hop=Transformer.from_crs(source.source_crs,prior_inv.source_crs,always_xy=True)
    x,y=hop.transform(x,y)
    stations={mode:fast_support(x+delta,y,prior_grid,support) for mode,delta in SHIFTS.items()}
    full=np.logical_and.reduce(list(stations.values()))
    assert full.sum()==period["common_coverage"]
    assert all(int(m.sum())==period["by_displacement"][k]["coverage_centered"] for k,m in stations.items())
    return x,y,full


def explicit_value(earlier, xy, j, mode, cutoff):
    rows,tree,_,_,inv=earlier
    x,y,_=xy
    lon,lat=inv.transform(x[j]+SHIFTS[mode],y[j])
    a,b = np.deg2rad([lon,lat])
    point=6371008.8*np.array([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)])
    distances=((tree.data-point)**2).sum(1)
    old=rows[distances<=200**2,0]
    strongest=np.max(old) if len(old) else -np.inf
    return min(max((strongest-cutoff)/1.25,0),1)


def one(data,day,scope,old,new,cutoff):
    target=calls(data,day,scope)
    info=get(HERE/f"both_support_{day}.json")[scope]
    first=reference_map(target,day,old,info["earlier"])
    second=reference_map(target,day,new,info["later"])
    assert int((first[-1]&second[-1]).sum())==info["both_measured"]
    assert int(second[-1].sum())==info["use_later"]
    assert int((first[-1]&~second[-1]).sum())==info["use_earlier_only"]
    keys={tuple(a):i for i,a in enumerate(target[:,1:])}
    count=0
    error=0.
    with np.load(data/HERE.name/f"both_{day}_{scope}.npz",allow_pickle=False) as scored:
        np.testing.assert_array_equal(target,scored["ordinary"])
        for mode in SHIFTS:
            new_order=scored[mode]
            p=np.empty(len(target))
            p[[keys[tuple(a)] for a in new_order[:,1:]]]=new_order[:,0]
            changed=np.flatnonzero(p!=target[:,0])
            check=np.unique(np.concatenate([changed[:32],
                np.linspace(0,len(target)-1,32,dtype=int),
                np.flatnonzero(first[-1]|second[-1])[:10]]))
            assert len(changed)==info["changed_candidates"][mode]
            for j in check:
                old_penalty=0.
                if second[-1][j]:
                    old_penalty=explicit_value(new,second,j,mode,cutoff)
                elif first[-1][j]:
                    old_penalty=explicit_value(old,first,j,mode,cutoff)
                error=max(error,abs(p[j]-(target[j,0]-old_penalty)))
                count+=1
    assert error<1e-12
    return dict(geometry_checked_candidates=len(target),explicit_score_checks=count,max_error=error)


def check(data):
    old,_=archive(data,ARCHIVE)
    new,_=archive(data,CAL)
    cutoff=get(HERE/"thresholds.json")["archive_input_score_threshold"]
    calib=calls(data,CAL,"full")
    cal=reference_map(calib,CAL,old,get(HERE/f"support_{CAL}.json")["full"])
    result={day:{scope:one(data,day,scope,old,new,cutoff) for scope in ("full","sub")} for day in DATES}
    save("verification.json",dict(compared_geometry= "direct projected CRS conversion",
        calibration_positions=len(calib),calibration_positions_with_common_support=int(cal[-1].sum()),later=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    check(p.parse_args().data)
