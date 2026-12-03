"""Diagnose local versus neighborhood support for fixed West COH12 pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"west_repeat_pass_coherence"))
import probe

SCALE = 1200
QUARTER_TILES = 4
FIRST = ("east","north","west","south")
SHIFT = np.array([[0,1],[1,0],[0,-1],[-1,0]],dtype=float)/(2*SCALE)
GRIDS = np.array([(r,c) for r in range(-2,3) for c in range(-2,3)],dtype=int)
RAD = np.abs(GRIDS).max(axis=-1)
SHORT = RAD == 1
OUTER = RAD == 2
CENTER = 12
COLUMNS = (
    "native_center", "minus_neighbor8_median", "neighbor8_median", "outer16_median",
    "center_connected_threshold60_count", "center_connected_reaches_outer16",
    *(f"subpixel_half_cell_{direction}" for direction in FIRST),
)


def global_cells(latlon):
    return np.floor(np.asarray(latlon) * [-SCALE,SCALE]).astype(np.int64)


def tile_codes(cells):
    keys = cells.reshape(-1,2)//SCALE
    return np.asarray([
        f"{'N' if y <= 0 else 'S'}{abs(y):02d}{'E' if x >= 0 else 'W'}{abs(x):03d}"
        for y,x in keys
    ]).reshape(cells.shape[:-1])


def candidate_pairs(active, roles, distinct, band):
    ships = np.flatnonzero(distinct & (roles=="tp"))
    negatives = np.flatnonzero(distinct & (roles=="explicit_nonship"))
    edges = sorted(
        (abs(float(active[s,0])-float(active[n,0])),int(s),int(n))
        for s in ships for n in negatives
        if abs(float(active[s,0])-float(active[n,0])) <= probe.MAX_SCORE_GAP and band[s]==band[n]
    )
    used, pairs = set(), []
    for _,s,n in edges:
        if {s,n}.isdisjoint(used):
            pairs.append((s,n))
            used.update((s,n))
    return np.array(pairs,dtype=int).reshape(-1,2)


def original_pairs(data, project):
    shots, zones = {}, {}
    for day in probe.LATE:
        calls,zone,origin = probe.read_calls(data,project,day,"full")
        active = calls[calls[:,0] >= probe.ORIGINAL_HIGH]
        shots[day,"full"] = calls,origin,active,None
        zones[day] = zone
    bands = probe.shore_bands(project,shots)
    picked = {}
    for (day,scope),(calls,origin,active,_) in shots.items():
        refs = probe.audit.references(project,data,day,origin)[scope]
        scene = probe.scene_for(calls,refs,origin)
        marker = {tuple(row[1:]): j for j,row in enumerate(active)}
        above = calls[:,0] >= probe.ORIGINAL_HIGH
        cursor = {i:marker[tuple(calls[i,1:])] for i in np.flatnonzero(above)}
        catalogue = ~probe.two_dates(project,scene.positions)[above]
        roles = np.full(len(active),"",dtype="<U20")
        for _,role,_,i in scene.mark(active[catalogue]):
            roles[cursor[i]] = role
        np.testing.assert_array_equal(roles!="",catalogue)
        with_known = probe.unique_nonships(scene,refs,cursor,roles)
        pairs = candidate_pairs(active,roles,with_known,bands[day,scope])
        assert len(pairs)=={"20200824":13,"20200910":23}[day]
        exact_ll = probe.inverse_utm(probe.center_xy(active[pairs.ravel()],origin),zones[day])
        np.testing.assert_array_equal(tile_codes(global_cells(exact_ll)),probe.tile_labels(exact_ll))
        picked[day] = exact_ll.reshape(len(pairs),2,2)
    return picked


def neighborhood(locations):
    core = global_cells(locations)
    moved = global_cells(locations[...,None,:]+SHIFT)
    return core[...,None,:]+GRIDS,moved


def choose_tiles(layout):
    coverage = []
    for cells, extra in layout.values():
        required = np.concatenate((tile_codes(cells),tile_codes(extra)),axis=2)
        coverage.extend(frozenset(x.ravel()) for x in required)
    possible = sorted(set().union(*coverage))
    choices = combinations(possible,min(len(possible),QUARTER_TILES))
    return min(choices,key=lambda selected:(-sum(req.issubset(selected) for req in coverage),selected)),possible


def sample(cells, tiles):
    flat_cells = cells.reshape(-1,2)
    labels = tile_codes(flat_cells)
    result = np.full(len(flat_cells),np.nan)
    for key,tile in tiles.items():
        if tile is None:
            continue
        take = labels==key
        row,col=(flat_cells[take]%SCALE).T
        values=tile[row,col].astype(float)
        values[values==0]=np.nan
        result[take]=values
    return result.reshape(cells.shape[:-1])


def connected_count(values):
    tile = np.asarray(values).reshape(5,5)
    if tile[2,2] < probe.MIN_COH:
        return 0,False
    groups, _ = label(tile>=probe.MIN_COH)
    part = groups==groups[2,2]
    return int(part.sum()),bool((part.ravel() & OUTER).any())


def shape(blocks, offsets):
    base = blocks[:,CENTER]
    short = np.median(blocks[:,SHORT],axis=1)
    outer = np.median(blocks[:,OUTER],axis=1)
    paths = np.array([connected_count(x) for x in blocks]).reshape(-1,2)
    return np.column_stack((base,base-short,short,outer,paths,offsets))


def group_table(vals):
    return dict(total=len(vals),
                median_center_short_outer=np.median(vals[:,[0,2,3]],axis=0).tolist() if len(vals) else None,
                median_center_residual=float(np.median(vals[:,1])) if len(vals) else None,
                center_ge60=int((vals[:,0]>=probe.MIN_COH).sum()),
                center_ge60_and_isolated=int((vals[:,4]==1).sum()),
                center_ge60_and_reaches_outer=int((vals[:,5]>0).sum()))


def summarize(blocks, offsets, windows, offsets_rc):
    finite = np.isfinite(blocks).all(axis=(1,2)) & np.isfinite(offsets).all(axis=(1,2))
    can = int(finite.sum())
    changes = (offsets_rc[finite]!=windows[finite,:,CENTER,None,:]).any(axis=-1)
    readings = shape(blocks[finite].reshape(-1,25),offsets[finite].reshape(-1,4)).reshape(can,2,len(COLUMNS))
    delta = readings[:,1]-readings[:,0]
    return dict(pairs_original=len(finite),pairs_all_common=can,
                nonship_higher=(delta>0).sum(axis=0).tolist(),ties=(delta==0).sum(axis=0).tolist(),
                nonship_minus_ship_median=np.median(delta,axis=0).tolist() if can else None,
                role_summary=dict(ship=group_table(readings[:,0]),explicit_nonship=group_table(readings[:,1])),
                phase_offsets_changing_address=changes.sum(axis=(0,1)).tolist(),
                pair_both_addresses_change=changes.all(axis=1).sum(axis=0).tolist(),
                center_wins_remaining_if_both_change=((delta[:,0,None]>0)&changes.all(axis=1)).sum(axis=0).tolist(),
                shifted_wins_if_both_change=((delta[:,-4:]>0)&changes.all(axis=1)).sum(axis=0).tolist())


def run(data,project):
    locations = original_pairs(data,project)
    layout = {day:neighborhood(ll) for day,ll in locations.items()}
    selected, possible = choose_tiles(layout)
    assert len(selected)<=QUARTER_TILES
    with ThreadPoolExecutor(max_workers=QUARTER_TILES) as pool:
        got = dict(zip(selected,pool.map(probe.read_tile,selected),strict=True))
    arrays = {k:v[0] for k,v in got.items()}
    stats, all_windows, all_offsets, all_rc, all_shifted_rc = {},[],[],[],[]
    for day,(cells,moves) in layout.items():
        sampled, shifted = sample(cells,arrays),sample(moves,arrays)
        stats[day] = summarize(sampled,shifted,cells,moves)
        all_windows.append(sampled)
        all_offsets.append(shifted)
        all_rc.append(cells)
        all_shifted_rc.append(moves)
    pooled = summarize(np.concatenate(all_windows),np.concatenate(all_offsets),
                       np.concatenate(all_rc),np.concatenate(all_shifted_rc))
    return dict(selected_tiles=list(selected), all_tiles_able_to_cover_some_points=possible,
                per_tile_byte_cap=probe.CAP_PER_TILE, number_tile_cap=QUARTER_TILES,
                tiles={k:v[1] for k,v in got.items()}, processed_bytes=sum(x[1]["bytes"] for x in got.values()),
                features=COLUMNS, by_day=stats,pooled=pooled,
                used_original_frozen_pairs=True,raw_tif_written=False,formal_confirmation_scored=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    content=json.dumps(run(args.data,args.project),indent=2,allow_nan=False)+"\n"
    path=HERE/"results.json"
    if args.check:
        assert path.read_text(encoding="utf8")==content
    else:
        path.write_text(content,encoding="utf8")

