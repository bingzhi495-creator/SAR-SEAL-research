"""Build training labels without opening archived private geometry or reference rosters."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_seed_consensus"))
from early_reference import references, recover_grid, read as read_json, SCENE_FILES, utm, xyz
sys.path.insert(0, str(PUBLIC / "range_band_randomized_control"))
import audit

TRAIN_DAY = "20200724"
EARLY = ("20200719", TRAIN_DAY)
SOURCES = "west_disjoint_consensus_rank"
ROLES = ("weak_background", "nonship", "ship")
WIDTH = 17
COLUMNS = dict(observed=(0,1,2,3), shifted=(0,1,5,6))


def checked_arrays(data, day, scope):
    if day == EARLY[0]:
        path = audit.ordinary(data/"paired_dense_teacher"/f"{day}_calls.npz")
        with np.load(path, allow_pickle=False) as a:
            calls = a["ordinary"]
        return calls, np.zeros((len(calls),7,4)), np.zeros(len(calls), bool)
    path = audit.ordinary(data/SOURCES/f"{day}_features.npz")
    with np.load(path, allow_pickle=False) as a:
        calls, values, measured = (a[f"{scope}_{x}"] for x in ("calls","features","measured"))
    assert values.shape == (len(calls),7,4) and measured.shape == (len(calls),)
    assert np.isfinite(values[measured]).all() and ((values[measured]>=0.) & (values[measured]<=1.)).all()
    assert np.all(np.diff(calls[:,0])<=0.)
    return calls, values, measured


def vectors(calls, values, mode):
    x = np.zeros((len(calls), WIDTH))
    x[:,0] = calls[:,0]
    if mode in COLUMNS:
        x[:,1:] = values[:,COLUMNS[mode],:].reshape(-1,WIDTH-1)
    return x


def sphere(calls, grid):
    return grid(calls[:,1],calls[:,2])


def split(train_day, i, j):
    token = f"{train_day}/{i//512}/{j//512}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:4],"big") % 3 != 0


def admit(data, day, grid, locations):
    # Guarded training mask, using the same tile cut that selected the frozen candidates.
    src = data/"dense_polar_channels"/day
    known = set(audit.read(src/"grid.json")["files"])
    u = utm(locations[:,0],locations[:,1],grid.zone)
    col,row = np.floor((u-grid.origin)/[20.,-20.]).astype(int).T
    maps = {}
    eligible = np.zeros(len(row),bool)
    for h, (i,j) in enumerate(zip(row,col,strict=True)):
        if not (32<=i%512<480 and 32<=j%512<480 and split(day,i,j)):
            continue
        key = f"{i//512*512}_{j//512*512}.npz"
        if key not in known:
            continue
        if key not in maps:
            with np.load(audit.ordinary(src/key),allow_pickle=False) as a:
                maps[key] = a["offset"], a["domain"]
        (r,c), mask = maps[key]
        eligible[h] = mask[i-r,j-c]
    return eligible


def product_truth(data, project, day):
    name = read_json(project/SCENE_FILES[day])["product"]
    grid = recover_grid(project,data,day,name)
    src = audit.ordinary(project/"engineering_local/SLCvalidation.csv")
    events = defaultdict(list)
    with src.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["SLC_product_identifier"]==name:
                events[row["detect_id"]].append(row)
    loc, role = [], []
    for rows in events.values():
        (confidence,) = {r["confidence"].strip().upper() for r in rows}
        (vessel,) = {r["is_vessel"].strip().lower() for r in rows}
        (xy,) = {(float(r["detect_lon"]),float(r["detect_lat"])) for r in rows}
        loc.append(xy)
        role.append({"true":2,"false":1}.get(vessel,-1) if confidence in ("HIGH","MEDIUM") else -1)
    loc = np.asarray(loc)
    role = np.asarray(role)
    chosen = admit(data,day,grid,loc)
    return grid, xyz(*loc.T), role, chosen


def training_data(data, project):
    calls, values, measured = checked_arrays(data,TRAIN_DAY,"train")
    grid, events, labels, admitted = product_truth(data,project,TRAIN_DAY)
    tree = cKDTree(events)
    points = sphere(calls,grid)
    size, nearest = tree.query(points,k=2)
    unique_ref = (size[:,0] <= 200.) & (size[:,1] > 200.)
    mapping = {}
    for i in np.flatnonzero(unique_ref):
        j = nearest[i,0]
        if admitted[j] and labels[j] >= 1:
            mapping.setdefault(j,i)
    selected = np.array([i for i in mapping.values() if measured[i]])
    true = np.array([labels[j] for j,i in mapping.items() if measured[i]])
    # Sample weak background controls from the same training blocks, away from the entire product roster.
    cells = (calls[:,1:].astype(int)//512)*512
    available = measured & (size[:,0] > 600.)
    weak = []
    for (row,col),num in sorted(Counter(map(tuple,cells[selected])).items()):
        local = np.flatnonzero(available & np.all(cells==[row,col],axis=1))
        rng = np.random.default_rng(np.random.SeedSequence([30533,int(row),int(col)]))
        weak.extend(rng.choice(local, min(num,len(local)), replace=False))
    weak = np.asarray(weak,int)
    idx = np.r_[selected,weak]
    y = np.r_[true,np.zeros(len(weak),int)]
    assert len(np.unique(idx))==len(idx) and measured[idx].all()
    assert all(np.count_nonzero(y==k)>0 for k in range(3))
    features = {name:vectors(calls[idx],values[idx],name) for name in ("observed","shifted","raw")}
    report = dict(day=TRAIN_DAY, original_candidates=len(calls), shared_measured=int(measured.sum()),
                  parent_reference_events=len(events), matched_before_support=len(mapping),
                  used_by_role={name:int((y==k).sum()) for k,name in enumerate(ROLES)},
                  min_weak_reference_distance_m=float(size[weak,0].min()), grid_reference_checks=grid.verification,
                  weight_roles=dict(weak_background=.2,nonship=.4,ship=.4))
    return features,y,report

