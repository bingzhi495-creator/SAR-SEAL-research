"""Test supported equal-spacing context on previously blind native RD alarm grids."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
CHINA = PARENT / "deepowt_3244_blind_fixed_controls"
ARMS = ("real", "rotated_minus", "rotated_plus")
ROTATION = np.array([0., -np.pi / 6, np.pi / 6])
OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
FILES = ("blind_receipt.json", "association.json")


def context_masks(cells, support):
    cells = np.asarray(cells, dtype=int)
    if cells.ndim != 2 or cells.shape[1] != 2:
        raise ValueError("Expected two integer coordinates per alarm cell")
    if len({tuple(x) for x in cells}) != len(cells):
        raise ValueError("Duplicate alarm sites must be resolved")
    hits = {name:np.zeros(len(cells), dtype=bool) for name in ("eligible", *ARMS)}
    if not len(cells):
        return hits
    tree = cKDTree(cells)
    rotation = np.stack((np.cos(ROTATION), -np.sin(ROTATION), np.sin(ROTATION),
                         np.cos(ROTATION)), axis=1).reshape(3, 2, 2)
    for i, center in enumerate(cells):
        for j in tree.query_ball_point(center, 6):
            direction = center - cells[j]
            if direction @ direction < 4 or tuple(cells[j]) not in support:
                continue
            expected = center + np.rint(rotation @ direction).astype(int)
            if any(tuple(pos + step) not in support for pos in expected for step in OFFSETS):
                continue
            hits["eligible"][i] = True
            for name, pos in zip(ARMS, expected, strict=True):
                options = tree.query_ball_point(pos, 1)
                hits[name][i] |= any(k not in (i,j) for k in options)
    return hits


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, item, verify):
    body = (json.dumps(item, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if verify or path.exists():
        if not path.exists() or path.read_bytes() != body:
            raise ValueError("Anonymous replay diverged: "+path.name)
    else:
        with path.open("xb") as handle:
            handle.write(body)
    return digest(path)


def replay_china(cache, verify):
    engine = runpy.run_path(str(CHINA / "scan.py"))
    prod, admit, meta = engine["fixed"], engine["adm"], engine["meta"]
    groups = engine["CONCEPTS"]
    name = engine["NAME"]
    parent_lock = read(CHINA/"prelock.json")
    parent_blind = read(CHINA/"blind.json")
    parent_truth = read(CHINA/"association.json")
    with ThreadPoolExecutor(5) as workers:
        calibration = workers.submit(prod["production"], name)
        catalogue = workers.submit(admit["asf_bursts"], name, admit["CASES"]["3244"]["bounds"])
        ocean = workers.submit(engine["water"])
        bursts = {g:workers.submit(prod["group_headers"], name, g) for g in groups}
        cfg = calibration.result()
        polygons, _ = catalogue.result()
        sea, water_info = ocean.result()
        prepared = {g:f.result() for g,f in bursts.items()}
    assert water_info==parent_lock["water"] and cfg["receipts"]==parent_lock["production"]
    plans = {}
    for g in groups:
        shape, = (row["geom"] for row in polygons if row["id"] == groups[g])
        plan, proof = engine["plan_group"](cfg,prepared[g],sea,shape)
        old = parent_lock["geometry"][str(g)]
        fields = ("object_plan_sha256", "support_and_rd_bounds_sha256", "supported_cells", "object_bytes")
        assert all(proof[x]==old[x] for x in fields)
        plans[g] = plan
    measured = {g:engine["scan_group"](cfg,g,z) for g,z in plans.items()}
    sides = {}
    for g,(_,proof) in measured.items():
        old = parent_blind["read"][str(g)]
        assert [x["sha256"] for x in proof["objects"]] == [x["sha256"] for x in old["objects"]]
        assert proof["bytes"] == old["bytes"]
        sides[g] = proof["bytes"]
    choice = {}
    for arm in parent_blind["blind_arms"]:
        joint = [row for r,_ in measured.values() for row in r[arm]]
        alerts, count = engine["old"]["dedup"](joint)
        count["alarms_sha256"] = engine["digest"](alerts)
        assert count == parent_blind["blind_arms"][arm]
        choice[arm] = alerts

    # Convert adopted projected alarm centers back to the exact original water grid.
    reverse = engine["Transformer"].from_crs(32650,6933,always_xy=True)
    base = choice["same_frequency"]
    filtered = {"inherited":base}
    by_group = {}
    for g,z in plans.items():
        index = np.asarray([i for i,row in enumerate(base) if row[1]==g],dtype=int)
        positions = np.asarray([base[i][-2:] for i in index],dtype=float).reshape(-1,2)
        xy = np.column_stack(reverse.transform(*positions.T))
        cells = np.floor(xy / engine["STEP"]).astype(int)
        assert all(tuple(c) in z["cells"] for c in cells)
        mask = context_masks(cells, set(z["cells"]))
        by_group[g] = {k:int(v.sum()) for k,v in mask.items()}
        for arm in ARMS:
            filtered.setdefault(arm, []).extend(base[i] for i in index[~mask[arm]])
    for arm in ARMS:
        keep = set(filtered[arm])
        filtered[arm] = [row for row in base if row in keep]
    guard = save(HERE/"blind_receipt.json", dict(group_comparison=by_group, total_inherited=len(base),
                    survivors={k:len(v) for k,v in filtered.items()},
                    new_labels_read_before_lock=False, area_km2=parent_blind["ocean_km2"],
                    bytes_by_group=sides, upstream_blind_sha256=digest(CHINA/"blind.json"),
                    protocol_sha256=digest(HERE/"PROTOCOL_ZH.md")), verify)

    # The existing association function checks the untouched upstream blind receipt.
    results = engine["check_truth"](cache,plans,filtered,digest(CHINA/"blind.json"))
    assert json.loads(json.dumps(results["arms"]["inherited"])) == parent_truth["arms"]["same_frequency"]
    results.pop("expert_receipts")
    save(HERE/"association.json",dict(new_blind_sha256=guard,result=results,
                                     formal_confirmation_scored=False),verify)
    print(by_group, {k:v["same_group_and_window"]["radii_m"][200]["matched"]
                     for k,v in results["arms"].items()},flush=True)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path)
    ap.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if (HERE/FILES[1]).exists()!=args.verify:
        raise ValueError("Check current row-context evidence")
    replay_china(args.cache,args.verify)


if __name__=="__main__":
    main()
