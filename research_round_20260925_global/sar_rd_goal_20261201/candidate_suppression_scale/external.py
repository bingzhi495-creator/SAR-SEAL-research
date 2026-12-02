"""Replay suppression on two historical Danish public RD grids; return aggregate counts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import from_wkb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scandinavia_candidate_union"))
from materialize import DATA, PROJECT, DAYS, domain, ring_sum, score_grid
from score_stage import matching_graph, assign

CACHE = DATA / HERE.name / "external"
GATES = (120, 200, 240)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            value.update(data)
    return value.hexdigest()


def scan(day, mode="z3"):
    """Suppression uses z3 throughout. Other modes serve october_external_proposal_order."""
    meta, cache = domain(day)
    arrays = []
    for group, entry in zip(meta["groups"], meta["parts"]):
        for part_index, part in enumerate(entry["parts"]):
            suffix = f"{group}_12_{part['part']}" if day == DAYS[0] else part["suffix"]
            with np.load(cache / str(group) / f"sea_{suffix}.npz") as z:
                mask, power, focus = z["mask"], z["power"], z["reference"]
                xy = np.full((*mask.shape, 2), np.nan)
                xy[mask] = z["xy"]
            valid = mask & np.isfinite(power) & (power > 0) & np.isfinite(focus) & (focus > 0)
            n = ring_sum(valid.astype(np.int32))
            core = ndimage.binary_erosion(valid, structure=np.ones((3,3))) & (n >= 100)
            assert int(core.sum()) == part["searched_cells"]
            score = score_grid(power, valid, core, n)
            choose = core & (score > 0)
            if mode in ("z3", "raw3"):
                field = score if mode == "z3" else np.where(core, power, -np.inf)
                choose &= field == ndimage.maximum_filter(field, size=3, mode="constant", cval=-np.inf)
            elif mode != "all_positive":
                raise ValueError(mode)
            r,c = np.nonzero(choose)
            arrays.append(np.column_stack((np.full(r.size,group), np.full(r.size,part_index), r, c,
                                           xy[r,c,0], xy[r,c,1], score[r,c])))
    return np.concatenate(arrays), meta


def suppress(arr, scores, radius):
    order = np.lexsort((arr[:,3], arr[:,2], arr[:,1], arr[:,0], -scores))
    xy = arr[:,4:6]
    tree = cKDTree(xy)
    unavailable = np.zeros(len(arr), bool)
    keep = []
    for i in order:
        if unavailable[i]:
            continue
        keep.append(i)
        unavailable[tree.query_ball_point(xy[i], radius)] = True
    result = np.asarray(keep)
    assert not cKDTree(xy[result]).query_pairs(radius)
    return result


def loc_score(arr, ids, scores):
    return np.column_stack((arr[ids][:,[0,4,5]], scores[ids]))


def prepare(day):
    raw, meta = scan(day)
    z = raw[:,-1]
    old = suppress(raw,z,240)
    hard = suppress(raw,z,120)
    soft_z = z - np.log(2.)
    soft_z[old] = z[old]
    soft = suppress(raw,soft_z,120)
    sets = {k:loc_score(raw,ids,s) for k,ids,s in (
        ("hard240",old,z),("hard120",hard,z),("two_radius",soft,soft_z))}
    with np.load(DATA/"scandinavia_candidate_union"/f"blind_{day}.npz") as archive:
        np.testing.assert_array_equal(archive["classic_before"],raw[:,[0,4,5]])
        np.testing.assert_array_equal(archive["classic_after"],sets["hard240"][:,:3])
    sets["before"] = loc_score(raw,np.lexsort((raw[:,3],raw[:,2],raw[:,1],raw[:,0],-z)),z)
    caps = read(HERE.parent/"scandinavia_candidate_context/blind.json")["dates"][day]["caps"]
    path = CACHE / f"peaks_{day}.npz"
    np.savez_compressed(path, **sets)
    return dict(sha256=sha(path), full_raw_coordinate_order_reproduced=True,
                original_after_nms_position_and_order_reproduced=True,
                area_km2=meta["combined_exposure_km2"], searched_cells=meta["summed_searched_native_cells"],
                low=caps["low"], medium=caps["medium"], n={k:len(a) for k,a in sets.items()})


def module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ordinary_references(day):
    meta, _ = domain(day)
    sys.path.append(str(PROJECT/"tools_local"))
    if day == DAYS[0]:
        folder = PROJECT / "denmark_rd_blind_search/private/new"
        domains = {g:from_wkb((folder/f"domain_{g}.wkb").read_bytes()) for g in meta["groups"]}
        sys.path.insert(0,str(PROJECT / "source_sea_background"))
        assess = module("historic_april_assess", PROJECT / "source_sea_background/assess.py")
        refs, crc = assess.load_references(domains)
        old = read(PROJECT/"source_sea_background/results.json")
        assert crc == old["historical_archive_crc32"] and len(refs) == old["unique_reference"] == 34
    else:
        from pyproj import Transformer
        folder = DATA / "october_independent_pass/private"
        domains = {g:from_wkb((folder/f"domain_{g}.wkb").read_bytes()) for g in meta["groups"]}
        scoring = module("historic_october_score", PROJECT / "october_reference_scoring/score.py")
        inst = scoring.read_instrument(DATA/"october_focus_reference/private/matched_bursts.geojson",meta["groups"])
        records, crc, n = scoring.collect(DATA/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip",
                                         [v[1] for v in inst.values()])
        refs, cohort = scoring.references(records,inst,domains,Transformer.from_crs(4326,3035,always_xy=True).transform)
        old = read(PROJECT/"october_reference_scoring/results.json")
        assert crc == old["day_archive_crc32"] and n == old["rows_streamed"] and cohort == old["cohort"] and len(refs) == 14
    # All identifiers disappear at this boundary, pending only in-memory matching.
    return {i:entry for i,entry in enumerate(refs.values())}


def evaluate(a, refs, caps):
    points = a[:,:3]
    edges, near = matching_graph(points,refs)
    out = {}
    for rule, n in (("low",caps["low"]),("medium",caps["medium"]),("z4",int((a[:,3]>=4).sum())),("all",len(a))):
        assert n == 0 or a[n-1,3] >= a[-1,3]
        if rule == "z4":
            assert np.all(a[:n,3] >= 4) and np.all(a[n:,3] < 4)
        eligible = {e:d for e,d in edges.items() if e[1] < n}
        out[rule] = dict(alarms=n, by_association_radius_m={})
        for r in GATES:
            row, _ = assign(points[:n],eligible,len(refs),r,False)
            out[rule]["by_association_radius_m"][str(r)] = row
    out["all"]["nearest_same_burst_bins_0_120_200_240_360_above"] = np.bincount(
        np.searchsorted([120,200,240,360],near), minlength=5).tolist()
    return out


def score(day, reg, refs=None):
    path = CACHE/f"peaks_{day}.npz"
    assert sha(path) == reg["sha256"]
    if refs is None:
        refs = ordinary_references(day)
    with np.load(path) as sets:
        tests = {k:evaluate(sets[k],refs,reg) for k in sets.files}
        baseline = sets["hard240"]
        for k in sets.files:
            current = sets[k]
            for method in ("low","medium","z4","all"):
                count = tests[k][method]["alarms"]
                oldcount = tests["hard240"][method]["alarms"]
                newrows = set(map(tuple,current[:count,:3]))
                oldrows = set(map(tuple,baseline[:oldcount,:3]))
                tests[k][method]["locations_common_with_original"] = len(newrows & oldrows)
    hist = read(HERE.parent/"scandinavia_candidate_union"/f"results_{day}.json")
    for arm,oldkey in (("before","classic_before"),("hard240","classic_after")):
        for r in map(str,GATES):
            old = hist["scores"][oldkey][r]
            assert tests[arm]["all"]["by_association_radius_m"][r]["matches"] == old["matches"]
    for r in map(str,GATES):
        assert tests["hard240"]["low"]["by_association_radius_m"][r]["matches"] == hist["scores"]["classic_low"][r]["matches"]
    return dict(reference_count=len(refs), blind=reg, methods=tests,
                reproduced_old_full_and_low_at_three_gates=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare","score","merge"))
    parser.add_argument("--day",choices=DAYS)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    if args.action == "merge":
        save(HERE/"external.json",dict(complete=True, temporal_scope="retrospective historical civilian",
             dates={d:read(CACHE/f"counts_{d}.json") for d in DAYS},true_whole_sea_precision=None,
             true_false_alarm_density=None))
    else:
        assert args.day
        path = CACHE/f"receipt_{args.day}.json"
        if args.action == "prepare":
            save(path,prepare(args.day))
        else:
            save(CACHE/f"counts_{args.day}.json",score(args.day,read(path)))


if __name__ == "__main__":
    main()
