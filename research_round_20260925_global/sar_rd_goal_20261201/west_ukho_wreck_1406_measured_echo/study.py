"""Measure actual public RD/focused responses near a predeclared maritime chart point."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree


DAY_1, DAY_2 = "20200824", "20200910"
RADIUS = (50,120,200)
ARMS = ("rd","focused")


def admits(domain, support):
    return bool(domain.any() and np.count_nonzero(domain & support) >= .90*domain.sum())


def peak(values, keep):
    if not keep.any() or not np.isfinite(values[keep]).all():
        raise ValueError("Peak requires a finite nonempty common region")
    take = np.flatnonzero(keep)
    idx = int(take[np.argmax(values[take])])
    return idx,float(values[idx]-np.median(values[take]))


def write(path, obj):
    path.write_bytes((json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))


class OrdinaryGrid:
    def __init__(self, archive, folder, origin):
        self.ordinary = archive["ordinary"]
        self.folder = folder
        self.origin = origin
        self.files = set(json.loads((folder/"grid.json").read_bytes())["files"])

    @lru_cache(maxsize=8)
    def block(self, name):
        with np.load(self.ordinary(self.folder/name),allow_pickle=False) as grid:
            return grid["offset"],grid["domain"],np.stack([grid[n] for n in ARMS])

    def values(self, xy):
        out = np.full((2,len(xy)),np.nan)
        rc = np.floor((xy-self.origin)/[20,-20]).astype(int)[:,::-1]
        blocks = rc//512
        for block in np.unique(blocks,axis=0):
            name = f"{block[0]*512}_{block[1]*512}.npz"
            if name not in self.files:
                continue
            where = np.flatnonzero((blocks==block).all(axis=1))
            origin,mask,value = self.block(name)
            relative = rc[where]-origin
            inside = ((relative>=0)&(relative<mask.shape)).all(axis=1)
            where, relative = where[inside],relative[inside]
            r,c = relative.T
            use = mask[r,c]
            out[:,where[use]] = value[:,r[use],c[use]]
        return out


def paired(x,y,geo_mask,shared):
    support = geo_mask & shared & np.isfinite(x) & np.isfinite(y)
    if not admits(geo_mask,support):
        return dict(valid_samples=int(support.sum()),passes_support=False)
    _,a = peak(x,support)
    _,b = peak(y,support)
    return dict(valid_samples=int(support.sum()),passes_support=True,
                nominal_contrast=a,offset_contrast=b,difference=a-b)


def source_sites(archive, chart, notice, data):
    observations, geoms, nearest_xy = {},{},{}
    grid_convert = archive["origin"].__globals__["utm"]
    for day in (DAY_1,DAY_2):
        path = archive["ordinary"](data/"paired_dense_teacher"/f"{day}_calls.npz")
        with np.load(path,allow_pickle=False) as bank:
            all_calls = bank["ordinary"]
        expected = {DAY_1:7591,DAY_2:23015}
        if len(all_calls)!=expected[day]:
            raise ValueError("Historical proposal set modified")
        origin = archive["origin"](data,day,all_calls)
        coords = archive["points"](all_calls,origin)
        tree = cKDTree(coords)
        mask = archive["mask_query"](data,day,origin)
        grid = OrdinaryGrid(archive,data/"dense_later_replay"/day,origin)
        observations[day],geoms[day] = {},{}
        for name,lonlat in notice["SITES"].items():
            site = np.array(grid_convert(*lonlat))
            geometry = chart["measure_geometry"](site,origin,mask)
            _,distances,xy,supported,center = geometry
            nearest, k = tree.query(site)
            table = {}
            all_values = {r:grid.values(pos) for r,pos in xy.items()}
            for r in all_values:
                if not np.array_equal(np.isfinite(all_values[r]).all(axis=0),supported[r]):
                    raise ValueError("Depth-independent stored source mask differs from the documented grid")
            for radius in RADIUS:
                domain=distances<=radius
                expected, valid, qualifies, supports = chart["groups_on_disk"](geometry,radius)
                out = dict(geometrical_cells=expected,own_water_cells=valid,
                           passes_own_support=bool(qualifies),arms={})
                for j,field in enumerate(ARMS):
                    x = all_values["true"][j]
                    arms = {arm: paired(x,all_values[arm][j],domain,supported["true"] & supported[arm])
                            for arm in supports if supports[arm][1]}
                    inner = domain & supported["true"]
                    idx, ratio = peak(x,inner)
                    meta = dict(diagnostic_own_contrast=ratio,distance_peak_from_chart_m=float(distances[idx]),
                                paired_controls=arms)
                    if nearest<=radius:
                        meta["peak_distance_to_nearest_existing_proposal_m"] = float(np.linalg.norm(xy["true"][idx]-coords[k]))
                        at = np.argmin(np.linalg.norm(xy["true"]-coords[k],axis=1))
                        if np.allclose(xy["true"][at],coords[k],rtol=0,atol=1e-6) and inner[at]:
                            meta["proposal_minus_peak_grid_value"] = float(x[at]-x[idx])
                    out["arms"][field]=meta
                table[str(radius)] = out
            if name=="official_2020_wreck_approximate":
                nearest_xy[day] = coords[k]
            observations[day][name] = dict(nearest_stored_proposal_distance_m=float(nearest),windows=table)
            geoms[day][name] = geometry
        grid.block.cache_clear()
    separation = float(np.linalg.norm(nearest_xy[DAY_1]-nearest_xy[DAY_2]))
    return observations,geoms,separation


def pair_repeat(values, positions, keep):
    if not keep.any():
        raise ValueError("No shared position for repeat peak diagnostic")
    ans = {}
    peaks, strength = zip(*(peak(v,keep) for v in values))
    for name,b in (("same",positions[peaks[0]]-positions[peaks[1]]),
                   ("reflect",positions[peaks[0]]+positions[peaks[1]])):
        length = float(np.linalg.norm(b))
        ans[name] = dict(peak_distance_m=length,peak_both_at_least_8db=bool(min(strength)>=8),
                         passes=bool(min(strength)>=8 and length<=20.))
    ans["contrasts_db"] = strength
    return ans


def pair_result(views, geometry):
    sites, dist, pos, known, centers = geometry
    disk = dist<=120
    relative = pos["true"]-sites["true"]
    table = {"shared":{},"member":{}}
    for name in sites:
        vals = views[name]
        common = known[name] & np.isfinite(vals).all(axis=0)
        if centers[name] and admits(disk,common):
            table["member"][name] = pair_repeat(vals,relative,disk&common)
        if name=="true":
            continue
        native = views["true"]
        common &= known["true"] & np.isfinite(native).all(axis=0)
        if centers["true"] and centers[name] and admits(disk,common):
            by_view = [pair_repeat(n,relative,disk&common) for n in (native,vals)]
            table["shared"][name] = dict(n_samples=int(np.sum(disk&common)),native=by_view[0],control=by_view[1])
    return table


def real_grd(public, geometries, scratch):
    source = json.loads((public/"west_grd_novelty/sources.json").read_bytes())
    opposite = json.loads((public/"west_opposite_track_assets/assets.json").read_bytes())
    recovered = runpy.run_path(str(public/"west_residual_facility_two_keys_recovery/recover.py"))
    records = []
    def group_definitions():
        for day in (DAY_1, DAY_2):
            groups = source[day]["groups"]
            yield day+"-current",groups[2]
            yield day+"-prior12",groups[0]
        for case in opposite["cases"][DAY_2]["groups"]:
            if int(case["relative_orbit"])==103:
                yield "asc103-"+case["date"],[opposite["assets"][k] for k in case["products"]]
    keys = dict(group_definitions())
    sites, distances, xy, _, _ = geometries
    sizes = {name:len(xy[name]) for name in xy}
    all_xy = np.vstack([xy[k][distances<=120] for k in xy])
    actually_sampled = distances<=120
    used = int(actually_sampled.sum())
    def measure(item):
        name, assets = item
        actual = np.full(len(all_xy),np.nan)
        receipts = []
        chosen = None
        api = recovered["reader_function"](receipts)
        for asset in assets:
            if np.isfinite(actual).all():
                break
            vals, _ = api(asset,31,all_xy,scratch)
            # Each reported member uses one product so that DN values stay comparable.
            if np.isfinite(vals).sum()>np.isfinite(actual).sum():
                chosen = asset["product"]
                actual = vals
        chosen = chosen if np.isfinite(actual).any() else None
        normalized = {}
        for k,site in enumerate(sizes):
            row = np.full(sizes[site],np.nan)
            row[actually_sampled] = actual[k*used:(k+1)*used]
            normalized[site] = row
        return dict(group=name,product_selected=chosen,attempts=receipts,views=normalized)

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(measure,keys.items()))
    pairs = {}
    lookup = {i["group"]:i["views"] for i in records}
    for before,after in ((DAY_1+"-prior12",DAY_1+"-current"),(DAY_2+"-prior12",DAY_2+"-current")):
        arrays={name:np.stack((lookup[before][name],lookup[after][name])) for name in sizes}
        pairs[before+" to "+after]=pair_result(arrays,geometries)
    dates = [k for k in keys if k.startswith("asc103")]
    arrays={name:np.stack([lookup[d][name] for d in dates]) for name in sizes}
    pairs["opposite_track_103"]=pair_result(arrays,geometries)
    for rec in records:
        rec["coverage_counts"]={name:int(np.isfinite(x).sum()) for name,x in rec.pop("views").items()}
    return dict(groups=records,relative_location_comparisons=pairs,
                actual_network_bytes=sum(x["network_bytes"] for row in records for x in row["attempts"]))


def main(data, public, destination):
    entry = runpy.run_path(str(public/"west_ukho_wreck_1406_admission/study.py"))
    archive = runpy.run_path(str(public/"west_dated_fixed_catalog/catalog_audit.py"))
    chart = runpy.run_path(str(public/"west_chart_nonship_linkage/study.py"))
    sampled,geo,nearest_separation = source_sites(archive,chart,entry,data)
    name = "official_2020_wreck_approximate"
    with TemporaryDirectory(prefix="west_wreck_test_",dir=data) as tmp:
        focused = real_grd(public,geo[DAY_2][name],Path(tmp))
    write(destination,dict(history=sampled,public_vh=focused,added_formal_scoreable_area_km2=0,
                           nearest_proposals_across_days_separation_m=nearest_separation,
                           no_object_identity_labels_opened=True,no_detector_calls_changed=True,
                           protocol_sha256=sha256(Path(__file__).with_name("PROTOCOL_ZH.md").read_bytes()).hexdigest()))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("data","public","destination"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    main(args.data,args.public,args.destination)
