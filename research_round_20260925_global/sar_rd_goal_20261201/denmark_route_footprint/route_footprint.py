"""Replay clipped local-focus routing windows on two completed public development acquisitions."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
DAYS = ("20240403", "20241026")
RADII = (240, 360, 600)
MULTIPLIERS = (1, 5, 10, 20, 40)
QUAD_SEGS = 32


def read(path):
    return json.loads(path.read_bytes())


def ordered_union(a, b):
    n = min(len(a), len(b))
    all_rows = np.vstack((np.stack([a[:n], b[:n]], axis=1).reshape(-1, 3), a[n:], b[n:]))
    _, keep = np.unique(all_rows, return_index=True, axis=0)
    return all_rows[np.sort(keep)]


def candidate_rank(bank, reference, radius):
    group_ids = bank[:,0].astype(int)
    ranks = np.full(len(reference), len(bank)+1, dtype=int)
    for g in np.unique(group_ids):
        ii = np.flatnonzero(group_ids==g)
        tree = cKDTree(bank[ii,1:])
        for j, entries in enumerate(reference.values()):
            if g in entries:
                nearby = tree.query_ball_point(entries[g], radius)
                if nearby:
                    ranks[j] = min(ranks[j], int(min(ii[nearby]))+1)
    return ranks


def footprint(bank, radius, domains, cores, trees=None, reference=None):
    if trees is None:
        trees = {g:cKDTree(xy) for g,xy in cores.items()}
    pieces = {}
    selected_max = 0
    native = 0
    verified_count = 0
    for g in np.unique(bank[:,0]).astype(int):
        source = bank[bank[:,0]==g,1:]
        coord = shapely.points(source)
        assert shapely.covers(domains[g],coord).all()
        buffer = shapely.buffer(coord, radius, quad_segs=QUAD_SEGS)
        pieces[g] = shapely.intersection(shapely.union_all(buffer), domains[g])
        assert pieces[g].is_valid and not pieces[g].is_empty
        neighbors = trees[g].query_ball_point(source, radius)
        picked = np.unique(np.concatenate([np.asarray(n,dtype=np.int64) for n in neighbors]))
        native += len(picked)
        selected_max = max(selected_max,len(picked))
        # Cross-check a deterministic subset in each burst against a reversed nearest center search.
        subset = np.linspace(0,len(cores[g])-1,min(37,len(cores[g])),dtype=int)
        reverse = cKDTree(source).query(cores[g][subset])[0] <= radius
        np.testing.assert_array_equal(reverse,np.isin(subset,picked))
        verified_count += len(subset)
    ground = shapely.union_all(list(pieces.values())).area / 1e6
    total = sum(p.area for p in pieces.values()) / 1e6
    assert ground<=total+1e-9
    out = dict(ground_union_km2=ground,burst_areas_summed_km2=total,
               selected_native_centers=native,active_bursts=len(pieces),
               max_native_centers_in_one_active_burst=selected_max,
               independent_center_recounts=verified_count)
    if reference is not None:
        out["clipped_polygon_reference_count"] = sum(
            any(g in pieces and pieces[g].covers(Point(*xy)) for g,xy in row.items()) for row in reference.values())
    return out


def domains_and_cores(day,data,project,bank_core):
    # Rebuild from the ordinary 120 m paired-development grids, not from the older alert bundles.
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from search import ring_sum, domain_geometry

    if day==DAYS[0]:
        base = project/"denmark_iw3_repeat/private"
        meta = read(project/"denmark_rd_blind_search/blind_search.json")
    else:
        base = data/"october_independent_pass/private"
        meta = read(project/"october_independent_pass/domain.json")
    domains, cores = {}, {}
    admitted = 0
    native_area = 0.
    for g, descriptor in zip(meta["groups"],meta["parts"]):
        assert g==descriptor["group"]
        slices, polys = [], []
        for part in descriptor["parts"]:
            part_name = f"{g}_12_{part['part']}" if day==DAYS[0] else part["suffix"]
            with np.load(base/str(g)/f"sea_{part_name}.npz",allow_pickle=False) as z:
                mask, rd, focused = z["mask"],z["power"],z["reference"]
                xy = np.full((*mask.shape,2),np.nan)
                xy[mask] = z["xy"]
            valid = mask & np.isfinite(rd) & (rd>0) & np.isfinite(focused) & (focused>0)
            core = ndimage.binary_erosion(valid,structure=np.ones((3,3))) & (ring_sum(valid.astype(np.int32))>=100)
            assert int(core.sum()) == part["searched_cells"]
            p, native = domain_geometry(xy,core)
            assert p.is_valid and abs(p.area-native) < max(1e-3, .001*native)
            native_area += native/1e6
            polys.append(p)
            slices.append(xy[core])
        cores[g]=np.vstack(slices)
        domains[g]=shapely.union_all(polys)
        assert abs(domains[g].area/1e6-descriptor["group_union_km2"]) < 1e-6
        np.testing.assert_array_equal(cores[g],bank_core[bank_core[:,0]==g,1:])
        admitted += len(cores[g])
    sea = shapely.union_all(list(domains.values())).area/1e6
    assert admitted==meta["summed_searched_native_cells"] and abs(sea-meta["combined_exposure_km2"])<1e-6
    return domains,cores,sea,native_area


def references(day,domains,data,project):
    if day==DAYS[0]:
        sys.path.insert(0,str(project/"source_sea_background"))
        from assess import load_references

        ref, crc = load_references(domains)
        before = read(project/"source_sea_background/results.json")
        assert crc==before["historical_archive_crc32"] and len(ref)==before["unique_reference"]==34
        assert sum(map(len,ref.values()))==before["reference_burst_pairs"]
        return ref
    sys.path.insert(0,str(project/"october_reference_scoring"))
    from score import collect,read_instrument,references as fetch_refs
    from pyproj import Transformer

    inst = read_instrument(data/"october_focus_reference/private/matched_bursts.geojson",domains.keys())
    archive = data/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip"
    tracks,crc,n = collect(archive,[k[1] for k in inst.values()])
    ref,cohort = fetch_refs(tracks,inst,domains,Transformer.from_crs(4326,3035,always_xy=True).transform)
    before = read(project/"october_reference_scoring/results.json")
    assert crc==before["day_archive_crc32"] and n==before["rows_streamed"] and cohort==before["cohort"]
    return ref


def run(day,data,project):
    info = read(HERE.parent/"scandinavia_candidate_union/blind.json")["dates"][day]
    with np.load(data/"scandinavia_candidate_union"/f"blind_{day}.npz",allow_pickle=False) as z:
        core = z["core"]
        classic,cnn,mixed = z["classic_after"],z["cnn_after"],z["mixed_low"]
        for key, array in (("core",core),("classic_after",classic),("cnn_after",cnn),("mixed_low",mixed)):
            assert len(array)==info["counts"][key]
        np.testing.assert_array_equal(classic[:info["low"]],z["classic_low"])
        np.testing.assert_array_equal(cnn[:info["low"]],z["cnn_low"])
        merged=ordered_union(classic,cnn)
        np.testing.assert_array_equal(np.unique(merged,axis=0),z["union_after"])
    domains,cores,area,native_area = domains_and_cores(day,data,project,core)
    print(day,"mask reconstructed",len(core),flush=True)
    trees = {g:cKDTree(xy) for g,xy in cores.items()}
    ref=references(day,domains,data,project)
    target=math.ceil(.8*len(ref))
    cap=info["low"]
    assert cap==int(area//100)
    arms={"classic":classic,"cnn":cnn,"balanced_union":merged,"original_equal_quota":mixed}
    out={}
    total_polygon_checks=0
    for name,bank in arms.items():
        results={}
        for radius in RADII:
            first=candidate_rank(bank,ref,radius)
            n_reachable=int((first<=len(bank)).sum())
            min_recall_rank=int(np.sort(first)[target-1])
            prefix=sorted(set(min(len(bank),cap*k) for k in MULTIPLIERS))
            selected=None if min_recall_rank>len(bank) or name=="original_equal_quota" else min_recall_rank
            if selected is not None:
                prefix=sorted(set(prefix+[selected]))
            footprints={}
            for n in prefix:
                row=footprint(bank[:n],radius,domains,cores,trees,ref)
                hits=int((first<=n).sum())
                assert hits==row["clipped_polygon_reference_count"], (day,name,radius,n,hits,row["clipped_polygon_reference_count"])
                total_polygon_checks+=len(ref)
                row.update(ground_area_fraction=row["ground_union_km2"]/area,
                           native_center_fraction=row["selected_native_centers"]/len(core),
                           geometric_references_covered=hits)
                footprints[str(n)]=row
            if n_reachable>=target and min_recall_rank<=len(bank):
                assert int((first<min_recall_rank).sum())<target<=int((first<=min_recall_rank).sum())
            results[str(radius)]=dict(all_candidates_geometric_references=n_reachable,
                                      least_prefix_for_80pct_known_reference=selected,
                                      footprints=footprints)
        out[name]=dict(all_candidates=len(bank),radii_m=results)
        print(day,name,"done",flush=True)
    previous=read(HERE.parent/"scandinavia_candidate_union"/f"results_{day}.json")
    for arm, key in (("classic","classic_after"),("cnn","cnn_after"),("balanced_union","union_after")):
        # Window coverage is point-in-route geometry and can share a window between ships.
        assert out[arm]["radii_m"]["240"]["all_candidates_geometric_references"] >= previous["scores"][key]["240"]["matches"]
    return dict(acquisition=day,exposure_projected_km2=area,native_cell_areas_summed_km2=native_area,
                native_core_centers=len(core),acquisition_bursts=len(domains),known_broadcast_vessels=len(ref),
                reference_burst_pairs=sum(map(len,ref.values())),known_target_80pct=target,
                baseline_low_proposals=cap,independent_point_in_clipped_polygon_checks=total_polygon_checks,
                geometry_only=True,whole_sea_precision=None,whole_sea_false_alarm_density=None,
                measured_processing_latency=None,arms=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",choices=DAYS)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--project",type=Path,required=True)
    args=p.parse_args()
    out=run(args.day,args.data,args.project)
    (HERE/f"results_{args.day}.json").write_text(
        json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
