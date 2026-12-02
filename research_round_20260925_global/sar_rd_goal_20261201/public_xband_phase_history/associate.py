"""Independently audit a locked historical harbor sample. Only counts leave the local cache."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
project=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import shapely

from admit import DATA, HERE

BLIND_DIGEST="c65188ac0d4c5873da8dd911e3b1db462ff17636240af30de85c7a042252c7f8"
DISTANCES=(20,50,120)
CASES=("bracket_60s","bracket_30s","bracket_120s","nearest_30s")


def polygons(cache):
    with np.load(cache/"plane_cache.npz",allow_pickle=False) as z:
        xyz=z["xyz"];step=float(z["spacing"]);basis=z["basis"]
    with np.load(cache/"water_domain.npz",allow_pickle=False) as z:
        keep=z["scoreable"];water=z["water"]
        centers=np.stack([z["center_x"],z["center_y"]],axis=-1)
    assert keep.dtype==bool and keep.shape==xyz.shape[:2] and np.all(~keep|water)
    ur=xyz[1,0]-xyz[0,0];uc=xyz[0,1]-xyz[0,0]
    i,j=np.indices(keep.shape)
    fit=xyz[0,0]+i[...,None]*ur+j[...,None]*uc
    err=float(np.linalg.norm(fit-xyz,axis=-1).max())
    assert err<1e-5 and np.allclose([ur,uc],step*basis[[1,0]],atol=1e-7,rtol=0)
    t=Transformer.from_crs(4978,32617,always_xy=True)
    def project(a):
        x,y,_=t.transform(*np.moveaxis(a,-1,0))
        return np.stack([x,y],axis=-1)
    center_err=float(np.linalg.norm(project(xyz)-centers,axis=-1).max())
    assert center_err<1e-5
    # The quadrilateral is the projection of four true common-plane cell corners.
    # Construct all shared vertices once to preserve coincident boundaries exactly.
    i,j=np.indices(np.asarray(keep.shape)+1)
    vertices=project(xyz[0,0]+(i[...,None]-.5)*ur+(j[...,None]-.5)*uc)
    r,c=np.nonzero(keep)
    corners=np.stack([vertices[r,c],vertices[r+1,c],vertices[r+1,c+1],vertices[r,c+1]],axis=1)
    cells=shapely.polygons(corners)
    assert np.all(shapely.is_valid(cells))
    domain=shapely.coverage_union_all(cells)
    areas=shapely.area(cells)
    assert domain.is_valid and abs(domain.area-areas.sum())<1e-4
    assert np.all(shapely.intersects_xy(domain,*centers[keep].T))
    report=dict(scoreable_cells=int(keep.sum()),charted_water_grid_centers=int(water.sum()),
                nominal_common_plane_km2=keep.sum()*step**2/1e6,
                utm_projected_quadrilateral_union_km2=domain.area/1e6,
                single_cell_projected_area_m2_range=[float(areas.min()),float(areas.max())],
                max_plane_affine_error_m=err,max_projected_center_discrepancy_m=center_err)
    return domain,centers[keep],report


def associate(reference,alarms,distance):
    n,m=len(reference),len(alarms)
    hits=0
    if n and m:
        costs=cdist(reference,alarms)
        allowed=costs<=distance
        # One more admissible pair always outweighs any possible sum of valid distances.
        a,b=linear_sum_assignment(np.where(allowed,costs,(min(n,m)+1)*(distance+1)))
        hits=int(allowed[a,b].sum())
    return dict(references=n,alarms=m,matched=hits,missed=n-hits,
                unassociated_alarms=m-hits,reported_reference_fraction=hits/n if n else None)


def endpoint_times(offsets):
    if not len(offsets):
        return None
    maxabs=np.max(np.abs(offsets),axis=1)
    span=offsets[:,1]-offsets[:,0]
    return dict(largest_endpoint_offset_s_min_median_max=[float(a) for a in np.quantile(maxabs,[0,.5,1])],
                sample_span_s_min_median_max=[float(a) for a in np.quantile(span,[0,.5,1])])


def run(cache):
    lock=json.loads((HERE.parent/"phase_history_rd/savannah_water.json").read_bytes())
    blind=cache/"water_blind.npz"
    digest=sha256(blind.read_bytes()).hexdigest()
    assert digest==BLIND_DIGEST==lock["positions_sha256"] and lock["frozen_no_labels"]
    domain,centers,geometry=polygons(cache)
    assert geometry["scoreable_cells"]==lock["n_water_centres_with_36_background"]
    tree=cKDTree(centers);fields={}
    with np.load(blind,allow_pickle=False) as z:
        for k in sorted(z.files):
            data=z[k];arm,budget=k.split("__")
            assert len(data)==lock["alarms"][arm][budget] and data.shape[1]==3
            assert np.isfinite(data).all() and np.all(np.diff(data[:,0])<=0)
            assert np.all(tree.query(data[:,1:])[0]<1e-5)
            fields[k]=data[:,1:]
    result={}
    cvt=Transformer.from_crs(4326,32617,always_xy=True)
    for clock,ref_file in (("short_aperture","anonymous_short_reference.npz"),("full_acquisition","anonymous_reference.npz")):
        desc="reference_short.json" if clock=="short_aperture" else "reference.json"
        reg=json.loads((HERE/desc).read_bytes())
        groups={}
        with np.load(DATA/ref_file,allow_pickle=False) as z:
            for case in CASES:
                ll=z[case+"_ll"];charted=z[case+"_water"];offsets=z[case+"_offsets_s"]
                xy=np.column_stack(cvt.transform(*ll.T)) if len(ll) else np.empty((0,2))
                valid=shapely.intersects_xy(domain,*xy.T)
                assert len(ll)==reg["reference_sets"][case]["common_nominal"]
                groups[case]=dict(inside_nominal=len(ll),inside_nominal_chart=int(charted.sum()),
                                  inside_searched_cells=int(valid.sum()),inside_searched_and_point_chart=int((valid&charted).sum()),
                                  endpoint_times_inside_cells=endpoint_times(offsets[valid]),
                                  scores={a:{str(d):associate(xy[valid],alarms,d) for d in DISTANCES} for a,alarms in fields.items()})
        result[clock]=dict(reference_utc=reg["phase_history_mid_utc"],reference_rules=groups)
    info=dict(blind_positions_sha256=digest,geometry=geometry,reference_sources=["NOAA OCM 2024-12-21, USCG NAIS","US Census TIGER/Line 2024 AREAWATER"],
              primary_clock="short_aperture",primary_time_rule="bracket_60s",comparison_distances_m=list(DISTANCES),
              objective="Maximum number of one-to-one pairs within each gate, then minimum sum of distances. Cell admission precedes matching.",
              cases=result,precision=None,false_alarms_per_square_kilometer=None,
              interpretation="Independent time-supported reported references only. A matched alarm is a geometric association. Unassociated alarms have unresolved identities.")
    (HERE/"association.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path,help="The ordinary local phase_history_rd measurement folder")
    run(p.parse_args().cache)
