"""Check metric geolocation and candidate retention without changing the fixed detector."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from pyproj import Transformer


HERE=Path(__file__).resolve().parent
RADS=(120,200,240)
GRID_TO_WGS=Transformer.from_crs(6933,4326,always_xy=True)


def close(points, ref, geod):
    arr=np.asarray(points).reshape(-1,2).T
    return geod.inv(np.full(len(arr[0]),ref[0]),np.full(len(arr[0]),ref[1]),*arr)[2]


def distribution(rows):
    return None if not len(rows) else [round(float(x),6) for x in np.percentile(rows,[0,50,100])]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def signed_result(r,base):
    def exact(fi,src,geo,prod,native,broad,strict,plans,nor,gate,candidates,data):
        ref,_=base["unique_reference"](data,fi,src,geo,broad,native)
        s,cell,pnt,*_=ref
        own=plans[s]
        point=np.asarray(fi["WGS_LOCAL"].transform(*pnt))
        geod=fi["EARTH"]
        back=Transformer.from_crs(32635,4326,always_xy=True)
        own_center=np.asarray(cell)*250+125
        centers=np.asarray(list(broad))*250+125
        all_ll=np.column_stack(geo.inverse(*centers.T))
        external_ll=np.column_stack(GRID_TO_WGS.transform(*centers.T))
        sig=close(all_ll,pnt,geod)
        p_centers=np.column_stack(fi["GRID_LOCAL"].transform(*centers.T))
        d_m=np.linalg.norm(p_centers-point,axis=1)
        pilot=np.abs(sig-d_m)
        all_same=np.asarray([broad[c][1]==s for c in broad])
        count=max(1,int((sig <= 750).sum()))
        ridx=np.argsort(sig)[:count]
        choice=next(i for i,c in enumerate(broad) if c==cell)
        geographic_consistency=close(external_ll,tuple(all_ll[choice]),geod)[choice]
        roundtrip=np.asarray(geo.equal_area(*pnt))-np.asarray(
            Transformer.from_crs(4326,6933,always_xy=True).transform(*pnt))
        x,y=own_center
        coords=np.array([[x-125,y-125],[x-125,y+125],[x+125,y-125],[x+125,y+125]])
        mapcoords=np.column_stack(geo.inverse(*coords.T))
        box=geod.inv(*mapcoords[[0,0]].T,*mapcoords[[2,1]].T)[2]
        half=geod.inv(*np.repeat(all_ll[choice,None],4,axis=0).T,*mapcoords.T)[2]
        inside=np.asarray(geo.equal_area(*pnt))-own_center
        expected={"own_center_distance_ellipsoid_m":round(float(sig[choice]),6),
            "own_center_distance_utm35n_m":round(float(d_m[choice]),6),
            "nearest_all_centres_ellipsoid_m":round(float(sig.min()),6),
            "nearest_same_window_centres_ellipsoid_m":round(float(sig[all_same].min()),6),
            "nearest_750m_max_utm_and_geodesic_distance_diff_m":round(float(pilot[ridx].max()),6),
            "custom_CEA_and_PROJ_grid_center_offset_ellipsoid_m":round(float(geographic_consistency),9),
            "custom_CEA_and_PROJ_AIS_offset_projected_m":round(float(np.linalg.norm(roundtrip)),9),
            "actual_grid_cell_width_then_height_ellipsoid_m":[round(float(v),6) for v in box],
            "own_cell_center_corner_max_distance_ellipsoid_m":round(float(max(half)),6),
            "AIS_is_inside_own_cell_by_both_projections":bool(np.max(abs(inside))<=125 and np.max(abs(inside-roundtrip))<=125),
            "distance_from_AIS_to_nearest_centre_with_geod_under_radius":{
                r:{"all_windows":int((sig<=r).sum()),"same_window":int(((sig<=r)&all_same).sum())}
                for r in RADS}}
        table=base["score_boxes"](base["detector_power"](base["_CAPTURE"][s][0]),
                 [own["limits"][own["grid"].index(cell)]],nor,gate)[0]
        f,sl=table["native_frequency"],table["native_range"]
        before=base["_CAPTURE"][s][1]
        parent=lambda a:a[1]==0 and a[2]==s and a[3]==f and a[4]==sl
        # Raw scan rows still carry the placeholder temporal index; this wrapper knows their actual slice.
        raw_matches=[a for a in before if a[3]==f and a[4]==sl]
        original_own=[a for a in raw_matches if np.linalg.norm(
            np.asarray(a[-2:])-np.asarray(fi["GRID_LOCAL"].transform(*own_center)))<.001]
        events={}
        for method,alarms in candidates["measured"].items():
            retained=[a for a in alarms if parent(a)]
            same_window=[a for a in alarms if a[2]==s]
            xy=np.asarray([a[-2:] for a in retained],dtype=float).reshape(-1,2)
            p_dist=close(np.column_stack(back.transform(*xy.T)),pnt,geod)
            window_distance=close(np.column_stack(back.transform(*np.asarray(
                [a[-2:] for a in same_window],dtype=float).reshape(-1,2).T)),pnt,geod)
            events[method]=dict(original_peak_survives_exact_native_and_spatial_dedup=bool(retained),
                original_peak_equals_own_cell_after_dedup=bool(retained and original_own and
                       np.linalg.norm(np.asarray(retained[0][-2:])-np.asarray(original_own[0][-2:]))<.001),
                original_exact_peak_retained_distance_ellipsoid_m=distribution(p_dist),
                nearest_same_window_retained_alarm_distance_ellipsoid_m=(
                    round(float(window_distance.min()),6) if len(window_distance) else None),
                original_peak_equivalent_grid_cells_before_dedup=len(raw_matches),
                own_cell_alarm_exists_in_original_raw_proposals=bool(original_own))
        result=dict(base_diagnosis_sha256=digest(HERE/"diagnosis.json"),
            blind_replay_sha256=digest(HERE/"blind_replay.json"),ground_projection=expected,
            same_native_peak_retention=events, uses_original_detector_weighting=True,
            original_blind_or_matching_rules_changed=False, coordinates_or_identities_saved=False)
        base["save"]("distance_and_dedup.json",result)
        print(json.dumps(result,sort_keys=True),flush=True)
        return r(fi,src,geo,prod,native,broad,strict,plans,nor,gate,candidates,data)
    return exact


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("data_root",type=Path)
    args=a.parse_args()
    main=runpy.run_path(str(HERE/"study.py"))["run"]
    scope=main.__globals__
    scope["analyze"]=signed_result(scope["analyze"],scope)
    main(args.data_root)
