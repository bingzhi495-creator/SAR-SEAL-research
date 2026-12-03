"""Apply independently read optical coverage only after radar ranking is locked."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import binary_closing
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, distance
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
RADIUS=(20.,50.,120.,240.)
ARMS=("rd","opposite_rd","frequency_shift_rd","short_aperture","inverse_phase_aperture","gec")
READER_RADIUS=40.
CORE_RADIUS=17.1


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def pick(d,optical,band,length_key,T):
    admitted=[]
    for row in d[band]:
        if row[length_key] < 40:
            continue
        r,c=row["row"],row["col"]
        assert 0<=r<optical[0] and 0<=c<optical[1]
        admitted.append(T*(c+.5,r+.5))
    return np.asarray(admitted).reshape(-1,2)


def mask_at(xy,mask,transform):
    cc,rr=(~transform)*xy.T
    col,row=np.floor(cc).astype(int),np.floor(rr).astype(int)
    in_bounds=(row>=0)&(row<mask.shape[0])&(col>=0)&(col<mask.shape[1])
    out=np.zeros(len(xy),bool)
    out[in_bounds]=mask[row[in_bounds],col[in_bounds]]
    return out


def overlap(a,b):
    delta=distance.cdist(a,b)
    if not delta.size:
        return np.empty(0,int),np.empty(0,int),np.empty(0)
    huge=(1+min(delta.shape))*(READER_RADIUS+1)
    i,j=linear_sum_assignment(np.where(delta<=READER_RADIUS,delta,huge))
    ok=delta[i,j]<=READER_RADIUS
    return i[ok],j[ok],delta[i[ok],j[ok]]


def match(points,alerts):
    close=distance.cdist(points,alerts[:,1:])
    result={}
    for r in RADIUS:
        if close.size:
            ad=csr_matrix(close<=r)
            n=int((maximum_bipartite_matching(ad,perm_type="column")>=0).sum())
        elif not len(points):
            n=None
        else:
            n=0
        result[str(int(r))]=dict(reference_candidates=len(points),matched=n,emitted=len(alerts))
    return result


def run(optical,scratch,output):
    spec=read(HERE/"source.json")
    lock=read(HERE/"radar_lock.json")
    array=scratch/"radar_rankings.npz"
    assert sha(array)==lock["rankings_sha256"] and not lock["optical_positions_read"]
    assert sha(HERE/"source.json")==lock["source_spec_sha256"]
    with np.load(array,allow_pickle=False) as a:
        core=a["xy_core"]
        arms={k:a[k] for k in ARMS}
    assert lock["independent_of_optical_cells"]==len(core)
    for k,m in arms.items():
        assert np.all(np.diff(m[:,0])<=0.) and len(m)==lock["classical_scores"][k]["candidates"]
    rgb_file=optical/"independent_L2A_rgb_10m.tif"
    scl_file=optical/"independent_L2A_scl_20m.tif"
    with rasterio.open(rgb_file) as rgb:
        assert rgb.crs.to_epsg()==spec["epsg"] and rgb.res==(10.,10.)
        rgb_shape,T=rgb.shape,rgb.transform
    with rasterio.open(scl_file) as scl:
        assert scl.crs.to_epsg()==spec["epsg"] and scl.res==(20.,20.)
        scl_T,scl_label=scl.transform,scl.read(1)
    water=scl_label==6
    forbidden=np.isin(scl_label,(0,1,3,8,9,10,11))
    clear=water | (binary_closing(water,np.ones((3,3),bool))&~forbidden)
    raw_a=read(optical/"optical_reader_a_local.json")
    raw_b=read(optical/"readerB.json")
    a=pick(raw_a,rgb_shape,"candidates","apparent_length_m",T)
    b=pick(raw_b,rgb_shape,"vessels","approx_length_m",T)
    i,j,disagree=overlap(a,b)
    consensus=.5*(a[i]+b[j])
    tree=cKDTree(core)
    physical=tree.query(consensus)[0]<=CORE_RADIUS
    inside=physical & mask_at(consensus,clear,scl_T) & mask_at(a[i],clear,scl_T) & mask_at(b[j],clear,scl_T)
    accepted=consensus[inside]
    # Inspect the class at the original annotation pixels without reporting their coordinates.
    classes=[int(scl_label[int(r),int(c)]) for x,y in consensus for c,r in [(~scl_T)*(x,y)] 
             if 0<=r<scl_label.shape[0] and 0<=c<scl_label.shape[1]]

    strict={}
    sensitivity={}
    for name,proposals in arms.items():
        if len(proposals):
            assert np.all(tree.query(proposals[:,1:])[0] < 1e-6)
        main=proposals[mask_at(proposals[:,1:],clear,scl_T)]
        strict[name]={k:match(accepted,x) for k,x in (
            ("top5",main[:5]),("top20",main[:20]),("z4",main[main[:,0]>=4.]))}
        # Consensus outside the clear support remains exploratory and is not a verification label.
        explored=consensus[physical & ~inside]
        sensitivity[name]={k:match(explored,x) for k,x in (
            ("top5_full",proposals[:5]),("top20_full",proposals[:20]),("z4_full",proposals[proposals[:,0]>=4.]))}
    radar_center=datetime.fromisoformat(lock["radar"]["central_transmit_utc"][1])
    optical_center=datetime.fromisoformat(spec["granule_line_time_utc"])
    report=dict(radar_lock_sha256=sha(HERE/"radar_lock.json"), radar_rankings_sha256=sha(array), optical_tiff_and_readers={
          p.name:sha(p) for p in (rgb_file,scl_file,optical/"optical_reader_a_local.json",optical/"readerB.json")},
          core_sample_count=len(core),cell_area_m2=lock["cell_step_m"]**2,
          core_clear_water_class6_count=int(mask_at(core,water,scl_T).sum()),core_clear_water_with_closing_count=int(mask_at(core,clear,scl_T).sum()),
          optical_tile_clear_class6_pixels=int(water.sum()), optically_independent_full_truth_available=False,
          annotated_candidates=dict(reader_a=len(a),reader_b=len(b),reader_a_ambiguous=len(raw_a["ambiguous"]),
                reader_b_ambiguous=len(raw_b["ambiguous"]),agreed_within_40m=len(i),agreement_distances_m=disagree.tolist(),
                agreed_centre_SCL_classes=dict(Counter(classes)),agreed_on_measured_radar_grid=int(physical.sum()),
                eligible_clear_agreed=len(accepted)),
          optical_granule_first_line_minus_radar_mid_seconds=(optical_center-radar_center).total_seconds(),
          matching=strict,exploratory_agreed_outside_clear_mask_not_admitted=sensitivity,
          no_denominator_for_true_precision_recall_or_false_alarm_rate=True,formal_confirmation_scored=False)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("optical",type=Path)
    p.add_argument("scratch",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"optical_comparison.json")
    a=p.parse_args()
    run(a.optical,a.scratch,a.output)