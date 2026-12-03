"""Register group 25 and test its static calibration within and across bursts."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from measure import HERE, echo_readouts, load, prepare, read_signal, save, statistics
from profiles import features, ridge_out_of_fold, swap_shapes, train_ridge
from read_public import public_geometry, read_calibration, read_orbit

LATER=25
LOCK=HERE/"lock_25.json"


def matrix(project,group,signal,lock,orb,cal):
    xyz,fold,record=public_geometry(project,group)
    assert record==lock["support"]
    rc,_,clock,pkt=read_signal(signal,group)
    cp,ip,okay,_,rr=echo_readouts(xyz,clock,rc,pkt,cal,orb)
    valid=np.isfinite(cp).all(1)&(cp>0).all(1)&np.isfinite(ip).all(1)&(ip>0).all(1)
    xyz=xyz[okay][valid]
    fold=fold[okay][valid]
    dist=rr[valid]
    time=clock.mean(axis=1)
    med=time[2]
    radial=orb(med)/np.linalg.norm(orb(med))
    direction=orb(med,1)-np.dot(orb(med,1),radial)*radial
    direction/=np.linalg.norm(direction)
    y=(xyz-orb(med))@direction
    chosen=[0,1,3,4]
    relative=time[chosen]-med
    natural=features(cp[valid][:,chosen],dist,relative)
    common=natural[:,:3]
    variants=dict(measured=natural,
                  score_range_only=np.column_stack((common,common[:,2]**2,common[:,0]*common[:,2])),
                  wrong_shape=np.column_stack((common,swap_shapes(natural[:,-2:],dist,fold))),
                  incoherent=features(ip[valid][:,chosen],dist,relative))
    return dict(y=y,xyz=xyz,fold=fold,distance=dist,features=variants,geometric=record["land_grid_count"],supported=len(y))


def run(project,train_file,test_file,output):
    sys.path.insert(0,str(project/"tools_local"))
    saved=load(LOCK)
    old=load(HERE/"lock.json")
    assert saved["burst"]==LATER
    assert saved["transfer_plan_sha256"]==sha256((HERE/"TRANSFER_ZH.md").read_bytes()).hexdigest()
    cal=read_calibration()
    orb,description=read_orbit()
    assert cal==saved["calibration"]==old["calibration"] and description==saved["orbit"]==old["orbit"]
    train=matrix(project,LATER,train_file,saved,orb,cal)
    test=matrix(project,10,test_file,old,orb,cal)
    f=train["fold"]
    n=[int((f==i).sum()) for i in range(4)]
    summary=dict(train_geometric=train["geometric"],train_measured=train["supported"],train_measured_by_fold=n,
                 heldout_burst_geometric=test["geometric"],heldout_burst_measured=test["supported"],
                 no_AIS_labels=True,formal_confirmation_scored=False,
                 cross_burst_ground_anchor_minimum_distance_m=float(cKDTree(train["xyz"]).query(test["xyz"])[0].min()))
    if len(f)<32 or min(n)<4:
        save(output,dict(summary,measured_qualification_failed=True))
        return
    yt,ys=train["y"],test["y"]
    distance=train["distance"]
    good=(test["distance"]>=np.min(distance))&(test["distance"]<=np.max(distance))
    arms={}
    for arm,x in train["features"].items():
        same=statistics(ridge_out_of_fold(x,yt,f)-yt)
        u=train_ridge(x,yt,test["features"][arm])-ys
        arms[arm]=dict(group25_spatial_holdout=same, group10_all=statistics(u),
                       group10_matched_slant=statistics(u[good]) if good.any() else None)
    save(output,dict(summary,geometry_phase="same public development acquisition",
                     heldout_burst_in_train_slant_support=int(good.sum()),
                     train_target_span_m=float(np.ptp(yt)),heldout_target_span_m=float(np.ptp(ys)),
                     arms=arms,ground_vessel_positions_corrected=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","compute"))
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--train-signal",type=Path)
    p.add_argument("--test-signal",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"transfer_results.json")
    a=p.parse_args()
    if a.stage=="prepare":
        prepare(a.project,LOCK,LATER)
    else:
        run(a.project,a.train_signal,a.test_signal,a.output)

