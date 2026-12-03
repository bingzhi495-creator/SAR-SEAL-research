"""Measured two-source candidate union and bounded calibrated score corrections."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import expit

CELL = 20.
PAIR_M = 120.
SUPPRESS_M = 240.
RD_CUT = -2.3752784729003906
SAR_CUT = -2.211256980895996
ARMS = ("anchor","partner","shuffled")
ALPHA = (0., .5, 1., 2.)
RIDGE = .05
SEED = 12871


@dataclass
class Pool:
    rows: np.ndarray
    from_focus: np.ndarray
    paired: np.ndarray
    gap: np.ndarray
    distance: np.ndarray
    day: str
    pairs_before_suppression: int
    union_before_suppression: int


def suppress(points, score, radius=SUPPRESS_M):
    """One stable 240 m NMS order shared by all ranking conditions."""
    tree=cKDTree(points)
    ignored=np.zeros(len(points),bool)
    kept=[]
    for i in np.argsort(-score,kind="stable"):
        if ignored[i]:
            continue
        kept.append(i)
        ignored[tree.query_ball_point(points[i],radius/CELL)]=True
    return np.asarray(kept,dtype=int)


def merge(rd,focus,day,*,suppress_union=True,joint_nms=SUPPRESS_M):
    my_margin=rd[:,0]-RD_CUT
    their_margin=focus[:,0]-SAR_CUT
    d, near=cKDTree(focus[:,1:]).query(rd[:,1:],distance_upper_bound=(PAIR_M+1e-8)/CELL)
    _, back=cKDTree(rd[:,1:]).query(focus[:,1:],distance_upper_bound=(PAIR_M+1e-8)/CELL)
    usable=np.isfinite(d)
    idx=np.flatnonzero(usable)
    r=idx[back[near[idx]]==idx]
    f=near[r]
    keep_r=np.ones(len(rd),bool)
    keep_f=np.ones(len(focus),bool)
    keep_r[r]=False
    keep_f[f]=False
    sar_wins=their_margin[f] > my_margin[r]
    pair_pos=np.where(sar_wins[:,None],focus[f,1:],rd[r,1:])
    score=np.r_[np.maximum(my_margin[r],their_margin[f]),my_margin[keep_r],their_margin[keep_f]]
    pos=np.vstack((pair_pos,rd[keep_r,1:],focus[keep_f,1:]))
    side=np.r_[sar_wins,np.zeros(keep_r.sum(),bool),np.ones(keep_f.sum(),bool)]
    paired=np.r_[np.ones(len(r),bool),np.zeros(keep_r.sum()+keep_f.sum(),bool)]
    gap=np.r_[np.abs(my_margin[r]-their_margin[f]),np.zeros(keep_r.sum()+keep_f.sum())]
    distance=np.r_[d[r]*CELL,np.zeros(keep_r.sum()+keep_f.sum())]
    rows=suppress(pos,score,joint_nms) if suppress_union else np.arange(len(pos))
    return Pool(np.column_stack((score[rows],pos[rows])),side[rows],paired[rows],gap[rows],distance[rows],
                day,len(r),len(pos))


def candidate_features(pool,arm):
    z=np.tanh(pool.rows[:,0]/2.)
    p=pool.paired
    common=np.column_stack((np.ones(len(z)),z,z*z,pool.from_focus,p))
    extra=np.column_stack((p*np.tanh(pool.gap/2.),p*(1.-pool.distance/PAIR_M)))
    if arm=="anchor":
        extra.fill(0.)
    elif arm=="shuffled":
        rng=np.random.default_rng(np.random.SeedSequence([SEED,int(pool.day)]))
        groups=np.column_stack((pool.from_focus,np.floor(pool.rows[:,0]).astype(int)))
        for grp in np.unique(groups[p],axis=0):
            i=np.flatnonzero(p & np.all(groups==grp,axis=1))
            order=rng.permutation(i)
            extra[order]=extra[np.roll(order,len(order)//2)]
    else:
        assert arm=="partner"
    return np.column_stack((common,extra))


def fit_linear(x,y):
    n_positive=int((y==1).sum())
    n_negative=int((y==-1).sum())
    if min(n_positive,n_negative)<5:
        raise ValueError("Insufficient genuine labels in a spatial training fold")
    weights=np.where(y==1,.5/n_positive,.5/n_negative)
    def objective(w):
        margin=y*(x@w)
        regular=np.r_[0.,w[1:]]
        value=np.dot(weights,np.logaddexp(0.,-margin))+.5*RIDGE*(regular@regular)
        jac=-(weights*y*expit(-margin))@x+RIDGE*regular
        return value,jac
    fit=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                 options={"maxiter":160,"ftol":1e-12,"gtol":1e-8},args=())
    assert fit.success
    return fit.x,dict(ships=n_positive,nonships=n_negative,steps=int(fit.nit),loss=float(fit.fun))


def corrections(features,weights):
    return 2.*expit(features@weights)-1.