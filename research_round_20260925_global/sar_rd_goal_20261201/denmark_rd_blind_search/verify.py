"""Verify lattice geometry, suppression, aggregate accounting and degenerate controls."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import convolve2d
from scipy.spatial import cKDTree
from shapely import covers, points
from associate import associate, read_frozen
from search import CHANNELS, SETTINGS, HERE, box_sum, domain_geometry, ring_sum, score_grid, write_json


def unit_checks():
    rng = np.random.default_rng(223)
    a = rng.normal(size=(24, 30))
    for w in (3, 5, 13):
        assert np.allclose(box_sum(a,w), convolve2d(a, np.ones((w,w)),mode="same"))
    r,c = np.indices((15,16))
    xy = np.stack((10*c+r, c+12*r),axis=2)
    m = np.ones((15,16), bool)
    m[[0,-1],:] = False
    m[:,[0,-1]] = False
    m[7,6:10] = False
    p, area = domain_geometry(xy,m)
    assert p.is_valid and np.isclose(p.area,m.sum()*119) and np.isclose(area,p.area) and len(p.interiors)==1
    v = np.ones((20,18))
    ok = np.ones(v.shape, bool)
    assert not np.isfinite(score_grid(v,ok,ok,ring_sum(ok.astype(int)))).any()
    ref = {"a":{1:np.array([0.,0.])},"b":{1:np.array([3.,0.])}}
    q = np.array([[1,1.,0.],[1,-2.,0.],[2,0.,0.]])
    idx, distances = associate(q,ref,2.1)
    assert len(idx)==2 and np.allclose(sorted(distances),[2,2])
    assert not associate(q[:1],{"c":{2:np.array([1.,0.])}},2)[0]


def main():
    unit_checks()
    log, domains, arr = read_frozen()
    observed = json.loads((HERE/"results.json").read_text())
    count = observed["unique_evaluable_references"]
    assert observed["true_precision"] is None and observed["true_false_alarm_rate"] is None
    checks = 0
    for ci,c in enumerate(CHANNELS):
        for si,s in enumerate(SETTINGS):
            a = arr[(arr[:,0]==ci)&(arr[:,1]==si),2:]
            row = observed["outcomes"][c][s]
            assert len(a) == row["alarms"] == log["counts"][c]["settings"][s]["alarms"]
            if c=="constant":
                assert len(a)==0
            if si:
                assert len(a)<=log["low_medium_alarm_caps"][si-1]
            if len(a)>1:
                assert not cKDTree(a[:,1:]).query_pairs(240)
            for group, domain in domains.items():
                subset = a[a[:,0]==group]
                if len(subset):
                    assert np.all(covers(domain,points(subset[:,1:])))
            for radius in (120,240):
                res=row[f"within_{radius}m"]
                n=res["reference_matches"]
                assert n+res["unmatched_evaluable_references"]==count
                assert n+res["unassociated_alerts"]==len(a)
                assert sum(res["matches_by_retained_burst"].values())==n
            assert row["within_120m"]["reference_matches"]<=row["within_240m"]["reference_matches"]
            checks += 1
    write_json(HERE/"verification.json",dict(analytic_geometry_and_holes=True, window_convolution=True,
        assignment_cardinality_synthetic=True, clear_separation_and_domain_membership=True,
        constant_control_empty=True, both_radii_conserved=True, settings_checked=checks))


if __name__=="__main__":
    main()
