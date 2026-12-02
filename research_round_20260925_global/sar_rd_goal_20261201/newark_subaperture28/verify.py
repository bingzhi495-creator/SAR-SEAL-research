"""Independently check the four received blocks, ring scores, fusion, alarm selection, and association."""
from hashlib import sha256
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from pyproj import Geod, Transformer

from compute import HERE, DATA, LOOKS, KINDS, READ, save, signals
from assess import GATES

def literal(iq,p,sign,xyz):
    n, width = iq.shape
    t = p["TxTime"] - p["TxTime"][0]
    d = p["SCSS"][0]
    assert np.all(p["SCSS"] == d)
    f0 = p["SC0"]
    lo = max(np.maximum(f0,p["FX1"]))
    hi = min(np.minimum(f0+(width-1)*d,p["FX2"]))
    first = np.maximum(np.ceil((lo-f0)/d-1e-10).astype(int),0)
    last = np.minimum(np.floor((hi-f0)/d+1e-10).astype(int),width-1)
    m = int(min(last-first+1))
    fx = f0+first*d
    carrier = np.median(fx)
    band = iq[np.arange(n)[:,None],first[:,None]+np.arange(m)]
    range_difference = sum(np.linalg.norm(p[key]-xyz,axis=1)-np.linalg.norm(p[key]-p["SRPPos"],axis=1) for key in ("TxPos","RcvPos"))
    tau = range_difference / 299792458.
    fd = sign*carrier*np.dot(t-t.mean(),tau-tau.mean())/np.dot(t-t.mean(),t-t.mean())
    r = tau.mean()*m*d
    i = int(np.floor(r))
    hz = 1/(n*np.diff(t).mean())
    columns = []
    for j in (i,i+1):
        delay = j/(m*d)
        kernel = np.exp(-sign*2j*np.pi*delay*d*np.arange(m))*np.hanning(m)/np.sqrt(m)
        columns.append((band @ kernel)*np.exp(-sign*2j*np.pi*delay*(fx-carrier)))
    output = []
    for f in (fd/hz,-fd/hz,fd/hz+n//4):
        h = int(np.floor(f))
        components = []
        for k in (h,h+1):
            wrapped = ((k+n//2)%n-n//2)*hz
            direct = np.exp(-2j*np.pi*wrapped*t)*np.hanning(n)/np.sqrt(n)
            components.append(sum(w*abs(direct @ col)**2 for w,col in zip((1-(r-i),r-i),columns)))
        output.append((1-(f-h))*components[0]+(f-h)*components[1])
    return output

def run():
    from compute import OLD
    report = READ(HERE/"results.json")
    locked = READ(HERE/"blind.json")
    iq,p,meta = signals()
    points_error = []; normalized_error = []; n_fusion = 0; n_alarms = 0; n_assoc = 0
    geod = Geod(ellps="WGS84")
    to_ll = Transformer.from_crs(32618,4326,always_xy=True)
    with np.load(OLD/"plane_cache.npz") as source:
        xyz = source["xyz"]
    with np.load(DATA/"water_domain.npz") as dom, np.load(DATA/"scores.npz") as scores, np.load(DATA/"power.npz") as powers, np.load(DATA/"water_blind.npz") as called, np.load(DATA/"reference.npz") as refs:
        wet, mask, x,y = [dom[k] for k in ("water","scoreable","center_x","center_y")]
        focused = scores["focused"][mask]
        focus_correlations = {arm:float(spearmanr(scores[arm][mask],focused).statistic)
                              for arm in scores.files if arm!="focused"}
        r,c = np.nonzero(mask)
        for j,look in enumerate(LOOKS):
            sl = slice(j*64,(j+1)*64)
            block = {k:v[sl] for k,v in p.items()}
            for i in (len(r)//4,3*len(r)//4):
                rr,cc = r[i],c[i]
                direct = literal(iq[sl],block,meta[3],xyz[rr,cc])
                actual = np.array([powers[f"{look}_{k}"][rr,cc] for k in KINDS])
                points_error.extend(abs(direct-actual)/abs(actual))
        assert max(points_error)<5e-5
        for k in powers.files:
            field = powers[k]
            for i in np.linspace(0,len(r)-1,7,dtype=int):
                rr,cc = r[i],c[i]
                lo_r,hi_r=max(0,rr-6),min(mask.shape[0],rr+7)
                lo_c,hi_c=max(0,cc-6),min(mask.shape[1],cc+7)
                sl = np.s_[lo_r:hi_r,lo_c:hi_c]
                row, col = np.mgrid[lo_r:hi_r,lo_c:hi_c]
                ring = wet[sl] & (np.maximum(abs(row-rr),abs(col-cc))>2)
                background = 10*np.log10(field[sl][ring])
                actual = (10*np.log10(field[rr,cc])-background.mean())/background.std()
                normalized_error.append(abs(actual-scores[k][rr,cc]))
        assert max(normalized_error)<1e-7
        for kind in KINDS:
            stack = np.stack([scores[f"{look}_{kind}"][mask] for look in LOOKS])
            np.testing.assert_array_equal(np.median(stack,axis=0),scores[f"median4_{kind}"][mask])
            np.testing.assert_array_equal(np.partition(stack,2,axis=0)[2],scores[f"second_highest4_{kind}"][mask])
            n_fusion+=2*len(r)
        for key in scores.files:
            z = scores[key]
            ij = np.argwhere(mask & (z>0) & (z==maximum_filter(z,3,mode="constant",cval=-np.inf)))
            candidates = sorted(((-float(z[a,b]),int(a),int(b)) for a,b in ij))
            retained = []
            for minus,a,b in candidates:
                xx,yy = x[a,b],y[a,b]
                if all((px-xx)**2+(py-yy)**2>120**2 for _,px,py in retained):
                    retained.append((-minus,xx,yy))
            all_rows = np.array(retained,float).reshape(-1,3)
            for policy, sel in [("cap5",all_rows[:5]),("cap20",all_rows[:20]),("z4",all_rows[all_rows[:,0]>=4])]:
                arm = f"{key}__{policy}"
                np.testing.assert_array_equal(sel,called[arm]);n_alarms+=1
                for rule in refs.files:
                    pts = refs[rule]
                    if len(sel) and len(pts):
                        xx,yy = to_ll.transform(sel[:,1],sel[:,2])
                        n,m = len(sel),len(pts)
                        dist = geod.inv(np.repeat(xx,m),np.repeat(yy,m),np.tile(pts[:,0],n),np.tile(pts[:,1],n))[2].reshape(n,m)
                    else:
                        dist = np.empty((len(sel),len(pts)))
                    for radius in GATES:
                        edges = dist<=radius
                        if edges.size:
                            a,b = linear_sum_assignment(~edges)
                            hits = int(edges[a,b].sum())
                        else:
                            hits = 0
                        assert report["matches"][rule][arm][str(radius)]==hits
                        n_assoc+=1
    w=locked["windows"]
    ranges = [range(w[group]["first_index"],w[group]["last_index"]+1) for group in LOOKS]
    joined = [value for group in ranges for value in group]
    assert joined == list(range(w["parent256"]["first_index"],w["parent256"]["last_index"]+1))
    assert not any(item["direct_reports_in_padded_spatiotemporal_window"] for item in report["window_direct"].values())
    save(HERE/"verification.json",dict(received_nonoverlapping_windows=len(ranges),union_real_pulses=len(joined),direct_two_axis_power_comparisons=len(points_error),
        max_relative_power_error=float(max(points_error)),literal_ring_score_checks=len(normalized_error),max_abs_ring_score_error=float(max(normalized_error)),
        median_and_second_highest_cell_comparisons=n_fusion,all_ranked_alarm_arrays_reconstructed=n_alarms,
        all_frozen_threshold_reference_associations_reconstructed=n_assoc,older_score_checks=report["original_threshold_associations_reproduced"],
        descriptive_local_z_spearman_with_official_focus_on_common_searchable_cells=focus_correlations))

if __name__=="__main__":
    run()
