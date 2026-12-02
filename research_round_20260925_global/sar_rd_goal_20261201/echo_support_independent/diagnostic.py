"""Independent support diagnostic for the two ordinary late-West development dates."""
import argparse
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import convolve1d

HERE = Path(__file__).resolve().parent
DATES = ("20200824", "20200910")


def read(path):
    return json.loads(path.read_bytes())


def inverse_quad(lat, lon, y, x):
    # Closed-form inverse for a bilinear quad, with the root close to its affine part.
    a,b,c = lon[1]-lon[0],lon[3]-lon[0],lon[0]-lon[1]+lon[2]-lon[3]
    d,e,f = lat[1]-lat[0],lat[3]-lat[0],lat[0]-lat[1]+lat[2]-lat[3]
    sy,sx = y-lat[0],x-lon[0]
    p,q,t = e*c-b*f, sx*f-b*d-sy*c+e*a, sx*d-sy*a
    delta = q*q-4*p*t
    assert np.all(delta > 0)
    v = -2*t/(q+np.copysign(np.sqrt(delta),q))
    u = ((a+c*v)*(sx-b*v)+(d+f*v)*(sy-e*v))/((a+c*v)**2+(d+f*v)**2)
    return v*511,u*511


def support_cells(mask, shape):
    h,w = shape
    raw = mask.reshape(h,2,w,2).all((1,3))
    # Integer arithmetic avoids ties near the exact 100-cell support cutoff.
    kernel = np.ones(21,dtype=np.uint16)
    row_count = convolve1d(raw.astype(np.uint16),kernel,axis=1,mode="constant",cval=0)
    footprint = convolve1d(row_count,kernel,axis=0,mode="constant",cval=0)
    return raw,raw & (footprint>=100)


def aggregate_inputs(day, data, project):
    sys.path[:0] = [str(project/"dense_later_replay"),str(project/"ossdd_dense_detector")]
    from grid import common, ChipGeometry, inverse_bilinear, NATIVE_TAGS, scan
    _,_,geometry_mask,*_ = scan.geolibs()

    obs,_,_,sea,affine,dims,to_grid,to_geo = common(day)
    h,w = [n//2 for n in dims]
    oldr = np.load(data/"dense_later_replay"/day/"cells10.npy",mmap_mode="r",allow_pickle=False)
    oldv = np.load(data/"dense_polar_channels"/day/"vv10.npy",mmap_mode="r",allow_pickle=False)
    assert oldr.shape == (*dims,3) and oldv.shape == dims
    old_mask = (oldr[:,:,0]>0) & (oldv>0)
    earth = geometry_mask([sea],dims,affine,invert=True)
    old_mask &= earth
    echo_mask = np.zeros(dims,dtype=bool)
    paired_mask = np.zeros_like(echo_mask)
    higher = np.zeros_like(echo_mask)
    equal = np.zeros_like(echo_mask)
    files = sorted(read(obs/"selection.json")["chart_ids"],key=int)
    shapes = read(obs/"native_shapes.json")
    assert set(shapes)==set(files)
    max_error = 0.
    coordinate_checks = 0
    native_r,native_c = np.ogrid[:512,:512]
    for key in files:
        xml = ET.parse(obs/"native"/f"DB_OPENSAR_VD_{key}.xml").getroot()
        assert {v.tag for v in xml.iter()}==NATIVE_TAGS
        model = ChipGeometry.from_metadata(xml,project/"engineering_local/safe_annotations",shapes[key])
        vh = np.load(obs/"images"/f"{key}.npy",allow_pickle=False)
        vv = np.load(project/"later_polar_transfer/private"/day/"vv"/f"{key}.npy",allow_pickle=False)
        focused = np.load(project/"later_paired_focus/private"/day/f"{key}.npy",allow_pickle=False)
        assert all(x.shape==(512,512) and np.isfinite(x).all() for x in (vh,vv,focused))
        native = model.valid(model.pulse(native_r),native_c) & (vh>0) & (vv>0)
        if not native.any():
            continue
        col,row = (~affine)*to_grid.transform(model.longitudes,model.latitudes)
        a,b = max(0,int(np.floor(row.min()))-2),min(dims[0],int(np.ceil(row.max()))+3)
        c,d = max(0,int(np.floor(col.min()))-2),min(dims[1],int(np.ceil(col.max()))+3)
        if a>=b or c>=d:
            continue
        yy,xx = np.mgrid[a:b,c:d]
        x,y = to_geo.transform(*(affine*(xx+.5,yy+.5)))
        p,q = inverse_quad(model.latitudes,model.longitudes,y,x)
        take = np.linspace(0,p.size-1,min(157,p.size),dtype=int)
        r0,c0 = inverse_bilinear(model,y.flat[take],x.flat[take])
        error = float(max(np.max(np.abs(p.flat[take]-r0)),np.max(np.abs(q.flat[take]-c0))))
        assert error < 2e-5
        max_error = max(error,max_error)
        coordinate_checks += len(take)
        i,j = np.clip(p.astype(int),0,510),np.clip(q.astype(int),0,510)
        admitted = earth[a:b,c:d] & (p>=0) & (q>=0) & (p<511) & (q<511)
        admitted &= native[i,j] & native[i+1,j] & native[i,j+1] & native[i+1,j+1]
        has_focus = ((focused[i,j]>0) & (focused[i+1,j]>0) &
                     (focused[i,j+1]>0) & (focused[i+1,j+1]>0))
        echo_mask[a:b,c:d] |= admitted
        paired_mask[a:b,c:d] |= admitted & has_focus
        compete = admitted & ~has_focus & old_mask[a:b,c:d]
        margin = (1+np.floor(64*np.minimum.reduce((p,q,511-p,511-q)))).astype(np.int16)
        old_margin = oldr[a:b,c:d,0]
        higher[a:b,c:d] |= compete & (margin>old_margin)
        equal[a:b,c:d] |= compete & (margin==old_margin)

    assert not (paired_mask & ~echo_mask).any()
    assert np.array_equal(paired_mask, old_mask), "Paired any-chip control does not exactly reproduce old support"
    old_raw,old_scored = support_cells(old_mask,(h,w))
    paired_raw,paired_scored = support_cells(paired_mask,(h,w))
    echo_raw,echo_scored = support_cells(echo_mask,(h,w))
    comp = higher.reshape(h,2,w,2).any((1,3)) & old_raw & echo_raw
    possible_tie = equal.reshape(h,2,w,2).any((1,3)) & old_raw & echo_raw
    old_manifest = read(data/"dense_polar_channels"/day/"grid.json")
    archived = np.zeros((h,w),dtype=bool)
    for path in old_manifest["files"]:
        with np.load(data/"dense_polar_channels"/day/path,allow_pickle=False) as tile:
            r,c = tile["offset"]
            a,b,ny,nx = tile["core"]
            archived[r+a:r+a+ny,c+b:c+b+nx] = tile["domain"][a:a+ny,b:b+nx]
    old_unequal = int(np.count_nonzero(old_scored ^ archived))
    assert old_unequal==0,old_unequal
    assert not (old_raw&~echo_raw).any()
    assert not (old_scored&~echo_scored).any()
    with np.load(data/"paired_dense_teacher"/f"{day}_calls.npz",allow_pickle=False) as arr:
        alarms = arr["ordinary"]
    assert np.all(np.diff(alarms[:,0])<=0)
    paired_rule_only = int((paired_scored&~old_scored).sum())
    focus_removed_only = int((echo_scored&~paired_scored).sum())
    rd_lock = read(HERE.parent/"paired_dense_teacher"/"thresholds.json")["locks"]["ordinary"]["cal_recall80"]

    stats = {}
    focus_delta = echo_raw&~paired_raw
    complete_delta = echo_raw&~old_raw
    any_input_risk = complete_delta|comp|possible_tie
    pools = {"all_ordinary_peaks":alarms,"peaks_at_original_july_recall_lock":alarms[alarms[:,0]>=rd_lock]}
    assert archived[alarms[:,1].astype(int),alarms[:,2].astype(int)].all()
    for key,subset in pools.items():
        idx = subset[:,1:].astype(int)
        stats[key] = {"count":len(idx)}
        for radius,tag in ((10,"normalizer"),(18,"center_logit"),(22,"peak_eligibility")):
            stats[key][tag] = {"raw_support_gain_within_chebyshev_radius":interest(idx,complete_delta,radius),
                               "focus_gate_only_gain_within_chebyshev_radius":interest(idx,focus_delta,radius),
                               "candidate_input_change_risk_within_chebyshev_radius":interest(idx,any_input_risk,radius),
                               "radius":radius}
    return dict(chips=len(files),geometry_positions_checked=coordinate_checks,max_inverse_error_px=max_error,
                ten_m=dict(legacy=int(old_mask.sum()),paired_union=int(paired_mask.sum()),echo_union=int(echo_mask.sum())),
                raw_twenty_m=dict(legacy=int(old_raw.sum()),paired_union=int(paired_raw.sum()),echo_union=int(echo_raw.sum())),
                scored_twenty_m=dict(legacy=int(old_scored.sum()),paired_union=int(paired_scored.sum()),
                                    echo_union=int(echo_scored.sum()),paired_winner_rule_difference=paired_rule_only,
                                    solely_excluded_by_focus_gate=focus_removed_only),
                common_raw_cells_higher_margin_new_chip=int(comp.sum()),
                common_raw_cells_equal_margin_new_chip=int(possible_tie.sum()),
                identical_legacy_scored_mask=(old_unequal==0), candidate_risk=stats)


def interest(idx,changed,radius):
    h,w = changed.shape
    return sum(bool(changed[max(r-radius,0):min(r+radius+1,h),max(c-radius,0):min(c+radius+1,w)].any())
               for r,c in idx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--date",choices=DATES)
    args = parser.parse_args()
    dates = (args.date,) if args.date else DATES
    for day in dates:
        stat = aggregate_inputs(day,args.data,args.project)
        (HERE/f"diagnostic_{day}.json").write_text(json.dumps(stat,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print(day,json.dumps(stat),flush=True)


if __name__ == "__main__":
    main()
