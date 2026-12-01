"""Check physical windows, complete-vs-partial overlap, analytic shapes, and real-field transforms."""
import argparse
import json
from pathlib import Path
import numpy as np
from measure import BANDS,DAYS,HERE,coordinates,descriptor,load_domain,patch,read,reference


def independent(image, valid, xy, step):
    radius2 = np.sum(xy**2,axis=-1)
    bg = np.median(image[valid&(radius2>=140**2)&(radius2<=220**2)])
    select = valid&(radius2<=100**2)&(image>2*bg)
    w = image[select]-2*bg
    w = w/w.sum()
    xx,yy = xy[select].T
    xc,yc = w@xx,w@yy
    vx,vy = w@(xx**2)-xc**2,w@(yy**2)-yc**2
    cov = (w*xx)@yy-xc*yc
    a = np.hypot(vx-vy,2*cov)/(vx+vy+step**2/6)
    inner = w[(xx-xc)**2+(yy-yc)**2<=40**2].sum()
    return np.array([a,inner])


def values(s):
    return np.array([s[k] for k in ("anisotropy","radial40")])


def verify(data):
    xy = coordinates(20)
    valid = np.ones(xy.shape[:2],bool)
    base = np.ones(valid.shape)
    line = base.copy()
    line[12,10:15]=8
    square = base.copy()
    square[np.ix_([11,13],[11,13])]=8
    assert np.allclose(values(descriptor(line,valid,xy,20)),[800/(800+400/6),1.])
    assert np.allclose(values(descriptor(square,valid,xy,20)),[0.,1.])
    qa = {}
    for day in DAYS:
        original,aff,_ = reference.reference(day,data)
        refs = [r for r in original if r[-1]]
        xyz = np.array([r[1] for r in refs])
        lon = np.rad2deg(np.arctan2(xyz[:,1],xyz[:,0]))
        lat = np.rad2deg(np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1])))
        fwd = reference.common(day)[-2]
        cols,rows = np.floor((~aff)*fwd.transform(lon,lat)).astype(int)
        tiles = data/"dense_polar_channels"/day
        vv = np.load(tiles/"vv10.npy",mmap_mode="r")
        raw = np.load(data/"dense_later_replay"/day/"cells10.npy",mmap_mode="r")
        mask = load_domain(tiles,vv.shape)
        assert mask[rows,cols].all()
        errors = [];coverage=[];equiv=0;actual=0
        for r,c in zip(rows,cols):
            ims = patch(raw,vv,mask,r,c)
            if ims is None:
                continue
            for step, (image, ok) in zip((10,20),ims):
                xy = coordinates(step)
                core = np.linalg.norm(xy,axis=-1)<=100
                if step==20:
                    coverage.append(ok[core].mean())
                    # Independently read the four archived 10 m values at the registered center.
                    sr,sc = slice(2*r,2*r+2),slice(2*c,2*c+2)
                    center = [raw[sr,sc,2],raw[sr,sc,1],vv[sr,sc].astype(float)-2048]
                    for k,db in enumerate(center):
                        expect = sum(10**(float(v)/10) for v in db.flat)/4
                        assert abs(image[k,12,12]/expect-1)<1e-12
                for k,_ in enumerate(BANDS):
                    full=descriptor(image[k],ok,xy,step)
                    partly=descriptor(image[k],ok,xy,step,.9)
                    if full["status"]=="measured":
                        assert partly==full
                        equiv+=1
                    if partly["status"]!="measured":
                        continue
                    a = values(partly)
                    b = independent(image[k],ok,xy,step)
                    rotated = values(descriptor(np.rot90(image[k]),np.rot90(ok),xy,step,.9))
                    reflected = values(descriptor(image[k][::-1],ok[::-1],xy,step,.9))
                    gain = values(descriptor(3.*image[k],ok,xy,step,.9))
                    errors.append(max(np.max(abs(a-v)) for v in (b,rotated,reflected,gain)))
                    actual+=1
        assert max(errors)<1e-8
        qa[day]=dict(registered_centers_checked=len(refs),real_band_resolution_windows_verified=actual,
                     complete_window_recovery_checks=equiv, max_descriptor_discrepancy=max(errors),
                     fraction_of_20m_core_observed_median=float(np.median(coverage)))
    for file in ("results.json","coverage90.json"):
        obj = read(HERE/file)
        for kind,group in obj["pooled"]["all_geographies"].items():
            for sensitivity,v in group.items():
                blocks = [part["matching"][kind][sensitivity] for day in obj["dates"].values() for part in day["domains"].values()]
                assert sum(z["measured_pairs"] for z in blocks)==v["measured_pairs"]
                assert sum(z["similar_on_all_six"] for z in blocks)==v["similar_on_all_six"]
                for k in BANDS:
                    for metric in ("ship_more_elongated","ship_less_compact","both_shapes_within_point1"):
                        assert sum(z["channels"][k][metric] for z in blocks)==v["channels"][k][metric]
    (HERE/"verification.json").write_text(json.dumps(dict(
        analytic_line_anisotropy=800/(800+400/6),analytic_square_anisotropy=0,
        actual_by_date=qa, checks=["direct raw moments","90 degree rotation","reflection","common gain",
        "independent four-pixel linear power mean","primary identical on complete windows","pooled directional counts"]),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);verify(p.parse_args().data)
