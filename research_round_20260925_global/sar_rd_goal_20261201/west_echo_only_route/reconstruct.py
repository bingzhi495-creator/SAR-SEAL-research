"""Rebuild ground RD and frozen vessel peaks without reading focused image pixels."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
DAYS = ("20200824", "20200910")


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def valid_native(geometry, vh, vv):
    return geometry & (vh>0) & (vv>0)


def replace_winners(target, r, c, margin, paired_codes):
    keep = margin > target[r,c,0]
    row,col = r[keep],c[keep]
    target[row,col,0] = margin[keep]
    target[row,col,1:] = np.asarray(paired_codes)[keep]
    return int(keep.sum())


def setup(project):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
    import train_scan
    sys.path.insert(0,str(project/"dense_later_replay"))
    from grid import common, inverse_bilinear, ChipGeometry
    return train_scan, common, inverse_bilinear, ChipGeometry


def ordinary_charts(day, project, obs):
    ids = sorted(read(obs/"selection.json")["chart_ids"],key=int)
    shapes = read(obs/"native_shapes.json")
    assert len(ids)=={"20200824":187,"20200910":301}[day] and set(ids)==set(shapes)
    vvfolder = project/"later_polar_transfer"/"private"/day/"vv"
    for key in ids:
        yield (obs/"native"/f"DB_OPENSAR_VD_{key}.xml",shapes[key],
               obs/"images"/(key+".npy"),vvfolder/(key+".npy"))


def project_echo(day, project, common, invert, geometry, charts=None):
    obs,_,_,_,grid,dims,forward,inverse = common(day)
    source = list(ordinary_charts(day,project,obs) if charts is None else charts)
    target = np.zeros((*dims,3),dtype=np.int16)
    native_rows,native_cols = np.indices((512,512))
    visits, used, changes, maxima = 0,0,0,[]
    for header, shape, vh_path, vv_path in source:
        meta = ET.parse(header).getroot()
        geo = geometry.from_metadata(meta,project/"engineering_local/safe_annotations",shape)
        vh = np.load(vh_path,allow_pickle=False)
        vv = np.load(vv_path,allow_pickle=False)
        assert vh.shape==vv.shape==(512,512) and np.isfinite(vh).all() and np.isfinite(vv).all()
        native = valid_native(geo.valid(geo.pulse(native_rows),native_cols),vh,vv)
        if not native.any():
            continue
        xx,yy=(~grid)*forward.transform(geo.longitudes,geo.latitudes)
        top,bottom = max(0,int(np.floor(yy.min()))-2), min(dims[0],int(np.ceil(yy.max()))+3)
        left,right = max(0,int(np.floor(xx.min()))-2), min(dims[1],int(np.ceil(xx.max()))+3)
        if top>=bottom or left>=right:
            continue
        r,c=np.mgrid[top:bottom,left:right]
        lon,lat=inverse.transform(*(grid*(c+.5,r+.5)))
        row,col=invert(geo,lat,lon)
        y,x=np.clip(row.astype(int),0,510),np.clip(col.astype(int),0,510)
        ok=(row>=0)&(row<511)&(col>=0)&(col<511)
        ok&=native[y,x]&native[y+1,x]&native[y,x+1]&native[y+1,x+1]
        y,x,r,c=row[ok],col[ok],r[ok],c[ok]
        if not len(r):
            continue
        la,lo=geo.geo(y[::121],x[::121])
        cc,rr=(~grid)*forward.transform(lo,la)
        maxima.append(float(np.hypot(cc-c[::121]-.5,rr-r[::121]-.5).max()))
        margin=(1+np.floor(64*np.minimum.reduce((x,y,511-x,511-y)))).astype("i2")
        vals=np.column_stack([map_coordinates(b,(y,x),order=1,prefilter=False) for b in (vh,vv)])
        assert (vals>0).all()
        encoded=np.rint(20*np.log10(vals)).astype("i2")
        changes+=replace_winners(target,r,c,margin,encoded)
        visits+=len(r)
        used+=1
    assert max(maxima)<.01
    return target, dict(registered_charts=len(source),projected_charts=used,source_visits=visits,
                       selected_updates=changes,max_residual_10m_pixels=max(maxima))


def echo_fields(samples, valid, normalize):
    h,w=np.array(valid.shape)//2
    coarse = valid.reshape(h,2,w,2).all((1,3))
    values = []
    for sensor in range(2):
        band=samples[:,:,sensor]
        power=np.power(10., np.where(valid,band,0).astype("f8")/10)
        db=10*np.log10(np.maximum(power.reshape(h,2,w,2).mean((1,3)),1e-20))
        z,usable=normalize(db,coarse)
        values.append(z)
    return values, usable


def suppress(base, parts):
    if not parts:
        return np.empty((0,3))
    pixels = [("sea",float(a),0,0,int(r),int(c),float(c)*20,float(r)*20)
              for a,r,c in np.concatenate(parts)]
    return np.array([(v[1],v[4],v[5]) for v in base.suppress(pixels)]).reshape(-1,3)


def radar_scan(day, data, project, evaluate):
    import shapely

    base,common,invert,geo=setup(project)
    _,_,_,sea,grid,dims,_,_=common(day)
    target, qa = project_echo(day,project,common,invert,geo)
    isolated=shapely.from_wkb((data/"multidate_dense_control"/f"{day}_subdomain.wkb").read_bytes())
    banks, full, separate = scan_projected(base, sea, grid, dims, target, evaluate, isolated)
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache/f"{day}_echo.npz",full_mask=full,sub_mask=separate,**banks)
    save(f"scan_{day}.json",dict(qa,valid_20m_cells=int(full.sum()),isolated_cells=int(separate.sum()),
                                proposals={k:len(v) for k,v in banks.items()},
                                focused_measurements_read_during_projection=False,
                                fixed_detector_seeds=base.SEEDS))
    print(day,int(full.sum()),int(separate.sum()),{k:len(v) for k,v in banks.items()},flush=True)


def scan_projected(base, sea, grid, dims, target, evaluate, isolated=None):
    from shapely.prepared import prep

    Affine,_,geometry_mask,box,*_=base.scan.geolibs()
    h,w=np.array(dims)//2
    size = (h,w)
    full=np.zeros(size,bool)
    separate=np.zeros(size,bool)
    area=prep(sea)
    isolated_prepared=prep(isolated) if isolated is not None else None
    Aff20=grid*Affine.scale(2)
    output = defaultdict(list)
    from dense import normalize
    for row in range(0,h,base.scan.CHUNK):
        for col in range(0,w,base.scan.CHUNK):
            end_r,end_c = min(h,row+base.scan.CHUNK),min(w,col+base.scan.CHUNK)
            core_geo=box(*(Aff20*(col,end_r)),*(Aff20*(end_c,row)))
            if not area.intersects(core_geo):
                continue
            r0,c0=max(0,row-base.scan.HALO),max(0,col-base.scan.HALO)
            r1,c1=min(h,end_r+base.scan.HALO),min(w,end_c+base.scan.HALO)
            sample=target[2*r0:2*r1,2*c0:2*c1]
            observed=sample[:,:,0]>0
            if not observed.any():
                continue
            polygon=sea.intersection(box(*(Aff20*(c0,r1)),*(Aff20*(c1,r0))))
            if not polygon.area:
                continue
            observed&=geometry_mask([polygon],observed.shape,grid*Affine.translation(2*c0,2*r0),invert=True)
            fields,mask=echo_fields(sample[:,:,1:],observed,normalize)
            if not mask.any():
                continue
            core=np.s_[row-r0:end_r-r0,col-c0:end_c-c0]
            if not mask[core].any():
                continue
            isolate=np.zeros(mask[core].shape,bool)
            if isolated_prepared is not None and isolated_prepared.intersects(core_geo):
                polygon=isolated.intersection(core_geo)
                if polygon.area:
                    isolate = mask[core]&geometry_mask([polygon],isolate.shape,
                                                                     Aff20*Affine.translation(col,row),invert=True)
            full[row:end_r,col:end_c]=mask[core]
            separate[row:end_r,col:end_c]=isolate
            heat = evaluate(np.stack(fields))
            rr,cc=base.peak_indices(heat,mask)
            keep=(rr>=row-r0)&(rr<end_r-r0)&(cc>=col-c0)&(cc<end_c-c0)
            rr,cc=rr[keep],cc[keep]
            proposals=np.column_stack((heat[rr,cc],rr+r0,cc+c0))
            output["full"].append(proposals)
            output["sub"].append(proposals[isolate[rr+r0-row,cc+c0-col]])

    banks={scope:suppress(base,output[scope]) for scope in ("full","sub")}
    for scope,grid_mask in (("full",full),("sub",separate)):
        r,c=banks[scope][:,1:].astype(int).T
        assert grid_mask[r,c].all()
    return banks,full,separate


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("days",choices=DAYS,nargs="+")
    p.add_argument("--gpu-python",type=Path)
    args=p.parse_args()
    from infer import backend
    with backend(args.data,args.project,args.gpu_python) as evaluate:
        for day in args.days:
            radar_scan(day,args.data,args.project,evaluate)
