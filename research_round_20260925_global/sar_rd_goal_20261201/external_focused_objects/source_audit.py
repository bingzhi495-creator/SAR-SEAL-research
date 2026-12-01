"""Offline, independent cross-date location, shoreline, and native-power sampling checks."""
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import argparse
import json
import sys
import zlib

import numpy as np
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score,roc_auc_score
from shapely.geometry import Point,box,shape
from shapely.ops import transform
import tifffile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
from pyproj import Transformer,Geod
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT/"denmark_focused_control"))
sys.path.insert(0,str(ROOT))
from offset import water_mask
from make_searchable_sea import gshhg_layer,TO_DEGREES


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def quant(values):
    return dict(zip(("minimum","median","p95","maximum"),map(float,np.quantile(values,(0,.5,.95,1))))) if len(values) else None


def frames(cache):
    if (HERE/"admission.json").exists():
        meta=load(HERE/"admission.json")
    else:
        meta=[load(path) for path in sorted(cache.glob("S*_IW_SLC*/admission.json"))]
    rows=[]
    for r in sorted(meta,key=lambda u:(u["date"],u["slc"])):
        with np.load(cache/r["slc"]/"windows.npz",allow_pickle=False) as p:
            rows.append((r,p["y"].copy(),p["ll"].copy()))
    return rows


def sphere(xy):
    a,b=np.radians(np.asarray(xy)).T
    return 6371008.8*np.column_stack((np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)))


def overlap(rows):
    fit=[(y,ll) for r,y,ll in rows if not r["source_holdout"]]
    fy=np.concatenate([y for y,_ in fit]);fc=sphere(np.concatenate([ll for _,ll in fit]))
    hy=np.concatenate([y for r,y,ll in rows if r["source_holdout"]])
    hc=sphere(np.concatenate([ll for r,y,ll in rows if r["source_holdout"]]))
    result={}
    for v,label in ((0,"nonship"),(1,"ship")):
        obs=hc[hy==v]
        near=cKDTree(fc).query(obs)[0]
        same=cKDTree(fc[fy==v]).query(obs)[0]
        other=cKDTree(fc[fy!=v]).query(obs)[0]
        result[label]=dict(holdout=len(near),nearest_fit_any_m=quant(near),nearest_fit_same_label_m=quant(same),
             within={str(r):dict(any_fit=int((near<=r).sum()),same_label_fit=int((same<=r).sum()),
             other_label_fit=int((other<=r).sum())) for r in (50,100,200,640,906)})
    within={}
    for side in (False,True):
        chosen=[(r["date"],y,sphere(ll)) for r,y,ll in rows if r["source_holdout"]==side]
        for v,label in ((0,"nonship"),(1,"ship")):
            near=[]
            for date,y,xy in chosen:
                peers=np.concatenate([p[z==v] for dt,z,p in chosen if dt!=date])
                if len(peers) and np.any(y==v):near.extend(cKDTree(peers).query(xy[y==v])[0].tolist())
            within[("holdout_" if side else "fit_")+label]=dict(count=len(near),other_date_same_label_within_50m=int((np.array(near)<=50).sum()),
                other_date_same_label_within_200m=int((np.array(near)<=200).sum()))
    result["within_split_distinct_date"]=within
    for i,(r,y,ll) in enumerate(rows):
        other=[(k,a,l) for j,(k,a,l) in enumerate(rows) if j!=i and k["date"]==r["date"]]
        if not other:continue
        if i<next(j for j,(k,a,l) in enumerate(rows) if k["date"]==r["date"] and k["slc"]!=r["slc"]):
            oth_y=np.concatenate([a for _,a,_ in other]);oth_ll=np.concatenate([l for _,_,l in other])
            result["same_day_adjacent_product"]={k:int((cKDTree(sphere(oth_ll[oth_y==v])).query(sphere(ll[y==v]))[0]<=200).sum())
                                                   for v,k in ((0,"nonship_with_same_label_within_200m"),(1,"ship_with_same_label_within_200m"))}
    return result


def native_inverse(xml, lonlat):
    doc=ET.parse(xml)
    pts=sorted((int(p.findtext("line")),int(p.findtext("pixel")),float(p.findtext("longitude")),
                float(p.findtext("latitude"))) for p in doc.findall(".//geolocationGridPoint"))
    src=np.array(pts)
    axes=[np.unique(src[:,k]) for k in (0,1)]
    ll=src[:,2:4].reshape(len(axes[0]),len(axes[1]),2)
    interp=RegularGridInterpolator(axes,ll,bounds_error=True)
    rc=LinearNDInterpolator(src[:,2:4],src[:,:2])(lonlat)
    for _ in range(3):
        # Central differences independently invert the annotation used by the product.
        at=interp(rc)
        jac=np.stack(((interp(rc+[.125,0])-interp(rc-[.125,0]))/.25,
                      (interp(rc+[0,.125])-interp(rc-[0,.125]))/.25),axis=-1)
        rc+=np.linalg.solve(jac,(lonlat-at)[:,:,None])[:,:,0]
    return rc,float(np.abs(interp(rc)-lonlat).max())


def approx_epsg(ll):
    lon,lat=np.median(ll,axis=0)
    return (32600 if lat>0 else 32700)+int(np.floor((lon+180)/6))+1


def check_assets(cache,rows):
    sizes=[]
    verified_zones=0
    for r,_,ll in rows:
        gid=r["grd_measured"]
        parts=gid.split("_")
        folder=cache/gid
        xml=ET.parse(folder/"vh.xml")
        h=xml.find(".//adsHeader")
        if (h.findtext("missionId"),h.findtext("productType"),h.findtext("mode"),h.findtext("polarisation"))!=(parts[0],"GRD","IW","VH"):
            raise ValueError("Source annotation disagrees with published product or polarization")
        assert int(h.findtext("absoluteOrbitNumber"))==int(parts[6])
        for field,p in (("startTime",4),("stopTime",5)):
            assert datetime.fromisoformat(h.findtext(field)).strftime("%Y%m%dT%H%M%S")==parts[p]
        shape=tuple(int(xml.findtext(".//imageInformation/"+k)) for k in ("numberOfLines","numberOfSamples"))
        with tifffile.TiffFile(BytesIO((folder/"tiff_head.bin").read_bytes())) as doc:
            assert doc.pages[0].shape==shape and doc.pages[0].dtype.name=="uint16"
        sizes.append(shape)
        missing=sum(r["selected_counts"].values())-len(ll)
        assert missing>=0
        # Bounds for the original median when the excluded coordinates are unknown.
        for lower_or_upper in ([-180.,-90.],[180.,90.]):
            bound=np.vstack((ll,np.tile(lower_or_upper,(missing,1))))
            assert approx_epsg(bound)==approx_epsg(ll)
        verified_zones+=1
    return dict(header_platform_type_pol_orbit_times_verified=len(rows),TIFF_native_shape_and_unsigned16_verified=len(sizes),
                original_UTM_zone_verified_including_excluded_coordinates=verified_zones)


def verify_crop(cache,row,labels,ll):
    rid=0 if not row["source_holdout"] else len(labels)//2
    folder=cache/row["grd_measured"]
    epsg=approx_epsg(ll)
    grid=Transformer.from_crs(4326,epsg,always_xy=True)
    back=Transformer.from_crs(epsg,4326,always_xy=True)
    east,north=grid.transform(*ll[rid])
    index=np.linspace(-317.5,317.5,128)
    ex,ny=np.meshgrid(east+index,north-index)
    lo,la=back.transform(ex,ny)
    rc,residual=native_inverse(folder/"vh.xml",np.c_[lo.ravel(),la.ravel()])
    oy,ox=np.floor(rc.min(axis=0)).astype(int)
    by,bx=np.ceil(rc.max(axis=0)).astype(int)
    with tifffile.TiffFile(BytesIO((folder/"tiff_head.bin").read_bytes())) as tiff:
        page=tiff.pages[0]
        assert int(page.compression)==8 and page.dtype.name=="uint16"
        th,tw=page.tilelength,page.tilewidth
        cols=(page.shape[1]+tw-1)//tw
        src=np.zeros((by-oy+1,bx-ox+1),np.float64)
        for ty in range(oy//th,by//th+1):
            for tx in range(ox//tw,bx//tw+1):
                payload=(folder/(str(ty*cols+tx)+".deflate")).read_bytes()
                raw=np.frombuffer(zlib.decompress(payload),dtype=tiff.byteorder+"u2").reshape(th,tw)
                if int(page.predictor)==2:raw=np.cumsum(raw,axis=1,dtype=np.uint16)
                else:assert int(page.predictor)==1
                y0,y1=max(oy,ty*th),min(by+1,(ty+1)*th)
                x0,x1=max(ox,tx*tw),min(bx+1,(tx+1)*tw)
                val=raw[y0-ty*th:y1-ty*th,x0-tx*tw:x1-tx*tw]
                src[y0-oy:y1-oy,x0-ox:x1-ox]=val.astype(float)**2
    interp=map_coordinates(src,(rc-[oy,ox]).T,order=1,mode="nearest",prefilter=False)
    pooled=interp.reshape(32,4,32,4).mean((1,3))
    ranked=((rankdata(pooled).reshape(32,32)-.5)*2/1024-1).astype(np.float32)
    with np.load(cache/row["slc"]/"windows.npz",allow_pickle=False) as saved:
        baseline=saved["x"][rid]
    diff=abs(ranked-baseline)
    return dict(valid_rank_pixels=int(diff.size),difference_pixels=int((diff>0).sum()),max_rank_difference=float(diff.max()),
                mean_rank_difference=float(diff.mean()),max_annotation_roundtrip_deg=residual,
                zero_or_negative_native_neighborhood_cells=int((src<=0).sum()))


def coast_and_orientation(rows):
    geod=Geod(ellps="WGS84")
    records={}
    coast_distances={}
    holdout_ocean=[]
    errors=[[],[],[]]
    data=ROOT/"engineering_local/gshhg-shp-2.3.7.zip"
    with ZipFile(data) as gsh:
        for r,y,ll in rows:
            epsg=approx_epsg(ll)
            proj=Transformer.from_crs(4326,epsg,always_xy=True)
            inv=Transformer.from_crs(epsg,4326,always_xy=True)
            e,n=map(np.array,proj.transform(ll[:,0],ll[:,1]))
            lo,la=inv.transform(e,n+635.)
            bearing,_,length=geod.inv(ll[:,0],ll[:,1],lo,la)
            errors[0].extend(np.abs(bearing))
            errors[1].extend(np.abs(length-635.))
            ne_xx,ne_yy=inv.transform(e+317.5,n+317.5)
            target_n=ll[:,1]+np.degrees(317.5/6371008.8)
            target_e=ll[:,0]+np.degrees(317.5/(6371008.8*np.cos(np.deg2rad(ll[:,1]))))
            errors[2].extend(geod.inv(ne_xx,ne_yy,target_e,target_n)[2])
            margin=np.array([.04/max(.05,np.cos(np.deg2rad(np.abs(ll[:,1]).max()))),.04])
            xmin,ymin=ll.min(axis=0)-margin
            xmax,ymax=ll.max(axis=0)+margin
            bounds=(xmin,ymin,xmax,ymax)
            ne=transform(proj.transform,water_mask(bounds).context)
            gf=transform(proj.transform,transform(TO_DEGREES,gshhg_layer(gsh,"f",1,box(*bounds))))
            for i,(x,z) in enumerate(zip(e,n)):
                p=Point(x,z)
                win=box(x-320,z-320,x+320,z+320)
                nc,gc=ne.covers(p),gf.covers(p)
                counts=records.setdefault(("holdout" if r["source_holdout"] else "fit")+"_"+("ship" if y[i] else "nonship"),Counter())
                dist=min(ne.distance(p) if not ne.is_empty else np.inf,gf.distance(p) if not gf.is_empty else np.inf)
                coast_distances.setdefault("holdout" if r["source_holdout"] else "fit",[]).append((y[i],dist))
                ocean=not win.intersects(ne) and not win.intersects(gf)
                if r["source_holdout"]:holdout_ocean.append(ocean)
                counts.update(total=1,center_ocean_both=int(not nc and not gc),center_land_both=int(nc and gc),
                              center_coasts_disagree=int(nc!=gc),whole_square_ocean_both=int(ocean),
                              centre_land_or_within_1km_either=int(dist<=1000))
    # Local coastline products are clipped to the scene envelope; use a 1 km binary rule, not long-range distance.
    proxy={}
    for split,pairs in coast_distances.items():
        y,dist=np.array(pairs).T
        offshore=(dist>1000.).astype(float)
        proxy[split]=dict(ship_positive_if_beyond_one_km_from_both_land_layers_AUROC=float(roc_auc_score(y,offshore)))
    result=dict(source_centres_and_full_windows={k:dict(c) for k,c in records.items()},
                coarse_shoreline_only_diagnostic=proxy,
                absolute_grid_north_to_true_north_deg=quant(errors[0]),absolute_635m_UTM_sidescale_error_m=quant(errors[1]),
                source_UTM_vs_target_spherical_NE_317p5m_corner_offset_m_at_source_locations=quant(errors[2]))
    return result,np.array(holdout_ocean,bool)


def held_scores(cache,rows,ocean):
    paths={k:cache/("scores_"+k+".npz") for k in ("labelled","permuted")}
    if not all(p.exists() for p in paths.values()) or not (HERE/"results.json").exists():return None
    published=load(HERE/"results.json")["mean_scores"]
    incoming=[r["slc"] for r in load(HERE/"admission.json") if r["source_holdout"]]
    selected=[(r["slc"],y,ll) for r,y,ll in rows if r["source_holdout"]]
    if incoming!=[r for r,_,_ in selected]:raise ValueError("Source score order differs from source admissions")
    y=np.concatenate([labels for _,labels,_ in selected])
    ll=np.concatenate([pts for _,_,pts in selected])
    fit=np.concatenate([pts for r,_,pts in rows if not r["source_holdout"]])
    distances=cKDTree(sphere(fit)).query(sphere(ll))[0]
    far=distances>200
    # Each square has a 452.55 m circumradius; 920 m additionally covers the local
    # sphere/ellipsoid and UTM scale differences in the two approximations.
    separated=distances>920
    masks={"all":np.ones(len(y),bool),"within_200m_of_any_training_point":~far,"more_than_200m_from_any_training_point":far,
           "full_640m_ocean_on_both_coastlines":ocean,"full_640m_ocean_and_more_than_200m_from_training":ocean&far,
           "full_640m_ocean_and_more_than_920m_from_training":ocean&separated}
    result={}
    for group,mask in masks.items():
        positive=int(y[mask].sum())
        total=int(mask.sum())
        record=dict(ships=positive,nonships=total-positive)
        for mode,path in paths.items():
            with np.load(path,allow_pickle=False) as data:score=data["source"]
            assert score.shape==y.shape
            values=dict(auroc=float(roc_auc_score(y[mask],score[mask])),ap=float(average_precision_score(y[mask],score[mask]))) if 0<positive<total else None
            if group=="all":
                assert abs(values["auroc"]-published[mode]["source"]["auroc"])<1e-12
            record[mode]=values
        result[group]=record
    return result


def run(cache,partial):
    rows=frames(cache)
    if not partial and len(rows)!=13:raise ValueError("Await the thirteen completed source products")
    if len(rows)<3:raise ValueError("At least three prepared products required")
    hold=[i for i,(r,_,_) in enumerate(rows) if r["source_holdout"]]
    selected=[0,hold[0] if hold and hold[0]!=0 else len(rows)//2,len(rows)-1]
    qa=[verify_crop(cache,*rows[i]) for i in sorted(set(selected))]
    rec=dict(admitted_products=len(rows),fit_products=sum(not r["source_holdout"] for r,_,_ in rows),
             holdout_dates=len({r["date"] for r,_,_ in rows if r["source_holdout"]}),independently_resampled_windows=qa,
             exact_inventory_product_names=sum(r["grd_source"]==r["grd_measured"] for r,_,_ in rows))
    rec["source_asset_metadata"]=check_assets(cache,rows)
    if not partial:
        rec["geo"]=overlap(rows)
        coast,water=coast_and_orientation(rows)
        rec.update(coast)
        rec["source_only_conditional_scores_if_fitted"]=held_scores(cache,rows,water)
        prior=load(ROOT/"gfw_candidate_transfer/target_admission.json")
        rec["previously_reported_target_internal_corner_residual_m_max"]=max(prior[d]["four_corner_internal_en_residual_m_p50_p95_max"][2]
                    for d in ("20200719","20200724","20200824","20200910"))
        (HERE/"source_audit.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        print(json.dumps(rec,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    run(args.cache,args.partial)
