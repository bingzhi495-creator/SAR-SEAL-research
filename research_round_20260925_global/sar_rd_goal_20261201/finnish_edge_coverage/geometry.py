"""Measure expanded common radar coverage from public instrument geometry and positive water grids.

Run before comparing any object references, alarms or models. Coordinates and cell
polygons stay in the ordinary local cache. Only counts, discrepancies and areas
are emitted publicly. Distances and areas use ETRS89 / LAEA Europe (EPSG:3035).
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator
import shapely
from shapely.geometry import Polygon, shape
from shapely.ops import transform as geom_transform, unary_union

HERE=Path(__file__).resolve().parent
KEYS=("A","B","C")


def read(path):
    return json.loads(path.read_bytes())


def polygonal(geom):
    if geom.is_empty:
        return Polygon()
    if geom.geom_type in ("Polygon","MultiPolygon"):
        return geom
    return unary_union([polygonal(p) for p in geom.geoms if p.geom_type in ("Polygon","MultiPolygon","GeometryCollection")])


def union(pieces):
    return polygonal(unary_union(pieces)) if pieces else Polygon()


def water(data):
    features=read(data/"independent_public_coastal_pairs/zones.bin")["features"]
    fin,=[f for f in features if f["properties"]["mrgid"]==5676]
    eez=shapely.make_valid(shape(fin["geometry"]))
    ocean=read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]
    return union([shapely.make_valid(shape(f["geometry"])).intersection(eez) for f in ocean])


def ring_count(mask):
    # Independent integer integral image, zero-padded at every slab boundary.
    def box(n):
        pad=n//2
        a=np.pad(mask.astype("i4"),((pad+1,pad),(pad+1,pad))).cumsum(0).cumsum(1)
        return a[n:,n:]+a[:-n,:-n]-a[n:,:-n]-a[:-n,n:]
    return box(13)-box(5)


@lru_cache(maxsize=3)
def official(xml):
    doc=ET.parse(xml)
    hdr=doc.find(".//adsHeader")
    assert hdr.findtext("polarisation")=="VV" and hdr.findtext("missionId")=="S1B" and hdr.findtext("absoluteOrbitNumber")=="28813"
    assert sha256(xml.read_bytes()).hexdigest()==read(xml.parent/"annotation_vv.xml.json")["sha256"]
    q=np.array(sorted(tuple(float(r.findtext(k)) for k in ("line","pixel","longitude","latitude","height"))
                      for r in doc.findall(".//geolocationGridPoint")))
    axes=(np.unique(q[:,0]),np.unique(q[:,1]))
    fwd=RegularGridInterpolator(axes,q[:,2:].reshape(len(axes[0]),len(axes[1]),3),bounds_error=False,fill_value=None)
    inv=LinearNDInterpolator(q[:,2:4],q[:,:2])
    return axes,fwd,inv


def ground_grid(xml,valid,measured,to_geo,to_area):
    # One anchor identifies this slab on the global 12-native-pixel lattice.
    # Every other valid center is held back to check this translation and both axes.
    rr,cc=np.nonzero(valid)
    anchor=len(rr)//2
    axes,fwd,inv=official(xml)
    lon,lat=to_geo.transform(*measured[anchor])
    coord=inv([[lon,lat]])[0]
    assert np.isfinite(coord).all()
    origin=12*np.rint((coord-1.5)/12)-12*np.array([rr[anchor],cc[anchor]])
    rows=origin[0]+12*np.arange(-1,valid.shape[0]+1)
    cols=origin[1]+12*np.arange(-1,valid.shape[1]+1)
    xyz_sum=np.zeros((len(rows),len(cols),3))
    off=np.zeros(xyz_sum.shape[:2])
    for dr,dc in ((-3,-3),(-3,3),(3,-3),(3,3)):
        r,c=np.meshgrid(rows+1.5+dr,cols+1.5+dc,indexing="ij")
        off=np.maximum.reduce([off,axes[0][0]-r,r-axes[0][-1],axes[1][0]-c,c-axes[1][-1]])
        lo,la,h=np.moveaxis(fwd(np.stack((r,c),axis=-1)),-1,0)
        a,b=np.deg2rad(lo),np.deg2rad(la)
        radius=6378137/np.sqrt(1-6.6943799901413165e-3*np.sin(b)**2)
        xyz_sum+=np.stack(((radius+h)*np.cos(b)*np.cos(a),(radius+h)*np.cos(b)*np.sin(a),
                           (radius*(1-6.6943799901413165e-3)+h)*np.sin(b)),axis=-1)
    projected=np.stack(to_area.transform(*np.moveaxis(xyz_sum/4,-1,0))[:2],axis=-1)
    discrepancy=np.linalg.norm(projected[1:-1,1:-1][valid]-measured,axis=1)
    assert np.isfinite(projected).all() and np.max(discrepancy)<.01
    assert not np.any(off[1:-1,1:-1][valid])
    projected[1:-1,1:-1][valid]=measured
    corners=(projected[:-1,:-1]+projected[:-1,1:]+projected[1:,:-1]+projected[1:,1:])/4
    corner_off=np.maximum.reduce([off[:-1,:-1],off[:-1,1:],off[1:,:-1],off[1:,1:]])
    cell_off=np.maximum.reduce([corner_off[:-1,:-1],corner_off[1:,:-1],corner_off[:-1,1:],corner_off[1:,1:]])
    alternate=corners.copy()
    ar,ac=np.nonzero(corner_off>0)
    if len(ar):
        # Evaluate the native half-step corner itself, clamped to the annotation if necessary.
        # This alternative never extrapolates a radar tie-grid value.
        r=np.clip((rows[ar]+rows[ar+1])/2+1.5,axes[0][0],axes[0][-1])
        c=np.clip((cols[ac]+cols[ac+1])/2+1.5,axes[1][0],axes[1][-1])
        lo,la,h=fwd(np.stack((r,c),axis=-1)).T
        a,b=np.deg2rad(lo),np.deg2rad(la);radius=6378137/np.sqrt(1-6.6943799901413165e-3*np.sin(b)**2)
        xyz=np.stack(((radius+h)*np.cos(b)*np.cos(a),(radius+h)*np.cos(b)*np.sin(a),
                       (radius*(1-6.6943799901413165e-3)+h)*np.sin(b)))
        alternate[ar,ac]=np.stack(to_area.transform(*xyz)[:2],axis=-1)
    return corners,cell_off,alternate,discrepancy


def cells(corners,mask):
    r,c=np.nonzero(mask)
    if not len(r):
        return Polygon(),0.
    xy=np.stack([corners[r,c],corners[r,c+1],corners[r+1,c+1],corners[r+1,c]],axis=1)
    assert np.isfinite(xy).all()
    delta=xy-xy[:,:1];x,y=delta[:,:,0],delta[:,:,1]
    signed=(x*np.roll(y,-1,axis=1)-y*np.roll(x,-1,axis=1)).sum(1)*.5
    assert np.all(signed>0) or np.all(signed<0)
    geom=shapely.coverage_union_all(shapely.polygons(xy))
    if not geom.is_valid:
        geom=shapely.make_valid(geom)
    raw=float(np.abs(signed).sum())
    assert abs(raw-geom.area)<max(.01,raw*1.e-9)
    return polygonal(geom),raw


def atomic(path,data):
    tmp=path.with_suffix(path.suffix+".partial");tmp.write_bytes(data);tmp.replace(path)


def main(project,data):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    from pyproj import Transformer
    src=HERE.parent/"finnish_full_water"
    cache=data/"finnish_full_water/private"
    dest=data/HERE.name/"private";dest.mkdir(parents=True,exist_ok=True)
    specs=read(src/"source_roster.json")["groups"]
    fp={r["properties"]["group"]:shape(r["geometry"]) for r in read(cache/"footprints.geojson")["features"]}
    xmls={x.parent.name[-4:]:x for x in (data/"finnish_independent_sea/private/official_xml").glob("*/annotation_vv.xml")}
    fin=water(data)
    to_area=Transformer.from_crs(4978,3035,always_xy=True)
    to_geo=Transformer.from_crs(3035,4326,always_xy=True)
    ll_to_area=Transformer.from_crs(4326,3035,always_xy=True)
    output={};mapped={};measured_area={}
    for spec in specs:
        g=spec["group"];meta=read(src/f"grid_{g}.json")
        domain=fp[g].intersection(fin)
        # Densify the lon/lat polygon before conversion. No straight edge can skip an entire grid cell.
        clip=polygonal(geom_transform(ll_to_area.transform,shapely.segmentize(domain,.0005)))
        assert clip.is_valid
        shapely.prepare(domain);shapely.prepare(clip)
        original_bytes=(cache/f"domain_{g}.wkb").read_bytes()
        old=shapely.from_wkb(original_bytes)
        pieces={k:[] for k in KEYS}; parts=[];discrepancies=[]
        for part in meta["parts"]:
            suffix=part["suffix"];grid=cache/str(g)/f"sea_{suffix}.npz"
            with np.load(grid,allow_pickle=False) as z:
                mask,oldcore,xy=z["mask"],z["core"],z["xy"]
                rd,focus=z["power"],z["reference"]
                valid=mask & np.isfinite(rd)&(rd>0)&np.isfinite(focus)&(focus>0)
            assert np.array_equal(valid,mask) and len(xy)==int(mask.sum())
            ring=ring_count(valid)
            a=ndimage.binary_erosion(valid,structure=np.ones((3,3),bool),border_value=0)&(ring>=100)
            assert np.array_equal(a,oldcore) and a.sum()==part["search_core"] and mask.sum()==part["common"]
            corners,off,alternative_corners,err=ground_grid(xmls[suffix],valid,xy,to_geo,to_area)
            discrepancies.append(err)
            both_inside=np.zeros_like(valid)
            ll=to_geo.transform(*xy.T)
            in_geo=shapely.intersects_xy(domain,*ll)
            in_proj=shapely.intersects_xy(clip,*xy.T)
            both_inside[valid]=in_geo&in_proj
            b=a|(valid&(ring>=100)&both_inside)
            c=b|(valid&(ring>=36)&both_inside)
            assert np.all(~a|b) and np.all(~b|c)
            masks={"A":a,"B":b,"C":c}
            base,base_area=cells(corners,a)
            pieces["A"].append(base)
            raw_added={}
            clipped_added={}
            halo={}
            for k,added in (("B",b&~a),("C",c&~b)):
                footprint,raw_m2=cells(corners,added)
                retained=polygonal(footprint.intersection(clip))
                assert retained.is_valid
                if added.any():
                    # Containment in its group's collective clipped-cell polygon is checked on each new center.
                    sel=added[valid];coords=xy[sel]
                    assert shapely.intersects_xy(retained,*coords.T).all()
                pieces[k].append(retained)
                raw_added[k]=raw_m2/1e6;clipped_added[k]=retained.area/1e6
                halo_cells=added&(off>0)
                r,c0=np.nonzero(halo_cells)
                def vertices(shape):
                    return np.stack((shape[r,c0],shape[r,c0+1],shape[r+1,c0+1],shape[r+1,c0]),axis=1)
                alt_m2=0.;max_move=0.
                if len(r):
                    v1,v2=vertices(corners),vertices(alternative_corners)
                    alt_m2=float(shapely.area(shapely.symmetric_difference(shapely.polygons(v1),shapely.polygons(v2))).sum())
                    max_move=float(np.linalg.norm(v1-v2,axis=-1).max())
                halo[k]=dict(cells=int(len(r)),maximum_extrapolated_native_pixel_offset=float(off[halo_cells].max()) if len(r) else 0.,
                             maximum_alternative_vertex_displacement_m=max_move,
                             upper_bound_clipped_union_symmetric_difference_m2=alt_m2)
            mapfile=dest/f"masks_{g}_{suffix}.npz";tmp=mapfile.with_suffix(".partial.npz")
            np.savez_compressed(tmp,B=b,C=c);tmp.replace(mapfile)
            parts.append(dict(suffix=suffix,common=int(valid.sum()),participating_cells={k:int(v.sum()) for k,v in masks.items()},
                rejected_new_centers_outside_registered_water={str(t):int((valid&(ring>=t)&~a&~both_inside).sum()) for t in (100,36)},
                geo_projected_center_tests_disagree=int(np.sum(in_geo!=in_proj)),A_centers_outside_registered_water=int((a&~both_inside).sum()),
                new_cells_using_extrapolated_halo_center={k:v["cells"] for k,v in halo.items()},
                no_extrapolation_corner_sensitivity_incremental=halo,
                official_vs_stored_center_error_m_max=float(np.max(err)),uncut_increment_km2=raw_added,
                clipped_increment_km2=clipped_added,mask_sha256=sha256(mapfile.read_bytes()).hexdigest()))
        reconstructed=union(pieces["A"])
        residual=old.symmetric_difference(reconstructed).area
        assert old.equals(reconstructed) or residual<.001
        geometry={"A":old}
        for k,prior in (("B","A"),("C","B")):
            geometry[k]=union([geometry[prior],*pieces[k]])
            assert geometry[k].is_valid and geometry[prior].difference(geometry[k]).area<.001
            new_geom=geometry[k].difference(old)
            assert new_geom.difference(clip).area<.001
        digests={}
        for k,object in geometry.items():
            raw=original_bytes if k=="A" else object.wkb
            out=dest/f"{k}_{g}.wkb";atomic(out,raw)
            digests[k]=sha256(raw).hexdigest()
            assert shapely.from_wkb(out.read_bytes()).equals(object)
        totals={k:sum(r["participating_cells"][k] for r in parts) for k in KEYS}
        err=np.concatenate(discrepancies) if discrepancies else np.array([])
        # Within-slab area addition for C consists of the original A and two exclusive increments.
        sum_area={k:sum(v.area for v in pieces[k]) for k in KEYS}
        sum_area["B"]+=sum_area["A"];sum_area["C"]+=sum_area["B"]
        measured_area[g]=sum_area;mapped[g]=geometry
        output[str(g)]=dict(full_source=spec["raw_shape"][0]>=1000,parts=parts,
            common_cells=sum(r["common"] for r in parts),participating_cells=totals,
            union_km2={k:v.area/1e6 for k,v in geometry.items()},polygon_sha256=digests,
            within_group_summed_part_area_minus_union_km2={k:max(0.,sum_area[k]-geometry[k].area)/1e6 for k in KEYS},
            A_source_sha256=sha256(original_bytes).hexdigest(),A_reconstructed_symmetric_difference_m2=float(residual),
            existing_A_area_outside_clip_km2=old.difference(clip).area/1e6,
            official_vs_stored_center_error_m_p95_max=list(map(float,np.percentile(err,[95,100]))) if len(err) else None)
        print("Verified geometry",g,totals,flush=True)
    cohorts={}
    for tag,groups in (("full_bursts",[g for g in sorted(mapped) if output[str(g)]["full_source"]]),("with_partial",sorted(mapped))):
        extents={}
        for key in KEYS:
            merged=union([mapped[g][key] for g in groups]);assert merged.is_valid
            group_sum=sum(mapped[g][key].area for g in groups);part_sum=sum(measured_area[g][key] for g in groups)
            extents[key]=dict(union_km2=merged.area/1e6,summed_group_km2=group_sum/1e6,
                between_group_overlap_km2=max(0.,group_sum-merged.area)/1e6,
                within_group_part_overlap_km2=max(0.,part_sum-group_sum)/1e6,
                all_repeated_exposure_km2=max(0.,part_sum-merged.area)/1e6,
                no_extrapolation_corner_upper_bound_union_symmetric_difference_m2=sum(
                    part["no_extrapolation_corner_sensitivity_incremental"][arm]["upper_bound_clipped_union_symmetric_difference_m2"]
                    for group in groups for part in output[str(group)]["parts"] for arm in KEYS[1:KEYS.index(key)+1]),
                participating_increment_inclusive_cells=sum(output[str(g)]["participating_cells"][key] for g in groups),
                union_wkb_sha256=sha256(merged.wkb).hexdigest())
        cohorts[tag]=dict(groups=groups,common_cells=sum(output[str(g)]["common_cells"] for g in groups),domains=extents)
    report=dict(coordinate_system="EPSG:3035, equal-area", raw_input_scope="Historical common finite positive RD and VV GRD water samples, registered burst silhouettes, Finnish maritime area, Natural Earth 1:10 million ocean, official geolocation annotations; no ship references, model or alarm inputs.",
        A="Original eight-neighbour 3x3 interior and at least 100 of the 144 square-annulus cells. Boundaries and WKB bytes are retained.",
        B="A plus other valid centers with at least 100 ring cells, inside registered water.",
        C="B plus other valid centers with at least 36 ring cells, inside registered water.",
        area_method="Use the 4-subpoint ECEF average on the official 12-native-pixel lattice. Restore observed projected centers verbatim after checking them. Cell vertices are averages of four neighbouring centers. Require new centers inside both geographic and 0.0005-degree densified projected footprints. Clip only newly admitted cells to registered burst × Finnish EEZ × Natural Earth ocean. Union complete group polygons across slabs and again across groups, reporting all duplicate area separately.",
        interpretation="Counts are instrument samples before geometric deduplication. Area is distinct water represented by the retained cell polygons. Absence of a reference or classification of any object is untested.",
        groups=output,cohorts=cohorts)
    atomic(HERE/"geometry.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("project",type=Path);parser.add_argument("data",type=Path)
    args=parser.parse_args();main(args.project,args.data)

