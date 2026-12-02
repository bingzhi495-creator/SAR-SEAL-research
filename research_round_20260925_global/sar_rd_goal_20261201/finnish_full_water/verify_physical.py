"""Recheck both physical swaths, all core cells and separate full vs partial area unions."""
import sys
import numpy as np
import shapely
from scipy import ndimage
from scipy.stats import spearmanr
from shapely.geometry import shape
from shapely.ops import unary_union,transform as geo_transform
from pyproj import Transformer
import zstandard

from intake_physical import CACHE,DATA,HERE,ROOT,SOURCE_DIR,GROUPS,META,SOURCE,read,write,water
from swath_geometry import four_points,prescription
from physical import common,map_pass,project
from instrument import shape_info


def direct_spectrum(g):
    d=CACHE/str(g)
    block=(SOURCE_DIR/"private/3/chunks") if g==3 else d/"chunks"
    signal=read(HERE/f"signal_{g}.json")
    packets=read(d/"headers.json")["attributes"]["metadata"]
    p=packets[0]
    (rows,cols),(h,w)=shape_info(read(META/SOURCE/f"shape{g}.json"))
    pow=np.load(d/"power.npy",mmap_mode="r")
    fs=signal["fc_sample_rate_hz"]
    length=round(fs*p["tx_pulse_length"]);fast=np.arange(length)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*fast+.5*p["tx_ramp_rate"]*fast**2))
    selected_windows=[0,len(pow)//2,len(pow)-1]
    columns=np.linspace(0,pow.shape[-1]-1,12,dtype=int)
    t=np.arange(64);taper=np.hanning(64)
    transform=np.exp(-2j*np.pi*(np.arange(64)-32)[:,None]*t/64)
    err=0.
    clock=read(d/"clock.json")
    starts=clock.get("pulse_start_indices",list(range(0,rows-63,16)))
    assert len(starts)==len(pow)
    for k in selected_windows:
        start=starts[k]
        for c in columns:
            x=np.zeros((64,length),dtype="c8")
            for ti in range(start//h,(start+63)//h+1):
                for tj in range(c//w,(c+length-1)//w+1):
                    raw=zstandard.ZstdDecompressor().decompress((block/f"{ti}_{tj}.zst").read_bytes(),max_output_size=h*w*8)
                    arr=np.frombuffer(raw,dtype="<c8").reshape(h,w)
                    ys,ye=max(start,ti*h),min(start+64,(ti+1)*h)
                    xs,xe=max(c,tj*w),min(c+length,(tj+1)*w)
                    x[ys-start:ye-start,xs-c:xe-c]=arr[ys-ti*h:ye-ti*h,xs-tj*w:xe-tj*w]
            rc=x.astype(complex)@replica.conj()/np.sqrt(length)
            expected=np.abs(transform@(rc*taper))**2/np.sum(taper**2)
            err=max(err,float(np.max(abs(expected-pow[k,:,c]))/max(1.e-20,expected.max())))
    assert err<1.e-5
    return dict(frames=len(selected_windows),slant_columns=len(columns),bins_per_column=64,
                max_difference_over_column_peak=float(err))


def land(g):
    if g==3:
        return read(HERE.parent/"finnish_independent_sea/land_3.json")["parts"]
    d=CACHE/str(g);info=read(HERE/f"grid_{g}.json")
    xmls,orb,poly,_=common()
    # Clip the coast before calculating its complement inside the whole burst. Using
    # domestic water alone as 'ocean' here would accidentally count foreign water as land.
    waters=unary_union([shapely.make_valid(shape(f["geometry"])).intersection(poly[g]) for f in
                         read(DATA/"independent_pass_inventory/catalog_cache/ocean.json")["features"]])
    land_region=poly[g].difference(waters)
    clock=read(d/"clock.json");headers=read(d/"headers.json")["attributes"]["metadata"]
    rd=np.load(d/"power.npy",mmap_mode="r");out=[]
    for xml in xmls:
        data=four_points(xml,info["swath"],land_region,map_pass.intensity)
        if data is None:continue
        mask,xyz,focus=data
        if not mask.any():continue
        ix=np.linspace(0,xyz.shape[1]-1,min(4096,xyz.shape[1]),dtype=int)
        field,support=project(rd,{"xyz":xyz[:,ix]},clock,prescription(headers,xml,info["swath"]),return_support=True,orbit=orb)
        keep=support>0
        if not keep.any():continue
        ref=focus[mask][ix][keep]
        corr={kind:float(spearmanr(x[keep],ref).statistic) for kind,x in zip(("signed","opposite","permuted_doppler_bins","frequency_marginal"),field)} if len(ref)>1 and np.ptp(ref)>0 else None
        out.append(dict(suffix=xml.parent.name[-4:],common=int(keep.sum()),spearman_with_grd=corr))
    return out


def verify():
    geo=read(HERE.parent/"finnish_independent_sea/geometry.json")
    _,_,polys,_=common();water_union=water()
    projected=Transformer.from_crs(4326,3035,always_xy=True).transform
    to_ll=Transformer.from_crs(3035,4326,always_xy=True).transform
    report=[];domains={};nominal={}
    for g in GROUPS:
        source=read(HERE/f"signal_{g}.json");meta=read(HERE/f"grid_{g}.json")
        assert source["raw_shape"][0]==len(read(CACHE/str(g)/"headers.json")["attributes"]["metadata"])
        full=source["raw_shape"][0]>=1000;d=shapely.from_wkb((CACHE/f"domain_{g}.wkb").read_bytes())
        cut=polys[g].intersection(water_union);bounded=geo_transform(projected,shapely.segmentize(cut,.001))
        bins=source["doppler_bin_spacing_hz"];coretotal=0;outside=0
        ring=np.ones((13,13),dtype="i4");ring[4:9,4:9]=0
        for p in meta["parts"]:
            with np.load(CACHE/str(g)/("sea_"+p["suffix"]+".npz")) as z:
                mask,xy,core=z["mask"],z["xy"],z["core"]
                assert mask.sum()==len(xy) and all(np.array_equal(mask,np.isfinite(z[k])&(z[k]>0)) for k in ("power","reference"))
                n=ndimage.convolve(mask.astype("i4"),ring,mode="constant",cval=0)
                safe=ndimage.minimum_filter(mask.astype("i4"),size=3,mode="constant",cval=0)>0
                assert np.array_equal(safe&(n>=100),core)
                sel=xy[core[mask]];coretotal+=len(sel)
                assert shapely.contains_xy(d,*sel.T).all()
                lon,lat=to_ll(*sel.T);outside+=int(np.sum(~shapely.contains_xy(cut,lon,lat)))
        assert coretotal==meta["searched_cells"] and abs(d.area/1.e6-meta["group_area_km2"])<1.e-8
        domains[g]=d;nominal[g]=bounded
        report.append(dict(group=g,swath=meta["swath"],partial=not full,pulses=source["raw_shape"][0],
            full_64_frames=source["power_shape"][0],slant_spacing_m=source["slant_spacing_m"],frequency_bin_hz=bins,
            valid_cells=meta["common_finite_cells"],core_cells=coretotal,area_km2=d.area/1e6,
            nominal_area_km2=bounded.area/1e6,area_outside_nominal_km2=d.difference(bounded).area/1e6,
            core_centers_outside_region=outside,first_utc=source["first_utc"],last_utc=source["last_utc"]))
    summaries={}
    for label,groups in (("full_13",[g for g in GROUPS if g!=0]),("including_partial_14",GROUPS)):
        area=unary_union([domains[g] for g in groups]);before=unary_union([nominal[g] for g in groups])
        summaries[label]=dict(number_of_groups=len(groups),group_area_sum_km2=sum(domains[g].area for g in groups)/1e6,
                  deduplicated_actual_km2=area.area/1e6,nominal_water_union_km2=before.area/1e6,
                  core_cells=sum(r["core_cells"] for r in report if r["group"] in groups),area_valid=area.is_valid)
    checks={}
    for g in (0,1,3):checks[str(g)]={"frequency_check":direct_spectrum(g),"static_land":land(g)}
    for g in GROUPS:
        if read(HERE/f"signal_{g}.json").get("excluded_by_consecutive_header_checks",0):
            checks.setdefault(str(g),{})["frequency_check"]=direct_spectrum(g)
    write(HERE/"physical_summary.json",dict(date="2021-09-22",polarization="VV",platform="S1B",read_broadcast_or_facilities=False,
          groups=report,coverage=summaries,frequency_and_land_checks=checks,geometry_ties=geo["slant_range_residual_m"],
          precise_orbit=geo["precise_orbit"],zero_doppler_residual_ms=geo["zero_doppler_residual_ms"]))


if __name__=="__main__":
    verify()
