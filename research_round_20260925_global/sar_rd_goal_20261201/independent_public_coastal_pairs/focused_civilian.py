"""Measure identical focused windows on all stable civilian references at the same historical pass."""
import argparse
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Point,shape
from pyproj import Geod
from finland import at,load_day,epoch
from focused_fixed import eligible_facilities,buffer_reader,footprint_inverse
from screen import HERE,read,write,masks


def summary(a):
    v=np.asarray(a)
    return dict(n=len(v),above_local_background=int((v>0).sum()),
                min_median_max_dB=np.percentile(v,[0,50,100]).tolist() if len(v) else None)


def run(data):
    cache=data/HERE.name
    private=data/"finnish_independent_sea/private"
    byclock,civil,_=load_day(cache)
    tracks=byclock["receiver"]
    water=masks(cache,data)["FIN"]
    geometry=read(cache/"matched.geojson")["features"]
    geod=Geod(ellps="WGS84")
    objects={}
    for f in sorted(geometry,key=lambda x:x["properties"]["index"]):
        a=f["properties"]
        midpoint=(epoch(a["first_measured_utc"])+epoch(a["last_estimated_utc"]))/2
        boundary=shape(f["geometry"]).intersection(water)
        reference=at(tracks,midpoint,30)
        for ident,ll in reference.items():
            if ident in civil and boundary.covers(Point(ll)) and ident not in objects:
                objects[ident]=midpoint,ll
    xmls=sorted((private/"official_xml").glob("*/annotation_vv.xml"))
    initial=np.asarray([v[1] for v in objects.values()])
    if not len(initial):
        return dict(source_contacts=0,validated_focused_windows=0)
    first={p:footprint_inverse(p,initial) for p in xmls}
    clocks={}; readers={}; types=[]; patches=[]; ll_xy=[];times=[]
    ratios=[];maximum=[];adjustments=[];nearest=[];excluded=Counter()
    y,x=np.mgrid[-7:8,-7:8];annulus=(x*x+y*y>=16)&(x*x+y*y<=49)
    turbines=eligible_facilities(cache)
    for j,(ident,(start,initial_ll)) in enumerate(objects.items()):
        selected=max(first,key=lambda k:first[k][1][j])
        if first[selected][1][j]<32:
            excluded["focused_boundary"]+=1;continue
        if selected not in clocks:
            pt=ET.parse(selected).findall(".//geolocationGridPoint")
            knots=np.asarray(sorted((int(v.findtext("line")),int(v.findtext("pixel")),
                                     epoch(v.findtext("azimuthTime")+"Z")) for v in pt))
            ax=[np.unique(knots[:,i]) for i in (0,1)]
            clocks[selected]=RegularGridInterpolator(ax,knots[:,2].reshape(len(ax[0]),len(ax[1])))
        rc=first[selected][0][j:j+1];timing=None
        for _ in range(3):
            timing=float(clocks[selected](rc)[0])
            bracket=at({ident:tracks[ident]},timing,30)
            if ident not in bracket:break
            ll=bracket[ident]
            rc,margin=footprint_inverse(selected,np.asarray([ll]))
            assert margin[0]>=32
        if ident not in bracket:
            excluded["no_focused_time_bracket"]+=1;continue
        assert abs(float(clocks[selected](rc)[0])-timing)<.001
        if selected not in readers:
            readers[selected]=buffer_reader(selected.parent.name,private,cache)
        window=readers[selected](rc[0])
        if np.any(window<=0) or not np.isfinite(window).all():
            excluded["focused_power_support"]+=1;continue
        baseline=np.median(window[annulus])
        ratios.append(float(10*np.log10(window[7,7]/baseline)))
        maximum.append(float(10*np.log10(np.max(window[6:9,6:9])/baseline)))
        adjustments.append(abs(timing-start))
        nearest.append(min(geod.inv(*ll,point.x,point.y)[2] for _, point in turbines))
        types.append(civil[ident]);patches.append(window);ll_xy.append(ll);times.append(timing)
    np.savez_compressed(cache/"declared_civilian_focused_VV.npz",power=np.asarray(patches),
                        categories=np.asarray(types),ll=np.asarray(ll_xy),epoch=np.asarray(times))
    return dict(source_contacts=len(initial),validated_focused_windows=len(patches),excluded=dict(excluded),
        source_selection="First eligible nominal paired echo/SLC footprint per unique stable civilian identity; date, receiver bracketing and sea jurisdiction fixed.",
        focused_zero_doppler_iteration="Three local updates using official GRD tie-grid azimuthTime and interpolated historic reports. Last timing update below 1 ms for all retained windows.",
        categories=dict(Counter(types)),maximum_time_adjustment_from_burst_midpoint_s=max(adjustments,default=None),
        within_200m_of_a_registered_finnish_turbine=sum(x<=200 for x in nearest),
        center_single_vs_local_median=summary(ratios),central_3x3_max_vs_local_median=summary(maximum),
        radar_identity_confirmed=0,
        scope="Presence reports are independent; a bright or dim registered cell does not isolate a ship, compensate maritime motion, or define an RD mask.")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("data",type=Path)
    v=a.parse_args();write(HERE/"focused_civilian.json",run(v.data))

