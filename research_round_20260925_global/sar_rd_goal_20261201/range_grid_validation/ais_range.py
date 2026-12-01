"""Report only aggregate broad native-window membership after reading the fixed range prescription."""
import argparse
from bisect import bisect_left
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Point, shape
from shapely.prepared import prep

from acquire import PRIVATE, ROOT, save
from range_support import GEO, geometric_delay, prescription
from validate_grid import EPOCH, annotation_orbit, embedded_orbit, fixed_xyz

sys.path.append(str(ROOT.parent/"public_segment_geometry"))
from ais_extent import collect


def position(rows, t):
    stamps = [r[0] for r in rows]
    j = bisect_left(stamps,t)
    if j<len(rows) and stamps[j]==t:
        return rows[j][1:]
    if j==0 or j==len(rows):
        return None
    a,b=rows[j-1],rows[j]
    if max(t-a[0],b[0]-t)>30:
        return None
    w=(t-a[0])/(b[0]-a[0])
    return a[1]+w*(b[1]-a[1]), a[2]+w*(b[2]-a[2])


def main(archive):
    frozen=json.loads((ROOT/"range_definition.json").read_text())
    xml=ET.parse(sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml"))[0])
    g=[tuple(float(r.findtext(k)) for k in ("longitude","latitude","height")) for r in xml.findall(".//geolocationGridPoint")]
    interpolated_height=LinearNDInterpolator(np.asarray(g)[:,:2],np.asarray(g)[:,2])
    orbit=annotation_orbit(xml)
    _,onboard=embedded_orbit()
    polygons=[shape(f["geometry"]) for f in json.loads(GEO.read_text())["features"][:2]]
    tracks,crc=collect(archive,prep(polygons[0].union(polygons[1]).envelope.buffer(.05)))
    results={}
    for i,poly in enumerate(polygons):
        rule=prescription(i,xml)
        geometry_times=np.asarray(rule["times"])
        t0,t1=geometry_times[[0,-1]]
        true_mid=(t0+t1)/2
        assert frozen[str(i)]["valid_native_columns"]==rule["n"] and frozen[str(i)]["native_fs_hz"]==rule["fs"]
        primary=0
        all_conditions=0
        margin_over_1km=0
        candidates=0
        all_times_covered=0
        for points in tracks.values():
            location=position(points,EPOCH.timestamp()+true_mid)
            if location is None or not poly.covers(Point(location)):
                continue
            candidates+=1
            lon,lat=location
            h=float(interpolated_height(lon,lat))
            assert np.isfinite(h)
            delay=geometric_delay(orbit,fixed_xyz(lon,lat,h),true_mid,rule["raw_origin"])
            j=(delay-rule["origins"]["physical_nominal"])*rule["fs"]
            primary+=int(0<=j<=rule["n"]-1)
            margins=[]
            covered=True
            for tt in [t0,true_mid,t1]:
                pt=position(points,EPOCH.timestamp()+tt)
                if pt is None:
                    covered=False
                    break
                hg=float(interpolated_height(*pt))
                for hh in (hg,-50.,0.,50.,100.):
                    xyz=fixed_xyz(*pt,hh)
                    for model in (orbit,onboard):
                        tau=geometric_delay(model,xyz,tt,rule["raw_origin"])
                        for origin in rule["origins"].values():
                            offset=(tau-origin)*rule["fs"]
                            margins.append(min(offset,rule["n"]-1-offset)*299792458/(2*rule["fs"]))
            if covered:
                all_times_covered+=1
                all_conditions+=int(min(margins)>=0)
                margin_over_1km+=int(min(margins)>1000)
        results[str(i)]=dict(subswath=rule["swath"],time_bracketed_candidates_in_focused_footprint=candidates,
              inside_nominal_native_range_at_midtime=primary, candidates_bracketed_at_all_three_test_times=all_times_covered,
              inside_native_range_all_time_orbit_height_delay_variants=all_conditions,
              more_than_1km_from_each_range_edge_all_variants=margin_over_1km)
    save(ROOT/"ais_range_result.json",dict(source_crc32=crc, scopes=results, max_report_seconds_each_side=30,
          geometry_frozen_before_ais=True, sensitivity_height_m=[-50,0,50,100],
          time_choices=["first received line","midpoint","last received line"],orbit_choices=["GRD reference","archived PVT"],
          range_origin_choices=list(rule["origins"]),scope="Native range support supplies no independent RD response, Doppler position or detection truth."))


if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("archive",type=Path)
    main(pa.parse_args().archive)
