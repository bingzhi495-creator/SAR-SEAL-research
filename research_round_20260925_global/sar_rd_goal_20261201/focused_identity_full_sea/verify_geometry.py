"""Independently check physical distances, north orientation and multi-chart native bilinear power samples."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from measure_windows import HERE,EARLY,LATER,Raster,banks,inverse_bilinear,put


def main(data):
    from pyproj import Geod
    ellipsoid=Geod(ellps="WGS84")
    records={}
    for day in (*EARLY,*LATER):
        source=Raster(data,day,True)
        raw=banks(data,day)["full"]
        use=np.linspace(0,len(raw)-1,min(301,len(raw)),dtype=int)
        row,col=raw[use,1:].T
        xx,yy=source.aff*(2*col+1,2*row+1)
        north=source.to_ll.transform(xx,yy+317.5)
        south=source.to_ll.transform(xx,yy-317.5)
        east=source.to_ll.transform(xx+317.5,yy)
        west=source.to_ll.transform(xx-317.5,yy)
        az,_,dist_ns=ellipsoid.inv(*south,*north)
        _,_,dist_ew=ellipsoid.inv(*west,*east)
        tx=2*col+1-5.75;ty=2*row+1+7.25
        measured=source.sample(ty,tx)
        lon,lat=source.to_ll.transform(*(source.aff*(tx,ty)))
        expected=np.full(len(measured),np.nan)
        for i,(x,y) in enumerate(zip(tx,ty)):
            best=0
            for k,(y0,y1,x0,x1) in enumerate(source.bounds):
                if not(y0<=y<=y1 and x0<=x<=x1):continue
                geom=source.geos[k]
                r,c=inverse_bilinear(geom,lat[i],lon[i])
                if not(0<=r<511 and 0<=c<511):continue
                vh,valid=source.native(k)
                ir,ic=int(r),int(c)
                if not valid[ir:ir+2,ic:ic+2].all():continue
                margin=1+int(np.floor(64*min(r,c,511-r,511-c)))
                if margin<=best:continue
                best=margin
                # Bilinear interpolation in an independently extracted 2x2 native power array.
                cells=vh[ir:ir+2,ic:ic+2].astype("f8")**2
                expected[i]=map_coordinates(cells,np.array([[r-ir],[c-ic]]),order=1,prefilter=False)[0]
        assert np.array_equal(np.isfinite(expected),np.isfinite(measured))
        valid=np.isfinite(expected)
        delta=np.max(np.abs(expected[valid]-measured[valid])/expected[valid])
        assert delta<1e-7 and np.max(np.abs(np.r_[dist_ns,dist_ew]-635))<1.
        records[day]=dict(grid_sampled_centers=len(use),independent_supported_power_samples=int(valid.sum()),
          largest_relative_direct_power_error=float(delta),
          north_south635m_ellipsoidal_range_m=[float(min(dist_ns)),float(max(dist_ns))],
          east_west635m_ellipsoidal_range_m=[float(min(dist_ew)),float(max(dist_ew))],
          grid_north_offset_from_true_north_deg_range=[float(min(az)),float(max(az))])
    put(HERE/"physical_checks.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)
