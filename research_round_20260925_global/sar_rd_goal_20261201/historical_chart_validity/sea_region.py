"""Identify the two historic sea areas using Marine Regions' pre-2020 IHO v3 boundary."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import requests
import numpy as np
from audit import read,domain,layer,compare


def main(project,data,cache,out):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    import shapely
    from shapely.geometry import shape
    from pyproj import Transformer
    url="https://geo.vliz.be/geoserver/MarineRegions/wfs"
    par=dict(service="WFS",version="1.0.0",request="GetFeature",typeName="MarineRegions:iho",
             outputFormat="application/json",srsName="EPSG:4326",CQL_FILTER="mrgid IN (2350,4286)")
    file=cache/"named_ihov3_seas.geojson"
    with requests.Session() as s:
        s.auth=lambda r:r
        if not file.exists():
            r=s.get(url,params=par,timeout=90)
            r.raise_for_status()
            assert len(r.json()["features"])==2
            file.write_bytes(r.content)
    features=read(file)["features"]
    assert {int(f["properties"]["mrgid"]) for f in features}=={2350,4286}
    north_iho=shape(next(f["geometry"] for f in features if int(f["properties"]["mrgid"])==2350))
    shapely.prepare(north_iho)
    north_releases={}
    for k in ["2017v1","2019v1","2019v2","2021v1"]:
        north_releases[k]=[r for r in layer(cache/(k+".zip")) if shapely.intersects_xy(north_iho,*r.point)]
    north_pairs={}
    stable_keys=[]
    for a,b in [("2019v1","2019v2"),("2017v1","2019v2"),("2019v2","2021v1"),("2017v1","2021v1")]:
        rec,stats=compare(north_releases[a],north_releases[b])
        north_pairs[a+"_"+b]=stats
        if (a,b)!=("2019v1","2019v2"):
            stable_keys.append({r.key for r in rec})
    results={}
    for day in ["20200824","20200910"]:
        _,_,west,north,cells,manifest=domain(project,data/"dense_later_replay"/day,day)
        inverse=Transformer.from_crs(32631,4326,always_xy=True)
        seas={}
        for f in features:
            ident=int(f["properties"]["mrgid"])
            g=shape(f["geometry"])
            shapely.prepare(g)
            total=0
            for first in range(0,len(cells),128):
                rr,cc=np.nonzero(cells[first:first+128])
                lon,lat=inverse.transform(west+20*(cc+.5),north-20*(first+rr+.5))
                total+=int(shapely.intersects_xy(g,lon,lat).sum())
            seas[{2350:"North Sea",4286:"Gulf of Guinea"}[ident]]=dict(cells=total,area_km2=total*.0004)
        results[day]=dict(whole_supported_cells=manifest["cells"],iho=seas)
    out.write_text(json.dumps(dict(service=url,query=par,
                                   official_boundary_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                   north_sea_release_totals={k:dict(all_rows=len(v),active_fixed=sum(r.fixed() for r in v))
                                                              for k,v in north_releases.items()},
                                   north_sea_version_comparisons=north_pairs,
                                   north_sea_active_fixed_three_dates_all_distances_within_200m=len(set.intersection(*stable_keys)),
                                   dates=results),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["project","data","cache","out"]:
        p.add_argument("--"+name,type=Path,required=True)
    main(**vars(p.parse_args()))
