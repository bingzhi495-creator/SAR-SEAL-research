"""Score every sealed representation at each aperture's own measured time, using the NOAA complete day."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry.polygon import orient
from shapely.ops import transform
from pyproj import Geod,Transformer

from source import HERE,PUB,CACHE,OLD,READ,save,LENGTHS

def score():
    manifest=READ(HERE/"blind.json")
    windows=READ(HERE/"physics.json")["windows"]
    for n in LENGTHS:
        folder=CACHE/f"n{n}"
        expected=manifest["windows"][str(n)]["positions_sha256"]
        assert sha256((folder/"water_blind.npz").read_bytes()).hexdigest()==expected
    spec=importlib.util.spec_from_file_location("old_newark_score",PUB/"newark_jan28_search/score.py")
    older=importlib.util.module_from_spec(spec);spec.loader.exec_module(older)
    geod=Geod(ellps="WGS84")
    def project(src,dst):return Transformer.from_crs(src,dst,always_xy=True).transform
    assessed={}
    for n in LENGTHS:
        folder=CACHE/f"n{n}"
        entry=windows[str(n)]
        save(folder/"plane.json",entry)
        cut=manifest["windows"][str(n)]["positions_sha256"]
        with np.load(folder/"plane.npz") as g,patch.object(older.association,"HERE",folder), \
            patch.object(older.association,"DATA",folder),patch.object(older.association,"LOCKS",{18:("","search.json",cut)}):
            mask,domain,alarms,_,area=older.association.mesh(18,32618,(g["xyz"],g["basis"],float(g["spacing"])))
        with patch.object(older,"HERE",folder):
            groups,common,water,_=older.load_references()
        square=transform(project(4326,32618),shapely.segmentize(common,.001))
        chart=transform(project(5070,32618),shapely.segmentize(water,70)).intersection(square)
        clipped=transform(project(32618,4326),domain.intersection(chart))
        wet_area=sum(abs(geod.geometry_area_perimeter(orient(p,1))[0]) for p in shapely.get_parts(clipped) if p.geom_type=="Polygon")/1e6
        count={};table={}
        for rule,rows in groups.items():
            ll=np.asarray([r[0] for r in rows]).reshape(-1,2)
            charted=np.array([r[1] for r in rows],bool)
            xy=older.association.project(ll,4326,32618) if len(ll) else ll
            active=shapely.intersects_xy(domain,*xy.T)
            selected=ll[active&charted];count[rule]=dict(nominal=len(rows),charted=int(charted.sum()),in_searched_cells=int(active.sum()),charted_and_searched=len(selected))
            hits={}
            for arm,calls in alarms.items():
                locs=older.association.project(calls,32618,4326) if len(calls) else calls
                dist=np.empty((len(selected),len(locs)))
                for k,pt in enumerate(selected):
                    if len(locs):dist[k]=geod.inv(np.full(len(locs),pt[0]),np.full(len(locs),pt[1]),*locs.T)[2]
                hits[arm]={str(r):older.association.counts(dist,r)["matched"] for r in (20,50,120)}
            table[rule]=hits
        row=dict(matched_one_to_one=table,reference=count,exact_common_chart_clipped_geodesic_km2=wet_area,
                 scoreable_cells=int(mask.sum()),alarm_counts={k:len(v) for k,v in alarms.items()})
        if n==64 and manifest["same_original_search_domain"]:
            old=READ(PUB/"newark_jan28_search/results.json")
            assert old["reference"]==count and old["matched_one_to_one"]==table and old["number_alarms"]==row["alarm_counts"]
            assert abs(old["area_and_qa"]["exact_common_chart_clipped_geodesic_km2"]-wet_area)<1e-9
        assessed[str(n)]=row
    assert len({x["scoreable_cells"] for x in assessed.values()})==1
    save(HERE/"results.json",dict(windows=assessed,reference_source="Complete NOAA day",true_precision=None,true_false_alarm_density=None,
         all_traffic_recall=None,existing_64_score_reproduced=bool(manifest["same_original_search_domain"])))
if __name__=="__main__":score()

