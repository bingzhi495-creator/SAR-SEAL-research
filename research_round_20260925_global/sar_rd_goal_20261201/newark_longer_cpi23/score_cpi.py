"""Re-query complete-day time windows only after all six-by-three alarms are locked."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point,shape
from shapely.geometry.polygon import orient
from shapely.ops import transform

from acquire import HERE,PUB,BASE,DATA,OLD,READ,LOCK
sys.path.insert(0,str(PUB/"newark_january_complete"))
import measure as earlier
from pyproj import Geod,Transformer
GEOD=Geod(ellps="WGS84")
NS=("64","128","256");RADII=(20,50,120)

def source_geometry():
    administrative=PUB/"newark_january_reference"
    private=BASE/administrative.name/"private"
    geo=shape(READ(private/"newark/common_geometry.geojson"))
    fwd,shore=earlier.score.intake.water(geo)
    utm=Transformer.from_crs(4326,32618,always_xy=True).transform
    return geo,shore,fwd,utm

def locked():
    report=READ(HERE/"lock.json")
    assert report["orig_sha256"]==LOCK and report["all_CPI_had_same_scoreable_mask"]
    with np.load(OLD/"plane_cache.npz") as z:parts=(z["xyz"],z["basis"],float(z["spacing"]))
    sets={};geoms={};areas={}
    for lab in NS:
        archive=(DATA/lab/"water_blind.npz")
        digest=sha256(archive.read_bytes()).hexdigest()
        assert digest==report["windows"][lab]["positions_sha256"]
        with patch.object(earlier.score.association,"DATA",DATA),patch.object(earlier.score.association,"HERE",DATA),patch.object(earlier.score.association,"LOCKS",{18:(lab,lab+"/blind_summary.json",digest)}):
            _,geoms[lab],sets[lab],_,areas[lab]=earlier.score.association.mesh(18,32618,parts)
    assert all(x.equals(geoms["64"]) for x in geoms.values())
    return sets,geoms["64"],areas

def run():
    fields,domain,areas=locked()
    geo,shore,fwd,to_zone=source_geometry()
    zchart=transform(Transformer.from_crs(5070,32618,always_xy=True).transform,shapely.segmentize(shore,70))
    zarea=transform(to_zone,shapely.segmentize(geo,.001))
    clipped=transform(Transformer.from_crs(32618,4326,always_xy=True).transform,domain.intersection(zchart.intersection(zarea)))
    precise=sum(abs(GEOD.geometry_area_perimeter(orient(g,1))[0]) for g in shapely.get_parts(clipped) if g.geom_type=="Polygon")/1.e6
    registry=READ(PUB/"newark_january_complete/archive.json")
    dayfile=BASE/"newark_january_complete/20250123.csv.zst"
    assert dayfile.stat().st_size==registry["archive_bytes"] and earlier.digests(dayfile)[0]==registry["whole_sha256"]
    times={lab:tuple(pd.Timestamp(s) for s in entry["first_mid_last_utc"]) for lab,entry in READ(HERE/"timing.json").items()}
    _,full=earlier.clocks()
    records,pop=earlier.stream(dayfile,geo,times,True)
    old=READ(PUB/"newark_january_complete/results.json")
    assert old["complete"]["complete_rows"]==pop["complete_rows"]
    scenes={};checks=0
    for lab in NS:
        members,_=earlier.ROSTER.qualify(records,times[lab],full,geo,lambda x,y:shore.covers(Point(fwd(x,y))),
                                  lambda x,y:domain.covers(Point(to_zone(x,y))),lab)
        counts={};tables={}
        for rule,m in members.items():
            counts[rule]={name:sum(bool(row[2][i]) for row in m.values()) for i,name in enumerate(earlier.ROSTER.SCOPES)}
            tables[rule]=earlier.hits(m,fields[lab])
            if lab=="64" and READ(HERE/"lock.json")["exact_64_all_alert_arrays"]:
                assert old["short_aperture_matches"][rule]==tables[rule]
                checks+=len(fields[lab])*len(RADII)
        scenes[lab]=dict(reference=counts,matched=tables,alarm_counts={a:len(v) for a,v in fields[lab].items()})
    out=dict(common_wgs84_cell_km2=areas["64"]["independent_sum_wgs84_geodesic_cells_km2"],
       common_chart_clipped_geodesic_km2=precise,common_actual_cells=areas["64"]["scoreable_cells"],
       frozen_alarm_64_counts_reproduced=checks,source_day_rows=pop["complete_rows"],
       full_census_of_real_ships=False,all_traffic_recall=None,precision=None,true_false_alarm_density=None,windows=scenes)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":run()
