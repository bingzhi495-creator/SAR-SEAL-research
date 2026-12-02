"""Associate the sealed short-aperture search only after the source and domain are bound."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Point,shape
from shapely.geometry.polygon import orient
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]
DATA=D/HERE.name
sys.path[:0]=[str(Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201/tools_local")),
              str(HERE.parent/"newark_january_reference"),str(HERE.parent/"newark_phase_history")]
import intake,association
SOURCES=HERE.parent/"newark_jan28_reference"
PRIVATE=D/SOURCES.name/"private"
sys.path.insert(0,str(SOURCES))
from day_points import scan_for_score as scan
from pyproj import Geod,Transformer

LOCK="6b806674143a3d7e23e217b6d61cd5f8233c91867bec8c15b8e9f343053969cf"
CONDITIONS=("bracket30","bracket60","bracket120","direct_short_aperture","direct_whole_aperture")


def load_references():
    plane=json.loads((HERE/"plane.json").read_bytes())
    short=np.array([datetime.fromisoformat(s).timestamp() for s in plane["first_mid_last_transmit_utc"]])
    published=json.loads((SOURCES/"radar.json").read_bytes())
    whole=datetime.fromisoformat(published["start_utc"].replace("Z","+00:00")).timestamp()+np.asarray(published["tx_first_last_s"])
    assert whole[0]<=short[0]<=short[2]<=whole[1]
    common=shape(json.loads((PRIVATE/"newark/common_geometry.geojson").read_bytes()))
    proj,water=intake.water(common)
    path=PRIVATE/"20250128.csv.zst"
    transcript=json.loads((SOURCES/"archive.json").read_bytes())
    tracks,rec=scan(path,common,short[1],intake.points.category)
    assert rec["sha256_of_entire_scan"]==transcript["whole_sha256"]
    out={k:[] for k in CONDITIONS}
    for items in tracks.values():
        rows=sorted(items);cats={s[3] for s in rows}
        ts=np.array([r[0] for r in rows]);ll=np.asarray([r[1:3] for r in rows])
        if len(cats)!=1 or "unconfirmed" in cats or len(np.unique(ts))!=len(ts):continue
        i=np.searchsorted(ts,short[1])
        for rule in CONDITIONS:
            if rule.startswith("bracket"):
                g=int(rule[7:])
                if not 0<i<len(ts) or max(short[1]-ts[i-1],ts[i]-short[1])>g:continue
                w=(short[1]-ts[i-1])/(ts[i]-ts[i-1]);p=ll[i-1]+w*(ll[i]-ll[i-1])
            else:
                window=whole if rule.endswith("whole_aperture") else short[[0,2]]
                j=np.flatnonzero((ts>=window[0])&(ts<=window[1]))
                if not len(j):continue
                p=ll[j[np.argmin(abs(ts[j]-short[1]))]]
            if common.covers(Point(p)):
                out[rule].append((p,water.covers(Point(proj(*p)))))
    return out,common,water,plane


def main():
    assert sha256((DATA/"water_blind.npz").read_bytes()).hexdigest()==LOCK
    with np.load(DATA/"plane_cache.npz") as z,patch.object(association,"DATA",DATA),patch.object(association,"HERE",HERE), \
         patch.object(association,"LOCKS",{18:("","blind.json",LOCK)}):
        _,domain,fields,_,summary=association.mesh(18,32618,(z["xyz"],z["basis"],float(z["spacing"])))
    groups,common,charted,plane=load_references()
    area=Geod(ellps="WGS84")
    convert=lambda src,dst:Transformer.from_crs(src,dst,always_xy=True).transform
    common_utm=transform(convert(4326,32618),shapely.segmentize(common,.001))
    wet=transform(convert(5070,32618),shapely.segmentize(charted,70)).intersection(common_utm)
    clipped=transform(convert(32618,4326),domain.intersection(wet))
    summary["exact_common_chart_clipped_geodesic_km2"]=sum(abs(area.geometry_area_perimeter(orient(p,1))[0]) for p in shapely.get_parts(clipped) if p.geom_type=="Polygon")/1e6
    summary["alarm_centers_outside_common_and_chart"]={key:int((~shapely.intersects_xy(wet,*pts.T)).sum()) for key,pts in fields.items()}
    counts={};tables={}
    for condition,rows in groups.items():
        ll=np.asarray([r[0] for r in rows]).reshape(-1,2)
        water_flag=np.asarray([r[1] for r in rows],dtype=bool)
        projected=association.project(ll,4326,32618) if len(ll) else ll
        ok=shapely.intersects_xy(domain,*projected.T)
        counts[condition]=dict(nominal=len(ll),charted=int(water_flag.sum()),in_searched_cells=int(ok.sum()),
                                 charted_and_searched=int((ok&water_flag).sum()))
        refs=ll[ok&water_flag]
        tables[condition]={}
        for key,points in fields.items():
            cand=association.project(points,32618,4326) if len(points) else points
            dist=np.empty((len(refs),len(cand)))
            for j,p in enumerate(refs):
                if len(cand):
                    dist[j]=area.inv(np.full(len(cand),p[0]),np.full(len(cand),p[1]),*cand.T)[2]
            tables[condition][key]={str(g):association.counts(dist,g)["matched"] for g in (20,50,120)}
    alarm={k:len(v) for k,v in fields.items()}
    report=dict(blind_hash=LOCK,short_first_mid_last_utc=plane["first_mid_last_transmit_utc"],area_and_qa=summary,
                 number_alarms=alarm,reference=counts,matched_one_to_one=tables,main_rule="bracket60",
                 score_eligibility="Nominal common footprint, charted water and cell in frozen radar domain",
                 complete_reference_population=None,precision=None,true_false_alarm_density=None,all_traffic_recall=None)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
