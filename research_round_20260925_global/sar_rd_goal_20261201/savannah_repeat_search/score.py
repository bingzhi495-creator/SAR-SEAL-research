"""Score already locked anonymous port candidates against an existing partial historical day."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer, Geod
import shapely
from shapely.geometry import Point
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/HERE.name
SOURCE=HERE.parent/"independent_us_port_reference"
sys.path[:0]=[str(SOURCE),str(HERE.parent/"newark_phase_history")]
import points
import association as previous
from reference import hydro

LOCK="46bfcc2cd7c15aeb791e5d004e108e03dd869571a9be2f7687affc081abf2c60"
PREFIX="e1a6cdabba63f0ac6248e38f29255342822af21dcac561e6f6b3ca859f6f612f"
GATES=(20,50,120)
RULES=("bracket30","bracket60","bracket120","direct_short_aperture","direct_whole_aperture")


def local_references(times,whole):
    common=shapely.from_geojson((points.DATA/"savannah/newark/common_geometry.geojson").read_text())
    toarea=Transformer.from_crs(4326,5070,always_xy=True).transform
    water=hydro(transform(toarea,shapely.segmentize(common,.0001)),toarea)
    prefix=points.DATA/"savannah/noaa_first_32m.zst.part"
    assert sha256(prefix.read_bytes()).hexdigest()==PREFIX
    tracks,info=points.data_window(common,times[1])
    assert info["sha256_of_contiguous_source_prefix"]==PREFIX
    groups={name:[] for name in RULES}
    for records in tracks.values():
        rows=sorted(records)
        classes={r[3] for r in rows}
        ts=np.array([r[0] for r in rows])
        if len(classes)!=1 or "unconfirmed" in classes or len(np.unique(ts))!=len(ts):
            continue
        coords=np.array([r[1:3] for r in rows])
        post=int(np.searchsorted(ts,times[1]))
        for name in RULES:
            if name.startswith("bracket"):
                limit=int(name[7:])
                if not 0<post<len(ts) or max(times[1]-ts[post-1],ts[post]-times[1])>limit:
                    continue
                p=coords[post-1]+(coords[post]-coords[post-1])*(times[1]-ts[post-1])/(ts[post]-ts[post-1])
            else:
                low,high=(times[0],times[2]) if name=="direct_short_aperture" else whole
                choices=np.flatnonzero((ts>=low)&(ts<=high))
                if not len(choices):
                    continue
                p=coords[choices[np.argmin(abs(ts[choices]-times[1]))]]
            if common.covers(Point(p)):
                groups[name].append((p,water.covers(Point(toarea(*p)))))
    return groups,common,water


def main():
    assert sha256((DATA/"water_blind.npz").read_bytes()).hexdigest()==LOCK
    previous.HERE=HERE;previous.DATA=DATA
    previous.LOCKS={17:("","blind.json",LOCK)}
    with np.load(DATA/"plane_cache.npz") as z:
        mask,domain,fields,_,notes=previous.mesh(17,32617,(z["xyz"],z["basis"],float(z["spacing"])))
    timestamps=json.loads((HERE/"plane.json").read_bytes())["first_mid_last_transmit_utc"]
    t=np.array([datetime.fromisoformat(s).timestamp() for s in timestamps])
    meta=json.loads((SOURCE/"radar_supplement.json").read_bytes())
    base=datetime.fromisoformat(meta["start_utc"].replace("Z","+00:00")).timestamp()
    groups,common,charted=local_references(t,base+np.asarray(meta["tx_first_last_s"]))
    common_utm=transform(Transformer.from_crs(4326,32617,always_xy=True).transform,shapely.segmentize(common,.001))
    # The discrete grid boundary can extend slightly past the nominal product polygon.
    notes["projected_area_outside_public_common_polygon_km2"]=domain.difference(common_utm).area/1e6
    water_utm=transform(Transformer.from_crs(5070,32617,always_xy=True).transform,shapely.segmentize(charted,70))
    wet_common=water_utm.intersection(common_utm)
    clipped=transform(Transformer.from_crs(32617,4326,always_xy=True).transform,domain.intersection(wet_common))
    # Sum per polygon in case components have different ring orientation.
    geod=Geod(ellps="WGS84")
    from shapely.geometry.polygon import orient
    notes["included_searched_area_inside_chart_and_common_geodesic_km2"]=sum(
        abs(geod.geometry_area_perimeter(orient(part,sign=1))[0]) for part in shapely.get_parts(clipped) if part.geom_type=="Polygon")/1e6
    notes["original_mask_alarms_with_centres_outside_nominal_common_chart_by_arm"]={
        name:int((~shapely.intersects_xy(wet_common,*coords.T)).sum()) for name,coords in fields.items()}
    reference_counts={};out={}
    for rule,rows in groups.items():
        ll=np.asarray([p for p,wet in rows]).reshape(-1,2)
        xy=previous.project(ll,4326,32617) if len(ll) else ll
        eligible=shapely.intersects_xy(domain,*xy.T)
        available=ll[eligible]
        reference_counts[rule]=dict(common_nominal=len(ll),charted_water=sum(w for _,w in rows),scoreable=len(available),
                                    scoreable_and_charted=sum(w for (_,w),q in zip(rows,eligible) if q))
        table={}
        for name,candidates in fields.items():
            ca=previous.project(candidates,32617,4326) if len(candidates) else candidates
            distances=np.empty((len(available),len(ca)))
            for i,point in enumerate(available):
                if len(ca):
                    distances[i]=Geod(ellps="WGS84").inv(np.repeat(point[0],len(ca)),np.repeat(point[1],len(ca)),
                                                          ca[:,0],ca[:,1])[2]
            table[name]={str(g):previous.counts(distances,g)["matched"] for g in GATES}
        out[rule]=table
    blind=json.loads((HERE/"blind.json").read_bytes())
    count={name:{k:v[k] for k in ("cap5","cap20","z4")} for name,v in blind["alarms"].items()}
    report=dict(archive_scope="Same 32 MiB incomplete historical NOAA source prefix as source admission",
                short_first_mid_last_utc=timestamps,where=notes,reference=reference_counts,
                alarms_by_predefined_selection=count,one_to_one_anonymous_hits=out,
                interpret_all_unassociated_as_unknown=True,precision=None,true_false_alert_density=None,all_traffic_recall=None)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

