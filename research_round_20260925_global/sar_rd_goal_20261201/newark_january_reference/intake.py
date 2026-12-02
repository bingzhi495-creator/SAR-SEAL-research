"""Admit one later historical public US port CPHD/SICD acquisition and archived AIS prefix."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import sys
import json
from urllib.parse import quote
from xml.etree import ElementTree as ET
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point,shape
from shapely.ops import transform
import requests

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]
PRIVATE=D/HERE.name/"private"
P=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path[:0]=[str(P/"tools_local"),str(HERE.parent/"independent_us_port_reference"),
              str(HERE.parent/"public_phase_catalogue_followup"),str(HERE.parent/"public_xband_phase_history")]
import catalogue,admit,coincidence,points
from full_prefix import scan

PREFIX="sar-data/tasks/Port of Newark (NY/NJ), United States/"
URL="https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-23.csv.zst"
CAP=32*1024**2


def dump(file,data):
    (HERE/file).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def radar():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    body,_=admit.get(admit.UM+"?list-type=2&prefix="+quote(PREFIX,safe=""),PRIVATE/"commercial_catalog.xml")
    root=ET.fromstring(body)
    assert root.findtext("{*}IsTruncated")=="false"
    keys={v.findtext("{*}Key") for v in root.findall("{*}Contents")}
    cphd=sorted((v for v in keys if v.endswith("_CPHD.cphd") and v.split("/")[-1].startswith("2025-01-")),
                key=lambda v:v.split("/")[-1])
    assert len(cphd)==2 and "2025-01-23" in cphd[0]
    base=cphd[0].removesuffix("_CPHD.cphd")
    for suffix in ("_GEC.tif","_SICD.nitf",".stac.v2.json"):
        assert base+suffix in keys
    url=admit.UM+quote(base)
    stac=json.loads(admit.get(url+".stac.v2.json",PRIVATE/"stac.json")[0])
    with patch.object(catalogue,"CACHE",PRIVATE):
        record=catalogue.pair(url,stac)
    record.pop("geometry_check",None)
    record.update(eligible_later_january_acquisitions=len(cphd),copyright="Umbra, CC BY 4.0",
                  license="https://registry.opendata.aws/umbra-open-data/")
    dump("radar.json",record)
    return record


def water(geo):
    # All four historical 2024 county sources already have verified ordinary local copies.
    bank=D/"public_phase_catalogue_followup/private"
    with patch.object(coincidence,"CACHE",bank):
        return coincidence.chart(geo)


def references(meta):
    common=shape(json.loads((PRIVATE/"newark/common_geometry.geojson").read_bytes()))
    project,wet=water(common)
    old=shape(json.loads((D/"public_phase_catalogue_followup/private/newark/common_geometry.geojson").read_bytes()))
    _,oldwet=water(old)
    t0=datetime.fromisoformat(meta["start_utc"].replace("Z","+00:00")).timestamp()
    begin,end=t0+np.array(meta["tx_first_last_s"]);mid=(begin+end)/2
    # Reuse the vetted bounded NOAA parser with this acquisition's URL and isolated storage.
    base=PRIVATE/"reference_work"
    (base/"savannah").mkdir(parents=True,exist_ok=True)
    sourcefile=base/"savannah/noaa_first_32m.zst.part"
    if not sourcefile.is_file():
        with patch.object(points,"URL",URL),patch.object(points,"DATA",base),patch.object(points,"CAP",CAP):
            points.data_window(common,mid)
    assert sourcefile.stat().st_size==CAP
    tracks,stats=scan(sourcefile,common,mid,points.category)
    rows={s:{"nominal":Counter(),"water":Counter(),"gaps":[]} for s in ("30","60","120","direct")}
    for obs in tracks.values():
        cats={r[3] for r in obs}
        if len(cats)!=1 or "unconfirmed" in cats:
            continue
        cat=next(iter(cats));items=sorted(obs)
        ts=np.asarray([x[0] for x in items]);xy=np.asarray([x[1:3] for x in items])
        if len(ts)!=len(set(ts)):
            continue
        j=np.searchsorted(ts,mid)
        for key,m in rows.items():
            if key=="direct":
                inside=np.flatnonzero((ts>=begin)&(ts<=end))
                if not len(inside):continue
                at=inside[np.argmin(abs(ts[inside]-mid))];ll=xy[at];delta=float(abs(ts[at]-mid))
            else:
                lim=int(key)
                if not 0<j<len(ts) or max(mid-ts[j-1],ts[j]-mid)>lim:continue
                w=(mid-ts[j-1])/(ts[j]-ts[j-1])
                ll=xy[j-1]+w*(xy[j]-xy[j-1]);delta=float(ts[j]-ts[j-1])
            if not common.covers(Point(ll)):continue
            m["nominal"][cat]+=1
            if wet.covers(Point(project(*ll))):
                m["water"][cat]+=1;m["gaps"].append(delta)
    counts={}
    for k,v in rows.items():
        counts[k]=dict(nominal=sum(v["nominal"].values()),water=sum(v["water"].values()),
                 common_water_categories=dict(v["water"]),bracket_gap_or_direct_offset_minmax_s=None if not v["gaps"] else [min(v["gaps"]),max(v["gaps"])])
    result=dict(utc_full_aperture_midpoint=datetime.fromtimestamp(mid,timezone.utc).isoformat(),
                acquisition_duration_s=float(end-begin), nominal_common_water_km2=wet.area/1e6,
                previous_november_water_km2=oldwet.area/1e6,overlap_with_previous_november_water_km2=wet.intersection(oldwet).area/1e6,
                new_nominal_water_beyond_november_km2=wet.difference(oldwet).area/1e6,
                combined_nominal_water_union_km2=wet.union(oldwet).area/1e6,counts=counts,coverage=stats,
                reference=URL,source_url="https://www.fisheries.noaa.gov/inport/item/77594",
                reference_license="CC0 1.0",chart_source="https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/",
                complete_ship_census=None,known_radar_confirmed_ships=None,scored_sea_km2=None,precision=None,recall=None)
    dump("references.json",result)


if __name__=="__main__":
    references(radar())
