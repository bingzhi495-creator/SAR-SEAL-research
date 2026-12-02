"""Check dated NOAA PORTS current-meter deployments and co-temporal observations."""
from datetime import datetime, timezone
import json
from pathlib import Path
import requests
from shapely.geometry import shape, Point

HERE=Path(__file__).resolve().parent
PRIVATE=HERE.parents[1]/HERE.name/"private"
SERVICE="https://api.tidesandcurrents.noaa.gov"
PORTS_LIST="https://tidesandcurrents.noaa.gov/cdata/StationList?filter=active&pid=21&type=Current+Data"
SITES=("n03020","n06010","n07010")
MID="2025-01-28 14:17:38"


def run():
    geo=shape(json.loads((PRIVATE/"newark/common_geometry.geojson").read_bytes()))
    cache=PRIVATE/"ports_currents"
    cache.mkdir(exist_ok=True)
    def fetch(url, params, name):
        file=cache/(name+".json")
        if not file.exists():
            with requests.get(url,params=params,auth=lambda r:r,timeout=20) as r:
                r.raise_for_status()
                assert len(r.content)<150000
                j=r.json()
            file.write_text(json.dumps(j),encoding="utf8")
        return json.loads(file.read_bytes())
    active=0; sensors=[]; records=0
    for site in SITES:
        meta=fetch(f"{SERVICE}/mdapi/prod/webapi/stations/{site}/deployments.json",{},site+"_deploy")
        rows=fetch(f"{SERVICE}/api/prod/datagetter",dict(station=site,product="currents",begin_date="20250128 14:08",
                   end_date="20250128 14:25",units="metric",time_zone="gmt",bin=2,format="json",
                   application="public_historical_research"),site+"_current")["data"]
        measured=[r["t"]+":00" for r in rows if r.get("s") and r.get("d")]
        records+=len(measured)
        if any(t<MID for t in measured) and any(t>MID for t in measured):
            active+=1
            positions=[Point(v["lng"],v["lat"]) for v in meta["deployments"] if v["deployed"]<=MID and (not v["retrieved"] or MID<=v["retrieved"])]
            if len(positions)==1:sensors.append(positions[0])
    result=dict(source=PORTS_LIST,metadata_api=SERVICE+"/mdapi/prod/",observations_api=SERVICE+"/api/prod/",
                regional_current_stations_checked=len(SITES),actual_current_measurements_in_window=records,
                stations_with_both_sides_observed=active,stations_uniquely_located_by_historical_deployment=len(sensors),
                historically_located_operating_stations_in_radar_footprint=sum(geo.covers(p) for p in sensors),
                other_facilities_exhaustively_checked=False)
    (HERE/"stations.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()

