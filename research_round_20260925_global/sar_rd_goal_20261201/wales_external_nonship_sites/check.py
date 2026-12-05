"""Read the Irish weather-buoy deployment epoch and compare fixed sites with 82C1."""
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from math import cos,hypot,radians
from pathlib import Path
import sys

import requests
from shapely.geometry import Point
from shapely.ops import nearest_points

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"wales_icoads_reference"))
from evaluate import same_collection

DATA="https://erddap.marine.ie/erddap/tabledap/IWBNetwork.csv"
QUERY=("station_id,time,latitude,longitude,WaveHeight,WavePeriod,QC_Flag"
       "&station_id=%22M5%22&time%3E=2020-12-03T16:00:00Z&time%3C=2020-12-03T20:00:00Z")
IRISH_DEPLOYMENT="https://data.gov.ie/dataset/y-observation-network-imdbon-deployment-of-weather-buoy-at-m5-celtic-sea-january-2020-september-2021/resource/1123c4de-d518-434f-8711-d0f7a2c1c782"
PEMBROKESHIRE="https://wavenet.cefas.co.uk/details/SPEMBROKWN/INT"
SCARWEATHER=("https://assets.publishing.service.gov.uk/media/623358078fa8f504a99f7356/"
             "Appendix_1d_-_Water_environment.pdf#page=29")
WAVENET_ACCESS="https://www.cefas.co.uk/data-and-publications/wavenet/data-download-procedure/"


def location(polygon,x,y):
    point=Point(x,y)
    closest=nearest_points(point,polygon)[1]
    gap=111.195*hypot((x-closest.x)*cos(radians((y+closest.y)*.5)),y-closest.y)
    return dict(inside_raw_polygon=bool(polygon.covers(point)),approximate_gap_km=round(gap,3))


def main():
    item,region,t0,t1,_=same_collection()
    lock=dict(raw_scene=item["id"],start_utc=t0.isoformat(),end_utc=t1.isoformat(),
              parent_geometry_sha256=sha256(region.wkb).hexdigest(),archival_coords_treated_as_candidate=True)
    lock_path=HERE/"lock.json"
    lock_path.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8",newline="\n")
    with requests.get(DATA+"?"+QUERY,timeout=(9,18),stream=True) as r:
        r.raise_for_status()
        raw=r.raw.read(24_001,decode_content=True)
    if len(raw)>24_000:
        raise ValueError("Unexpected response size")
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf8"))))[1:]
    if any(row["station_id"]!="M5" for row in rows) or not rows:
        raise ValueError("No matching M5 observations")
    positions={(float(row["longitude"]),float(row["latitude"])) for row in rows}
    if len(positions)!=1:
        raise ValueError("Multiple distinct archive coordinates; audit each")
    observed,=positions
    description=-(7+17.858/60),51+41.394/60
    instant=t0+(t1-t0)/2
    nearest=min(rows,key=lambda row:abs((datetime.fromisoformat(row["time"].replace("Z","+00:00"))-instant).total_seconds()))
    marine={
        "deployment_record":IRISH_DEPLOYMENT,"recorded_hourly_source":DATA+"?"+QUERY,
        "received_bytes":len(raw),"sha256":sha256(raw).hexdigest(),"nearby_time_records":len(rows),
        "hourly_position":location(region,*observed),"deployment_text_position":location(region,*description),
        "approximate_longitude_difference_km":111.195*cos(radians(observed[1]))*abs(observed[0]-description[0]),
        "nearest_report_utc":nearest["time"],"nearest_wave_height_m":float(nearest["WaveHeight"]),
        "source_qc_flag":nearest["QC_Flag"],
        "latest_position_retained_in_anonymous_output":False
    }
    pemb=location(region,-(5+13/60+49/3600),51+27/60+22/3600)
    scar=location(region,-(3+56/60),51+26/60)
    result=dict(lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),marine_institute=marine,
                cefas=dict(south_pembrokeshire=dict(**pemb,source=PEMBROKESHIRE,
                                                  nominal_last_known_redeployment_2020="2020-11-06"),
                           scarweather=dict(**scar,source=SCARWEATHER),
                           publisher_archive_access=WAVENET_ACCESS,exact_2020_rows_read=0),
                formal_scored=False,raw_waveforms_at_fixed_locations_read_here=False)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({"irish":marine,"cefas":result["cefas"]}))


if __name__=="__main__":
    main()
