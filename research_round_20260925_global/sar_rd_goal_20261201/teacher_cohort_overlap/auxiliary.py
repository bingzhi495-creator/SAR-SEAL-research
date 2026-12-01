"""Acquire only matched precise orbit and standard SNAP GL1/EGM96 resources for the two public passes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession, write_atomic

BASE="https://step.esa.int/auxdata/"
DAYS=("20200719","20200724")


def fetch(url,optional=False):
    with PublicSession() as session:
        for attempt in range(3):
            try:
                response=session.get(url,timeout=(10,50))
                if optional and response.status_code==404:
                    return None
                response.raise_for_status()
                return response.content
            except (OSError,ValueError):
                if attempt==2:
                    raise


def run(day):
    scene=HERE/"private"/day/"product.SAFE"
    archive=HERE/"private/auxiliary"
    xml,=(scene/"annotation").glob("*-vh-*.xml")
    doc=ET.parse(xml)
    sat=doc.findtext(".//adsHeader/missionId")
    tm=datetime.strptime(day,"%Y%m%d")
    prefix=BASE+"orbits/Sentinel-1/POEORB/"+sat+"/"+day[:4]+"/"+day[4:6]+"/"
    listing=fetch(prefix).decode()
    pred=(tm-timedelta(days=1)).strftime("%Y%m%d")
    succ=(tm+timedelta(days=1)).strftime("%Y%m%d")
    orbit,=[v for v in re.findall('href="([^"]+)"',listing) if f"_V{pred}T225942_{succ}T005942.EOF.zip" in v]
    body=fetch(prefix+orbit)
    with ZipFile(BytesIO(body)) as z:
        filename=orbit.removesuffix(".zip")
        copies=[n for n in z.namelist() if Path(n).name==filename]
        if not copies:
            raise ValueError("Orbit archive lacks its named EOF")
        eof=z.read(copies[0])
        if not all(z.read(n)==eof for n in copies[1:]):
            raise ValueError("Orbit archive has conflicting copies")
        dst=archive/"Orbits/Sentinel-1/POEORB"/sat/day[:4]/day[4:6]/Path(filename).name
        dst.parent.mkdir(parents=True,exist_ok=True)
        write_atomic(dst,eof)
    egm=archive/"dem/egm96"
    egm.mkdir(parents=True,exist_ok=True)
    if not (egm/"ww15mgh_b.grd").exists():
        value=fetch(BASE+"dem/egm96/ww15mgh_b.zip")
        with ZipFile(BytesIO(value)) as z:
            grid,=[n for n in z.namelist() if Path(n).name.lower()=="ww15mgh_b.grd"]
            write_atomic(egm/"ww15mgh_b.grd",z.read(grid))
        write_atomic(egm/"ww15mgh_b.zip",value)
    coords=[(float(v.findtext("longitude")),float(v.findtext("latitude"))) for v in doc.findall(".//geolocationGridPoint")]
    xs,ys=zip(*coords)
    tile_dir=archive/"dem/SRTM 1Sec HGT"
    tile_dir.mkdir(exist_ok=True)
    names=[f"{'N' if y>=0 else 'S'}{abs(y):02d}{'E' if x>=0 else 'W'}{abs(x):03d}.SRTMGL1.hgt.zip"
           for y in range(math.floor(min(ys)),math.floor(max(ys))+1)
           for x in range(math.floor(min(xs)),math.floor(max(xs))+1)]
    def get(name):
        if not (tile_dir/name).is_file():
            body=fetch(BASE+"dem/SRTMGL1/"+name,optional=True)
            if body is None:
                return False
            with ZipFile(BytesIO(body)) as z:
                if z.testzip() is not None:
                    raise ValueError("Corrupt GL1 archive")
            write_atomic(tile_dir/name,body)
        return True
    with ThreadPoolExecutor(6) as pool:
        obtained=list(pool.map(get,names))
    central=math.floor((sum(xs)/len(xs)+180)/6)+1
    meta=dict(satellite=sat,precise_orbit=dst.name,dem_source=BASE+"dem/SRTMGL1/",
              bounding_tile_count=len(names),received_tiles=sum(obtained),missing_publisher_tiles=[n for n,ok in zip(names,obtained) if not ok],
              egm96_grid=True,epsg=(32600 if sum(ys)>0 else 32700)+central)
    (HERE/("aux_"+day+".json")).write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print(day,meta,flush=True)


if __name__=="__main__":
    for day in DAYS:
        run(day)
