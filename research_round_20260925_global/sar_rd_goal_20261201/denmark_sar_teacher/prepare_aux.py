"""Copy the official precise orbit and fetch SNAP's area-specific SRTM GL1 and EGM96 tiles."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile
from io import BytesIO
from xml.etree import ElementTree as ET
import json
import math

from acquire import BASE, ROOT, HERE, reply, write_atomic


def main():
    aux=BASE/"jhome/.snap/auxdata"
    dest=aux/"Orbits/Sentinel-1/POEORB/S1A/2024/04"
    dest.mkdir(parents=True,exist_ok=True)
    orbit,=(ROOT/"range_grid_validation/private").glob("S1A_OPER_AUX_POEORB*20240402T225942*EOF")
    copyfile(orbit,dest/orbit.name)
    tree=ET.parse(ROOT/"denmark_focused_control/private/annotation.xml")
    points=[(float(n.findtext("latitude")),float(n.findtext("longitude"))) for n in tree.findall(".//geolocationGridPoint")]
    ymin,xmin=map(math.floor,map(min,zip(*points)))
    ymax,xmax=map(math.floor,map(max,zip(*points)))
    tile_dir=aux/"dem/SRTM 1Sec HGT"
    tile_dir.mkdir(parents=True,exist_ok=True)
    def fetch_tile(name):
        z=tile_dir/name
        if not z.exists():
            data=reply("https://step.esa.int/auxdata/dem/SRTMGL1/"+name).content
            member=ZipFile(BytesIO(data)).testzip()
            if member is not None:raise ValueError("Incomplete DEM")
            write_atomic(z,data)
        return name
    names=[f"N{y:02d}E{x:03d}.SRTMGL1.hgt.zip" for x in range(xmin,xmax+1) for y in range(ymin,ymax+1)]
    with ThreadPoolExecutor(5) as pool:names=list(pool.map(fetch_tile,names))
    egm=aux/"dem/egm96"
    egm.mkdir(parents=True,exist_ok=True)
    data=reply("https://step.esa.int/auxdata/dem/egm96/ww15mgh_b.zip").content
    with ZipFile(BytesIO(data)) as z:
        for s in z.namelist():
            if Path(s).name.casefold()=="ww15mgh_b.grd":write_atomic(egm/Path(s).name,z.read(s))
    write_atomic(egm/"ww15mgh_b.zip",data)
    (HERE/"aux_source.json").write_text(json.dumps(dict(precise_orbit=orbit.name,
        dem_tiles=len(names),dem="SRTM 1Sec HGT",egm96=True),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()
