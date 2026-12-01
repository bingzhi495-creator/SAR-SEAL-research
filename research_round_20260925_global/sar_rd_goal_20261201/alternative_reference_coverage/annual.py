"""Check anonymous NOAA annual transit-map coverage independently of marine jurisdiction."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import math
import sys
from urllib.parse import urlencode

from PIL import Image
from shapely import contains_xy,segmentize
from shapely.ops import transform

from coverage import BASE,HERE,Path,PublicSession,box,cached,footprints,json,np,unary_union,write_atomic
sys.path.insert(0,str(BASE/"tools_local"))
from pyproj import Transformer

URL="https://coast.noaa.gov/arcgis/rest/services/MarineCadastre/AISVesselTransitCounts{}/MapServer"
project=Transformer.from_crs(4326,3857,always_xy=True).transform


def check_map(folder,year,polygon,key):
    u=URL.format(year)
    meta=cached(u+"?f=json",folder/f"noaa_{year}.json")
    if "error" in meta:return "no_open_year",0,None
    e=meta["fullExtent"]
    assert e["spatialReference"]["wkid"] in (3857,102100)
    bounds=box(e["xmin"],e["ymin"],e["xmax"],e["ymax"])
    if not polygon.intersects(bounds):return "outside_service",0,None
    clip=polygon.intersection(bounds)
    x0,y0,x1,y1=clip.bounds
    side=max(x1-x0,y1-y0)+200
    lo=(x0+x1-side)/2
    hi=(y0+y1+side)/2
    n=min(2048,max(128,math.ceil(side/100)))
    q=dict(bbox=",".join(str(v) for v in (lo,hi-side,lo+side,hi)),bboxSR=3857,imageSR=3857,
           size=f"{n},{n}",f="image",format="png32",transparent="true")
    cache=folder/f"noaa_{year}_{key}.png"
    if not cache.is_file():
        with PublicSession() as s:
            r=s.get(u+"/export",params=q,timeout=(10,90));r.raise_for_status()
            assert r.headers["Content-Type"].startswith("image/")
        write_atomic(cache,r.content)
    rgba=np.asarray(Image.open(BytesIO(cache.read_bytes())).convert("RGBA"))
    assert rgba.shape==(n,n,4)
    yy,xx=np.where(rgba[:,:,3]>0)
    pitch=side/n
    mass=int(contains_xy(polygon,lo+(xx+.5)*pitch,hi-(yy+.5)*pitch).sum())
    return "tested",mass,pitch


def run(old,folder):
    ar=footprints(old)
    def one(r):
        geom=transform(project,segmentize(r["geometry"],max_segment_length=.05))
        status,num,pitch=check_map(folder,r["start"][:4],geom,r["start"])
        return dict(year=r["start"][:4],status=status,alpha_pixels=num,nominal_map_pitch_m=pitch,
                    distinct_key=r["start"],start=r["start"])
    with ThreadPoolExecutor(4) as pool:out=list(pool.map(one,ar))
    control=box(-74.10,40.5,-73.9,40.7)
    ctrl=check_map(folder,"2024",transform(project,control),"positive_control")
    assert ctrl[0]=="tested" and ctrl[1]>0
    result=dict(products=len(out),by_status=Counter(x["status"] for x in out),
        years_without_open_map=sorted({x["year"] for x in out if x["status"]=="no_open_year"}),
        with_any_visible_transit_pixel=sum(x["alpha_pixels"]>0 for x in out),
        positive_control_2024_harbour_map_pixels=ctrl[1],
        map_sampling_mercator_m_per_pixel_range=[min(x["nominal_map_pitch_m"] for x in out if x["status"]=="tested"),
                                                max(x["nominal_map_pitch_m"] for x in out if x["status"]=="tested")])
    selected=json.loads((folder/"geographic_candidates.json").read_bytes())
    inland={r["start"] for r in selected if r["US_land"] and not r["whole_product_any_ocean"]}
    assert len(inland)==5
    result["inland_footprints_with_any_annual_transit_pixel"]=sum(x["alpha_pixels"]>0 and x["start"] in inland for x in out)
    result["any_annual_pixel_outside_these_five"]=sum(x["alpha_pixels"]>0 and x["start"] not in inland for x in out)
    write_atomic(folder/"annual_regions.json",json.dumps(out).encode())
    write_atomic(HERE/"noaa.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--inventory-cache",required=True,type=Path)
    ap.add_argument("--cache",required=True,type=Path)
    p=ap.parse_args();run(p.inventory_cache,p.cache)
