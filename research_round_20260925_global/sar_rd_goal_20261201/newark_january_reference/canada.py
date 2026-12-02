"""Screen a public Canadian civil harbour gazetteer against the 145 public ESA catalogue footprints."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch
import json
import requests
import shapely
from shapely.geometry import Point,box
from shapely.ops import transform
import numpy as np

from intake import P,D,HERE,PRIVATE,dump
sys.path.insert(0,str(HERE.parent/"independent_public_coastal_pairs"))
import screen
from pyproj import Transformer

MAP="https://egisp.dfo-mpo.gc.ca/arcgis/rest/services/open_data_donnees_ouvertes/small_craft_harbours_en/MapServer"


def fetch(layer):
    cache=PRIVATE/f"canadian_chart_{layer}.geojson"
    if cache.exists():
        raw=cache.read_bytes()
    else:
        with requests.get(MAP+f"/{layer}/query",params={"where":"1=1","outFields":"OBJECTID","returnGeometry":"true","outSR":4326,"f":"geojson"},
                          stream=True,timeout=(15,45),auth=lambda rq:rq) as q:
            q.raise_for_status();raw=bytearray()
            for block in q.iter_content(65536):
                raw.extend(block)
                assert len(raw)<=600000
            raw=bytes(raw)
        ge=json.loads(raw);assert ge["type"]=="FeatureCollection" and ge["features"]
        cache.write_bytes(raw)
    data=json.loads(raw);assert not data.get("exceededTransferLimit")
    with requests.get(MAP+f"/{layer}/query",params={"where":"1=1","returnCountOnly":"true","f":"json"},timeout=25,auth=lambda rq:rq) as q:
        q.raise_for_status();count=q.json()["count"]
    assert len(data["features"])==count
    return [Point(*r["geometry"]["coordinates"][:2]) for r in data["features"]],len(raw)


def main():
    # Replace the earlier European clip with the full Canadian bounding rectangle.
    with patch.object(screen,"REGION",box(-143,40,-49,85)):
        domains=screen.list_raw(P,D)
    with ThreadPoolExecutor(3) as ex:
        rows=list(ex.map(fetch,range(3)))
    harbours=[p for batch,_ in rows for p in batch]
    project=Transformer.from_crs(4326,3347,always_xy=True).transform
    pts=shapely.points(np.stack(project(np.asarray([p.x for p in harbours]),np.asarray([p.y for p in harbours])),axis=1))
    candidates={k:transform(project,shapely.segmentize(g,.025)) for k,g in domains.items() if not g.is_empty}
    count={};exact=[]
    for radius in (0,10000):
        total=0;mentioned=set()
        for k,g in candidates.items():
            ids=np.flatnonzero(shapely.intersects(g,pts) if radius==0 else shapely.dwithin(g,pts,radius))
            if len(ids):
                total+=1;mentioned.update(map(int,ids))
                if radius==0:
                    ocean=json.loads((D/"independent_pass_inventory/catalog_cache/ocean.json").read_bytes())["features"]
                    sea=shapely.union_all([shapely.make_valid(shapely.geometry.shape(f["geometry"])) for f in ocean])
                    exact.append(dict(date=k.split("-")[5][:8],raw_product=k,source_entries=len(ids),
                             core_fishing_harbours=sum(int(j)<len(rows[0][0]) for j in ids),
                             entries_in_natural_earth_ocean=sum(sea.covers(harbours[j]) for j in ids)))
        count[str(radius)]=dict(acquisitions=total,harbour_entries=len(mentioned))
    dump("canada.json",dict(radar_acquisitions=145,canada_bbox_intersections=len(candidates),source=MAP,
        registry="https://open.canada.ca/data/dataset/262451e7-6416-47b5-8453-f31d212ea657",
        federally_registered_current_core_noncore_recreational_harbours=[len(j) for j,_ in rows],
        entries=sum(len(j) for j,_ in rows),source_geojson_bytes=sum(b for _,b in rows),
        nominal_intersections_and_10km_proximity=count,exact_exposure=exact,scope="Federal small craft fishing/recreational harbour gazetteer at query time; not industrial port inventory, not existence or broadcast at radar acquisition, names and locations omitted."))


if __name__=="__main__":
    main()
