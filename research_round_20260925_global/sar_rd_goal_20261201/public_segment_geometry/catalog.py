"""Cross-check time/subswath keyed matches against independent official burst product catalogues."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from urllib.parse import urlencode
import sys
from shapely.geometry import shape,mapping
from shapely.ops import transform,unary_union
from baseline import OUT,LOCAL,fetch,save
sys.path.insert(0,str(OUT.parent/"tools_local"))
from pyproj import Transformer

CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
TM=Transformer.from_crs(4326,6933,always_xy=True).transform


def clock(time):
    return datetime.fromisoformat(time.replace("Z","+00:00")).timestamp()


def acquire():
    params=dict(collection_concept_id="C2709161906-ASF",temporal="2024-04-03T05:24:29Z,2024-04-03T05:25:12Z",page_size=200)
    rows=fetch(CMR+"?"+urlencode(params))["feed"]["entry"]
    parents=set()
    cids={}
    for r in rows:
        if "_VH_" not in r["title"]:
            continue
        links=[x["href"] for x in r["links"] if "sentinel1-burst.asf.alaska.edu/" in x["href"] and x["href"].endswith(".xml")]
        if not links:
            continue
        parent=links[0].split("/")[-4]+".SAFE"
        if "_053265_0674B9_" not in parent:
            continue
        parents.add(parent)
        cids[(parent,r["title"].split("_")[2],int(r["title"].split("_")[1]))]=r["id"]
    def get_parent(p):
        query={"$filter":"ParentProductName eq '"+p+"'","$top":100}
        obj=fetch(CDSE+"?"+urlencode(query))
        assert not obj.get("@odata.nextLink")
        return obj["value"]
    with ThreadPoolExecutor(3) as ex:
        groups=list(ex.map(get_parent,sorted(parents)))
    records=[]
    for rows in groups:
        for r in rows:
            parent,sw,bid=r["ParentProductName"],r["SwathIdentifier"],r["BurstId"]
            if r["PolarisationChannels"]!="VH" or (parent,sw,bid) not in cids:
                continue
            assert r["DatatakeID"]==int("0674B9",16) and r["RelativeOrbitNumber"]==168
            records.append(dict(parent=parent,swath=sw,id=bid,nasa_id=cids[(parent,sw,bid)],
                                first=clock(r["ContentDate"]["Start"]),last=clock(r["ContentDate"]["End"]),
                                azimuth_time=r["AzimuthTime"],focused_shape=[r["LinesPerBurst"],r["SamplesPerBurst"]],
                                geometry=r["GeoFootprint"]))
    assert records
    save(LOCAL/"catalog.json",records)


def compare():
    obs=json.loads((LOCAL/"instrument.json").read_text())
    products=json.loads((LOCAL/"catalog.json").read_text())
    pairs=[]
    for r in obs:
        t0,t1=clock(r["utc_first"]),clock(r["utc_last"])
        eligible=[x for x in products if x["swath"]==r["swath"] and min(t1,x["last"])>max(t0,x["first"])]
        assert len(eligible)==1,(r["index"],[v["id"] for v in eligible])
        p=eligible[0]
        intersect=min(t1,p["last"])-max(t0,p["first"])
        pairs.append(dict(index=r["index"],swath=r["swath"],relative_burst_id=p["id"],cmr_id=p["nasa_id"],
            raw_start=r["utc_first"],raw_end=r["utc_last"],raw_first_minus_official_first_s=t0-p["first"],
            raw_last_minus_official_last_s=t1-p["last"],pulse_interval_s=r["pri_s"],
            intersection_fraction_of_raw=intersect/(t1-t0),intersection_fraction_of_catalog=intersect/(p["last"]-p["first"]),
            parent=p["parent"],geometry=p["geometry"]))
    assert len(set((p["swath"],p["relative_burst_id"]) for p in pairs))==len(obs)
    save(LOCAL/"matched_bursts.geojson",dict(type="FeatureCollection",features=[
        dict(type="Feature",geometry=p["geometry"],properties={k:v for k,v in p.items() if k!="geometry"}) for p in pairs]))
    full=[p for p in pairs if p["intersection_fraction_of_catalog"]>=.98]
    def area(ps):
        return transform(TM,unary_union([shape(p["geometry"]) for p in ps])).area/1e6
    summary=dict(n_telemetry_bursts=len(obs),unique_catalog_matches=len(pairs),n_slc_parent_slices=len(set(p["parent"] for p in pairs)),
        sub_swath_range=["IW1","IW2","IW3"],catalog_time_overlap_fraction_of_raw_range=[
            min(p["intersection_fraction_of_raw"] for p in pairs),max(p["intersection_fraction_of_raw"] for p in pairs)],
        at_least_98pct_catalog_duration=len(full),others=[dict(index=p["index"],subswath=p["swath"],
            fraction=p["intersection_fraction_of_catalog"]) for p in pairs if p not in full],
        catalog_focused_footprint_union_km2=area(pairs),catalog_footprint_union_for_98pct_duration_km2=area(full),
        scope="Focused burst footprints are upper-level context only. No verified RD pixel support, sea area, or complete ship truth.")
    save(OUT/"comparison.json",summary)


if __name__=="__main__":
    acquire() if sys.argv[1]=="acquire" else compare()
