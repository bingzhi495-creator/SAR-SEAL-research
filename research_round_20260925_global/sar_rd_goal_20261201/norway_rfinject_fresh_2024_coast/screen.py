"""Cross the complete public RFInject directory with actual official Norwegian water coverage."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import numpy as np
from pyproj import Transformer
import requests
from shapely import make_valid, segmentize
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CATALOG=ROOT/"independent_pass_inventory"/"catalog_cache"
REGISTRY=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201/independent_pass_inventory/inventory.csv")
ZONES=ROOT/"north_atlantic_source_check"/"zones.geojson"
REMOTE="https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
KNOWN="s1a-iw-raw-s-vh-20240311t154317-20240311t154350-052936-06685c.zarr"
JURISDICTIONS={"norway":5686,"svalbard":33181,"jan_mayen":8437,"joint_sweden":48977,"joint_russia":64459}
CORE=tuple(JURISDICTIONS)[:3]
ATLAS=box(-40,52,75,86)
AREA=Transformer.from_crs("EPSG:4326","EPSG:6933",always_xy=True).transform
SEPARATION=Transformer.from_crs("EPSG:4326","EPSG:3035",always_xy=True).transform
FILENAME=re.compile(r"s1[abc]-iw-raw-s-[vh]{2}-\d{8}t\d{6}-\d{8}t\d{6}-\d{6}-[a-f0-9]{6}\.zarr$")
ORB_BOUND=runpy.run_path(str(HERE.parent/"north_atlantic_source_check/coverage.py"))
CLOCK=runpy.run_path(str(HERE.parent/"norway_d14f_2bcb_kystverket_archive/probe.py"))


def digest(b):
    return sha256(b).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def scoped_http(url,cap,params):
    with requests.Session() as s:
        s.auth=lambda req:req
        with s.get(url,params=params,headers={"Accept-Encoding":"identity"},allow_redirects=False,
                   timeout=(6,15),stream=True) as r:
            b=r.raw.read(cap+1,decode_content=True)
            if len(b)>cap or r.status_code!=200:
                raise ValueError(f"Public metadata request failed bounded HTTP read {r.status_code}")
            record=dict(url=url,http=r.status_code,body_bytes=len(b),sha256=digest(b),
                        pagination_link_present=bool(r.headers.get("Link")))
    return json.loads(b),record


def rings(pts):
    return ORB_BOUND["rings"](pts)


def population():
    listing,q=scoped_http(REMOTE,80_000,{"recursive":"false","limit":300})
    names={r["path"] for r in listing if r["type"]=="directory" and FILENAME.fullmatch(r["path"])}
    cache=set(load(CATALOG/"names.json"))
    rows=list(csv.DictReader(REGISTRY.open(encoding="utf8")))
    if (len(names)!=145 or names!=cache or {r["official_echo_collection"] for r in rows}!=names or
            q["pagination_link_present"]):
        raise ValueError("Current complete publisher and registered public asset inventories differ")
    return rows,q| {"root_entries":len(listing),"unique_public_zarr_products":len(names),
                    "complete_public_parent_names_sha256":digest(json.dumps(sorted(names)).encode())}


def shapes(latest):
    parent={}
    atlas=sorted(CATALOG.glob("cmr[0-9]*.json"))
    for a in atlas:
        for k,v in load(a).items():
            if k in parent:
                raise ValueError("Cached scientific record set repeats a source ID")
            parent[k]=v
    all_bound=[]
    for v in latest:
        slug=v["official_echo_collection"]
        matches=[n for n in parent if ORB_BOUND["product_match"](n,slug)]
        if matches:
            n,=matches
            p=rings(parent[n]["points"])
            provider="NASA_ASF_CMR"
        else:
            fallback=CATALOG/("cdse_"+slug.split("-")[5].upper()+".json")
            q,=[item for item in load(fallback)["value"] if ORB_BOUND["product_match"](item["Name"],slug)]
            n=q["Name"].removesuffix(".SAFE")
            p=rings(q["GeoFootprint"]["coordinates"])
            provider="Copernicus_Data_Space"
        if p.is_empty or not p.is_valid:
            raise ValueError("An exact nominal mother product polygon is invalid")
        all_bound.append((slug,n,p,provider))
    sources=[REGISTRY,CATALOG/"names.json",ZONES,CATALOG/"ocean.json", *atlas,
             *sorted(CATALOG.glob("cdse_20*.json"))]
    bound={p.name:digest(p.read_bytes()) for p in sources}
    return all_bound,bound


def coverage():
    zones={f["properties"]["mrgid"]:make_valid(shape(f["geometry"])) for f in load(ZONES)["features"]}
    if set(zones)!=set(JURISDICTIONS.values()):
        raise ValueError("Published Marine Regions definition changed")
    shore=unary_union([make_valid(shape(x["geometry"])).intersection(ATLAS)
                       for x in load(CATALOG/"ocean.json")["features"]])
    national={code:zones[i].intersection(shore).intersection(ATLAS) for code,i in JURISDICTIONS.items()}
    return national,shore


def km2(poly):
    return transform(AREA,segmentize(poly,.025)).area/1e6 if not poly.is_empty else 0.


def evaluate(prepared,national,shore):
    main=unary_union([national[k] for k in CORE])
    compare=transform(SEPARATION,segmentize(main,.025))
    nearest=[]
    matches=[]
    count=Counter()
    for slug,n,p,src in prepared:
        if not ATLAS.intersects(p):
            continue
        count["in_broad_north"]+=1
        common=p.intersection(shore)
        if not common.is_empty and km2(common)>1e-4:
            count["has_sea_in_broad_north"]+=1
        areas={code:km2(common.intersection(a)) for code,a in national.items()}
        purview=common.intersection(main)
        core=km2(purview)
        row=dict(bucket_parent=slug,science_product=n,baseline_authority=src,nominal_official_main_sea_km2=round(core,5),
                 all_positive_zone_km2={k:round(v,5) for k,v in areas.items() if v>1e-4})
        if core>1e-4:
            matches.append((row,p,purview))
        elif not common.is_empty:
            approx=transform(SEPARATION,segmentize(common,.025)).distance(compare)/1000.
            nearest.append((round(approx,4),row,p))
            if max(areas.values())>1e-4:
                count["joint_zone_only"]+=1
    return matches,sorted(nearest,key=lambda e:(e[0],e[1]["science_product"])),count


def fresh(row,cached):
    slug=row["bucket_parent"]
    n=row["science_product"]
    if row["baseline_authority"]=="NASA_ASF_CMR":
        q,p=scoped_http(CMR,70_000,{"provider":"ASF","producer_granule_id":n,"page_size":10})
        candidates=[v for v in q["feed"]["entry"] if v["producer_granule_id"].removesuffix(".SAFE")==n and v.get("polygons")]
        if not candidates:
            raise ValueError("No exact recent official CMR record for selected verification")
        geometries=[rings([np.fromstring(s,sep=" ").reshape(-1,2)[:,::-1]
                                      for group in v["polygons"] for s in group]) for v in candidates]
        if not all(v.equals(cached) for v in geometries):
            raise ValueError("Fresh exact official polygon differs from registered shape")
        receipt={"same_product_directory_identifiers":sorted(v["id"] for v in candidates),
                 "clock_starts":sorted({v["time_start"] for v in candidates}),
                 "clock_ends":sorted({v["time_end"] for v in candidates})}
    else:
        q,p=scoped_http("https://catalogue.dataspace.copernicus.eu/odata/v1/Products",60_000,
                         {"$filter":f"Name eq '{n}.SAFE'","$select":"Id,Name,GeoFootprint,ContentDate","$top":4})
        v,=q["value"]
        if not rings(v["GeoFootprint"]["coordinates"]).equals(cached):
            raise ValueError("Fresh exact official CDSE polygon differs from the registered shape")
        receipt={"same_product_directory_identifiers":[v["Id"]],"clock_starts":[v["ContentDate"]["Start"]],
                 "clock_ends":[v["ContentDate"]["End"]]}
    return receipt|p|{"verified_same_geographic_polygon":True,"bucket_parent":slug}


def run():
    rows,live=population()
    latest=[x for x in rows if x["date_utc"]>="2024-01-01"]
    prepared,inputs=shapes(latest)
    national,shore=coverage()
    matches,nearest,n=evaluate(prepared,national,shore)
    selected=[(v,p) for v,p,_ in matches]+[(v,p) for _,v,p in nearest[:3]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        ff={v["bucket_parent"]:pool.submit(fresh,v,p) for v,p in selected}
        receipts={k:v.result() for k,v in ff.items()}
    current={}
    for m,_,poly in matches:
        slug=m["bucket_parent"]
        if slug==KNOWN:
            continue
        t=receipts[slug]
        a,b=CLOCK["utc"](t["clock_starts"][0]),CLOCK["utc"](t["clock_ends"][0])
        current[slug]=CLOCK["positions"](poly,a,b,180)
    output=dict(protocol_sha256=digest((HERE/"PROTOCOL.md").read_bytes()),
       implementation_sha256=digest(Path(__file__).read_bytes()),
       primary_public_inventory=live,checked_cached_authority_inputs_sha256=inputs,
       products_2024_or_later=len(latest),catalogue_source_count=dict(Counter(z[3] for z in prepared)),
       date_counts=dict(sorted(Counter(x["date_utc"][:4] for x in latest).items())), northern_prefilter=dict(n),
       openness_scope=JURISDICTIONS,existing_registered_overlap_excluded=KNOWN,
       products_with_norwegian_covered_sea=[v|{"already_measured":v["bucket_parent"]==KNOWN} for v,_,_ in matches],
       outside_closest=[v|{"approx_distance_to_covered_sea_km":d} for d,v,_ in nearest[:8]],
       publication_ready_intersection_geometries_rechecked=receipts,
       new_public_AIS_queries=current,
       count_new_tracks_ge4=sum((r.get("expanded_exact_UTC_keys") or 0)>=4 for r in current.values()),
       new_RFInject_waveforms_requested=False,unknown_population_denominator=True)
    path=HERE/"receipt.json"
    path.write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({k:output[k] for k in ("products_2024_or_later","northern_prefilter","date_counts",
        "products_with_norwegian_covered_sea","outside_closest","count_new_tracks_ge4")},indent=1),flush=True)


if __name__=="__main__":
    run()
