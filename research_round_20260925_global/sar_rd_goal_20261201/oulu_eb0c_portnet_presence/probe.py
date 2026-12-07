"""Check Oulu historical port calls against the publicly readable EB0C local native scan."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
import requests
from types import FunctionType

from bs4 import BeautifulSoup
import fitz
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
READ = runpy.run_path(str(HERE.parent/"ballard_lock_coincident_grd_tiles"/"probe.py"))["read"]
RAW = runpy.run_path(str(HERE.parent/"manche_cab1_timestamp_reference"/"probe.py"))
NAME = "S1B_IW_RAW__0SDV_20210922T154939_20210922T155012_028813_03704F_EB0C"
ZARR = "s1b-iw-raw-s-vv-20210922t154939-20210922t155012-028813-03704f.zarr"
PORT = "https://meri.digitraffic.fi/api/port-call/v1/"
PORTMAP = "https://ouluport.com/wp-content/uploads/2018/04/jatehuoltosuunnitelma2017liitteineen.pdf"
DRAFT = "https://ouluport.com/en/berth-specific-draft-restrictions-for-vessels/"
CAMERA = "https://ouluport.com/en/live/webcam/"
CDX = "https://web.archive.org/cdx/search/cdx"
ANC = "https://julkinen.traficom.fi/inspirepalvelu/avoin/wfs"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CODES = ("FIOUL", "FIKEM", "FITOT", "FIRAA")
UTC = ("2021-09-22T15:49:39Z", "2021-09-22T15:50:12Z")


def parse(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def json_read(url, cap, params=None):
    if url.startswith(PORT):
        with requests.get(url, params=params, stream=True, auth=lambda req:req,
                          timeout=(8,15), allow_redirects=False) as r:
            body = r.raw.read(cap+1,decode_content=True)
            assert r.status_code == 200 and len(body) <= cap
            receipt = dict(url=r.url,status=r.status_code,bytes=len(body),sha256=sha256(body).hexdigest())
    else:
        body, receipt = READ(url, cap, params=params)
    return json.loads(body), receipt


def calls(code, wide=True):
    params = {"locode":code, "from": ("2021-09-17" if wide else "2021-09-20")+"T00:00:00Z",
              "to": ("2021-10-01" if wide else "2021-09-26")+"T00:00:00Z"}
    data, receipt = json_read(PORT+"port-calls", 140_000, params)
    rows = data["portCalls"]
    assert all(row["portToVisit"]==code for row in rows)
    captures = []
    start, end = map(parse,UTC)
    for row in rows:
        for a in row["portAreaDetails"]:
            first,last=a.get("ata"),a.get("atd")
            if first and last and parse(first)<start<=end<parse(last):
                ship = row.get("imoLloyds") or row.get("mmsi")
                assert ship
                captures.append((ship, dict(port_area=a["portAreaCode"],berth=a["berthCode"],
                                     ata_utc=first, atd_utc=last, ata_source=a["ataSource"], atd_source=a["atdSource"])))
    count=len({i for i,_ in captures})
    unique = sorted({tuple(v.items()) for _,v in captures})
    return dict(source=receipt, returned_history_rows=len(rows),
                strict_intervals_matching_all_product_seconds=[dict(row) for row in unique],
                unique_registry_keys=count)


def wfs():
    q={"service":"WFS","version":"2.0.0","request":"GetFeature","typeNames":"avoin:Berths_L",
       "outputFormat":"application/json","srsName":"EPSG:4326","bbox":"25.33,64.96,25.48,65.05,CRS:84","count":60}
    o,r=json_read(ANC,35_000,q)
    return r|{"wfs_vector_berth_features_found":len(o["features"])}


def names_and_map():
    text, r = READ(DRAFT, 90_000)
    s=BeautifulSoup(text,"html.parser").get_text(" ",strip=True)
    assert "OR 102" in s and "NS 201, 202" in s
    pdf, p = READ(PORTMAP, 4_500_000)
    with fitz.open(stream=pdf,filetype="pdf") as portable:
        doc=portable[32]
        printed={w[4] for w in doc.get_text("words")}
        assert {"102","201","ORITKARIN"} <= printed
        pages=len(portable)
    return {"official_current_berth_names":r,"pre_acquisition_harbor_diagram":p,
            "page_checked_one_indexed":33,"total_pages":pages,"matched_quays":["OR 102","NS 201"],
            "georeference_verified":False}


def camera():
    image,r=READ(CAMERA,100_000)
    h=BeautifulSoup(image,"html.parser")
    image_href="/wp-content/themes/ouluport/dist/webcamimage.jpg"
    assert any(x.get("src")==image_href for x in h.select("img[src]"))
    data, proof=json_read(CDX, 30000, {"url":"https://ouluport.com"+image_href,"from":20210921,
                                      "to":20210923,"limit":30,"filter":"statuscode:200","output":"json"})
    return {"public_camera_page":r,"known_still_image_index":proof,"historical_capture_count":max(0,len(data)-1)}


def outline(record):
    e=record["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]
    return Polygon([(p["Longitude"],p["Latitude"]) for p in e["Boundary"]["Points"]])


def port_domains():
    data, proof=json_read(PORT+"ports",5_400_000)
    port_areas={f["portAreaCode"]:Point(*f["geometry"]["coordinates"])
                for f in data["portAreas"]["features"] if f["locode"]=="FIOUL" and f["geometry"]}
    berth_geo={f["berthCode"]:f for f in data["berths"]["berths"]
               if f["locode"]=="FIOUL" and f["berthCode"] in ("102","201")}
    assert berth_geo["102"]["portAreaCode"]=="OR" and berth_geo["201"]["portAreaCode"]=="NS"
    assert set(berth_geo["102"])==set(berth_geo["201"])=={"locode","portAreaCode","berthCode","berthName"}
    exact, parent_proof=json_read(CMR, 25_000, {"provider":"ASF","producer_granule_id":NAME})
    parent,=[v for v in exact["items"] if v["umm"]["GranuleUR"]==NAME+"-RAW"]
    polygon=outline(parent)
    assert all(polygon.covers(port_areas[k]) for k in ("OR","NS"))
    sides={}
    for target in ("OR","NS"):
        p=port_areas[target]
        q=dict(collection_concept_id="C2709161906-ASF",temporal="2021-09-22T15:49:38Z,2021-09-22T15:50:14Z",
               point=f"{p.x},{p.y}",page_size=50)
        entries, r=json_read(CMR, 80_000,q)
        assert entries["hits"]==len(entries["items"])
        granules=[]
        for row in entries["items"]:
            im=row["umm"]
            if "028813_03704F" not in im["InputGranules"][0]:
                continue
            assert outline(row).covers(p)
            clock=im["TemporalExtent"]["RangeDateTime"]
            granules.append(dict(id=row["meta"]["concept-id"],title=im["GranuleUR"],
                                 utc=[clock["BeginningDateTime"],clock["EndingDateTime"]]))
        sides[target]={"source":r,"granules":sorted(granules,key=lambda v:v["id"])}
    return {"fintraffic_reference_registry":proof,"official_berth_objects_include_coordinate_fields":False,
            "parent_ASF":parent_proof,"port_area_anchors_in_nominal_parent":2,"anchor_footprints":sides}


def wave():
    old=RAW["measured_window"]
    new=FunctionType(old.__code__,old.__globals__|{"ZARR":ZARR,"SWATHS":{10:"IW1",11:"IW2",12:"IW3"}})
    return new(1)


def audit():
    with ThreadPoolExecutor(8) as pool:
        nom={k:pool.submit(calls,k) for k in CODES}
        controls=pool.submit(calls,"FIOUL",False)
        sources={fn.__name__:pool.submit(fn) for fn in (wfs,names_and_map,camera,port_domains,wave)}
        ship={k:task.result() for k,task in nom.items()}
        inner=controls.result()
        assert inner["strict_intervals_matching_all_product_seconds"]==ship["FIOUL"]["strict_intervals_matching_all_product_seconds"]
        assert inner["unique_registry_keys"]==ship["FIOUL"]["unique_registry_keys"]
        result={k:v.result() for k,v in sources.items()}
    coverage=result["port_domains"]["anchor_footprints"]
    assert coverage["OR"]["granules"]==coverage["NS"]["granules"]
    burst,=[r for r in coverage["OR"]["granules"] if "VV" in r["title"]]
    raw=parse(result["wave"]["first_last_packet_utc"][0])
    timing=round(1e6*(raw-parse(burst["utc"][0])).total_seconds(),3)
    assert burst["id"]=="G2988786797-ASF" and abs(timing)<20
    return dict(result,port_calls=ship,inner_window_duplicate_check=inner,
                same_official_burst_and_raw_first_clock_error_microseconds=timing,
                old_blind_domain_requires_350m_shore_erosion=True,old_blind_exact_cells_reread=False,
                new_measured_range_bins_assigned_to_berth=False,new_scored_vessels=0,new_formal_area_km2=0)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    args=p.parse_args()
    result=audit()
    args.receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")

