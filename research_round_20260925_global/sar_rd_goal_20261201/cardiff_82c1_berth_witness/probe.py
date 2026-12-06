"""Independent historical commercial berth admission for a public Sentinel-1 IW burst."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon, box
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError

ABP = "https://www.southwalesports.co.uk"
CDX = "https://web.archive.org/cdx/search/cdx"
MEMENTO = "https://web.archive.org/web/20201202064343id_/" + ABP + "/live_shipping/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
BLOG = "https://gryphonps.blogspot.com/2020/12/cardiff-fri-4th-december-2020.html"
RAW = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
       "s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr/")
PATHS = ("live_shipping/berthed/", "live_shipping/movements/",
         "live_shipping/on_passage/", "live_shipping/sailed/",
         "xml/swberthed.xml", "xml/swextract.xml", "xml/swonpassage.xml", "xml/swsailed.xml")
FOOTPRINT_RADIUS_METRES = 500
STUDY_DAY = "3-Dec"


def request(url, cap, query=None, prefix=None):
    headers = {"Accept-Encoding":"identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{prefix-1}"
    for index in range(3):
        record = dict(url=url, query=query, cap=cap)
        try:
            with requests.get(url, params=query, auth=lambda req:req, stream=True, timeout=(6,10), headers=headers) as resp:
                record.update(http=resp.status_code, mime=resp.headers.get("Content-Type"),
                              date_memento=resp.headers.get("Memento-Datetime"), final_host=urlsplit(resp.url).hostname)
                if prefix and (resp.status_code!=206 or not resp.headers.get("Content-Range","").startswith(f"bytes 0-{prefix-1}/")):
                    raise ValueError("Server did not honor the exact public byte range")
                record["range"] = resp.headers.get("Content-Range")
                data=resp.raw.read(cap+1,decode_content=True)
                if len(data)>cap or (prefix and len(data)!=prefix):
                    raise ValueError("Public response exceeds fixed cap or was truncated")
                record.update(bytes=len(data),sha256=sha256(data).hexdigest())
                if resp.status_code not in {502,503,504,429} or index==2:
                    return data,record
        except (requests.RequestException,OSError,HTTPError) as exc:
            record["error"] = type(exc).__name__
            if index==2:
                return b"", record


def polygon(item):
    return unary_union([Polygon(zip(numbers[1::2],numbers[::2]))
                        for entries in item["polygons"] for s in entries
                        for numbers in ([float(x) for x in s.split()],)])


def reconstruct_entries(body):
    soup=BeautifulSoup(body,"html.parser")
    tables=[]
    for table in soup.select("table"):
        rows=[[t.get_text(" ",strip=True) for t in row.select("td,th")] for row in table.select("tr")]
        if rows and rows[0]==["2020","Arr/Dep","Type","Name","From/To","Berth","load/dis. Cargo"]:
            tables.append(rows[1:])
    rows,=tables
    dated = [r for r in rows if len(r)==7]
    observed = [r for r in dated if r[0]==STUDY_DAY]
    arrival=[r for r in dated if r[0]=="2-Dec" and r[1]=="arr" and r[5]=="EMR"]
    if len(arrival)!=1:
        raise ValueError("Expected one EMR arrival on 2 Dec")
    ship=arrival[0][3]
    linked=[r for r in dated if r[3]==ship]
    if len(linked)!=2 or not any(r[0]=="4-Dec" and r[1]=="dep" for r in linked):
        raise ValueError("Missing next day departure bracket")
    provenance = any("Shipping movements information gathered from ABP South Wales and other sources"
                     in snippet for snippet in soup.stripped_strings)
    if not provenance:
        raise ValueError("Author's port-log source statement was not found")
    return dict(rows=len(dated), target_day_actions=dict(Counter(r[1] for r in observed)),
                target_day_distinct_ships=len({r[3] for r in observed}),
                arrival_departure_bracket=dict(anonymous_ship_count=1,arrival_date="2020-12-02",
                                              departure_date="2020-12-04",reported_arrival_berth="EMR",
                                              intervening_entries_for_same_ship=0),
                clock_precision="UTC zone consistent with Wales in December, fields only contain local calendar date",
                original_reported_abis_provenance="ABP South Wales and other sources, not distinguished per row")


def native_packet(body):
    text=body.decode("utf-8")
    first=text.index("{",text.index("[",text.index('"metadata"')))
    pkt,end=json.JSONDecoder().raw_decode(text,first)
    when=datetime(1980,1,6,tzinfo=timezone.utc)+timedelta(seconds=pkt["coarse_time"]-18+pkt["fine_time"])
    return when,pkt["swath_number"],pkt["signal_type_name"],pkt["sync_marker_valid"],pkt["error_flag"]


def archive(path):
    query={"url":ABP+"/"+path,"from":"20201201","to":"20201205","output":"json","limit":25,"fl":"timestamp,mimetype,statuscode"}
    data, proof=request(CDX,16_000,query)
    if proof.get("http")!=200:
        return dict(captures=None, proof=proof)
    hit=json.loads(data)
    if len(hit)>=26 or (hit and hit[0]!=["timestamp","mimetype","statuscode"]):
        raise ValueError("Unexpected or incomplete archive search")
    return dict(captures=[dict(stamp=x[0],kind=x[1],http=x[2]) for x in hit[1:]],proof=proof)


def locked_ranges(root, center):
    support_file = root/"swansea_iw2_water_support"/"raster.json"
    dat=support_file.read_bytes()
    support=json.loads(dat)["scales"]["250"]["range_phase"]
    point=Point(*center)
    cells=[box(lo*250, row*250,hi*250,(row+1)*250) for row, spans in support for lo,hi in spans]
    union=unary_union(cells)
    return dict(swansea_grid_source="../swansea_iw2_water_support/raster.json",
                swansea_grid_sha256=sha256(dat).hexdigest(),
                swansea_condition="250 m calibration diagnostic including range/phase before antenna threshold",
                dock_proxy_disk_intersects_swansea_conditional_support=union.intersects(point.buffer(FOOTPRINT_RADIUS_METRES)),
                dock_proxy_center_to_swansea_grid_equal_area_km=round(union.distance(point)/1000,6))


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("catalog",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    to_geo = Transformer.from_crs(27700,4326,always_xy=True).transform
    to_area = Transformer.from_crs(27700,6933,always_xy=True).transform
    # Government planning document, table 8.9: grid reference ST 20300 75200 for EMR Cardiff.
    site_os = (320300,175200)
    site_ll = Point(*to_geo(*site_os))
    proxy = transform(to_geo,Point(*site_os).buffer(FOOTPRINT_RADIUS_METRES))
    registry=runpy.run_path(str(args.root/"sarfish_holdout_honduras_reference"/"probe.py"))["registry"](args.catalog)
    parent_id,parent = next((k,v) for k,v in registry.items() if k.endswith("_82C1"))
    q={"collection_concept_id":"C2709161906-ASF","temporal":"2020-12-03T18:05:55Z,2020-12-03T18:07:05Z",
       "bounding_box":"-3.22,51.43,-3.08,51.50","granule_ur":"S1*VV*BURST","options[granule_ur][pattern]":"true","page_size":60}
    jobs={
        "movements_blog":(BLOG,520_000),
        "archive_page_memento":(MEMENTO,70_000),
        "asf_bursts":(CMR,85_000,q),
        "public_group_3_echo_metadata":(RAW+"burst_3/echo/zarr.json",6000),
        "public_group_3_packet":(RAW+"burst_3/zarr.json?cardiff_metadata=8192",8192,None,8192),
        "public_current_berths_control":(ABP+"/xml/swberthed.xml",90_000),
        "public_current_activities_control":(ABP+"/xml/swextract.xml",90_000),
    }
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures={k:pool.submit(request,*v) for k,v in jobs.items()}
        ar={p:pool.submit(archive,p) for p in PATHS}
        payload={k:it.result() for k,it in futures.items()}
        archives={k:it.result() for k,it in ar.items()}
    if any(p.get("http")!=200 for k,(_,p) in payload.items() if k!="public_group_3_packet"):
        raise ValueError("Primary source/archive returned unexpected status")
    blog=reconstruct_entries(payload["movements_blog"][0])
    mast=BeautifulSoup(payload["archive_page_memento"][0],"html.parser")
    historical_links = sorted({a.get_text(" ",strip=True) for a in mast.select("a[href]")
                               if "/live_shipping/" in ("/"+a["href"]).lower()})
    old = dict(page_has_movement_links=historical_links, vessel_table_rows=len(mast.select("table tr")),
               utc_metadata=payload["archive_page_memento"][1]["date_memento"])
    asf = json.loads(payload["asf_bursts"][0])["feed"]["entry"]
    if len(asf)>=60:
        raise ValueError("Catalogue result cap reached")
    matches=[]
    for item in asf:
        if not any("_035525_04274E_" in x.get("href","") for x in item["links"]):
            continue
        poly=polygon(item)
        if poly.intersects(proxy):
            matches.append(dict(cmr_id=item["id"],title=item["title"],utc=[item["time_start"],item["time_end"]],
                                covers_site_center=poly.covers(site_ll),covers_full_proxy_disk=poly.covers(proxy)))
    when,swath,kind,sync,error=native_packet(payload["public_group_3_packet"][0])
    group_id = min(matches,key=lambda x:abs((when - datetime.fromisoformat(x["utc"][0].replace("Z","+00:00"))).total_seconds()))
    residual=abs((when - datetime.fromisoformat(group_id["utc"][0].replace("Z","+00:00"))).total_seconds())
    echo=json.loads(payload["public_group_3_echo_metadata"][0])
    if (group_id["cmr_id"]!="G3012780248-ASF" or residual>=.001 or not sync or error
            or (swath,kind,echo["shape"],echo["data_type"])!=(12,"echo",[1410,19726],"complex64")):
        raise ValueError("Failed matching exact real Level-0 group")
    support=locked_ranges(args.root,to_area(*site_os))
    out=dict(parent_id=parent_id, parent_covers_dock_reference=parent.covers(site_ll),
             parent_covers_full_dock_proxy=parent.covers(proxy),dock_proxy_radius_m=FOOTPRINT_RADIUS_METRES,
             site_source="https://atlanticwharfcardiff.co.uk/wp-content/uploads/2021/08/Chapter-8-Water-Resources-FINAL-FOR-PAC.pdf#page=14",
             blog=blog, archived_landing_page=old, current_live_control_xml={
                 k: (payload[k][1]["mime"] or "").startswith("text/xml") for k in
                 ("public_current_berths_control","public_current_activities_control")},
             archival_subpaths=archives, nominal_bursts=matches,
             group_3=dict(cmr_id=group_id["cmr_id"],first_packet_UTC=when.isoformat(),
                          first_packet_residual_ms=round(residual*1000,6),shape=echo["shape"],dtype=echo["data_type"]),
             support=support, timestamp_admitted_ship_points=0, complete_scene_labels=0, science_echo_bytes=0,
             receipts={k:v[1] for k,v in payload.items()})
    args.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
