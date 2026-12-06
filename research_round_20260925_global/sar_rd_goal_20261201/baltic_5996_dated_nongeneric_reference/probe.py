"""Check official Danish port-call access and dated fixed-reference coverage in Baltic IW."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

from bs4 import BeautifulSoup
import fitz
import requests
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
PAGE = "https://www.cmport.com/terminals/ships-in-port/"
SCRIPT = "https://www.cmport.com/wp-content/themes/salient-child/js/custom.js?ver=1754916321"
CALLS = "https://www.cmport.com/wp-content/themes/salient-child/inc/shipsInPort/tableGeneratorFromDB.php"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAW = "S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996"
BURSTS = {"25": "G3621647798-ASF", "31": "G3621643842-ASF"}
NOTICES = {
    "in_force_2025_07_24": ("https://edziennik.gdansk.uw.gov.pl/WDU_G/2025/2320/akt.pdf","2025-06-26",10),
    "effective_next_day": ("https://edziennik.gdansk.uw.gov.pl/WDU_G/2025/2607/akt.pdf","2025-07-25",20),
}
DATES = {
    "april_copenhagen": ("2024/04/03","2024/04/04"),
    "october_danish_iw": ("2024/10/26","2024/10/27"),
    "raw_5996_date": ("2025/07/24","2025/07/25"),
    "recent_port_data_control": ("2026/11/25","2026/11/28"),
}
SITE_DMS = re.compile(r"(\d{1,2})\s*°\s*(\d{1,2})\s*[’′]\s*([\d.,]+)\s*[″”]\s*([NE])")
OFFICIAL_DMS = re.compile(
    r'(\d{2})\s*[°º]\s*(\d{2})[′’\x27]\s*(\d{1,2}[.,]\d{2})[″”"]\s*N\s*i\s*λ\s*=\s*'
    r'(\d{2,3})\s*[°º]\s*(\d{2})[′’\x27]\s*(\d{1,2}[.,]\d{2})[″”"]\s*E'
)
FORM_ROUTE = "/inc/shipsInPort/tableGeneratorFromDB.php"


def read(url, cap, *, query=None, form=None):
    headers = {"Referer":PAGE,"X-Requested-With":"XMLHttpRequest"} if form else {}
    method = requests.post if form else requests.get
    args = {"data":form} if form else {"params":query}
    with method(url, **args, headers=headers, auth=lambda r:r, allow_redirects=False,
                stream=True, timeout=(8,17)) as response:
        assert response.status_code==200
        body = response.raw.read(cap+1,decode_content=True)
        assert len(body)<=cap
        return body,dict(url=response.url,http=response.status_code,bytes=len(body),
                         sha256=sha256(body).hexdigest())


def coord(degree, minute, second):
    return int(degree)+int(minute)/60+float(second.replace(",", "."))/3600


def notice(item):
    label, (source, effective, expected) = item
    body, receipt = read(source,350_000)
    with fitz.open(stream=body,filetype="pdf") as pdf:
        flat = " ".join(" ".join(page.get_text().split()) for page in pdf)
    positions = [Point(coord(x,y,z),coord(a,b,c)) for a,b,c,x,y,z in OFFICIAL_DMS.findall(flat)]
    assert len(positions)==expected
    return label,positions,dict(receipt,operator_stated_effective_date=effective,points_in_enumeration=expected)


def catalog(params):
    b, receipt = read(CMR,30_000,query=params)
    entries = json.loads(b)["feed"]["entry"]
    if "producer_granule_id" in params:
        row, = (i for i in entries if i["title"]==RAW+"-RAW")
    else:
        row, = entries
    coordinates = row["polygons"][0][0].split()
    geom = Polygon(zip(map(float,coordinates[1::2]),map(float,coordinates[::2])))
    return geom,dict(receipt,concept_id=row["id"],title=row["title"],times_utc=[row["time_start"],row["time_end"]])


def cmp_page():
    page, pr = read(PAGE,600_000)
    script, sr = read(SCRIPT,80_000)
    assert "datesToSearch" in script.decode() and FORM_ROUTE in script.decode()
    html = BeautifulSoup(page,"html.parser")
    assert html.find(id="searchByDate") is not None
    geo = [coord(a,b,c) for a,b,c,_ in SITE_DMS.findall(html.get_text(" ",strip=True))]
    assert len(geo)==12
    points = list(dict.fromkeys(zip(geo[1::2],geo[::2])))
    assert len(points)==3
    return [Point(lon,lat) for lon,lat in points],dict(page=pr,client_script=sr)


def cmp_day(item):
    key, (start,end) = item
    form = {"city":"","vesselSearch":"","agencySearch":"","quaySearch":"","realQuayToSearch":"",
            "datesToSearch[]":[start,end],"cruiseShipsOnly":"false","tankerShipsOnly":"false",
            "containerShipsOnly":"false"}
    b, receipt = read(CALLS,620_000,form=form)
    text = BeautifulSoup(b,"html.parser")
    rows = text.select(".statusWrapper")
    counts = {}
    for row in rows:
        state=row.get_text(" ",strip=True).lower()
        clean=re.search(r"\b(arrived|departed|expected|cancelled)\b",state)
        key_status=clean.group(1) if clean else "unknown"
        counts[key_status]=counts.get(key_status,0)+1
    return key,dict(receipt,display_date_filter=[start,end],display_call_count=len(rows),display_status_count=counts,
                    contains_empty_body=len(b)==0)


def main(output):
    with ThreadPoolExecutor(max_workers=9) as worker:
        p_raw = worker.submit(catalog,{"provider":"ASF","producer_granule_id":RAW})
        p_bursts = {k:worker.submit(catalog,{"concept_id":i}) for k,i in BURSTS.items()}
        p_cmp = worker.submit(cmp_page)
        q_dated = [worker.submit(notice,v) for v in NOTICES.items()]
        q_calls = [worker.submit(cmp_day,v) for v in DATES.items()]
        hydros = [query.result() for query in q_dated]
        port_area, cmp_metadata = p_cmp.result()
        surveys = {k:f.result() for k,f in p_bursts.items()}
        raw, raw_receipt = p_raw.result()
        archive = dict(f.result() for f in q_calls)
    assert raw_receipt["concept_id"]=="G3621632688-ASF"
    counts = {}
    support = {"iw3_"+key: value[0] for key,value in surveys.items()}
    support["raw_nominal"] = raw
    for label, points, log in hydros:
        counts[label] = dict(log, nominal_geometry_counts={k:sum(g.covers(x) for x in points) for k,g in support.items()})
    result = dict(
        raw_catalogue=raw_receipt, focused_burst_catalogue={k:v[1] for k,v in surveys.items()},
        dated_fixed_foundation_references=counts, cmp_information_source=cmp_metadata,
        cmp_date_filter_results=archive, cmp_public_port_point_geometry_counts={
            k:sum(g.covers(x) for x in port_area) for k,g in support.items()},
        radar_science_bytes_read=0, conditional_per_cell_membership_evaluated=False,
        actual_full_water_ship_reference=False, published_individual_locations=0,
    )
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    print(counts,archive,result["cmp_public_port_point_geometry_counts"],flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
