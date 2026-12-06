"""Verify a public nautical notice and its ordinary measured West RD grid support."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import fitz
import numpy as np
import requests
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape


HOME = Path(__file__).resolve().parent
PUBLIC = HOME.parent
UKHO = "https://nmwebsearch.ukho.gov.uk/NMsByNmNumber.aspx"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
SOURCE = "https://shipsandports.com.ng/nimasa-alerts-on-dangers-to-navigation-on-escravos-waters/"
PARENTS = {
    "20200824": "S1A_IW_GRDH_1SDV_20200824T052155_20200824T052224_034044_03F3B6_6212",
    "20200910": "S1A_IW_SLC__1SDV_20200910T053004_20200910T053034_034292_03FC65_1F7A",
}
SITES = {
    "official_2020_wreck_approximate": (5+7.69/60,5+31.69/60),
    "distinct_2013_grounding_report": (5+7/60+38.5/3600,5+31/60+10.3/3600),
}
HEIGHT = 131072


def measured_body(response, expected_type):
    with response:
        response.raise_for_status()
        kind = response.headers.get("Content-Type","").split(";")[0]
        if kind != expected_type:
            raise ValueError(f"Unexpected content type: {kind}")
        body = response.raw.read(HEIGHT+1,decode_content=True)
        if len(body)>HEIGHT:
            raise ValueError("Public body exceeded the declared bound")
        return body,dict(status=response.status_code,bytes=len(body),sha256=sha256(body).hexdigest())


def verify_notice():
    prefix = "ctl00$ContentPlaceHolder1$"

    def controls(page):
        soup = BeautifulSoup(page,"html.parser")
        return {e["name"]:e.get("value","") for e in soup.select('input[type="hidden"]')}

    with requests.Session() as session:
        html, _ = measured_body(session.get(UKHO,stream=True,timeout=(5,12)),"text/html")
        fields = controls(html)
        fields.update({prefix+"txtNM":"1406",prefix+"txtYear":"2020",prefix+"BtnAdd.x":"1",prefix+"BtnAdd.y":"1"})
        selected, _ = measured_body(session.post(UKHO,data=fields,stream=True,timeout=(5,20)),"text/html")
        if "NIGERIA - Wreck" not in BeautifulSoup(selected,"html.parser").get_text(" ",strip=True):
            raise ValueError("UKHO selected notice changed")
        fields = controls(selected)
        fields.update({prefix+"BtnNext.x":"1",prefix+"BtnNext.y":"1"})
        response = session.post(UKHO,data=fields,stream=True,timeout=(5,20))
        if urlsplit(response.url).netloc != urlsplit(UKHO).netloc:
            raise ValueError("UKHO PDF not served at the original official domain")
        pdf, receipt = measured_body(response,"application/pdf")
    with fitz.open(stream=pdf,filetype="pdf") as doc:
        text = " ".join(page.get_text() for page in doc)
    collapsed = " ".join(text.split())
    for part in ("1406/2020","NIGERIA","Wreck","Nigerian Navy Notice 1/2/20","Chart 3321","2892","WGS84","PA","31'","07'"):
        if part not in collapsed:
            raise ValueError("UKHO official text changed")
    if len(re.findall(r"[·.]69[NE]",collapsed)) != 2:
        raise ValueError("UKHO reported position changed")
    return dict(source=UKHO,notice="1406/2020",basis="WGS84",position="approximate",
                source_notice="Nigerian Navy Notice 1/2/20",chart="3321 (INT 2892)",**receipt)


def footprints():
    result = {}
    for day, product in PARENTS.items():
        response = requests.get(ASF,params=dict(granule_list=product,output="geojson"),stream=True,timeout=(5,15))
        with response:
            response.raise_for_status()
            raw = response.raw.read(HEIGHT+1,decode_content=True)
            if len(raw)>HEIGHT:
                raise ValueError("Public catalogue body exceeded its transfer bound")
            status = response.status_code
        records = [x for x in json.loads(raw)["features"] if x["properties"]["sceneName"]==product]
        unique = {json.dumps(x["geometry"],sort_keys=True) for x in records}
        if len(unique)!=1:
            raise ValueError("Expected one nominal product outline")
        geographic = shape(json.loads(unique.pop()))
        result[day] = dict(source=ASF,product=product,status=status,bytes=len(raw),
                           identical_footprints=len(records),sites={k:geographic.covers(Point(xy)) for k,xy in SITES.items()})
    return result


def run(data):
    notice = verify_notice()
    outlines = footprints()
    archive = runpy.run_path(str(PUBLIC/"west_dated_fixed_catalog"/"catalog_audit.py"))
    chart = runpy.run_path(str(PUBLIC/"west_chart_nonship_linkage"/"study.py"))
    grid_convert = archive["origin"].__globals__["utm"]
    results = {}
    for day in PARENTS:
        ordinary = archive["ordinary"](data/"paired_dense_teacher"/f"{day}_calls.npz")
        with np.load(ordinary,allow_pickle=False) as z:
            proposals = z["ordinary"]
        if len(proposals)!={"20200824":7591,"20200910":23015}[day]:
            raise ValueError("Ordinary proposal universe changed")
        origin = archive["origin"](data,day,proposals)
        candidates = archive["points"](proposals,origin)
        count = cKDTree(candidates)
        support = archive["mask_query"](data,day,origin)
        sites = {}
        for key,geo in SITES.items():
            centered = np.array(grid_convert(*geo))
            geometry = chart["measure_geometry"](centered,origin,support)
            dists = {}
            for meters in chart["RADII"]:
                g,n,valid,by_direction = chart["groups_on_disk"](geometry,meters)
                dists[str(meters)] = dict(geometrical_grid_cells=g,actual_search_cells=n,admitted_real_circle=bool(valid),
                                         common_support_control_count=sum(bool(s[1]) for s in by_direction.values()),
                                         all_proposals_inside=len(count.query_ball_point(centered,meters)))
            sites[key] = dict(real_centre_measurable=bool(support(centered[None,:])[0]),
                              all_proposal_minimum_distance_m=float(count.query(centered)[0]),radii_m=dists)
        results[day] = dict(full_ordinary_proposal_count=len(proposals),sites=sites)
    return dict(official_notice=notice,catalogue=outlines,actual_grid=results,
                second_reference=SOURCE,same_object_asserted=False,scored_alarm_identities=0,
                minimum_disk_support_fraction=.9,offset_control_distance_m=600,
                control_direction_count=8,added_formal_scored_area_km2=0)


if __name__ == "__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("data",type=Path)
    args.add_argument("output",type=Path)
    opt=args.parse_args()
    result=run(opt.data)
    opt.output.write_bytes((json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))
