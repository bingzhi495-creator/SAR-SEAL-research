"""Cross-check the pre-acquisition Light List against later official points and January notices."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import fitz
from pyproj import Geod
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from sources import HERE, PRIVATE

D=HERE.parents[1]
GEOD=Geod(ellps="WGS84")
LAT=r"\d{2}-\d{2}-[\d.]+N"
LON=r"\d{3}-\d{2}-[\d.]+W"
MARK=r"\d+(?:\.\d+)?"
def textkey(t):return " ".join(re.findall(r"[a-z0-9]+",t.lower()))
def dms(raw):
    d,m,s=map(float,raw[:-1].split("-"))
    return (d+m/60+s/3600)*(-1 if raw[-1]=="W" else 1)
def annual(doc,region):
    sites=[]
    for page in doc:
        words=page.get_text("words")
        rows=[w for w in words if 23<w[0]<49 and re.fullmatch(MARK,w[4])]
        for i,start in enumerate(rows):
            end=rows[i+1][1]-.5 if i+1<len(rows) else page.rect.height-18
            row=[w for w in words if start[1]-.5<=w[1]<end]
            latitude=[q[4] for q in row if re.fullmatch(LAT,q[4])]
            longitude=[q[4] for q in row if re.fullmatch(LON,q[4])]
            if len(latitude)!=1 or len(longitude)!=1:continue
            lon,lat=dms(longitude[0]),dms(latitude[0])
            if not region.covers(Point(lon,lat)):continue
            name=" ".join(w[4] for w in row if 51<=w[0]<123)
            structure=" ".join(w[4] for w in row if 273<w[0]<345)
            role="other"
            if "buoy" in name.lower():role="moored"
            if re.search(r"\b(tower|pile|dolphin)\b",structure,re.I):role="fixed"
            if re.search(r"\b(virtual|VAIS)\b",name,re.I):role="other"
            sites.append((start[4],name,role,lon,lat))
    assert len(sites)==len(set(r[0] for r in sites))
    return sites


def run():
    receipts=json.loads((HERE/"sources.json").read_bytes())["files"]
    for k,v in receipts.items():assert sha256((PRIVATE/k).read_bytes()).hexdigest()==v["sha256"]
    files=[D/key/"private/newark/common_geometry.geojson" for key in ["newark_january_reference","newark_jan28_reference"]]
    region=unary_union([shape(json.loads(p.read_bytes())) for p in files])
    pdf=fitz.open(PRIVATE/"annual2025.pdf")
    assert "01/02/2025" in pdf[2].get_text()
    original=annual(pdf,region)
    current=defaultdict(list)
    for i in range(1,11):
        obj=json.loads((PRIVATE/f"current{i}.geojson").read_bytes())
        for feature in obj["features"]:
            current[str(feature["properties"]["LIGHT_LIST_NUMBER"])].append(feature)
    notices={}
    for week,expected in ((3,"01/14/2025"),(4,"01/21/2025"),(5,"01/28/2025")):
        pages=fitz.open(PRIVATE/f"notice{week}.pdf")
        assert expected in pages[0].get_text()
        alltext=" ".join(" ".join(p.get_text().split()) for p in pages)
        assert "LLNR" in alltext and "discrep" in alltext.lower()
        notices[expected]=(alltext,textkey(alltext))
    approved=[]; distances=[]; ledger=Counter(); tagged=Counter(); date_revisions=Counter()
    for key,name,role,lon,lat in original:
        hits=current[key]
        if len(hits)!=1 or role=="other":
            ledger["ambiguous_key_or_structure"]+=1;continue
        item=hits[0];p=item["properties"]
        newer="fixed" if p["AID_SUBTYPE"]=="FX" else "moored" if p["AID_SUBTYPE"]=="FL" else "other"
        if newer!=role or p["INACTIVE"]!="0" or textkey(name)!=textkey(p["NAME"]) or p["SEASON_FROM"] or p["SEASON_TO"]:
            ledger["different_name_type_inactive_or_seasonal"]+=1;continue
        x,y=item["geometry"]["coordinates"][:2]
        dist=GEOD.inv(lon,lat,x,y)[2]
        if dist>20:
            ledger["site_moved_over_20m"]+=1;continue
        issue=False
        for date,(raw,normalized) in notices.items():
            ident=bool(re.search(r"(?<![\d.])"+re.escape(key)+r"(?![\d.])",raw))
            named=" "+textkey(name)+" " in " "+normalized+" "
            if ident or named:tagged[date]+=1;issue=True
        if issue:
            ledger["mentioned_by_site_number_or_full_name_in_january_notices"]+=1;continue
        distances.append(dist);approved.append(dict(type=role,lon=lon,lat=lat))
    (PRIVATE/"sites.json").write_text(json.dumps(approved),encoding="utf8")
    result=dict(source_annual_utc_calendar_date="2025-01-02",later_source_server_date_range_utc=sorted(set(v["server_last_modified"][:16] for k,v in receipts.items() if k.startswith("current"))),
                historic_by_type=Counter(v[2] for v in original),cross_period_accepted=Counter(v["type"] for v in approved),
                distinct_historic_in_union=len(original),post_crosscheck_total=len(approved),scope="union of both public product footprints, prior to water masks",
                max_stationary_or_moored_intercatalogue_m=max(distances,default=None),notice_dates=list(notices),
                catalogue_sites_named_or_numbered_in_notices={k:tagged[k] for k in notices},excluded=ledger,
                source_geometry_at_instant_of_overpass=None,are_all_static_objects_labeled=False,
                later_source_may_change=True)
    (HERE/"intake.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":run()

