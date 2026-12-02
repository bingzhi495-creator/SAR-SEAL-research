"""Recover every historic DMS pair directly from the PDF text, without parsing its table."""
from collections import Counter
from datetime import datetime,timezone
import json
import re

import fitz
from pyproj import Geod
from shapely.geometry import Point,shape
from shapely.ops import unary_union

from sources import HERE,PRIVATE
D=HERE.parents[1]

def coord(value):
    degree,minute,second=map(float,value[:-1].split("-"))
    magnitude=(degree*3600+minute*60+second)/3600
    return magnitude if value[-1]=="N" else -magnitude


def run():
    forms=[shape(json.loads((D/k/"private/newark/common_geometry.geojson").read_bytes()))
           for k in ("newark_january_reference","newark_jan28_reference")]
    both=unary_union(forms)
    pub=fitz.open(PRIVATE/"annual2025.pdf")
    pattern=r"(\d{2}-\d{2}-[\d.]+N)\s+(\d{3}-\d{2}-[\d.]+W)"
    allpairs=[(coord(lon),coord(lat)) for p in pub for lat,lon in re.findall(pattern,p.get_text())]
    seen=[p for p in allpairs if both.covers(Point(p))]
    staged=json.loads((PRIVATE/"sites.json").read_bytes())
    assert len(seen)==len(set(seen))==len(staged)
    geod=Geod(ellps="WGS84")
    largest=max(min(geod.inv(x,y,s["lon"],s["lat"])[2] for s in staged) for x,y in seen)
    assert largest<1e-6
    matches=[]
    for f in sorted(PRIVATE.glob("current*.geojson")):
        features=json.loads(f.read_bytes())["features"]
        for row in features:
            p=row["properties"]
            if row["geometry"]["type"]!="Point" or not both.covers(shape(row["geometry"])):continue
            nearby=[r for r in staged if geod.inv(*row["geometry"]["coordinates"][:2],r["lon"],r["lat"])[2]<=20]
            matches.append((p,nearby))
    paired=[(p,v[0]) for p,v in matches if len(v)==1]
    assert len(paired)==len(staged) and len({(s["lon"],s["lat"]) for p,s in paired})==len(staged)
    for p,s in paired:
        if s["type"]=="fixed":
            assert p["AID_SUBTYPE"]=="FX" and p["STRUCTURE_TYPE"]=="ST"
        else:assert p["AID_SUBTYPE"]=="FL" and p["DESCRIPTION_TYPE"] in ("LB","ULB")
    review=Counter()
    for p,s in paired:
        review[s["type"]]+=1
    result=dict(district_historical_text_coordinate_pairs=len(allpairs),eligible_union_positions=len(seen),
                current_points_with_unique_nearest_historical_site=len(paired),
                current_extra_points_in_footprint=len(matches)-len(paired),max_historical_text_to_staged_difference_m=largest,
                independently_confirmed_type_counts=review,dates_are_same_port_revisits=True,
                direct_time_instant_visual_confirmation=False)
    (HERE/"site_verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":run()

