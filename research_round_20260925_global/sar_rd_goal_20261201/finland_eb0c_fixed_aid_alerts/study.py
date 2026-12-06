"""Replay frozen Finnish alerts against dated open fixed-navigation records."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import math
import re
import runpy

import numpy as np
from pyproj import Transformer
import requests
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "finland_eb0c_fixed_positive_blind"
WFS = "https://avoinapi.vaylapilvi.fi/vaylatiedot/ows"
TYPE = "vesivaylatiedot:turvalaitteet_uusi"
DAY = "2021-09-22"
GROUPS = (1, 4)
RADII = (120, 200, 240)
STEP = 250
WGS = Transformer.from_crs(4326,32635,always_xy=True)
GRID = Transformer.from_crs(6933,32635,always_xy=True)
FILES = ("prelock.json","blind.json","results.json")


def dates(p):
    if p["alityyppi"] != "KIINTEÄ" or p["toimintatilakoodi"] != 1:
        return "other"
    documented = any(str(p[key])[:10]<DAY and re.fullmatch(r"\d{4}-\d\d-\d\d",str(p[key])[:10])
                     for key in ("mittauspaivamaara","vahvistuspvm"))
    if not documented:
        return "undated"
    years = re.findall(r"(?<!\d)(?:18\d\d|19\d\d|20\d\d)(?!\d)",str(p["rakennusvuodet"]))
    return "strict" if years and max(map(int,years))<2021 else "dated"


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def saved(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf8")
    return file_sha(path)


def fixed_registry(bounds):
    props = ("id","geom","turvalaitenumero","alityyppi","toimintatilakoodi",
             "rakennusvuodet","mittauspaivamaara","vahvistuspvm","turvalaitetyyppifi")
    params = dict(service="WFS",version="2.0.0",request="GetFeature",typeNames=TYPE,
                  srsName="EPSG:4326",outputFormat="application/json",
                  bbox=",".join(map(str,(*bounds,"EPSG:4326"))),propertyName=",".join(props),
                  sortBy="id A",count=250)
    cursor = 0
    entries = {}
    counts = {}
    keys = set()
    last = -1
    pages = []
    total = None
    with requests.Session() as session:
        while total is None or cursor<total:
            with session.get(WFS,params=params|{"startIndex":cursor},timeout=(10,35),stream=True) as resp:
                resp.raise_for_status()
                data = resp.raw.read(600_001,decode_content=True)
                if len(data)>600_000:
                    raise ValueError("Public registry page exceeded the declared cap")
            response = json.loads(data)
            rows = response["features"]
            total = int(response["numberMatched"]) if total is None else total
            if cursor+len(rows)>total or len(rows)!=response["numberReturned"] or response["numberMatched"]!=total or not rows:
                raise ValueError("Incomplete date-qualified register pagination")
            timed = Counter()
            for row in rows:
                p = row["properties"]
                uid = int(p["id"])
                if uid in keys or uid<=last:
                    raise ValueError("Duplicated or unordered registry record")
                keys.add(uid)
                last = uid
                status = dates(p)
                timed[status]+=1
                if status not in ("strict","dated"):
                    continue
                if row["geometry"]["type"]!="MultiPoint" or len(row["geometry"]["coordinates"])!=1:
                    timed["non_single_point_excluded"]+=1
                    continue
                lon,lat = row["geometry"]["coordinates"][0]
                if not (20<lon<30 and 60<lat<70):
                    raise ValueError("Unexpected public longitude/latitude order")
                if not (bounds[0]<=lon<=bounds[2] and bounds[1]<=lat<=bounds[3]):
                    timed["outside_exact_bbox_excluded"]+=1
                    continue
                m = tuple(float(v) for v in WGS.transform(lon,lat))
                obj = p["turvalaitenumero"]
                if (obj in entries and entries[obj][0]!=m):
                    raise ValueError("Multiple positions reported for one fixed aid")
                if obj not in entries or status=="strict":
                    entries[obj] = (m,status,p["turvalaitetyyppifi"])
            counts[cursor] = dict(timed)
            pages.append(dict(bytes=len(data), filtered_rows=len(rows), status=resp.status_code))
            cursor += len(rows)
            if total>2500 or len(pages)>12:
                raise ValueError("Bounded two-group register scope changed")
    return entries,dict(source=WFS,layer=TYPE,records=total,anonymous_pages=pages,
                        eligibility_by_page=counts,clipped_nominal_box=bounds,
                        retained_fixed_dated_site_counts=Counter(v[1] for v in entries.values()))


def captures(data, out):
    st = runpy.run_path(str(OLD/"study.py"))
    old_plan = read(OLD/"prelock.json")
    old_blind = read(OLD/"blind.json")
    frozen = {}
    original_geometry = st["geometry"]

    def geometry(*args):
        sources, plans = original_geometry(*args)
        for g,plan in plans.items():
            for k in ("official_geom_subset_sha256","supported_cells","support_cells_and_windows_sha256",
                      "planned_raw_objects","planned_echo_bytes","plan_sha256"):
                if plan[k]!=old_plan["actual_groups"][str(g)][k]:
                    raise ValueError("Original physical plan changed")
        return sources,plans

    def write(name,value):
        if name=="prelock.json":
            if value["union_supported_cells"]!=4458 or value["planned_echo_bytes"]!=40_944_346:
                raise ValueError("Original exact area or byte inventory changed")
            payload = dict(protocol_sha256=file_sha(HERE/"PROTOCOL_ZH.md"),
                           source_code_sha256=file_sha(Path(__file__)),
                           geometry_sha256=file_sha(OLD/"prelock.json"),
                           frozen_alert_sha256=file_sha(OLD/"blind.json"),
                           output_sealed_before_source=True, common_actual_area_km2=278.625)
            return saved(out/name,payload)
        if name=="blind.json":
            if json.loads(json.dumps(value["per_group"]))!=old_blind["per_group"] or value["merged"]!=old_blind["merged"]:
                raise ValueError("The Finnish original alert counts, order or waveform digest changed")
            return saved(out/name,dict(original_merged=value["merged"],exact_prior_wave_digest=True,
                                       before_fixed_register=True, original_object_count=187,
                                       waveform_bytes=40_944_346, prelock_sha256=file_sha(out/"prelock.json")))
        return ""

    def after_blind(sources,data_unused,src,geo,arms):
        frozen.update(sources=sources, alarms=arms, geo=geo)
        return {"cohorts": "The original blind alerts were captured without rereading AIS."}

    with patch.dict(st["run"].__globals__,geometry=geometry,write=write,assess=after_blind):
        st["run"](data,False)
    if set(frozen)!={"sources","alarms","geo"}:
        raise ValueError("Blind scan failed to reach the ordinary reference boundary")
    return frozen


def get_extents(data):
    fina = data / "independent_public_coastal_pairs" / "matched.geojson"
    geometry = [shape(f["geometry"]) for f in read(fina)["features"] if f["properties"]["index"] in GROUPS]
    if len(geometry)!=2:
        raise ValueError("Missing exact two source geometries")
    west,south = np.min([g.bounds[:2] for g in geometry],axis=0)
    east,north = np.max([g.bounds[2:] for g in geometry],axis=0)
    return (math.floor((west-.02)*100)/100,math.floor((south-.02)*100)/100,
            math.ceil((east+.02)*100)/100,math.ceil((north+.02)*100)/100)


def contexts(sources, entry, offset=0):
    label = {}
    for key,(site,*_) in entry.items():
        e,n = site
        x,y = GRID.transform(e+offset,n,direction="INVERSE")
        grid = (math.floor(x/STEP),math.floor(y/STEP))
        available = {g:support[1][grid][1] for g,support in sources.items() if grid in support[1]}
        if available:
            label[key] = ((e+offset,n),available)
    return label


def compare(points, alarms):
    keys = sorted(points)
    arr = np.full((len(points),len(alarms)),np.inf)
    for i,key in enumerate(keys):
        (x,y),views = points[key]
        for j,(_,g,s,_,_,e,n) in enumerate(alarms):
            if views.get(g)==s:
                arr[i,j] = math.hypot(e-x,n-y)
    finite = arr[np.isfinite(arr)]
    by_radius={}
    for r in RADII:
        a,b = linear_sum_assignment(np.where(arr<=r,arr,1e9))
        within = arr<=r
        by_radius[r] = dict(one_to_one=int(within[a,b].sum()),
                            distinct_alerts_in_ref_circles=int(within.any(axis=0).sum()))
    return dict(references=len(keys),within_radius=by_radius,
                closest_eligible_in_native_window_m=round(float(finite.min()),3) if finite.size else None)


def measurements(frozen, entries):
    source = frozen["sources"]
    arms = frozen["alarms"]
    named = {k:v for k,v in entries.items() if v[1]=="strict"}
    registered = contexts(source,named)
    wide = contexts(source,entries)
    west = contexts(source,named,-500)
    east = contexts(source,named,500)
    shared = {k for k in registered.keys() & west.keys() & east.keys()
              if registered[k][1].keys() & west[k][1].keys() & east[k][1].keys()}
    if named:
        all_sites = np.array([v[0] for v in named.values()], dtype=float).reshape(-1,2)
        shared = {k for k in shared
                  if min(cdist([west[k][0]],all_sites).min(),cdist([east[k][0]],all_sites).min())>240}
    paired = {"original":{},"west":{},"east":{}}
    for k in shared:
        common = {g:s for g,s in registered[k][1].items()
                  if west[k][1].get(g)==s and east[k][1].get(g)==s}
        if not common:
            continue
        for name, values in zip(paired,(registered,west,east),strict=True):
            paired[name][k] = (values[k][0],common)
    report = {arm:dict(strict=compare(registered,alerts),wide=compare(wide,alerts),
                       same_window_shift={k:compare(v,alerts) for k,v in paired.items()})
              for arm,alerts in arms.items()}
    return dict(per_arm=report, strict_registry_geometry_count=len(registered),
                strict_types=Counter(entries[k][-1] for k in registered),
                all_dated_registry_geometry_count=len(wide), joint_shift_geometry_count=len(paired["original"]),
                same_overpass_identity_proven=False, formal_workpoint_scored=False,
                new_formally_scored_water_km2=0)


def run(data,out):
    frozen = captures(data,out)
    entries, receipt = fixed_registry(get_extents(data))
    score = measurements(frozen,entries)
    saved(out/"results.json",dict(score=score,source=receipt, blind_sha256=file_sha(out/"blind.json")))
    print("Anonymous fixed-reference outcome:",score,flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_data",type=Path)
    parser.add_argument("--verify",action="store_true")
    a = parser.parse_args()
    if any((HERE/n).is_file()!=a.verify for n in FILES):
        parser.error("Use --verify only when all three locked outputs exist")
    with TemporaryDirectory(prefix="fixed_aid_",dir=HERE) as work:
        out = Path(work)
        run(a.ordinary_data,out)
        if a.verify:
            for n in FILES:
                if (out/n).read_bytes()!=(HERE/n).read_bytes():
                    raise ValueError(f"Public replay differed: {n}")
            saved(HERE/"verification.json",dict(anonymous_byte_exact={n:file_sha(HERE/n) for n in FILES}))
        else:
            for n in FILES:
                (out/n).replace(HERE/n)


if __name__=="__main__":
    main()
