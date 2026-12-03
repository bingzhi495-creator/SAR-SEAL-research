"""Trace the KTH D/E grids to official public CPHD metadata without reading IQ."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote, unquote
from xml.etree import ElementTree as ET

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "umbra_thesis_scene_match"))
from probe import BUCKET, FRACTIONS, THESIS, grid_sizes, metadata, number, pvp_array, PublicFile

INDEX = "https://api.umbra-py.space/search"
BBOX = {"D": "120.17,22.48,120.39,22.70", "E": "121.68,24.20,121.86,24.45"}
TIMES = "2022-01-01T00:00:00Z/2026-06-02T23:59:59Z"
APPENDIX_D = [[12132,11590],[11963,9278],[11736,5795],[11544,2419]]
TASK = "00174818-00fe-4c89-bf45-cc6149253707"
LEGACY_PREFIX = f"sar-data/tasks/ship_detection_testdata/{TASK}/"
CANONICAL_PREFIX = f"sar-data/task-data/{TASK}/"
LEGACY_SCENE = "2023-04-15-01-17-53_UMBRA-05"
NEW_SCENE = "2023-04-15-01-17-56_UMBRA-05"
LEGACY = LEGACY_PREFIX + LEGACY_SCENE + "/" + LEGACY_SCENE + "_CPHD.cphd"
NEW = CANONICAL_PREFIX + NEW_SCENE + "/" + NEW_SCENE + "_CPHD.cphd"
LABEL_PATTERN = r"annot|label|ground.?truth|\.(csv|xml|geojson|txt|zip|gpkg|shp)$"


class MetadataFile(PublicFile):
    def __init__(self, url):
        super().__init__(url)
        self.session.trust_env = False

    def part(self, start, amount):
        if self.total_read + amount > 110000:
            raise ValueError("CPHD ancillary read cap exceeded")
        return super().part(start, amount)


def small(url, cap, params=None):
    with requests.Session() as session:
        session.auth = lambda req: req
        with session.get(url, params=params, stream=True, timeout=(6, 10)) as r:
            r.raise_for_status()
            body = r.raw.read(cap+1, decode_content=True)
    if not 0 < len(body) <= cap:
        raise ValueError("Unexpected size in public metadata response")
    return body, {"url": url, "bytes": len(body), "sha256": sha256(body).hexdigest()}


def discover(letter):
    body, doc = small(INDEX, 150000, dict(bbox=BBOX[letter], datetime=TIMES, limit=30))
    a = json.loads(body)
    if any(x["rel"] == "next" for x in a.get("links", [])):
        raise ValueError("Discovery window was only partially read")
    items = a["features"]
    files = []
    for item in items:
        asset = item["assets"].get("cphd")
        if asset:
            base = BUCKET + "/"
            if not asset["href"].startswith(base):
                raise ValueError("Candidate does not use the official Umbra bucket")
            files.append(unquote(asset["href"].removeprefix(base)))
    doc.update(bbox=BBOX[letter], time_filter=TIMES, items=len(items), cphd_assets=len(files))
    return sorted(set(files)), doc


def inventory(prefix):
    body, receipt = small(BUCKET, 25000, {"list-type": "2", "prefix": prefix, "max-keys": 100})
    xml = ET.fromstring(body)
    for node in xml.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    if xml.findtext("IsTruncated") != "false":
        raise ValueError("Actual official task listing incomplete")
    keys = [n.findtext("Key") for n in xml.findall("Contents")]
    receipt.update(prefix=prefix, files=[key.removeprefix(prefix) for key in keys],
                   file_types=dict(Counter(k.rsplit(".",1)[-1].lower() for k in keys)),
                   potential_label_paths=[key for key in keys if re.search(LABEL_PATTERN, key,re.I)])
    return receipt


def geometry_valid(row):
    return all(np.isfinite(row[k]).all() for k in ("TxPos","RcvPos","SRPPos","FX1","FX2","TxTime"))


def first_true(check, n):
    if check(0):
        return 0
    hi=n//8
    if not check(hi):
        raise ValueError("First eighth of CPHD has no trusted finite vector for boundary bisection")
    lo=0
    while hi-lo>1:
        mid=(lo+hi)//2
        if check(mid):
            hi=mid
        else:
            lo=mid
    return hi


def examine(key):
    url = f"{BUCKET}/{quote(key)}"
    f = MetadataFile(url)
    try:
        m = metadata(f)
        _, xml, blocks, _, fx = m
        if blocks["PVP"][0] + blocks["PVP"][1] > blocks["SIGNAL"][0]:
            raise ValueError("Ancillary and signal blocks overlap")
        channel, = xml.findall("Data/Channel")
        n = int(channel.findtext("NumVectors"))
        scene = xml.find("SceneCoordinates")
        grid = scene.find("ImageGrid")
        span = [number(grid,"IAXExtent/LineSpacing")*number(grid,"IAXExtent/NumLines"),
                number(grid,"IAYExtent/SampleSpacing")*number(grid,"IAYExtent/NumSamples")]
        pos = scene.find("IARP/LLH")
        llh = [number(pos,k) for k in ("Lat","Lon")]
        cache = {}

        def load(first, count):
            _, data = pvp_array(f,m,first,count)
            for j in range(count):
                cache[first+j] = {k:v[j] for k,v in data.items()}

        def row(i):
            if i not in cache:
                load(i,1)
            return cache[i]

        def usable(i):
            v = row(i)
            return geometry_valid(v) and int(v.get("SIGNAL",1))==1

        if key == LEGACY:
            load(0,104)
            load(n-100,100)
        for i in np.linspace(0,n-1,13,dtype=int).tolist():
            row(i)
        first_geometry=first_true(lambda i: geometry_valid(row(i)),n)
        first_signal=first_true(usable,n)
        last_geometry=n-1-first_true(lambda i: geometry_valid(row(n-1-i)),n)
        last_signal=n-1-first_true(lambda i: usable(n-1-i),n)
        finite=[v for i,v in sorted(cache.items()) if first_geometry<=i<=last_geometry and geometry_valid(v)]
        recommendation=[grid_sizes(finite,llh,span)]
        partial_ends=[]
        for frac in FRACTIONS[1:]:
            end=min(last_signal,first_signal+round(n*frac/100)-1)
            row(end)
            partial_ends.append(end)
            vectors=[v for i,v in sorted(cache.items()) if first_signal<=i<=end and usable(i)]
            recommendation.append(grid_sizes(vectors,llh,span))
        return {"url": url, "size_bytes": f.size,"etag": f.etag,"vectors_in_storage":n,"fx_format":fx,
                "native_xml_collection_start":xml.findtext("Global/Timeline/CollectionStart"),
                "exact_ancillary_bytes":f.total_read,"actual_complex_signal_bytes":0,
                "first_last_finite_pvp": [first_geometry,last_geometry],
                "first_last_signal_flag_one_pvp": [first_signal,last_signal],
                "physical_fraction_last_row": partial_ends,
                "actual_signal_flag_one_first_last_tx_seconds": [float(row(i)["TxTime"]) for i in (first_signal,last_signal)],
                "number_of_pvp_rows_read":len(cache),"grid_recommendations":recommendation,
                "signed_difference_to_appendix_D":(np.array(recommendation)-np.array(APPENDIX_D)).tolist()}
    finally:
        f.close()


def task_sidecars():
    path = LEGACY_PREFIX + LEGACY_SCENE + "/" + LEGACY_SCENE + "_METADATA.json"
    body, old = small(BUCKET+"/"+path, 15000)
    v = json.loads(body)
    collect, = v["collects"]
    if collect["taskId"] != TASK:
        raise ValueError("Legacy sidecar task not bound")
    polygon = np.array(collect["footprintPolygonLla"]["coordinates"][0])
    old.update(top_level_fields=sorted(v), collection_fields=sorted(collect), polarizations=collect["polarizations"],
               native_start_utc=collect["startAtUTC"],native_end_utc=collect["endAtUTC"],
               nominal_footprint_bbox_wsen=[*polygon[:,:2].min(axis=0).tolist(),*polygon[:,:2].max(axis=0).tolist()],
               native_data_task_id=TASK)
    body, new = small(BUCKET+"/"+CANONICAL_PREFIX+NEW_SCENE+"/"+NEW_SCENE+".stac.v2.json",15000)
    v = json.loads(body)
    new.update(bbox=v["bbox"], start=v["properties"]["start_datetime"], end=v["properties"]["end_datetime"],
               asset_keys=sorted(v["assets"]))
    return {"legacy": old, "canonical": new}


def main():
    with ThreadPoolExecutor(8) as p:
        d,e=[p.submit(discover,k) for k in ("D","E")]
        futures=[p.submit(inventory,h) for h in (LEGACY_PREFIX,CANONICAL_PREFIX,"sar-data/tasks/Heping",
                                                "sar-data/tasks/Port of Heping","sar-data/tasks/Hualien")]
        side=p.submit(task_sidecars)
        candidates_by_index, d_index=d.result()
        e_paths,e_index=e.result()
        if e_paths or LEGACY not in candidates_by_index or NEW not in candidates_by_index:
            raise ValueError("Discovery inputs changed; review scene scope before updating historical receipt")
        jobs={key:p.submit(examine,key) for key in candidates_by_index}
        candidates={key:f.result() for key,f in jobs.items()}
        proof=[f.result() for f in futures]
        sides=side.result()
    matches=[k for k,v in candidates.items() if v["grid_recommendations"]==APPENDIX_D]
    if matches!=[LEGACY]:
        raise ValueError("Expected unique complete Appendix fingerprint in this inventory")
    result={"thesis":THESIS,"appendix_a1_scene_D":APPENDIX_D,
            "official_exact_task_assets":proof,"coverage_and_scene_clocks":sides,"D_candidate_index":d_index,
            "E_candidate_index":e_index,"D_screened_actual_cphds":candidates,"D_unique_exact_fingerprint":LEGACY,
            "E_candidate":None,"public_manual_annotation_asset_verified":False,
            "boat_detection_score":None,"verified_scored_civilian_area_km2":None}
    (HERE/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print("D exact",LEGACY,len(candidates),"Heping",e_index["items"],
          "actual ancillary",sum(x["exact_ancillary_bytes"] for x in candidates.values()),flush=True)


if __name__=="__main__":
    main()
