"""Bounded NOAA SUMD catalogue and independent civil ship position admission."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy

import requests
from urllib3.exceptions import HTTPError as StreamingHTTPError
from shapely.geometry import box, mapping


SOURCE = "https://www.ncei.noaa.gov/metadata/granule/geoportal/opensearch"
PAC = Path(__file__).resolve().parent.parent
KEYS = {"82C1", "CAB1", "C1E0", "44A7", "2AE9", "5996"}
CONTROL = ("control", "2020-01-12", (-80.62, 29.99, -79.99, 30.52))
NOAA_LIMIT = 512_000


def bounded(url, cap, params=None, headers=None):
    requested = dict(headers or {}, **{"Accept-Encoding": "identity"})
    for _ in range(3):
        try:
            with requests.get(url, params=params, headers=requested, stream=True, auth=lambda z:z,
                              timeout=(7, 11)) as r:
                b = r.raw.read(cap+1, decode_content=True)
                receipt = dict(url=r.url, bytes=len(b), status=r.status_code, sha256=sha256(b).hexdigest(),
                               content_range=r.headers.get("Content-Range"))
            if len(b) > cap:
                return None, dict(receipt, state="response_exceeded_budget")
            if receipt["status"] in (200,206):
                return b, receipt
            cause = dict(receipt, state="http_failure")
        except (requests.RequestException, StreamingHTTPError) as error:
            cause = dict(url=url, status="network_exception", state=type(error).__name__)
    return None, cause


def catalog(key, day, bounds):
    west,south,east,north = bounds
    terms = [
        {"term":{"src_source_name_s":"NCEI-SUMD"}},
        {"nested":{"path":"timeperiod_nst","query":{"bool":{"must":[
            {"range":{"timeperiod_nst.begin_dt":{"lte":day+"T23:59:59Z"}}},
            {"range":{"timeperiod_nst.end_dt":{"gte":day+"T00:00:00Z"}}}]}}}},
        {"geo_shape":{"envelope_geo":{"shape":{"type":"envelope","coordinates":[[west,north],[east,south]]},
                                     "relation":"intersects"}}},
    ]
    params = dict(q="", start=1, num=20, f="json", esdsl=json.dumps({"query":{"bool":{"must":terms}}}))
    data, evidence = bounded(SOURCE, NOAA_LIMIT, params=params)
    if data is None:
        return dict(key=key, day=day, catalogue_status="unavailable", receipt=evidence)
    doc = json.loads(data)
    if doc.get("sourceType") != "Geoportal" or "results" not in doc:
        raise ValueError("Unexpected NOAA Geoportal response")
    total = doc["total"]
    if isinstance(total, dict):
        if total.get("relation") != "eq":
            raise ValueError("Catalogue total is only a lower bound")
        total = total["value"]
    if doc["nextStart"] != -1 or total != len(doc["results"]):
        raise ValueError("The fixed query response did not return the whole candidate set")
    reduced = []
    for row in doc["results"]:
        if not row["id"].startswith("gov.noaa.nodc:NCEI-SUMD."):
            raise ValueError("Result left the source-defined NCEI-SUMD collection")
        links = [dict(rel=link.get("rel"), type=link.get("type"), href=link.get("href"))
                 for link in row.get("links", []) if "sumd" in link.get("href", "").lower()
                 and "metadata/item" not in link.get("href", "").lower()]
        reduced.append(dict(id=row["id"], description=row.get("description"), links=links))
    return dict(key=key, day=day, catalogue_status="complete", exact_file_envelope_candidates=total,
                source_files=reduced, receipt=evidence)


def mothers(cache):
    old = runpy.run_path(str(PAC/"sarfish_holdout_honduras_reference/probe.py"))
    raw = old["registry"](cache)
    output = {}
    for name, poly in raw.items():
        key = name.removesuffix(".SAFE").rsplit("_",1)[-1]
        if key in KEYS:
            _, start, end = old["parse"](name)
            output[key] = (name, old["utc"](start), old["utc"](end), poly)
    if set(output) != KEYS:
        raise ValueError("Missing fixed RAW mother product")
    west = runpy.run_path(str(PAC/"west_icoads_exact_days/evaluate.py"))
    def get(url, cap, params):
        payload, _ = bounded(url, cap, params=params)
        if payload is None:
            raise ValueError("Unavailable fixed named ASF product")
        return payload
    for product in west["DAYS"].values():
        key = product.rsplit("_",1)[-1]
        a, b, poly, _ = west["publisher_window"](get, product)
        output[key] = (product, a, b, poly)
    return output


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    scope=mothers(args.cache)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={key:pool.submit(catalog,key,a.date().isoformat(),poly.bounds)
               for key, (_,a,b,poly) in scope.items()}
        control = pool.submit(catalog,*CONTROL)
        r={key:dict(product=scope[key][0],start=scope[key][1].isoformat(),end=scope[key][2].isoformat(),
                    **future.result()) for key,future in tasks.items()}
        r["positive_control"]=control.result()
    args.output.write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    for k,c in r.items():
        print(k,c.get("exact_file_envelope_candidates"), [(x['id'],x['links']) for x in c.get('source_files',[])],c['receipt']['status'])


if __name__=="__main__":
    main()

