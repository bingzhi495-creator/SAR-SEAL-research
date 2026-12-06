
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from datetime import datetime
import requests,json,re
ROOT=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201/continuation_public/polish_port_historical_csv_time_screen")
BASE="https://api.dane.gov.pl/1.4/datasets"
WIKI="https://commons.wikimedia.org/w/api.php"
HEADERS={"User-Agent":"Open coastal publication-reference check; requests/2 research. Dataset metadata only."}
PORTS=("Gdynia","Gda\u0144sk","Ustka","Dar\u0142owo")
DATE_REG=r"(?<!\d)(20(?:0[0-9]|1[0-9]|2[0-9])[-.]\d\d[-.]\d\d|\d\d[-.]\d\d[-.]20(?:0[0-9]|1[0-9]|2[0-9]))(?!\d)"
def read(url, cap, *, params=None, headers=None):
    with requests.get(url,params=params,headers=headers,stream=True,auth=lambda r:r,timeout=(5,12)) as r:
        data=r.raw.read(cap+1,decode_content=True)
        if len(data)>cap: raise ValueError("network ceiling exceeded")
        return data,dict(url=url,status=r.status_code,bytes=len(data),sha256=sha256(data).hexdigest(),
                         content_range=r.headers.get("Content-Range"))
def listing(n):
    data,p=read(f"{BASE}/{n}/resources",60000,params={"page":"1","per_page":"100"})
    body=json.loads(data)
    if p["status"]!=200 or len(body["data"])!=body["meta"]["count"]:
        raise ValueError("incomplete resource list")
    return [x["attributes"] for x in body["data"]],p
def decode_date(token):
    exact=token.replace(".","-")
    iso=exact if len(exact.split("-")[0])==4 else "-".join(reversed(exact.split("-")))
    try: return datetime.fromisoformat(iso).date().isoformat()
    except ValueError: return None
def tail(resource):
    data,p=read(resource["file_url"],131072,headers={"Range":"bytes=-131072"})
    if p["status"]!=206 or not p["content_range"]: raise ValueError("invalid CSV suffix")
    text=data.decode("cp1250",errors="replace")
    dates=sorted(set(filter(None,map(decode_date,re.findall(DATE_REG,text)))))
    if not dates: raise ValueError("empty historical dates")
    return dict(title=resource["title"],documented_data_date=resource["data_date"],proof=p,
                lines_in_suffix=len(text.splitlines()),dates_in_sample=len(dates),
                calendar_min_max=[dates[0],dates[-1]],
                target_days={day:dates.count(day) for day in ("2024-10-26","2023-06-15")})
def nearby(args):
    n,lat,lon,date=args
    q=dict(format="json",formatversion="2",action="query",list="search",srnamespace="6",srlimit="30",
           srsearch=f'nearcoord:800m,{lat},{lon} "{date}"')
    b,p=read(WIKI,64000,params=q,headers=HEADERS)
    j=json.loads(b)
    if p["status"]!=200 or j.get("continue") or "searchinfo" not in j.get("query",{}):
        raise ValueError("Commons search did not return bounded hits")
    return n,dict(proof=p,clocks_dates_from_qualified_photo_records=0,query=q["srsearch"],
                  full_search_hit_count=j["query"]["searchinfo"]["totalhits"],
                  full_return_count=len(j["query"]["search"]))
def run():
    with ThreadPoolExecutor(6) as pool:
        f=pool.submit(listing,1468);g=pool.submit(listing,762)
        history,p=f.result(); live,z=g.result()
        candidates=[item for item in history if any(k in item["title"] for k in PORTS)]
        if len(candidates)!=10:raise ValueError("Expected range scope changed")
        pend=[pool.submit(tail,job) for job in candidates]
        wiki=list(pool.map(nearby,[("gdynia_44A7",54.518,18.553,"2024-10-26"),
                                   ("gdansk_44A7",54.350,18.658,"2024-10-26"),
                                   ("gdynia_115F",54.534,18.551,"2023-06-15")]))
        tails=[i.result() for i in pend]
    if any(w["full_search_hit_count"] for _,w in wiki):
        raise ValueError(f"One or more Commons results require reading capture metadata: {wiki}")
    return dict(historical_catalogue=dict(proof=p,total_resources=len(history)),
                current_board_catalogue=dict(proof=z,total_resources=len(live),
                links_for_target_ports=[i["link"] for i in live if any(k in i["title"] for k in PORTS)]),
                scope_distinct_count=len(tails),historic_csv_actual_samples=tails,
                sampled_csv_bytes=sum(x["proof"]["bytes"] for x in tails),
                exact_phrase_spatial_commons_metadata=dict(wiki),new_scoring_objects=0,new_water_area_km2=0,
                disclaimer="Dates are from sampled CSV suffixes or whole small files, not a global archive coverage claim.")
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    doc=run()
    a.output.write_text(json.dumps(doc,indent=2,sort_keys=True,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:doc[k] for k in ("sampled_csv_bytes","exact_phrase_spatial_commons_metadata")},ensure_ascii=False))

