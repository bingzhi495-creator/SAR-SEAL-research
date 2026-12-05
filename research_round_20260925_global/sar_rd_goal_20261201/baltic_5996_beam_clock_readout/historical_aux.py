from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import requests
from urllib.parse import urlsplit

MPC="https://sar-mpc.eu/api/v1/"
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
RESTO="https://catalogue.dataspace.copernicus.eu/resto/api/collections/SENTINEL-1/search.json"
QC="https://qc.sentinel1.copernicus.eu/"
NAME="S1A_AUX_INS_V20231201T000000_G20250116T092837"
Q0="S1A_AUX_INS_V20250601T000000_G20251015T084917"
DAY="2025-07-24T05:00:18"
CAP=60000


def bounded(url,q):
    for proxy in (False,True):
        try:
            with requests.Session() as s:
                s.trust_env=proxy
                s.auth=lambda req:req
                with s.get(url,params=q,stream=True,allow_redirects=False,timeout=(5,10)) as r:
                    status=r.status_code
                    to=urlsplit(r.headers.get("Location","")).hostname
                    encoding=r.headers.get("Content-Type","")
                    data=r.raw.read(CAP+1,decode_content=True)
            if len(data)>CAP:
                raise ValueError("Unexpected ancillary catalogue response size")
            return data,dict(url=url,params=q,status=status,bytes=len(data),sha256=sha256(data).hexdigest(),
                             redirect_host=to,format=encoding)
        except requests.RequestException as exc:
            last=type(exc).__name__
    return b"",dict(url=url,params=q,status=None,bytes=0,transport_error=last)


def probe_one(job):
    key,(u,q)=job
    b,r=bounded(u,q)
    parsed=None
    if r["status"]==200:
        try:
            x=json.loads(b)
            if u==MPC:
                parsed=[]
                for item in x.get("results",[]):
                    public={k:item.get(k) for k in ("product_name","uuid","hash","size","validity_start","creation_date")}
                    adf=item.get("adf",{})
                    public["adf"]={"active":adf.get("active"),"stop_time":adf.get("stop_time"),
                                   "format_change_IPF_4": "IPF 4.00" in adf.get("change_description",""),
                                   "reformatted_reference": "RDBADF-220" in adf.get("change_description","")}
                    parsed.append(public)
                r["catalogue_total_count"]=x.get("count")
            elif u==CDSE:
                parsed=[{k:v.get(k) for k in ("Name","Id","ContentLength","ContentDate")} for v in x["value"]]
            elif u==RESTO:
                parsed=[(v["id"],v["properties"].get("title")) for v in x.get("features",[])]
        except (ValueError,KeyError):
            pass
    return key,dict(receipt=r,decoded_records=parsed)


def audit():
    jobs={
        "mpc_named":(MPC,{"product_type":"AUX_INS","product_name":NAME,"mode":"extended","page_size":10}),
        "mpc_positive":(MPC,{"product_type":"AUX_INS","product_name":Q0,"mode":"extended","page_size":10}),
        "mpc_instrument_active_time":(MPC,{"product_type":"AUX_INS","sentinel1__mission":"S1A",
             "sentinel1__instr_conf_id":7,"adf__active":1,"validity_start__lte":DAY,"adf__stop_time__gt":DAY,
             "mode":"extended","page_size":10}),
        "mpc_validity_date_prefix":(MPC,{"product_type":"AUX_INS","product_name__startswith":"S1A_AUX_INS_V20231201",
             "mode":"extended","page_size":10}),
        "cdse_named":(CDSE,{"$filter":"Name eq '"+NAME+".SAFE' or Name eq '"+NAME+".SAFE.zip' or Name eq '"+NAME+"'",
                           "$select":"Name,Id,ContentLength,ContentDate","$top":10}),
        "resto_auxins_period":(RESTO,{"productType":"AUX_INS","startDate":"2023-12-01T00:00:00Z",
                                    "completionDate":"2025-01-17T00:00:00Z","maxRecords":12}),
        "official_legacy_portal":(QC,{})
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        out=dict(pool.map(probe_one,jobs.items()))
    return out


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,ensure_ascii=False))
