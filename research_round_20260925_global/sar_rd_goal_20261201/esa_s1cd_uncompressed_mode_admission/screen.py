"""Read the ESA coauthored published level-zero appendix and screen acquisition modes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import requests

XML = "https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-03682/article_deploy/remotesensing-18-03682.xml"
NOTICE = "https://dataspace.copernicus.eu/news/2026-11-3-copernicus-sentinel-1-sar-dataset-acquired-without-onboard-fdbaq-compression"
S3 = "https://eodata.dataspace.copernicus.eu/eodata"


def fetch(uri, cap, *, only_status=False, **kwargs):
    with requests.get(uri, timeout=(9, 22), auth=lambda req: req, stream=True, **kwargs) as response:
        proof = dict(url=uri, status=response.status_code)
        if not only_status:
            response.raise_for_status()
            payload=response.raw.read(cap+1,decode_content=True)
            if len(payload)>cap:
                raise ValueError("Publisher body read cap reached")
            proof |= dict(bytes=len(payload),sha256=sha256(payload).hexdigest())
            return payload,proof
        return None,proof


def inventory(content):
    root=ElementTree.fromstring(content)
    appendix, = [t for t in root.findall(".//table-wrap")
        if "List of released uncompressed SAR Level-0 products" in "".join(t.find("caption").itertext())]
    modes=Counter()
    satellites=Counter()
    keys=set()
    for row in appendix.findall(".//tbody/tr"):
        fields=["".join(x.itertext()).strip() for x in row.findall("td")]
        upid,sat,polar,clock,*_=fields
        assert re.fullmatch("[A-F0-9]{4}",upid) and re.fullmatch("S1[CD]",sat)
        assert re.fullmatch(r"\d{8}T\d{6}",clock) and re.fullmatch("(?:EW|IW|S[1-6])-D[HV]",polar)
        key=sat,clock,upid
        if key in keys:
            raise ValueError("Duplicated published row")
        keys.add(key)
        modes[polar.split("-")[0]]+=1
        satellites[sat]+=1
    return dict(publisher_table_rows=len(keys), mode_counts=modes, missions=satellites,
                first_day=min(k[1][:8] for k in keys), last_day=max(k[1][:8] for k in keys))


def run():
    contents,proof=fetch(XML,300000)
    catalogue=inventory(contents)
    official,notice=fetch(NOTICE,300000)
    text=official.decode("utf8",errors="replace")
    if "S1CD_Uncompressed" not in text or not re.search("valid S3 credentials",text,re.I):
        raise ValueError("CDSE publisher notice no longer describes the expected access")
    _,listing=fetch(S3,0,only_status=True,params={"list-type":"2","max-keys":1,
                                          "prefix":"Sentinel-1/SAR/S1CD_Uncompressed/"})
    if catalogue["publisher_table_rows"]!=65:
        raise ValueError("Entire table A1 was not parsed")
    return dict(mode_inventory=catalogue, publisher_xml=proof, official_notice=notice,
                anonymous_public_list=listing, official_requires_registered_S3_credentials=True,
                publication_only_has_metadata_in_scope=True, raw_waveform_bytes=0,
                formal_scoring_area_added_km2=0)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.out.open("xb") as f:
        f.write((json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))
