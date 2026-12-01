"""Retrieve OSPAR official historical releases and factual metadata without publishing facility rows."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree as ET
import json
from bs4 import BeautifulSoup
import requests

INDEX="https://odims.ospar.org/en/submissions/ospar_offshore_installations_"
VERSIONS={"2017v1":"2017_01_001","2019v1":"2019_01_001","2019v2":"2019_01_002","2021v1":"2021_02_001"}


def main(cache,out):
    s=requests.Session()
    s.auth=lambda req:req
    items={}
    for name,slug in VERSIONS.items():
        url=INDEX+slug+"/"
        page=s.get(url,timeout=25);page.raise_for_status()
        soup=BeautifulSoup(page.content,"html.parser")
        links={a.get_text(" ",strip=True):urljoin(url,a["href"]) for a in soup.select("a[href]")}
        row=dict(source=url)
        for k,ext in [("Download Metadata","xml"),("Download Shapefile","zip"),("Download Other File","xlsx")]:
            src=links[k];p=cache/(name+"."+ext)
            if not p.exists():
                r=s.get(src,timeout=45);r.raise_for_status()
                assert 100<len(r.content)<15_000_000
                p.write_bytes(r.content)
            b=p.read_bytes()
            row[ext]=dict(source=src,bytes=len(b),sha256=sha256(b).hexdigest())
        xml=ET.parse(cache/(name+".xml"))
        def values(key):
            return [" ".join(" ".join(x.itertext()).split()) for x in xml.getroot().iter() if x.tag.rsplit("}",1)[-1]==key]
        row.update(metadata_date=values("dateStamp"),temporal_begin=values("beginPosition"),
                   temporal_end=values("endPosition"),ci_dates=values("CI_Date"))
        items[name]=row
    out.write_text(json.dumps(items,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.cache.mkdir(parents=True,exist_ok=True);main(args.cache,args.out)
