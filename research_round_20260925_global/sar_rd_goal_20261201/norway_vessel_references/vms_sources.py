"""Resolve only official historical VMS downloads; fetch the two small single-year public archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from urllib.parse import urljoin
from zipfile import ZipFile

import requests
from bs4 import BeautifulSoup

BASE="https://www.fiskeridir.no/statistikk-tall-og-analyse/data-og-statistikk-om-yrkesfiske/apne-data-posisjonsrapportering-vms"
DOC=BASE+"/dokumentasjon-fiskerisporing"
LICENSE="https://www.fiskeridir.no/statistikk-tall-og-analyse/lisens-for-bruk-av-fiskeridirektoratets-data"


def links():
    r=requests.get(BASE,timeout=30)
    r.raise_for_status()
    found={}
    for a in BeautifulSoup(r.content,"html.parser").find_all("a",href=True):
        match=re.search(r"Posisjonsrapportering\s*\(VMS\)\s*[-–]\s*(2019|2021|2024)",a.get_text(" ",strip=True))
        if match:found[int(match[1])]=urljoin(r.url,a["href"])
    assert set(found)=={2019,2021,2024}
    return found


def small(year,url,cache):
    path=cache/f"{year}.zip"
    if not path.exists():
        tmp=path.with_suffix(".part")
        session=requests.Session();session.trust_env=False
        with session.get(url,stream=True,timeout=(20,90)) as r:
            r.raise_for_status()
            with tmp.open("wb") as fp:
                for part in r.iter_content(1024*1024):
                    fp.write(part)
                    if fp.tell()>80*1024*1024:raise ValueError("Unexpected archive size")
        with ZipFile(tmp) as z:
            assert z.testzip() is None
        tmp.replace(path)
    with ZipFile(path) as z:
        print(year,path.stat().st_size,[(v.filename,v.compress_size,v.file_size) for v in z.infolist()],flush=True)


def run(data):
    cache=data/"norway_vessel_references"
    cache.mkdir(parents=True,exist_ok=True)
    source=links()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda y:small(y,source[y],cache),(2019,2021)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
