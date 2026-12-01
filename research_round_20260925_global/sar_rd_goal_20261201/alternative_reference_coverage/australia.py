"""Read only the public cadence documentation, report type, anonymous key and time."""
import argparse
from io import RawIOBase
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import fitz
import pandas as pd
import pyarrow.parquet as pq

from coverage import HERE,Path,PublicSession,json,write_atomic

BASE="https://www.operations.amsa.gov.au"
FILE=("https://data-uplift-public.s3.ap-southeast-2.amazonaws.com/stored/datauplift/amsa/dataset/"
      "year=2024/source=cts_srr_12_2024_pt.shp/0.parquet")


def minimum(session,folder,number):
    page=session.get(BASE+"/spatial/DataServices/Download",params={"contentItemId":number},timeout=30)
    page.raise_for_status()
    link=BeautifulSoup(page.content,"html.parser").select_one("a[href*=attachmentId]")
    cached=folder/f"metadata_{number}.pdf"
    if not cached.is_file():
        doc=session.get(urljoin(BASE,link["href"]),timeout=40);doc.raise_for_status()
        write_atomic(cached,doc.content)
    with fitz.open(cached) as pdf:
        text=" ".join(" ".join(p.get_text().split()) for p in pdf)
    minutes,=re.findall(r"interval between successive vessel position reports of (\d+) minutes",text,re.I)
    return int(minutes)


class HTTPFile(RawIOBase):
    def __init__(self,session):
        self.http=session
        r=self.http.get(FILE,params={"cadence_range":"tail"},headers={"Range":"bytes=-8"},timeout=30)
        assert r.status_code==206 and len(r.content)==8
        self.size=int(r.headers["Content-Range"].split("/")[-1])
        self.position=0
        self.transferred=8

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=[offset,self.position+offset,self.size+offset][whence]
        assert self.position>=0
        return self.position
    def read(self,count=-1):
        stop=self.size if count<0 else min(self.size,self.position+count)
        if stop<=self.position:return b""
        query=f"{self.position}-{stop-1}"
        r=self.http.get(FILE,params={"cadence_range":query},headers={"Range":"bytes="+query},timeout=60)
        assert r.status_code==206 and r.headers.get("Content-Range")==f"bytes {query}/{self.size}" and len(r.content)==stop-self.position
        self.position=stop
        self.transferred+=len(r.content)
        return r.content


def run(folder):
    with PublicSession() as s:
        stated={k:minimum(s,folder,n) for k,n in (("national",6009),("higher_density_subregions",6010))}
        f=HTTPFile(s)
        pqf=pq.ParquetFile(f)
        q=pqf.read(columns=["craftID","eventDate","type"]).to_pandas()
        types=q["type"].astype(str).str.lower().str.strip()
        keep=types.str.match(r"^(?:cargo(?: ship)?|passenger(?: ship)?|tanker|fishing|tug)(?:$| - )")
        numeric=pd.to_numeric(types,errors="coerce")
        keep|=numeric.between(60,89)|numeric.isin([30,52])
        if not keep.any():
            raise ValueError("Unrecognised type encoding: "+repr(sorted(types.unique())[:30]))
        civil=q.loc[keep,["craftID","eventDate"]].dropna().copy()
        civil["eventDate"]=pd.to_datetime(civil.eventDate,utc=True)
        civil=civil.sort_values(["craftID","eventDate"])
        diffs=civil.groupby("craftID").eventDate.diff().dt.total_seconds().dropna()
        assert len(diffs) and diffs.min()>=0
        out=dict(example_month="2024-12",official_minimum_minutes=stated,selected_columns=["craftID","eventDate","type"],
                 source_file_bytes=f.size,anonymous_range_read_bytes=f.transferred,all_monthly_rows=pqf.metadata.num_rows,
                 selected_civilian_rows=len(civil),selected_classes=["cargo","passenger","tanker","fishing","tug"],
                 selected_observed_type_labels=int(types[keep].nunique()),same_anonymous_key_adjacent_pairs=len(diffs),
                 timestamp_gap_min_s=float(diffs.min()),timestamp_gap_median_s=float(diffs.median()),
                 pairs_with_gap_at_most_60_s=int((diffs<=60).sum()),exact_duplicate_instants=int((diffs==0).sum()))
    write_atomic(HERE/"australia.json",(json.dumps(out,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,required=True)
    run(ap.parse_args().cache)
