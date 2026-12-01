"""Acquire ordinary L1 measurement sources for the two historic teacher hold-outs only."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import re
import sys
from xml.etree import ElementTree as ET

import tifffile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"denmark_sar_teacher"))
from acquire import ranged,reply,write_atomic


def fetch_product(day,record):
    if record["used_in_single_model_fit"] or record["competition_fold"]!=77:
        raise ValueError("Not one of the teacher's internal hold-outs")
    product=record["product"]
    url=record["public_archive_prefix"]
    dest=HERE/"private"/day/"product.SAFE"
    dest.mkdir(parents=True,exist_ok=True)
    manifest=reply(url+"manifest.safe").content
    write_atomic(dest/"manifest.safe",manifest)
    tree=ET.fromstring(manifest)
    members=sorted({p.attrib["href"].removeprefix("./") for p in tree.iter() if "href" in p.attrib})
    if any(not p or ":" in p or "\\" in p or PurePosixPath(p).is_absolute() or ".." in PurePosixPath(p).parts for p in members):
        raise ValueError("Unexpected SAFE manifest member")
    def one(name):
        alias=re.sub(r"s1[ab]-iw-grd-(v[hv])-[0-9a-fTt-]+(?=\.)",r"iw-\1",name)
        path=dest/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if name.startswith("measurement/"):
            pol,=re.findall(r"-(vv|vh)-",name)
            return ranged(url+alias,path,expected=record["measurement_bytes"][pol])
        content=reply(url+alias).content
        write_atomic(path,content)
        return len(content)
    with ThreadPoolExecutor(3) as workers:
        sizes=list(workers.map(one,members))
    shapes={}
    for pol in ("vv","vh"):
        ann,=(dest/"annotation").glob(f"*-{pol}-*.xml")
        tif,=(dest/"measurement").glob(f"*-{pol}-*.tiff")
        doc=ET.parse(ann)
        dims=tuple(int(doc.findtext(".//"+key)) for key in ("numberOfLines","numberOfSamples"))
        with tifffile.TiffFile(tif) as data:
            pg=data.pages[0]
            if pg.shape!=dims or pg.dtype.name!="uint16" or doc.findtext(".//adsHeader/polarisation")!=pol.upper():
                raise ValueError("Measurement and annotation disagree")
        shapes[pol]=dims
    return dict(product=product,manifest_members=len(members),member_bytes=sum(sizes),dimensions=shapes,
                source="public AWS L1 GRD; terrain correction and dB conversion are separate")


if __name__=="__main__":
    cohort=json.loads((HERE/"audit.json").read_text(encoding="utf8"))["dates"]
    allowed=[k for k,v in cohort.items() if not v["used_in_single_model_fit"]]
    if allowed!=["20200719","20200724"]:
        raise ValueError("Holdout roster changed")
    report={}
    for day in allowed:
        report[day]=fetch_product(day,cohort[day])
        print(day,flush=True)
    (HERE/"measured_source.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
