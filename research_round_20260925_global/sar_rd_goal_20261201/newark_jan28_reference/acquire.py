"""Admit the next January Newark port acquisition before spatial association."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote
from xml.etree import ElementTree as ET
import json
import sys

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
PRIVATE = D / HERE.name / "private"
sys.path.insert(0, str(HERE.parent / "newark_january_reference"))
import intake

DATE = "2025-01-28"
AIS = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{DATE}.csv.zst"


def radar():
    PRIVATE.mkdir(exist_ok=True, parents=True)
    prior_listing = intake.PRIVATE / "commercial_catalog.xml"
    raw, _ = intake.admit.get(intake.admit.UM+"?list-type=2&prefix="+quote(intake.PREFIX,safe=""),prior_listing)
    root = ET.fromstring(raw)
    keys = {r.findtext("{*}Key") for r in root.findall("{*}Contents")}
    assert root.findtext("{*}IsTruncated") == "false"
    january = sorted(k for k in keys if k.split("/")[-1].startswith("2025-01-") and k.endswith("_CPHD.cphd"))
    choices = [k for k in january if k.rsplit("/",1)[-1][:10] > "2025-01-23"]
    base = min(choices,key=lambda x:x.rsplit("/",1)[-1]).removesuffix("_CPHD.cphd")
    assert DATE in base and all(base+s in keys for s in ("_SICD.nitf","_GEC.tif",".stac.v2.json"))
    url = intake.admit.UM+quote(base)
    stac = json.loads(intake.admit.get(url+".stac.v2.json",PRIVATE/"stac.json")[0])
    with patch.object(intake.catalogue,"CACHE",PRIVATE):
        result = intake.catalogue.pair(url,stac)
    result.pop("geometry_check",None)
    result.update(copyright="Umbra, CC BY 4.0",license="https://registry.opendata.aws/umbra-open-data/",
                  time_ordered_january_options=len(january),compared_to="2025-01-23")
    (HERE/"radar.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


def reference():
    meta=json.loads((HERE/"radar.json").read_bytes())
    with patch.object(intake,"PRIVATE",PRIVATE),patch.object(intake,"HERE",HERE),patch.object(intake,"URL",AIS):
        intake.references(meta)


if __name__ == "__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("stage",choices=["radar","reference"])
    if args.parse_args().stage == "radar":
        radar()
    else:
        reference()

