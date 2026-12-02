"""Qualify a date-selected civilian port acquisition with bounded public asset reads."""
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET
import json
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / HERE.name
sys.path[:0] = [str(HERE.parent/"public_phase_catalogue_followup"), str(HERE.parent/"public_xband_phase_history")]
import catalogue
import admit

PREFIX = "sar-data/tasks/Port of Long Beach, California, United States/"


def qualify(prefix=PREFIX, subdir=""):
    data = DATA / subdir
    data.mkdir(parents=True, exist_ok=True)
    catalogue.CACHE = data
    # The reused reader caches its bounded measurement samples in a fixed subfolder.
    uri = admit.UM + "?list-type=2&prefix=" + quote(prefix, safe="")
    raw, _ = admit.get(uri, data/"port.xml")
    listing = ET.fromstring(raw)
    assert listing.findtext("{*}IsTruncated") == "false"
    files = {f.findtext("{*}Key") for f in listing.findall("{*}Contents")}
    choices = sorted((name for name in files if name.endswith("_CPHD.cphd") and name.rsplit("/",1)[-1].startswith("2025-01-")),
                     key=lambda n:n.rsplit("/",1)[-1])
    base = choices[0].removesuffix("_CPHD.cphd")
    required = [".stac.v2.json", "_SICD.nitf", "_GEC.tif"]
    assert all(base+e in files for e in required)
    url = admit.UM+quote(base)
    stac = json.loads(admit.get(url+required[0],data/"item.json")[0])
    result = catalogue.pair(url,stac)
    result["assets_in_civil_port_prefix"] = len(files)
    result["january_2025_cphd_choices"] = len(choices)
    result["source"] = "https://registry.opendata.aws/umbra-open-data/"
    result["public_original_license"] = "CC BY 4.0"
    result.pop("geometry_check", None)
    (HERE/("radar_supplement.json" if subdir else "radar.json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    qualify()
    qualify("sar-data/tasks/Port of Savannah, Georgia, United States/", "savannah")

