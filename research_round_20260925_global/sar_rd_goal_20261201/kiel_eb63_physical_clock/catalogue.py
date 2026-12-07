"""Measure Copernicus and ASF catalogue clocks of the same public Kiel contribution."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import requests

CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
ASF = "https://cmr.earthdata.nasa.gov/search/concepts/"
QUERY = {"$filter": "BurstId eq 92683 and SwathIdentifier eq 'IW1' and ContentDate/Start ge "
                    "2026-07-02T17:00:00Z and ContentDate/Start lt 2026-07-02T17:00:55Z",
         "$top": 12}
PARENT = "S1C_IW_SLC__1SDV_20260702T170010_20260702T170037_008367_0108E3_4641.SAFE"
ITEMS = {"VV": "G4245207702-ASF", "VH": "G4245207704-ASF"}
EXPOSURE_LABEL = datetime.fromisoformat("2026-07-02T17:00:22+00:00")


def get_json(url, query=None):
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, params=query, timeout=(7,18), stream=True) as response:
            response.raise_for_status()
            body = response.raw.read(35_001, decode_content=True)
            if len(body)>35_000:
                raise ValueError("Public catalogue metadata exceeded 35 KB")
            return json.loads(body), {"source": response.request.url,
                                     "response_sha256": sha256(body).hexdigest(),
                                     "metadata_bytes": len(body), "status": response.status_code}


def classify(bounds):
    a,b = [datetime.fromisoformat(t.replace("Z","+00:00")) for t in bounds]
    return {"utc": list(bounds), "span_s": (b-a).total_seconds(),
            "inside_for_exact_burn_in": a <= EXPOSURE_LABEL <= b,
            "required_exposure_minus_label_s": [(t-EXPOSURE_LABEL).total_seconds() for t in (a,b)]}


def asf_item(pol):
    data,receipt = get_json(ASF+ITEMS[pol]+".umm_json")
    attrs = {x["Name"]:x["Values"][0] for x in data["AdditionalAttributes"]}
    if (attrs["BURST_ID_FULL"], attrs["POLARIZATION"]) != ("044_092683_IW1", pol):
        raise ValueError("Incorrect physical IW1 identity in ASF registry")
    if not any(PARENT.removesuffix(".SAFE") + "/IW1/" + pol + "/" in i["URL"] for i in data["RelatedUrls"]):
        raise ValueError("Incorrect focused SAFE parent in ASF registry")
    t = data["TemporalExtent"]["RangeDateTime"]
    return {"transport": receipt, "id": ITEMS[pol],
            "range": classify((t["BeginningDateTime"], t["EndingDateTime"])),
            "focused_first_zero_doppler_utc": attrs["AZIMUTH_TIME"]+"Z"}


def run():
    with ThreadPoolExecutor(3) as pool:
        stage = pool.submit(get_json, CDSE, QUERY)
        other = dict(zip(ITEMS,pool.map(asf_item,ITEMS),strict=True))
        cat,receipt = stage.result()
    cdse = {}
    for row in cat["value"]:
        pol = row["PolarisationChannels"]
        if row["ParentProductName"] != PARENT or row["BurstId"]!=92683 or pol not in ITEMS or pol in cdse:
            raise ValueError("Unexpected physical match in CDSE list")
        cdse[pol] = {"range": classify((row["ContentDate"]["Start"],row["ContentDate"]["End"])),
                     "focused_first_zero_doppler_utc": row["AzimuthTime"]}
    if set(cdse) != set(ITEMS) or any(cdse[p]["focused_first_zero_doppler_utc"]!=other[p]["focused_first_zero_doppler_utc"] for p in ITEMS):
        raise ValueError("Expected two matching channels and the same first focused zero-Doppler timestamp")
    return {"focused_safe":PARENT,"candidate_burn_in_utc":EXPOSURE_LABEL.isoformat(),"asf":other,
            "cdse_source":receipt,"cdse":cdse,"formal_independent_water_km2":0}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    summary = run()
    with a.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
