"""Acquire civilian Sentinel-1 orbit, echo sampling headers, and matching GRD annotations."""
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private"
PRIVATE.mkdir(exist_ok=True)
BUCKET = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
HUB = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
       "s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr/")


def read(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def keys(prefix, folders):
    query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    if folders:
        query["delimiter"] = "/"
    r = ET.fromstring(read(BUCKET + "?" + urlencode(query)))
    assert r.findtext("{*}IsTruncated") == "false"
    query_path = "{*}CommonPrefixes/{*}Prefix" if folders else "{*}Contents/{*}Key"
    return [n.text for n in r.findall(query_path)]


def get_grd():
    stamp = "GRD/2024/4/3/IW/DV/S1A_IW_GRDH_1SDV_20240403T052"
    products = [k for k in keys(stamp, True) if "_053265_0674B9_" in k and k.split("_")[4][-6:] in
                {"052413", "052438", "052503"}]
    assert len(products) == 3, products
    for path in products:
        annotations = keys(path+"annotation/", False)
        target, = [k for k in annotations if k.endswith("/annotation/iw-vh.xml")]
        data = read(BUCKET+target)
        xml = ET.fromstring(data)
        assert xml.findtext("adsHeader/productType") == "GRD"
        (PRIVATE/(path.rstrip("/").split("/")[-1]+".xml")).write_bytes(data)
        if "052413_" in path:
            (PRIVATE/"grd_manifest.xml").write_bytes(read(BUCKET+path+"manifest.safe"))


def get_aux():
    model = "S1A_AUX_INS_V20190228T092500_G20211103T111906"
    url = "https://sar-mpc.eu/api/v1/?" + urlencode({"product_name":model, "format":"json"})
    hit, = json.loads(read(url))["results"]
    assert hit["product_name"] == model
    body = read(hit["remote_url"])
    assert len(body) == hit["size"] and hit["hash"] == "md5:"+hashlib.md5(body).hexdigest()
    with ZipFile(BytesIO(body)) as z:
        member, = [n for n in z.namelist() if "/data/" in n and n.endswith(".xml")]
        (PRIVATE/"aux_ins.xml").write_bytes(z.read(member))


def get_precise_orbit():
    base="https://s1-orbits.s3.us-west-2.amazonaws.com/"
    prefix="AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_202404"
    root=ET.fromstring(read(base+"?"+urlencode({"list-type":2,"prefix":prefix})))
    assert root.findtext("{*}IsTruncated")=="false"
    key,=[n.text for n in root.findall("{*}Contents/{*}Key")
          if n.text.endswith("_V20240402T225942_20240404T005942.EOF")]
    (PRIVATE/Path(key).name).write_bytes(read(base+key))


def get_orbit():
    rows = json.loads(read(HUB + "zarr.json"))["attributes"]["ephemeris"]
    keep = ("time_stamp", "x", "y", "z", "vx", "vy", "vz")
    save(PRIVATE/"ephemeris.json", [{k: r[k] for k in keep} for r in rows])


def get_headers():
    keys = ("coarse_time", "fine_time", "pri", "rank", "swst", "swl", "range_decimation",
            "tx_pulse_length", "samples_per_line", "swath_number")
    for burst in (0, 1):
        rows = json.loads(read(HUB + "burst_" + str(burst) + "/zarr.json"))["attributes"]["metadata"]
        save(PRIVATE/("packet_" + str(burst) + ".json"), [{k: r[k] for k in keys} for r in rows])


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(fn) for fn in (get_grd, get_orbit, get_headers, get_aux, get_precise_orbit)]
        for f in futures:
            f.result()
