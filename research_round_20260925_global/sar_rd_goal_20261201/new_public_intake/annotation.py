"""Check anonymously advertised annotation resources for the two burst controls."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
import sys

import requests

from catalog import HERE, save
sys.path.insert(0, str(HERE.parent))
from acquire_positive import PublicSession

PARENT = "S1A_IW_SLC__1SDV_20240403T052412_20240403T052439_053265_0674B9_CD0B.SAFE"
CDSE_ID = "48cdd1ba-2822-44e0-834f-ef1902f7e87d"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1"


def check_xml(url):
    with PublicSession() as session:
        with session.get(url, timeout=30, stream=True, allow_redirects=False) as r:
            out = dict(url=url, status=r.status_code, redirect_host=urlsplit(r.headers.get("Location","")).hostname)
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                out["root_name"] = root.tag
                out["bursts"] = len(root.findall(".//burstList/burst"))
                out["first_valid_sample_tags"] = len(root.findall(".//firstValidSample"))
            return out


def main():
    with PublicSession() as session:
        cpath = f"/Products({CDSE_ID})/Nodes({PARENT})/Nodes(annotation)/Nodes"
        listing = session.get(CDSE+cpath, timeout=30)
        listing.raise_for_status()
        nodes = [v["Name"] for v in listing.json()["result"]]
        urls = []
        for cmr_id, beam in [("G2918415921-ASF","iw2"),("G2918416009-ASF","iw3")]:
            response = session.get("https://cmr.earthdata.nasa.gov/search/concepts/"+cmr_id+".umm_json", timeout=30)
            response.raise_for_status()
            urls += [x["URL"] for x in response.json()["RelatedUrls"] if x["URL"].endswith(".xml")]
            member, = [name for name in nodes if name.startswith("s1a-"+beam+"-slc-vh-") and name.endswith(".xml")]
            path = cpath+"("+member+")/$value"
            urls += [f"https://{service}.dataspace.copernicus.eu/odata/v1"+path for service in ("download","zipper")]
        with ThreadPoolExecutor(max_workers=3) as pool:
            tests = list(pool.map(check_xml,urls))
        s3 = session.get("https://sentinel1-slc.s3.amazonaws.com/",params={"list-type":"2","delimiter":"/","max-keys":100},timeout=30)
        s3.raise_for_status()
        tr = ET.fromstring(s3.content)
        aws_years = [v.text for v in tr.findall("{*}CommonPrefixes/{*}Prefix")]
        terra = "https://stac.terrabyte.lrz.de/public/api/collections/sentinel-1-slc/items/"+PARENT.removesuffix(".SAFE")
        try:
            with session.get(terra,timeout=10,stream=True,allow_redirects=False) as r:
                terra_status = r.status_code
        except requests.RequestException as e:
            terra_status = type(e).__name__
    save(HERE/"annotation_status.json",dict(parent=PARENT,public_cdse_nodes=listing.status_code,
         members_for_iw2_iw3_vh_listed=True,advertised_file_tests=tests,
         aws_germany_s3_root_prefixes=aws_years,aws_germany_root_truncated=tr.findtext("{*}IsTruncated"),
         terrabyte_item_response=terra_status))


if __name__ == "__main__":
    main()
