"""Inventory Dec 31 Barcelona SAFE delivery objects from anonymous node metadata."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from requests import Session


HERE = Path(__file__).resolve().parent
NAME = "S1A_IW_RAW__0SDV_20241231T060134_20241231T060206_057232_070A23_7391.SAFE"
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
MANUAL = "https://documentation.dataspace.copernicus.eu/APIs/OData.html"


def inventory():
    with Session() as opened:
        opened.trust_env = False
        response = opened.get(CATALOGUE, params={
            "$filter": f"Name eq '{NAME}'", "$select": "Id,Name,ContentLength,S3Path,Online",
        }, timeout=(5, 12))
        response.raise_for_status()
        product, = response.json()["value"]
        selected = {n: product[n] for n in ("Id", "Name", "ContentLength", "S3Path", "Online")}
        assert selected["Name"] == NAME and selected["Online"]
        asset = f"https://download.dataspace.copernicus.eu/odata/v1/Products({selected['Id']})"
        node_list = asset + "/Nodes"

        def nodes(url):
            target = urlsplit(url)
            if target.scheme != "https" or target.netloc != "download.dataspace.copernicus.eu":
                raise ValueError("Expected only official CDSE node metadata")
            if not target.path.endswith("/Nodes"):
                raise ValueError("Expected an inventory endpoint")
            reply = opened.get(url, headers={"Accept": "application/json"}, timeout=(5, 12),
                               allow_redirects=False)
            reply.raise_for_status()
            return reply.json()["result"], reply.status_code

        (parent,), parent_http = nodes(node_list)
        assert parent["Name"] == NAME
        files, list_http = nodes(parent["Nodes"]["uri"])
        names = sorted([{k: x[k] for k in ("Name", "ContentLength", "ChildrenNumber")} for x in files],
                       key=lambda x: x["Name"])
        radar = [x for x in names if x["Name"].endswith(".dat") and
                 not x["Name"].endswith(("-annot.dat", "-index.dat"))]
        assert len(radar) == 2
        with opened.get(asset + "/$value", headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                        timeout=(5, 12), stream=True, allow_redirects=False) as gated:
            delivery_probe = {"http": gated.status_code, "body_bytes_read": 0,
                              "declared_content_range": gated.headers.get("Content-Range")}
        return {
            "product": selected, "node_list": node_list, "files": names,
            "http_status": {"catalogue": response.status_code, "root": parent_http, "child": list_http},
            "sum_two_measured_data_asset_bytes": sum(x["ContentLength"] for x in radar),
            "documentation": MANUAL, "scope": "Anonymous JSON inventory and one headers-only delivery probe",
            "whole_product_delivery_probe": delivery_probe,
            "waveform_requests": 0, "waveform_bytes_read": 0, "formal_confirmation_scored": False,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    output = HERE / "raw_nodes.json"
    result = json.dumps(inventory(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.verify:
        assert result.encode("utf-8") == output.read_bytes()
    else:
        with output.open("xb") as staged:
            staged.write(result.encode("utf-8"))
    print(output.name)
