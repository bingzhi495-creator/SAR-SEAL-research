"""Check authoritative anonymous Level-1 annotation links for the first matched SLC parent."""
import json
from urllib import error
from urllib.parse import urlencode, urlparse
from urllib.request import build_opener, HTTPRedirectHandler, Request
import xml.etree.ElementTree as ET

from baseline import LOCAL, OUT, fetch, save
from catalog import CMR


class FirstResponse(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def probe(url):
    opener = build_opener(FirstResponse())
    try:
        with opener.open(Request(url), timeout=45) as reply:
            body = reply.read(6_000_000)
            return reply.status, body, None
    except error.HTTPError as exc:
        return exc.code, b"", urlparse(exc.headers.get("Location", "")).hostname


def main():
    matched = json.loads((LOCAL / "matched_bursts.geojson").read_text())["features"][0]["properties"]
    parent = matched["parent"].removesuffix(".SAFE")
    item = fetch("https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-slc/items/"+parent)
    candidate = item["assets"]["schema-product-iw2-vh"]["alternate"]["https"]["href"]
    assert "/Nodes(annotation)/Nodes(s1a-iw2-slc-vh-" in candidate
    status, body, host = probe(candidate)
    slc_tags = []
    if status == 200:
        root = ET.fromstring(body)
        slc_tags = sorted({e.tag.split("}")[-1] for e in root.iter()} &
                          {"azimuthTimeInterval", "burstList", "firstValidSample", "fmRateList", "sensingTime"})
        if "firstValidSample" in slc_tags:
            (LOCAL/"iw2_annotation.xml").write_bytes(body)
    query = dict(collection_concept_id="C1214470496-ASF", temporal="2024-04-03T05:24:12Z,2024-04-03T05:24:39Z", page_size=100)
    records = [r for r in fetch(CMR+"?"+urlencode(query))["feed"]["entry"] if parent in r["title"]]
    iso = []
    for rec in records:
        cmr_iso = "https://cmr.earthdata.nasa.gov/search/concepts/" + rec["id"] + ".iso19115"
        for link in [{"href": cmr_iso}] + rec.get("links", []):
            url = link.get("href", "")
            if url.startswith("https://") and (url.endswith(".xml") or url.endswith(".iso19115")):
                s, data, redirect = probe(url)
                names = set()
                if s == 200:
                    try:
                        names = {e.tag.split("}")[-1] for e in ET.fromstring(data).iter()}
                    except ET.ParseError:
                        pass
                iso.append(dict(uri_host=urlparse(url).hostname,status=s,redirect_host=redirect,
                                xml_has_first_valid_sample="firstValidSample" in names,
                                xml_has_burst_list="burstList" in names))
    save(OUT/"annotation_access.json",dict(parent=parent,
         cdse_iw2_slc_annotation=dict(http_status=status,redirect_host=host,found_fields=slc_tags),
         asf_slc_iso_catalog_matches=len(records),asf_iso_metadata_checks=iso))


if __name__=="__main__":
    main()
