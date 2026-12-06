"""Verify the dated scene list and the public preprint-only deposit."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import md5
import json
from pathlib import Path
import re
import runpy

from bs4 import BeautifulSoup
import fitz


HERE = Path(__file__).resolve().parent
PRODUCER = "https://esamoun.github.io/dark-vessel-detection/map/"
Z = "https://zenodo.org/records/20492437"
EXPECTED_MD5 = "b76a67baab532b71b42a9cd160b9caa5"
PRODUCT = re.compile(r"S1[A-D]_IW_GRDH_1SDV_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[A-F0-9]{6}_[A-F0-9]{4}")


def run(cache):
    tools = runpy.run_path(str(HERE / "probe.py"))
    source = runpy.run_path(str(tools["SOURCE"]))
    raw_names = tuple(source["registry"](cache))
    raw_intervals = [(source["utc"](start), source["utc"](end))
                     for _, start, end in map(source["parse"], raw_names)]
    get = tools["get"]
    with ThreadPoolExecutor(2) as pool:
        archive = pool.submit(get, PRODUCER)
        manuscript = pool.submit(get, Z)
        html, archive_receipt = archive.result()
        deposit, deposit_receipt = manuscript.result()
    found = PRODUCT.findall(BeautifulSoup(html, "html.parser").get_text(" ", strip=True))
    names = sorted(set(found))
    pairs = [(source["utc"](start), source["utc"](end)) for _, start, end in map(source["parse"], names)]
    pad = timedelta(seconds=180)
    matches = sum(first <= y + pad and last >= x - pad for first, last in pairs for x, y in raw_intervals)
    if len(found) != 189 or len(names) != 49:
        raise ValueError("Kattegat map index version changed")
    links = {node["href"] for node in BeautifulSoup(deposit, "html.parser").find_all("a", href=True)
             if "/records/20492437/files/" in node["href"]}
    file_link, = links
    blob, pdf_receipt = get("https://zenodo.org" + file_link)
    if md5(blob, usedforsecurity=False).hexdigest() != EXPECTED_MD5:
        raise ValueError("Published preprint digest mismatch")
    with fitz.open(stream=blob, filetype="pdf") as doc:
        contents = " ".join(" ".join(p.get_text().split()) for p in doc)
        public_links = {link["uri"] for p in doc for link in p.get_links() if "uri" in link}
        pages = len(doc)
    scope = "Gulf of Mexico spanning May–August 2024" in contents
    automated = "without any manual annotation" in contents
    if not scope or not automated:
        raise ValueError("Unexpected Shaya article scope")
    return dict(kattegat=dict(scene_count=len(names), model_detections=len(found),
                             first_utc=tools["iso"](min(x for x, _ in pairs)),
                             last_utc=tools["iso"](max(y for _, y in pairs)),
                             any_raw_within_180_seconds=matches, receipt=archive_receipt,
                             public_scene_ids=names),
                shaya=dict(origin="Gulf of Mexico", acquisition_range="May–August 2024",
                           labels="automated type resolution", linked_deposit_files=len(links),
                           article_external_links=len(public_links), pdf_pages=pages,
                           metadata_receipt=deposit_receipt, public_manuscript_receipt=pdf_receipt,
                           expected_md5=EXPECTED_MD5), source_pixels_or_radar_bytes=0, formal_score=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(json.dumps({"kattegat_acquisitions": result["kattegat"]["scene_count"],
                      "kattegat_raw_links": result["kattegat"]["any_raw_within_180_seconds"],
                      "shaya_linked_files": result["shaya"]["linked_deposit_files"]}))


if __name__ == "__main__":
    main()