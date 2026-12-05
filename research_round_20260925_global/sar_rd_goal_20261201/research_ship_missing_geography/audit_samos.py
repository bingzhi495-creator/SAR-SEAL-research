"""Independently check bounded SAMOS date files for the R2R missing-boundary candidates."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import quote
from xml.etree import ElementTree

import requests

from audit_missing import read, registry
from audit_positions import check

CATALOGUE = "https://tds.coaps.fsu.edu/thredds/catalog/samos/data/"
QC_LEVELS = ("research", "intermediate")
LIMIT = 450_000
OFFICIAL_SHORT_NAMES = {"3206": "Palmer", "3250": "Thompson", "33RR": "Revelle"}


@lru_cache(maxsize=40)
def callsign(name, ices):
    query_name = OFFICIAL_SHORT_NAMES.get(ices, name)
    rows, receipt = read("vessel/?vessel_shortname=" + quote(query_name, safe=""), allow_null=True)
    if rows is None:
        return None, receipt
    matches = {row["call_sign"].strip().upper() for row in rows
               if row.get("call_sign") and (row.get("ices_code") == ices and ices is not None
                                            or row["name"].casefold() == name.casefold())}
    allowed = sorted(s for s in matches if re.fullmatch("[A-Z0-9]{2,8}", s))
    return (allowed[0] if len(allowed) == 1 else None), receipt


@lru_cache(maxsize=60)
def files(qc, station, year):
    path = f"{qc}/{station}/{year}/catalog.xml"
    for attempt in range(2):
        try:
            with requests.get(CATALOGUE + path, auth=lambda request: request, timeout=(7, 16), stream=True,
                              headers={"Accept-Encoding": "identity"}) as response:
                body = response.raw.read(LIMIT + 1, decode_content=True)
                status = response.status_code
            break
        except requests.RequestException:
            if attempt == 1:
                raise
    receipt = {"path": path, "status": status, "bytes": len(body), "sha256": sha256(body).hexdigest()}
    if status == 404:
        return (), receipt
    if status != 200 or len(body) > LIMIT:
        raise ValueError(f"Invalid or oversized FSU catalog response for {path}")
    names = {item.get("name") for item in ElementTree.fromstring(body).iter()
             if item.get("urlPath") and item.get("name", "").endswith(".nc")}
    return tuple(sorted(names)), receipt


def candidate(row, geometry):
    receipt = {k: row[k] for k in ("cruise", "date", "product")}
    try:
        station, vessel_receipt = callsign(row["vessel"], row["ices_code"])
        receipt["r2r_vessel_receipt"] = vessel_receipt
        if station is None:
            return receipt | {"status": "vessel_callsign_unverified"}
        date = row["date"].replace("-", "")
        file_prefix = f"{station}_{date}v"
        catalogue_receipts = []
        for quality in QC_LEVELS:
            catalog, meta = files(quality, station, date[:4])
            catalogue_receipts.append(meta)
            found = [f for f in catalog if f.startswith(file_prefix)]
            if not found:
                continue
            ending = row["product"].removesuffix(".SAFE").split("_")[-1]
            observations = [check((ending, f"{quality}/{station}/{date[:4]}/{f}"), geometry) for f in found]
            return receipt | {"status": "daily_positions_read", "quality": quality,
                              "catalogues": catalogue_receipts, "files": observations}
        return receipt | {"status": "selected_date_file_unlisted", "catalogues": catalogue_receipts}
    except (requests.RequestException, ValueError, ElementTree.ParseError) as error:
        return receipt | {"status": type(error).__name__}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("navigation_result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    products = registry(args.catalogue_cache)
    pairs = json.loads(args.navigation_result.read_bytes())["missing_bound_pairs"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        outcome = list(executor.map(lambda row: candidate(row, products), pairs))
    args.output.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
