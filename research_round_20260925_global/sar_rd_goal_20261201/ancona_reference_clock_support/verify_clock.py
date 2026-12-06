"""Audit public registry and reception-clock limits at the frozen Ancona reference."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import runpy
import sys

from bs4 import BeautifulSoup
import requests
from shapely.geometry import Point
from shapely.ops import nearest_points

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "ancona_e642_terrestrial_ais"
sys.path.insert(0, str(PREVIOUS))
import probe

ITU = "https://mmsapp.itu.int/mmsapp/shipstation/list"
BTYPE = "Search.MaritimeMobileServiceIdentity"
KPLER = "https://services.exactearth.com/gws/wfs"
GFW = "https://api-doc.globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/key-concepts/"
PUBLIC_POSITIVE_CONTROL = 310627000
OUT = "results.json"
PORT = Point(13.5063, 43.5864)
RADIUS_KM = 45 * 1.852
CLOCK_OFFSETS = (-10, -5, -1, 0, 1, 5, 10)
CIVIL_FAMILIES = ("fishing", "cargo", "tanker", "passenger", "container", "dredger", "tug", "pleasure", "yacht")


def read(session, url, *, limit=600_000, params=None, data=None):
    options = {"data": data} if data is not None else {"params": params}
    method = session.post if data is not None else session.get
    with method(url, stream=True, timeout=(8, 18), **options) as response:
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit:
            raise ValueError("Registry response exceeds the declared bound")
        return response.status_code, body


def registry(session, mmsi):
    code, page = read(session, ITU)
    blank = {"list_status": code, "search_status": None, "matching_public_rows": 0, "detail_status": None,
             "explicit_civilian_family": None, "has_registration_history_at_acquisition": False}
    if code != 200:
        return blank
    soup = BeautifulSoup(page, "html.parser")
    form = soup.select_one(f'form:has(input[name="{BTYPE}"])')
    payload = {field["name"]: field.get("value", "") for field in form.select("input[name]")}
    payload.update({BTYPE: str(mmsi), "viewCommand": "Search"})
    code, page = read(session, ITU, data=payload)
    blank["search_status"] = code
    if code != 200:
        return blank
    found = []
    soup = BeautifulSoup(page, "html.parser")
    for row in soup.select("table tbody tr"):
        cells = row.select("td")
        if len(cells) < 5 or not any(cell.get_text(strip=True) == str(mmsi) for cell in cells):
            continue
        found.append(cells[0].select_one('button[type="submit"][name="onview"][value]'))
    blank["matching_public_rows"] = len(found)
    if len(found) != 1 or found[0] is None:
        return blank
    payload.pop("viewCommand")
    payload[found[0]["name"]] = found[0]["value"]
    code, page = read(session, ITU, data=payload)
    blank["detail_status"] = code
    if code != 200:
        return blank
    soup = BeautifulSoup(page, "html.parser")
    for text in soup.find_all(string=lambda text: text and "classification" in text.lower()):
        desc = text.lower().strip(": ")
        if desc not in {"general classification", "primary individual classification", "secondary individual classification"}:
            continue
        next_tag = text.parent.find_next_sibling()
        if next_tag is None:
            next_tag = text.parent.parent.find_next_sibling()
        if next_tag is None:
            continue
        next_text = " ".join(next_tag.stripped_strings).lower()
        for family in CIVIL_FAMILIES:
            if family in next_text:
                blank["explicit_civilian_family"] = family
                break
    return blank


def distance(a, b):
    dlat, dlon = map(radians, (b[1] - a[1], b[0] - a[0]))
    q = sin(dlat / 2) ** 2 + cos(radians(a[1])) * cos(radians(b[1])) * sin(dlon / 2) ** 2
    return 2 * 6_371_008.8 * asin(min(1.0, sqrt(q)))


def station_scope(data):
    reader = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
    scenes = reader["registry"](data / "independent_pass_inventory/catalog_cache")
    closest = []
    for name, footprint in scenes.items():
        foot = nearest_points(PORT, footprint)[1]
        closest.append((distance((PORT.x, PORT.y), (foot.x, foot.y)) / 1_000, name))
    inside = sorted(k for v, k in closest if v <= RADIUS_KM)
    return {
        "products_scanned": len(closest),
        "published_nominal_radius_nmi": 45,
        "distance_metric": "spherical great-circle distance from station proxy to nearest point on longitude-latitude catalogue polygon",
        "inside": inside,
        "nearest_other_parent_km": round(min(v for v, k in closest if k != probe.PRODUCT), 3),
    }


def choose(data, rows):
    _, groups = probe.geo(data)
    name, = [g for g in groups if "_202720_IW1_" in g]
    start, end, geom = groups[name]
    position = [row for row in rows if row[4] in probe.POSITION_TYPES and 200_000_000 <= row[1] < 800_000_000]
    eligible = [(max(start - row[0], row[0] - end, 0), row) for row in position
                if start - 30 <= row[0] <= end + 30 and geom.covers(Point(row[3], row[2]))]
    selected = sorted(eligible, key=lambda item: item[0])
    if len(selected) != 2 or sum(v <= 5 for v, _ in selected) != 1:
        raise ValueError("Near-record set disagrees with first audit")
    return name, start, end, selected, position


def bracket_summary(candidate, all_rows, center):
    source = sorted([r for r in all_rows if r[1] == candidate[1]])
    before = max((r for r in source if r[0] <= center), default=None)
    after = min((r for r in source if r[0] >= center), default=None)
    separation = lambda row: round(abs(center - row[0]), 3) if row is not None else None
    estimate = None if before is None or after is None or after[0] <= before[0] else distance(
        (before[3], before[2]), (after[3], after[2])) / (after[0] - before[0])
    return {
        "nearest_before_seconds_from_midpoint": separation(before),
        "nearest_after_seconds_from_midpoint": separation(after),
        "bracket_apparent_displacement_m_per_s": None if estimate is None else round(estimate, 3),
        "bracket_endpoint_displacement_m": None if estimate is None else round(estimate * (after[0] - before[0]), 2),
        "signed_clock_brackets_at_0_offset": {
            str(limit): bool(before is not None and after is not None
                             and center - before[0] <= limit and after[0] - center <= limit)
            for limit in (30, 60, 180)
        }
    }


def external_access(session):
    kpler, _ = read(session, KPLER, limit=100_000, params={"request": "GetCapabilities", "service": "WFS"})
    gfw, body = read(session, GFW, limit=600_000)
    return {"historical_kpler_public_capabilities_http": kpler,
            "gfw_public_documentation_http": gfw,
            "gfw_presence_temporal_reduction_documented": b"one position per hour per vessel" in body}


def run(data):
    old = json.loads((PREVIOUS / "result.json").read_bytes())
    archive, _ = probe.fetch_member()
    if sha256(archive).hexdigest() != old["archive_7z_sha256"]:
        raise ValueError("Ancona public annual archive changed")
    rows, counts, _ = probe.selected_rows(archive, probe.MID("2022-10-06T00:00:00Z"),
                                          probe.MID("2022-10-07T00:00:00Z"))
    if len(rows) != old["day_all_message_count"]:
        raise ValueError("Ancona day totals disagree with the published audit")
    name, start, end, selected, position = choose(data, rows)
    offset, representative = selected[0]
    center = (start + end) / 2
    with requests.Session() as session:
        session.auth = lambda req: req
        session.headers.update({"Accept": "text/html, application/xml;q=0.9,*/*;q=0.8"})
        try:
            external = external_access(session)
        except requests.RequestException:
            external = {"public_interface_transport_failed": True}
        identity = registry(session, representative[1])
        control = registry(session, PUBLIC_POSITIVE_CONTROL)
        if control["matching_public_rows"] != 1 or control["detail_status"] != 200:
            raise ValueError("Maritime registry failed its known civil public control")
    brackets = bracket_summary(representative, position, center)
    result = {
        "burst": name,
        "reference_policy": "nearest observation within the two enclosing positions",
        "nominated_station_report_polarity": "before" if representative[0] < start else "after",
        "nominated_report_seconds_to_burst_edge": round(offset, 3),
        "conditional_records_before_or_after_burst": {
            str(o): {"exact": sum(start <= row[0] + o <= end for _, row in selected),
                     "inside_plus_minus_5": sum(start - 5 <= row[0] + o <= end + 5 for _, row in selected)}
            for o in CLOCK_OFFSETS},
        "archive_sha256": sha256(archive).hexdigest(),
        "archive_day_rows": len(rows),
        "archive_year_rows": sum(counts.values()),
        "within_station_bracket": brackets,
        "public_static_identity": identity,
        "public_registry_positive_control": {"matching_public_rows": control["matching_public_rows"],
                                              "detail_status": control["detail_status"]},
        "independent_secondary_position_sources": external,
        "potential_station_expansion": station_scope(data),
        "independent_secondary_position_count": 0,
        "engineering_scored": False,
    }
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = run(args.data)
    result = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    output = HERE / OUT
    if not args.verify:
        with output.open("xb") as destination:
            destination.write(result)
    else:
        if output.read_bytes() != result:
            raise ValueError("Independent bounded rerun changed the scientific summary")
        (HERE / "verification.json").write_text(json.dumps({"byte_exact": True,
            "sha256": sha256(result).hexdigest()}, indent=2) + "\n", encoding="utf-8")
    print(result.decode())


if __name__ == "__main__":
    main()
