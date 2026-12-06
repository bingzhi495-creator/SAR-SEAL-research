"""Compare public instrument auxiliary data versions for Sentinel-1A 5996."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests

HERE = Path(__file__).resolve().parent
MPC = "https://sar-mpc.eu/api/v1/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
GRD = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/"
NAMES = (
    "S1A_IW_GRDH_1SDV_20250724T045959_20250724T050024_060221_077BCD_6B29",
    "S1A_IW_GRDH_1SDV_20250724T050024_20250724T050049_060221_077BCD_2A91",
)
PRODUCTION = "S1A_AUX_INS_V20231201T000000_G20250116T092837"
REISSUES = {
    "2023-12-01": "S1A_AUX_INS_V20231201T000000_G20251015T084505",
    "2025-06-01": "S1A_AUX_INS_V20250601T000000_G20251015T084917",
}
COMMON = ("deltaTGuard1", "deltaTSuppr", "deltaTXLatch", "radarFrequency")


def local_name(name):
    return name.rsplit("}", 1)[-1]


def read_manifest_bindings(body):
    keys = {"AUX_INS", "AUX_CAL", "Level-0 Product"}
    bindings = {}
    for element in ET.fromstring(body).iter():
        if local_name(element.tag) != "resource" or element.get("role") not in keys:
            continue
        role = element.get("role")
        value = element.attrib["name"].rsplit("/", 1)[-1].removesuffix(".SAFE")
        if role in bindings and value != bindings[role]:
            raise ValueError(f"Ambiguous manifest reference for {role}")
        bindings[role] = value
    if set(bindings) != keys:
        raise ValueError("Manifest reference is incomplete")
    return bindings


def leaf_values(root):
    def descend(element, path):
        text = (element.text or "").strip()
        attributes = tuple(sorted((local_name(k), v) for k, v in element.attrib.items()))
        if text or attributes or not len(element):
            yield path, (text, attributes)
        counter = {}
        for child in element:
            tag = local_name(child.tag)
            index = counter.get(tag, 0)
            counter[tag] = index + 1
            yield from descend(child, f"{path}/{tag}[{index}]")

    return dict(descend(root, local_name(root.tag)))


def fetch(url, cap, params=None, expected_size=None):
    headers = {"Accept-Encoding": "identity"}
    if expected_size is not None:
        headers["Range"] = f"bytes=0-{expected_size - 1}"
    last = None
    for _ in range(3):
        try:
            with requests.Session() as session:
                session.auth = lambda response: response
                response = session.get(url, params=params, headers=headers, timeout=(6, 18),
                                       stream=True, allow_redirects=True)
                with response:
                    if expected_size is None:
                        response.raise_for_status()
                    elif response.status_code != 206 or response.headers.get("Content-Range") != (
                        f"bytes 0-{expected_size - 1}/{expected_size}"
                    ):
                        raise OSError("The official archive did not return its exact byte range")
                    body = response.raw.read(cap + 1)
                    if len(body) > cap or (expected_size is not None and len(body) != expected_size):
                        raise ValueError("Source exceeded or failed the registered byte bound")
                    return body, dict(bytes=len(body), http=response.status_code,
                                      sha256=sha256(body).hexdigest(), url=url,
                                      content_range=response.headers.get("Content-Range"))
        except (requests.RequestException, OSError) as exc:
            last = exc
    raise OSError(f"Could not read authoritative source {url}") from last


def catalogue(url, params, key):
    body, receipt = fetch(url, 25_000, params=params)
    record = json.loads(body)
    entries = record[key]
    if record.get("next") or record.get("@odata.nextLink"):
        raise ValueError("The catalogue query requires additional pages")
    if record.get("count", len(entries)) != len(entries):
        raise ValueError("The catalogue result count disagrees with the listed objects")
    return entries, receipt


def manifest(name):
    body, receipt = fetch(f"{GRD}{name}/manifest.safe", 70_000)
    return dict(bindings=read_manifest_bindings(body), source=receipt)


def member(row):
    expected = row["size"]
    if not 100_000 <= expected <= 650_000:
        raise ValueError("Archive size outside the registered bounds")
    url = f"https://sar-mpc.eu/download/{row['uuid']}/"
    if row["remote_url"] != url:
        raise ValueError("Unexpected publication URL in the MPC catalogue")
    body, receipt = fetch(url, expected, expected_size=expected)
    if "md5:" + md5(body).hexdigest() != row["hash"]:
        raise ValueError("Archive MD5 does not match the published metadata")
    with ZipFile(BytesIO(body)) as archive:
        item = archive.getinfo(row["product_name"] + ".SAFE/data/s1a-aux-ins.xml")
        if item.file_size > 3_000_000:
            raise ValueError("Unexpected extracted instrument XML size")
        xml = archive.read(item)
    root = ET.fromstring(xml)
    for element in root.iter():
        element.tag = local_name(element.tag)
    readouts = {}
    swaths = {}
    for node in root.findall(".//swathParams"):
        name = node.findtext("swath")
        if name is None or name in swaths:
            raise ValueError("Unexpected instrument sub-swath layout")
        swaths[name] = node
        rate = node.findtext("radarParams/azimuthSteeringRate")
        if rate is not None:
            readouts[name] = float(rate)
    if "IW3" not in readouts:
        raise ValueError("Missing IW3 steering parameters")
    common = {tag: [float(value.text) for value in root.findall(f".//{tag}")] for tag in COMMON}
    return root, swaths, dict(source=receipt, archive_md5=row["hash"],
                               product_name=row["product_name"], xml_bytes=len(xml),
                               xml_sha256=sha256(xml).hexdigest(), steering_deg_s=readouts,
                               common_instrument_values=common)


def compare(a, b):
    one, two = leaf_values(a), leaf_values(b)
    both = one.keys() & two.keys()
    different = sorted(k for k in both if one[k] != two[k])
    return dict(a_values=len(one), b_values=len(two), shared=len(both),
                distinct_shared=len(different), paths_only_in_a=len(one.keys() - two.keys()),
                paths_only_in_b=len(two.keys() - one.keys()), differing_paths_first_30=different[:30])


def run():
    mpc = {"product_type": "AUX_INS"}
    old_generation = mpc | {"creation_date__gte": "2025-01-16T09:28:36",
                            "creation_date__lt": "2025-01-16T09:28:38"}
    other = {"$filter": f"startswith(Name,'{PRODUCTION}')", "$top": 2,
             "$select": "Name,Id,ContentLength,Online"}
    with ThreadPoolExecutor(max_workers=7) as pool:
        manifests = {name[-4:]: pool.submit(manifest, name) for name in NAMES}
        precise = pool.submit(catalogue, MPC, {"product_name": PRODUCTION}, "results")
        gen = pool.submit(catalogue, MPC, old_generation, "results")
        cdse = pool.submit(catalogue, CDSE, other, "value")
        editions = {date: pool.submit(catalogue, MPC, mpc | {
            "validity_start__gte": date + "T00:00:00", "validity_start__lt": date[:8] + "02T00:00:00",
        }, "results") for date in REISSUES}
        bound = {name: job.result() for name, job in manifests.items()}
        hits = [precise.result(), gen.result(), cdse.result()]
        editions = {date: job.result() for date, job in editions.items()}
    if any(m["bindings"]["AUX_INS"] != PRODUCTION for m in bound.values()):
        raise ValueError("Exact production AUX_INS changed in a source manifest")
    if any(x for x, _ in hits):
        raise ValueError("A public exact production file now needs individual inspection")
    for date, (rows, _) in editions.items():
        if [row["product_name"] for row in rows] != [REISSUES[date]]:
            raise ValueError(f"Unexpected public editions on {date}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(member, [entries[0][0] for entries in editions.values()])
    aroot, aswath, ap = a
    broot, bswath, bp = b
    if set(aswath) != set(bswath):
        raise ValueError("The editions contain different swaths")
    return dict(
        manifest_bindings=bound, production_name=PRODUCTION, production_archive_read=False,
        exact_edition_queries={label: {"count": len(x), "source": receipt}
                               for label, (x, receipt) in zip(("mpc_name", "mpc_generation", "cdse_name"), hits)},
        reissue_catalogues={key: {"count": len(rows), "source": rec} for key, (rows, rec) in editions.items()},
        reissue_archives={"2023-12-01": ap, "2025-06-01": bp},
        xml=compare(aroot, broot),
        sub_swaths={key: compare(aswath[key], bswath[key]) for key in sorted(aswath)},
        nominal_iw3_rate_delta_deg_s=ap["steering_deg_s"]["IW3"] - bp["steering_deg_s"]["IW3"],
        absolute_beam_calibrated=False, formal_confirmation_scored=False, protocol_sha256=sha256(
            (HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = HERE / "result.json"
    if path.exists() != args.verify:
        parser.error("Check whether first-run results already exist")
    result = run()
    body = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if body != path.read_bytes():
            raise ValueError("Independent public reread differs from the first result")
        data = {"fresh_read_and_byte_exact": sha256(body).hexdigest(), "formal_confirmation_scored": False}
        (HERE / "verification.json").write_bytes((json.dumps(data, indent=2) + "\n").encode("utf8"))
    else:
        path.write_bytes(body)
    print(result["nominal_iw3_rate_delta_deg_s"], result["xml"]["distinct_shared"], flush=True)


if __name__ == "__main__":
    main()
