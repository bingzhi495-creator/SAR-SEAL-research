"""Match three anonymous thesis scene grids against bounded official Umbra CPHD metadata."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import quote
from xml.etree import ElementTree as ET

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_history_rd"))
from sample import C, PublicFile, metadata, pvp_array

BUCKET = "https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog"
THESIS = "https://kth.diva-portal.org/smash/get/diva2%3A2065875/FULLTEXT01.pdf"
CODE = "https://github.com/TovaJahnke/focusing_SAR/blob/94bb792bfab5d2bf6ef7508c22395762da08f8e0/focusing/main_focus.py"
PORTS = {"A": "Port of Long Beach", "B": "Port of Singapore", "C": "Port of Rotterdam"}
FRACTIONS = (100, 80, 50, 20)
TABLE = {
    "A": [[15843, 34131], [15368, 27777], [14810, 18291], [14435, 8873]],
    "B": [[21076, 37946], [19482, 31749], [16980, 22517], [14349, 13373]],
    "C": [[17363, 33707], [16619, 27096], [15648, 17640], [14847, 8243]],
}
CAP = 78000
JAN9_TASK = "19be299e-45be-4afb-ba08-56b44d39f210"
JAN9_VERSION = "2025-01-09-18-05-27_UMBRA-07"


class MetadataFile(PublicFile):
    def __init__(self, url):
        super().__init__(url)
        self.session.trust_env = False

    def part(self, start, count):
        if self.total_read + count > CAP:
            raise ValueError("Per-product public metadata cap exceeded")
        return super().part(start, count)


def listing(letter):
    prefix = "sar-data/tasks/" + PORTS[letter]
    params = {"list-type": "2", "prefix": prefix, "max-keys": 1000}
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(BUCKET, params=params, stream=True, timeout=(6, 10)) as response:
            response.raise_for_status()
            body = response.raw.read(160001, decode_content=True)
    if len(body) > 160000:
        raise ValueError("Port listing exceeded the public byte cap")
    xml = ET.fromstring(body)
    for node in xml.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    if xml.findtext("IsTruncated") != "false":
        raise ValueError("Port listing is incomplete")
    rows = [(n.findtext("Key"), int(n.findtext("Size"))) for n in xml.findall("Contents")]
    keys = [key for key, size in rows if key.lower().endswith(".cphd") and size > 0]
    return letter, keys, {"prefix": prefix, "bytes": len(body), "objects": len(rows),
                          "sha256": sha256(body).hexdigest(), "actual_cphd_objects": len(keys)}


def number(xml, name):
    return float(xml.findtext(name))


def grid_sizes(elements, srp_llh, span):
    lat, lon = np.deg2rad(srp_llh)
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    direction = np.array([r["SRPPos"] - .5 * (r["TxPos"] + r["RcvPos"]) for r in elements])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    components = direction @ np.c_[east, north]
    k = np.concatenate([components * np.array([r[field] for r in elements])[:, None] * (4*np.pi/C)
                        for field in ("FX1", "FX2")])
    # Centering subtracts a common vector and cancels from peak-to-peak span.
    return np.ceil(np.array(span) * np.ptp(k, axis=0) / (2*np.pi)).astype(int).tolist()


def inspect_scene(letter, key):
    url = BUCKET + "/" + quote(key)
    f = MetadataFile(url)
    try:
        h = f.part(0,4096)
        m = metadata(f)
        _, xml, blocks, _, fmt = m
        channel, = xml.findall("Data/Channel")
        n = int(channel.findtext("NumVectors"))
        grid = xml.find("SceneCoordinates/ImageGrid")
        span = [number(grid, "IAXExtent/LineSpacing") * number(grid, "IAXExtent/NumLines"),
                number(grid, "IAYExtent/SampleSpacing") * number(grid, "IAYExtent/NumSamples")]
        srp = xml.find("SceneCoordinates/IARP/LLH")
        llh = [number(srp, v) for v in ("Lat", "Lon")]
        endpoints = {
            "truncate": [(n*frac)//100-1 for frac in FRACTIONS],
            "nearest": [round(n*frac/100)-1 for frac in FRACTIONS],
        }
        selected = sorted(set(sum(endpoints.values(), []) + np.linspace(0, n-1, 13, dtype=int).tolist()))
        vectors = {}
        stride = int(xml.findtext("Data/NumBytesPVP"))
        for i in selected:
            if blocks["PVP"][0] + (i+1)*stride > blocks["SIGNAL"][0]:
                raise ValueError("PVP read would leave public ancillary block")
            _, pvp = pvp_array(f, m, i, 1)
            vectors[i] = {k: v[0] for k, v in pvp.items()}
        answers = {mode: [grid_sizes([v for i, v in vectors.items() if i <= end], llh, span) for end in ends]
                   for mode, ends in endpoints.items()}
        mismatch = {mode: (np.array(grid)-np.array(TABLE[letter])).tolist() for mode, grid in answers.items()}
        result = dict(url=url, object_size=f.size, etag=f.etag, header_4k_sha256=sha256(h).hexdigest(),
                      exact_ancillary_bytes=f.total_read, raw_signal_bytes=0, fx_format=fmt,
                      vector_count=n, frequency_samples=int(channel.findtext("NumSamples")),
                      native_collection_start=xml.findtext("Global/Timeline/CollectionStart"),
                      image_grid_extent_m=span, sampled_pvp_indices=selected,
                      recomputed_grid=answers, signed_cells_difference_from_appendix_a1=mismatch)
        if letter == "A" and JAN9_TASK in key:
            canonical = f"{BUCKET}/sar-data/task-data/{JAN9_TASK}/{JAN9_VERSION}/{JAN9_VERSION}_CPHD.cphd"
            other = MetadataFile(canonical)
            try:
                head = other.part(0,4096)
                result["previously_admitted_canonical_object"] = dict(
                    url=canonical, object_size=other.size, etag=other.etag, actual_bytes=len(head),
                    header_4k_sha256=sha256(head).hexdigest(),
                    same_task_uuid=JAN9_TASK, byte_identical_object=other.size==f.size and head==h and other.etag==f.etag)
            finally:
                other.close()
    finally:
        f.close()
    return result


def main():
    with ThreadPoolExecutor(max_workers=8) as pool:
        inventory = list(pool.map(listing, PORTS))
        jobs = {letter: [pool.submit(inspect_scene, letter, key) for key in files]
                for letter, files, _ in inventory}
        scans = {letter: [j.result() for j in candidates] for letter, candidates in jobs.items()}
    winners = {}
    for letter, candidates in scans.items():
        match, = [v for v in candidates if np.max(np.abs(v["signed_cells_difference_from_appendix_a1"]["nearest"])) == 0]
        winners[letter] = match["url"]
    receipt = {"thesis": THESIS, "pfa_geometry_source": CODE, "fractions_percent": FRACTIONS,
               "screen": {letter: rec for letter, _, rec in inventory}, "appendix_a1": TABLE,
               "candidates": scans, "unique_nearest_fraction_grid_match": winners,
               "reference_box_coordinates_found_in_public_figures_or_source": False,
               "actual_raw_signal_bytes": 0, "scenes_d_and_e_identification": None}
    (HERE / "match.json").write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for letter,url in winners.items():
        print(letter,url)


if __name__ == "__main__":
    main()
