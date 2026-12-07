"""Read 0C85 compact public packet headers and 24FB annotation only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EXISTING = PUBLIC / "horten_moss_exact_native_focus_access"
RAW = "S1D_IW_RAW__0SDV_20261206T165344_20261206T165416_005787_00B231_0C85"
SLC = "S1D_IW_SLC__1SDV_20261206T165321_20261206T165348_005787_00B231_24FB"
ROOT = "https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/12/06/IW/"
C = 299_792_458
F_REF = 37_534_722.24
SUPPRESSION = 320 / (8 * F_REF)
IW1_UTC = "2026-12-06T16:53:46.466957"
MPC = "https://sar-mpc.eu/api/v1/"


def header_parameters(data):
    value = lambda i, j: int.from_bytes(data[i:j], "big")
    if len(data) != 68 or data[12:16].hex() != "352ef853" or data[63] >> 4:
        raise ValueError("Unexpected science packet identifier")
    return dict(pri_count=value(33, 37), signal=data[63] >> 4, swath=data[64], rank=data[49] & 31,
                pri_ticks=value(50, 53), swst_ticks=value(53, 56), swl_ticks=value(56, 59),
                range_decimation=data[40], quadratures=value(65, 67))


def raw_run(archive):
    path = PUBLIC / "horten_moss_311802_native_transform" / "receipt.json"
    record = json.loads(path.read_bytes())["native_rd"]
    fixed = [("matched_iw1", (0, 1, 2)), ("overlapping_clock_wrong_swath_iw2_control", (0, 1))]
    all_data = {}
    a = archive(f"{ROOT}{RAW}.zip", cap=1000)
    for key, checks in fixed:
        back = record[key]
        cursor = int(back["content_range"].split()[1].split("-")[0])
        heads = []
        for _ in checks:
            data = a.get(cursor, 68)
            cursor += int.from_bytes(data[4:6], "big") + 7
            heads.append(header_parameters(data))
        distinct = {name: sorted({p[name] for p in heads}) for name in heads[0]}
        assert all(len(v) == 1 for k, v in distinct.items() if k != "pri_count")
        counters = distinct.pop("pri_count")
        assert counters == list(range(counters[0], counters[0] + len(checks)))
        fields = {k: v[0] for k, v in distinct.items()}
        all_data[key] = dict(fields=fields, verified_adjacent_headers=len(checks), pinned_numeric=back["fields"])
    return {"ranges": a.reads, "bytes": a.transferred, "url": a.url, "runs": all_data}


def slc_run(archive):
    a = archive(f"{ROOT}{SLC}.zip", cap=3_600_000)
    with ZipFile(a) as product:
        entries = product.namelist()
        entries = [n for n in entries if n.rsplit("/", 1)[0].endswith("/annotation") and n.endswith(".xml")]
        names = [n for n in entries if "-iw1-slc-vh-" in n or "-iw2-slc-vh-" in n]
        assert len(names) == 2
        docs = {n.split("/")[-1].split("-")[1]: (n, ET.fromstring(product.read(n))) for n in names}
        manifests = [n for n in product.namelist() if n.endswith("/manifest.safe")]
        assert len(manifests) == 1
        manifest = ET.fromstring(product.read(manifests[0]))
    inputs = [n.attrib for n in manifest.iter() if
              any("AUX_" in str(v) or "RAW__" in str(v) for v in n.attrib.values())]
    views = {}
    for swath, (name, tree) in docs.items():
        image = tree.find(".//imageInformation")
        product_info = tree.find(".//productInformation")
        assert image is not None and product_info is not None
        readout = {k: image.findtext(k) for k in ("slantRangeTime", "rangePixelSpacing", "numberOfSamples",
                                                "azimuthTimeInterval", "productFirstLineUtcTime")}
        readout["rangeSamplingRate"] = product_info.findtext("rangeSamplingRate")
        replicas = [{k: node.findtext(k) for k in ("timeDelay", "pgSource", "chirpSource")}
                    for node in tree.findall(".//replicaInformation/referenceReplica")]
        assert len(replicas) == 1
        bursts = [{k: node.findtext(k) for k in ("azimuthTime", "azimuthAnxTime", "sensingTime", "byteOffset")}
                  for node in tree.findall(".//swathTiming/burstList/burst")]
        timing = {k: next((node.findtext(k) for node in tree.iter() if node.find(k) is not None), None)
                  for k in ("pri", "rank")}
        # SWST in the annotation is an event list, not the scalar first-window value.
        for key in ("swst", "swl"):
            node = next(n.find(key) for n in tree.iter() if n.find(key) is not None)
            timing[key] = [{x.tag: x.text.strip() for x in element} if len(element) else
                           {element.tag: element.text.strip()} for element in node]
        gcps = {int(n.findtext("pixel")): float(n.findtext("slantRangeTime"))
                for n in tree.findall(".//geolocationGridPoint") if n.findtext("line") == "0"}
        views[swath] = dict(member=name, image=readout, bursts=bursts, instrument_timing=timing,
                            replica=replicas, tie_grid_line0=gcps)
    return {"ranges": a.reads, "bytes": a.transferred, "url": a.url, "manifest_inputs": inputs, "swaths": views}


def fetch(url, cap, parameters=None):
    with requests.get(url, params=parameters, stream=True, auth=lambda r: r,
                      timeout=(8, 25), headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(cap + 1)
        if len(data) > cap:
            raise ValueError("Exceeded metadata size bound")
    return data


def auxiliary(slc):
    selected = {entry["role"]: entry["name"].rsplit("/", 1)[-1].removesuffix(".SAFE")
                for entry in slc["manifest_inputs"] if entry["role"] in ("AUX_INS", "AUX_PP1", "AUX_CAL")}
    outputs = {}
    for key, product in selected.items():
        listing = fetch(MPC, 25_000, {"product_name": product, "format": "json"})
        row, = json.loads(listing)["results"]
        if row["product_name"] != product or row["size"] > 900_000:
            raise ValueError("Auxiliary tied to wrong time, instrument, or exceeds bound")
        body = fetch(row["remote_url"], row["size"])
        if len(body) != row["size"] or "md5:" + md5(body, usedforsecurity=False).hexdigest() != row["hash"]:
            raise ValueError("Exact operational auxiliary metadata failed byte check")
        with ZipFile(BytesIO(body)) as zipped:
            member, = [n for n in zipped.namelist() if f"/data/s1d-{key.lower().replace('_', '-')}.xml" in n.lower()]
            root = ET.fromstring(zipped.read(member))
        for node in root.iter():
            node.tag = node.tag.split("}")[-1]
        if key == "AUX_INS":
            params = {n.findtext("swath"): {k: float(n.findtext(k)) for k in ("swstBias", "azimuthTimeBias")}
                      for n in root.iter("internalCalibrationParams")
                      if n.findtext("swath") in ("IW1", "IW2") and n.findtext("polarisation") == "VH"}
            readout = {"params": params, "deltaTSuppr": float(root.findtext(".//deltaTSuppr")),
                       "deltaTXLatch": root.findtext(".//deltaTXLatch")}
        elif key == "AUX_PP1":
            readout = {"methods": sorted({x.text for x in root.iter("correctBistaticDelayMethod")}),
                       "flags": sorted({x.text for x in root.iter("correctBistaticDelayFlag")})}
        else:
            pattern, = [x.find("azimuthAntennaPattern") for x in root.findall(".//calibrationParams")
                        if x.findtext("swath") == "IW1" and x.findtext("polarisation") == "VH"]
            coeff = pattern.find("values")
            n = int(coeff.get("count"))
            assert len(coeff.text.split()) == n
            readout = {"iw1_vh_azimuth_gain_coefficients": n,
                       "iw1_vh_azimuth_degree_increment": float(pattern.findtext("azimuthAngleIncrement"))}
        outputs[key] = dict(product=row, sha256=sha256(body).hexdigest(), archive_bytes=len(body),
                            catalog_bytes=len(listing), readout=readout)
    assert len(outputs) == 3
    return outputs


def calculations(raw, slc, aux):
    results = {}
    for name, run in raw["runs"].items():
        f = run["fields"]
        source = run["pinned_numeric"]
        pri = f["pri_ticks"] / F_REF
        fs = source["native_sampling_hz"]
        assert abs(pri - source["native_PRI_seconds"]) < 1e-15
        swath = "iw1" if f["swath"] == 10 else "iw2"
        tau_header = (f["rank"] * f["pri_ticks"] + f["swst_ticks"]) / F_REF
        tau_sample0 = tau_header + SUPPRESSION
        origin = source["first_valid_control_sample_index"]
        n = source["reference_pulse_samples"]
        valid = source["decoded_iq_shape"][1] - n + 1
        reduced = {"header_delay_s": tau_header, "suppression_s": SUPPRESSION, "swst_s": f["swst_ticks"] / F_REF,
                   "pri_s": pri, "sample0_pdu_seconds": tau_sample0, "sample0_pdu_metres": tau_sample0 * C / 2,
                   "sample0_header_metres": tau_header * C / 2,
                   "slant_range_stride_m": C / (2 * fs), "suppression_native_samples": SUPPRESSION * fs,
                   "first_valid_control_lag": origin, "nominal_chirp_n": n,
                   "half_chirp_error_m": ((n - 1) / 2) * C / (2 * fs),
                   "valid_lag_span": [0, valid - 1],
                   "verified_512_slant_endpoints_m": [(tau_sample0 + j / fs) * C / 2
                                                      for j in (origin, origin + 511)]}
        grid = slc["swaths"][swath]
        tau_slc = float(grid["image"]["slantRangeTime"])
        ds_slc = float(grid["image"]["rangePixelSpacing"])
        replica, = grid["replica"]
        ins = aux["AUX_INS"]["readout"]
        assert abs(ins["deltaTSuppr"] - SUPPRESSION) < 1e-17
        assert int(grid["instrument_timing"]["rank"]) == f["rank"]
        assert abs(float(grid["instrument_timing"]["pri"]) - pri) < 1e-15
        bias = ins["params"][swath.upper()]["swstBias"]
        correction = ins["deltaTSuppr"] - float(replica["timeDelay"]) - bias
        production_delay = tau_header + correction
        slc_index = lambda lag, first: (first + lag / fs - tau_slc) / (2 * ds_slc / C)
        deltas = [abs(tau_slc + 2 * pixel * ds_slc / C - delay) for pixel, delay in grid["tie_grid_line0"].items()]
        reduced.update(slc_zero_delay_s=tau_slc, slc_slant_range_stride_m=ds_slc, slc_zero_m=tau_slc * C / 2,
                       slc_zero_in_raw_pdu_samples=(tau_slc - tau_sample0) * fs,
                       swst_bias_s=bias, net_ipf_processing_delay_s=correction,
                       net_ipf_processing_shift_m=correction * C / 2,
                       nominal_raw0_on_production_range_m=production_delay*C/2,
                       corresponding_512_slc_columns_pdu=[slc_index(j, tau_sample0) for j in (origin, origin+511)],
                       corresponding_512_slc_columns_ipf=[slc_index(j, production_delay) for j in (origin, origin+511)],
                       max_line0_tiepoint_delay_error_s=max(deltas, default=None))
        results[name] = reduced
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = runpy.run_path(str(EXISTING / "native.py"))["Archive"]
    with ThreadPoolExecutor(2) as work:
        raw_future, slc_future = work.submit(raw_run, archive), work.submit(slc_run, archive)
        raw = raw_future.result()
        print("Raw header bytes:", raw["bytes"], [r["fields"] for r in raw["runs"].values()], flush=True)
        slc = slc_future.result()
        print("SLC annotation bytes:", slc["bytes"], [r["image"] for r in slc["swaths"].values()], flush=True)
    aux = auxiliary(slc)
    record = dict(raw=raw, slc=slc, auxiliary=aux, calculation=calculations(raw, slc, aux),
                  raw_science_bytes=0, focused_science_bytes=0)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(record, out, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
