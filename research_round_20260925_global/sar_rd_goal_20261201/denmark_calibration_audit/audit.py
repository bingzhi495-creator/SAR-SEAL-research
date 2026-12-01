"""Audit the archived physical calibration and two independent delay choices on fixed real echo rows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree as ET
import json
import hashlib
import sys

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from acquire_positive import PublicSession

PRIVATE = ROOT/"range_grid_validation/private"
RAW = "S1A_IW_RAW__0SDV_20240403T052434_20240403T052507_053265_0674B9_C1E0"
PUBLIC = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
ZARR = "s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1"
LIGHT = 299792458.0
REV = "192ded687391b536180af29d59c07ace9cb0344f"


def verify_source():
    files = {
        "l0_to_range_compressed/l0_to_range_compressed/utilities/match.py":"fb416945f5838178e7642a230e4b23d75b8cdb11",
        "l0_to_range_compressed/l0_to_range_compressed/scripts/range_compressed.py":"62c6eabe451935e2fb81fe40c193055930d636d9",
        "L0_preparation/main/L0Reader-main/L0Reader/read_sentinel_raw_burstmode.py":"ec757e2b24a24a6d821794d94d3923168cc3f38f",
        "L0_preparation/scripts/range_compression.m":"b347357ae53d243067ec7218c52c4fd4e60d039e",
    }
    base = "https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/"+REV+"/backend/dataset_generation_scripts/"
    with PublicSession() as s:
        for path, sha in files.items():
            r = s.get(base+path,timeout=30)
            r.raise_for_status()
            b = r.content
            assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest() == sha
    return dict(commit=REV,verified_git_blobs=files)


def access():
    def listing(path):
        with PublicSession() as s:
            r = s.get(PUBLIC + path, params={"recursive":"false","limit":100}, timeout=45)
            r.raise_for_status()
            if "next" in r.links:
                raise ValueError("Incomplete object listing")
            return sorted(Path(o["path"]).name for o in r.json())

    groups = listing(ZARR)
    assert set(groups) == {"zarr.json"} | {f"burst_{i}" for i in range(36)}
    with ThreadPoolExecutor(6) as pool:
        objects = list(pool.map(listing,[ZARR+f"/burst_{i}" for i in range(36)]))
    assert all(names == ["echo","rfi","zarr.json"] for names in objects)
    with PublicSession() as s:
        def query(expr):
            r = s.get(CDSE+"/Products",params={"$filter":expr,"$count":"true","$select":"Id,Name","$top":5},timeout=45)
            r.raise_for_status()
            return r.json()
        standard, = query("Name eq '"+RAW+".SAFE'")["value"]
        calibration = query("contains(Name,'RAW__0C') and ContentDate/Start gt 2024-04-03T00:00:00Z and ContentDate/Start lt 2024-04-04T00:00:00Z")
        base = f"/Products({standard['Id']})/Nodes({standard['Name']})/Nodes"
        node = s.get(CDSE+base, timeout=45)
        node.raise_for_status()
        target, = [x for x in node.json()["result"] if "-vh-" in x["Name"] and x["Name"].endswith(".dat") and not x["Name"].endswith(("-annot.dat","-index.dat"))]
        cmr = s.get("https://cmr.earthdata.nasa.gov/search/concepts/G2918375228-ASF.umm_json",timeout=30)
        cmr.raise_for_status()
        asf, = [u["URL"] for u in cmr.json()["RelatedUrls"] if u["Type"] == "GET DATA"]
        urls = [asf, "https://download.dataspace.copernicus.eu/odata/v1"+base+"("+target["Name"]+")/$value"]
        statuses = []
        for url in urls:
            for _ in range(3):
                with s.get(url,headers={"Range":"bytes=0-0"},allow_redirects=False,stream=True,timeout=30) as test:
                    dest = urljoin(url,test.headers["location"]) if "location" in test.headers else ""
                    host = urlsplit(dest).hostname
                    statuses.append(dict(host=urlsplit(url).hostname,status=test.status_code,redirect_host=host))
                    if not dest or host != "sentinel1.asf.alaska.edu":
                        break
                    url = dest
    return dict(published_echo_groups=36,root_children=len(groups),all_group_names_equal=objects[0],
                source_vh_measurement_bytes=target["ContentLength"],source_raw_test=statuses,
                cdse_distinct_raw_calibration_class_records_on_date=calibration["@odata.count"])


def references():
    manifest = ET.parse(PRIVATE/"grd_manifest.xml")
    models = [n.attrib["name"].split("/")[-1] for n in manifest.iter() if n.attrib.get("role") == "AUX_INS"]
    assert models == ["S1A_AUX_INS_V20190228T092500_G20211103T111906.SAFE"]
    parent_files = sorted(PRIVATE.glob("S1A_IW_GRDH*0674B9*.xml"))
    assert len(parent_files) == 3
    summaries = []
    sample_delays = []
    for parent in parent_files:
        tree = ET.parse(parent)
        by_swath = {}
        for record in tree.findall(".//replicaInformation"):
            swath = record.findtext("swath")
            ref = record.find("referenceReplica")
            assert ref.findtext("pgSource") == "Extracted" and ref.findtext("chirpSource") == "Nominal"
            measured = []
            for sample in record.findall("replicaList/replica"):
                assert all(sample.findtext(flag) == "true" for flag in
                           ("reconstructedReplicaValidFlag","relativePgProductValidFlag","absolutePgProductValidFlag"))
                measured.append(float(sample.findtext("internalTimeDelay"))*1e9)
            sample_delays.extend(measured)
            by_swath[swath] = dict(sequence_records=len(measured),reference_ns=float(ref.findtext("timeDelay"))*1e9,
                                   sequence_range_ns=[min(measured),max(measured)])
        assert set(by_swath) == {"IW1","IW2","IW3"}
        summaries.append(dict(product=parent.stem,by_swath=by_swath))
    ins = ET.parse(PRIVATE/"aux_ins.xml")
    nominal = {s.findtext("swath"):float(s.findtext("timeDelay"))*1e9 for s in ins.iter("internalCalibrationParams")
               if s.findtext("swath") in ("IW1","IW2","IW3") and s.findtext("polarisation") == "VH"}
    return dict(official_parent_products=summaries,manifest_aux_ins=models[0],
                all_sequence_records=len(sample_delays),unique_sequence_values=len(set(sample_delays)),
                measured_sequence_range_ns=[min(sample_delays),max(sample_delays)],
                aux_ins_vh_model_delay_ns_by_swath=nominal)


def compare(lag_s, model_s):
    # Three rows chosen by fractional pulse index without any spatial or vessel input.
    path = ROOT/"new_public_intake/private"
    arr = np.load(path/"iw3_burst1_echo.npy",mmap_mode="r")
    rows = [0,len(arr)//2,len(arr)-1]
    x = arr[rows].astype(np.complex128)
    packet = json.loads((path/"echo"/(ZARR+"_burst_1_zarr.json")).read_text())["attributes"]["metadata"][0]
    assert packet["range_decimation"] == 9
    fs = 4*37.53472224e6*5/16
    width = int(round(packet["tx_pulse_length"]*fs))
    f = packet["tx_pulse_start_freq"] + packet["tx_ramp_rate"]*packet["tx_pulse_length"]/2
    def profile(delay):
        t = (np.arange(width)-width/2)/fs - delay
        chirp = np.exp(2j*np.pi*(f*t + packet["tx_ramp_rate"]*t*t/2))/width
        return fftconvolve(x,chirp[None,::-1].conj(),mode="valid",axes=1)[:,:-1]
    delayed = profile(lag_s)
    def metrics(base_s):
        base = np.abs(profile(base_s)).ravel()
        current = np.abs(delayed).ravel()
        ns = (lag_s-base_s)*1e9
        return dict(difference_ns=ns,nominal_slant_offset_m=ns*1e-9*LIGHT/2,
                    difference_in_raw_image_samples=(lag_s-base_s)*fs,
                    amplitude_correlation_fixed_indices=float(np.corrcoef(base,current)[0,1]),
                    relative_amplitude_difference=float(np.linalg.norm(current-base)/np.linalg.norm(current)))
    return dict(rows=rows,image_sampling_rate_hz=fs,valid_output_width=delayed.shape[1],
                ipf_extracted_vs_zero=metrics(0),ipf_extracted_vs_aux_model=metrics(model_s),
                opensar_cal_lag_s=None,opensar_ipf_error_bound_s=None)


def main():
    reads = access()
    records = references()
    # This first GRD slice contains the complete measured IW3 burst at 05:24:35-36.
    first = records["official_parent_products"][0]
    assert "T052413_" in first["product"]
    lag_s = first["by_swath"]["IW3"]["reference_ns"]*1e-9
    model_s = records["aux_ins_vh_model_delay_ns_by_swath"]["IW3"]*1e-9
    result = dict(author_implementation=verify_source(),public_archive=reads,canonical_calibration=records,
                  conditioned_real_echo=compare(lag_s,model_s))
    (HERE/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
