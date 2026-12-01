"""Extract the registered VH SLC pairs and replay the same low-floor network as the measured RD scans."""
import argparse
import io
import json
import re
import sys
import tarfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import tifffile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def extract():
    import zstandard
    from focused_ceiling.extract import Parts
    cohorts = read(ROOT/"later_acquisitions/admission.json")["cohorts"]
    owners = {}
    folders = {}
    for group in cohorts:
        day = group["date"]
        old = ROOT/"later_acquisitions"/day/"private"
        roster = read(old/"selection.json")
        folder = OUT/"private"/day
        folder.mkdir(exist_ok=True, parents=True)
        folders[day] = folder
        for key in roster["chart_ids"]:
            if key in owners or ET.parse(old/"native"/f"DB_OPENSAR_VD_{key}.xml").findtext("SARData/SARProduct") != group["product"]:
                raise ValueError("Ambiguous SLC crop registration")
            owners[key] = day
    cache = ROOT/"slc_local/range_cache/train/patches"
    files = sorted(cache.glob("*.bin"))
    if [int(f.stem) for f in files] != list(range(len(files))):
        raise ValueError("Missing public archive part")
    stream = Parts(files)
    seen = set()
    with zstandard.ZstdDecompressor().stream_reader(stream, closefd=False) as reader:
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                match = re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VH\.tiff?",Path(member.name).name,re.I)
                if not match or match[1] not in owners:
                    continue
                key = match[1]
                if not member.isfile() or member.size > 4_000_000 or key in seen:
                    raise ValueError("Invalid duplicate or oversized SLC pair")
                image = tifffile.imread(io.BytesIO(tar.extractfile(member).read()))
                if image.shape != (512,512) or not np.iscomplexobj(image) or not np.isfinite(image).all():
                    raise ValueError("Invalid focused measurement")
                np.save(folders[owners[key]]/(key+".npy"), np.abs(image).astype("float32"), allow_pickle=False)
                seen.add(key)
        while reader.read(1<<20):
            pass
    expected = read(ROOT/"focused_ceiling/intake.json")
    if seen != owners.keys() or stream.sha.hexdigest()!=expected["compressed_sha256"] or stream.size!=expected["compressed_source_bytes"]:
        raise ValueError("Public source identity or registered pairs changed")
    prepared = dict(matched_later_vh_crops=len(seen),archive_bytes=stream.size,archive_sha256=stream.sha.hexdigest())
    (OUT/"intake.json").write_text(json.dumps(prepared,indent=2)+"\n",encoding="utf8")


def run():
    import torch
    from later_acquisitions.project_and_scan import detector, save, scan
    cohorts = read(ROOT/"later_acquisitions/admission.json")["cohorts"]
    folders = {group["date"]: OUT/"private"/group["date"] for group in cohorts}
    torch.set_num_threads(2)
    model = detector()
    summary = {}
    calibration = "20200706"
    folders[calibration] = ROOT/"focused_ceiling/private"/calibration/"slc"
    (OUT/"private"/calibration).mkdir(exist_ok=True)
    for day, folder in folders.items():
        keys = (read(ROOT/"third_development_footprint/additional"/calibration/"private/selection.json")["chart_ids"]
                if day==calibration else read(ROOT/"later_acquisitions"/day/"private/selection.json")["chart_ids"])
        outputs = scan(model,folder,keys)
        save(OUT/"private"/day/"focused.json",outputs,True)
        summary[day] = dict(charts=len(keys),candidates=sum(len(r["scores"]) for r in outputs.values()))
        print(day,summary[day],flush=True)
    save(OUT/"scan.json",dict(days=summary,separate_calibration_charts=68))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("extract","scan"))
    {"extract":extract,"scan":run}[parser.parse_args().stage]()
