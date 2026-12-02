"""Verify official focused scene and instrument references before reading signal windows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import sys

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT", "D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
P = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
PRIVATE = DATA / HERE.name / "private"
sys.path[:0] = [str(P / "october_focus_reference"), str(HERE.parent / "adriatic_reference_intake")]
from metadata_binding import verified_xml


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def scene(info):
    folder = PRIVATE / info["grd"]
    base = info["measurement_url"].split("/measurement/")[0] + "/"
    doc, ann = verified_xml(base + "annotation/iw-vh.xml", folder / "annotation_vh.xml", "product")
    man, manrec = verified_xml(base + "manifest.safe", folder / "manifest.safe", "XFDU")
    text = (folder / "manifest.safe").read_text(encoding="utf8")
    header = doc.find(".//adsHeader")
    assert [header.findtext(k) for k in ("missionId", "polarisation", "absoluteOrbitNumber")] == ["S1A", "VH", "45317"]
    assert int(header.findtext("missionDataTakeId")) == int("056AF5", 16)
    aux = set(re.findall(r"S1A_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}", text))
    assert len(aux) == 1
    down = {}
    for v in doc.findall(".//downlinkInformation"):
        sub = v.findtext("swath")
        if sub in down:
            raise ValueError("Repeated sub-swath downlink")
        down[sub] = dict(pri_s=float(v.findtext("downlinkValues/pri")),
                         rank=int(v.findtext("downlinkValues/rank")),
                         fast_hz=float(v.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation")))
    return dict(product=info["grd"], start=header.findtext("startTime"), end=header.findtext("stopTime"),
                manifest=manrec, annotation=ann, aux_instrument=next(iter(aux)), sub_swath_downlink=down,
                geographic_tie_points=len(doc.findall(".//geolocationGridPoint")), measurement=info["measurement_url"])


if __name__ == "__main__":
    files = json.loads((HERE.parent / "adriatic_reference_intake/native.json").read_text())["focused_VH_measurements"]
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(scene, files))
    assert len(records) == 3 and len({r["aux_instrument"] for r in records}) == 1
    save("metadata.json", records)
