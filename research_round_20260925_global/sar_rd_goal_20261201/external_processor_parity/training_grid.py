"""Count the complete pulse rows and physical range spacing of early supervised OpenSAR patches."""
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FOLDERS = ("rolling_origin/private/new_power_vh", "power_rd_dual/private/packs_vh_train",
           "third_development_signal/private/packs", "third_development_signal/additional/20200514/private/packs")


@lru_cache()
def sampling(scene, swath):
    root = ET.parse(ROOT / "engineering_local/safe_annotations" / scene / (swath+".xml"))
    return tuple(float(root.findtext(".//"+tag)) for tag in ("samplingFrequencyAfterDecimation","rangeSamplingRate"))


def run():
    rows = json.loads((ROOT/"rolling_origin/private/train_records.json").read_text(encoding="utf8"))
    assert len(rows)==328 and len({r["scene"] for r in rows})==5
    counts = defaultdict(list)
    rates = defaultdict(set)
    for row in rows:
        scene = row["scene"]
        if scene.split("_")[5][:8] >= "20200701":
            raise ValueError("Only the five early supervised scenes are accepted")
        annotation = ET.parse(ROOT / ("intake_local/full_labels/train/DB_OPENSAR_VD_"+row["id"]+".xml"))
        assert annotation.findtext(".//SARProduct")==scene
        swath = "IW"+annotation.findtext(".//SLCSwath")
        packed = next(p for folder in FOLDERS if (p:=ROOT/folder/(row["id"]+".npz")).is_file())
        with np.load(packed,allow_pickle=False) as archive:
            counts[swath].append(int(archive["sample_count"]))
        rates[swath].add(sampling(scene,swath))
    summary = {}
    for swath,x in sorted(counts.items()):
        summary[swath] = dict(chart_count=len(x), min_pulses=min(x),median_pulses=float(np.median(x)),max_pulses=max(x),
                             up_to_159=sum(n<=159 for n in x),
                             annotation_sampling_rate_pairs_hz=[dict(raw=v[0],slc=v[1]) for v in sorted(rates[swath])])
    return dict(training_scenes=5, charts=len(rows), per_swath=summary,
                evaluated_fields=["sample_count","SARProduct","SLCSwath","samplingFrequencyAfterDecimation","rangeSamplingRate"])


if __name__=="__main__":
    (HERE/"training_grid.json").write_text(json.dumps(run(),indent=2)+"\n",encoding="utf8")
