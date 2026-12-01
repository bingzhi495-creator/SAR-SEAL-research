"""Check the shared spatial representation using measured pairs and two fixed within-flight controls."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
from focused_ceiling.registration import describe,feature


def run():
    results={}
    for cohort in json.loads((ROOT/"later_acquisitions/admission.json").read_text())["cohorts"]:
        day=cohort["date"]
        src=ROOT/"later_acquisitions"/day/"private"
        roster=json.loads((src/"selection.json").read_text())
        groups=defaultdict(list)
        for key in sorted(roster["chart_ids"],key=int):
            slc=feature(OUT/"private"/day/(key+".npy"))
            rd=feature(src/"images"/(key+".npy"))
            meta=ET.parse(src/"native"/f"DB_OPENSAR_VD_{key}.xml")
            if slc is not None and rd is not None:
                groups[meta.findtext(".//SLCSwath")].append((rd,slc))
        aligned,shuffled,rotated=[],[],[]
        for group in groups.values():
            if len(group)<2:
                raise ValueError("Insufficient comparators in matched swath")
            for i,(rd,slc) in enumerate(group):
                other=group[(i+len(group)//2)%len(group)][1]
                aligned.append(float(np.sum(rd*slc)))
                shuffled.append(float(np.sum(rd*other)))
                rotated.append(float(np.sum(rd*slc[::-1,::-1])))
        results[day]=dict(registered=cohort["charts"],valid=len(aligned),aligned=describe(aligned),
                          wrong_same_swath=describe(shuffled),same_crop_rotated=describe(rotated),
                          aligned_exceeds_wrong=int(np.sum(np.greater(aligned,shuffled))))
    (OUT/"alignment.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
