"""Check that the focused-image inference entry point replays the recorded RD detector on both rosters."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
from focused_reference import main


if __name__=="__main__":
    report={}
    for day,cohort in (("20200706","calibration"),("20200719","target")):
        new=OUT/"private"/day/"rd_replay.json"
        main(SimpleNamespace(teacher=ROOT/"rolling_origin/private/last.pt",
            projection=ROOT/"third_development_signal/additional"/day/"private/images",
            projection_roster=ROOT/"third_development_footprint/additional"/day/"private/selection.json",out=new))
        original=json.loads((ROOT/"rolling_origin/private"/(cohort+"_boxes.json")).read_text(encoding="utf8"))
        replay=json.loads(new.read_text(encoding="utf8"))
        assert set(original)==set(replay)
        delta={"boxes":0.,"scores":0.}
        for key in original:
            for field in delta:
                a,b=np.asarray(original[key][field]),np.asarray(replay[key][field])
                assert a.shape==b.shape
                delta[field]=max(delta[field],float(np.max(np.abs(a-b),initial=0)))
        report[day]=dict(charts=len(original),candidates=sum(len(r["scores"]) for r in original.values()),max_abs=delta)
    (OUT/"replay.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report)
