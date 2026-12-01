"""Run the predeclared focused source-only adaptation without reading calibration or target annotations."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"focused_adapt"))
from train_focused import run


def main(a):
    root=a.study.resolve()
    rows=json.loads(a.roster.read_text())
    groups={name:[] for name in ("ship","nonship")}
    for r in sorted(rows,key=lambda r:Path(r["path"]).name):
        groups[r["group"]].append((Path(r["path"]),r["positive"],r["ignore"]))
    src=root.parent/"sar_rd_cv_training_20261201/runs_local/faster_320_s43_dedup/detector.pt"
    summary=dict(source="SSDD-only seed43, before any OpenSAR supervised adaptation", train_charts=len(rows),
                 products=sorted({r["scene"] for r in rows}), positive_pool=len(groups["ship"]),
                 explicit_negative_pool=len(groups["nonship"]), local_detector_checkpoints_as_input=0)
    cfg=SimpleNamespace(teacher=src,weights=a.out,summary=a.summary)
    run(cfg,(groups["ship"],groups["nonship"],summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","roster","out","summary"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
