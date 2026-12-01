"""Resolve only the four registered public development arrays and permitted ordinary metadata."""
from pathlib import Path
import os
import json
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
DAYS=("20200719","20200724","20200824","20200910")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def put(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


def observed(day):
    if day not in DAYS:
        raise ValueError("Unregistered acquisition")
    if day==DAYS[0]:
        return ROOT/"third_development_signal/additional"/day/"private"
    return ROOT/"later_acquisitions"/day/"private"


def polar_cache(day):
    return ROOT/("early_dual_inputs/private/extra" if day==DAYS[0] else "later_polar_transfer/private")/day
