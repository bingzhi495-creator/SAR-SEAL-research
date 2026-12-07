"""Reproduce the fixed native VV samples for two Iffezheim catalogue parents."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import sys
from types import FunctionType


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "manche_cab1_timestamp_reference" / "probe.py"))["measured_window"]
PARENTS = {
    "79BF": ("s1a-iw-raw-s-vv-20240603t171630-20240603t171702-054162-06962d.zarr", 0),
    "40DA": ("s1a-iw-raw-s-vv-20231109t054317-20231109t054349-051136-062aca.zarr", 7),
}


def read_sample(key):
    name, group = PARENTS[key]
    globals_for_capture = BASE.__globals__ | {"ZARR": name, "SWATHS": {10: "IW1", 11: "IW2", 12: "IW3"}}
    reader = FunctionType(BASE.__code__, globals_for_capture)
    return key, reader(group)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        captured = dict(pool.map(read_sample, PARENTS))
    Path(sys.argv[1]).write_text(json.dumps(captured, indent=2, allow_nan=False) + "\n", encoding="utf-8")
