"""Rebuild the ordinary Long Beach maps in a separate working directory."""
import sys
from unittest.mock import patch

from study import BASE, PUBLIC, read

ORIGINAL = PUBLIC / "long_beach_clock_check"
DATA = BASE / "port_peak_clock_replay"
sys.path.insert(0, str(ORIGINAL))
import measure
import range_transport


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    receipts = DATA / "local_receipts"
    receipts.mkdir(exist_ok=True)
    radar = read(ORIGINAL / "source.json")
    with patch.object(measure, "DATA", DATA), patch.object(measure, "HERE", receipts), \
         patch.object(measure, "admit_scene", lambda: radar), \
         patch.object(range_transport, "CACHE", DATA / "bounded_cphd"):
        range_transport.lock()
    for name in ("timing.json", "lock.json", *(f"blind_{key}.json" for key in measure.LABELS)):
        trial = read(receipts / name)
        proven = read(ORIGINAL / name)
        assert trial == proven, name
    print("Long Beach maps reproduced with unchanged provider and two report windows", flush=True)


if __name__ == "__main__":
    main()
