"""Check known civilian fixed aids against the already frozen Savannah rankings."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from lock import ARMS, CLOCK, DOMAINS, PROTOCOL, PUB, fingerprint, read_module, write
from score import measurements, SUPPORT

AID_PROTOCOL = Path(__file__).with_name("FIXED_PROTOCOL_ZH.md")


def evaluate(research, scratch):
    sys.path.insert(0, str(research / "tools_local"))
    from pyproj import Transformer
    reference_source = PUB / "savannah_civil_ais_20241004/fixed_reference.py"
    read_eligible = read_module("savannah_fixed_aids", reference_source).read_eligible
    lock = scratch / "lock.json"
    rank = scratch / "rank_bank.npz"
    receipt = json.loads(lock.read_bytes())
    assert receipt["bank_sha256"] == fingerprint(rank)
    assert receipt["protocol_sha256"] == fingerprint(PROTOCOL)
    assert lock.stat().st_mtime_ns >= rank.stat().st_mtime_ns
    assert rank.stat().st_mtime_ns >= AID_PROTOCOL.stat().st_mtime_ns
    assert receipt["fixed_protocol_sha256"] == fingerprint(AID_PROTOCOL)
    assert receipt["search_source_sha256"] == fingerprint(Path(__file__).with_name("lock.py"))
    assert receipt["transport_source_sha256"] == fingerprint(Path(__file__).with_name("parallel_ranges.py"))
    assert receipt["orbital_clock_receipt_sha256"] == fingerprint(CLOCK)
    assert receipt["actual_reference_read_before_lock"] is False
    points, source = read_eligible()
    x, y = Transformer.from_crs(4326, 32617, always_xy=True).transform(*zip(*points))
    locations = np.column_stack((x, y))
    with np.load(rank, allow_pickle=False) as bank:
        out = {}
        for scope in DOMAINS:
            if receipt["domains"][scope].get("skipped_reason"):
                out[scope] = dict(skipped_reason=receipt["domains"][scope]["skipped_reason"])
                continue
            grid = bank[scope+"_joint_xy"]
            nearest = cdist(locations, grid).min(axis=1)
            out[scope] = dict(known_civil_fixed_aids=len(locations),
                              within_24m_of_a_supported_center=int((nearest <= SUPPORT).sum()),
                              sorted_nearest_valid_center_m=sorted(nearest.tolist()),
                              by_arm={name:measurements(bank[scope+"_"+name], locations) for name in ARMS})
    write(scratch/"fixed_score.json", dict(lock_sha256=fingerprint(lock), bank_sha256=receipt["bank_sha256"],
                                          protocol_sha256=fingerprint(AID_PROTOCOL), reference=source,
                                          reference_code_sha256=fingerprint(reference_source),
                                          domains=out, exhaustive_nonship_inventory=False))
    print("Fixed aid references", len(locations), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("research", type=Path)
    p.add_argument("scratch", type=Path)
    a = p.parse_args()
    evaluate(a.research, a.scratch)

