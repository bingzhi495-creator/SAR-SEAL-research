"""Replay the geometry and wave study with a capture-local stopwatch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
LEGACY_PATH = HERE.parent / "norway_06685c_fixed_AIS_echo_response" / "measure.py"
CLOCK_FIELDS = ("EPOCH", "GPS_AT_EPOCH", "ORBIT", "ORBIT_FILE")
original_run_path = runpy.run_path


def isolated_run_path(path, *args, **kwargs):
    if Path(path) != LEGACY_PATH:
        return original_run_path(path, *args, **kwargs)
    import public_inputs
    current = {k:getattr(public_inputs,k) for k in CLOCK_FIELDS}
    with patch.multiple(public_inputs, **current):
        return original_run_path(path, *args, **kwargs)


def replayed_save(original, name, data):
    destination = HERE/name
    if name != "geometry_lock.json" or not destination.is_file():
        return original(name,data)
    locked = destination.read_bytes()
    before = json.loads(locked)
    after = json.loads(json.dumps(data))
    a, b = before.pop("CMR_public_response"), after.pop("CMR_public_response")
    if before != after or {k:v for k,v in a.items() if k not in ("sha256","bytes")} != {
            k:v for k,v in b.items() if k not in ("sha256","bytes")}:
        changed = [k for k in before if before[k] != after[k]]
        raise ValueError(f"Physical geometry, catalog request or preserved claim differs: {changed}")
    original("geometry_replay.json", dict(original_geometry_lock_sha256=sha256(locked).hexdigest(),
             same_retained_geometry_and_AIS_free_grid=True, actual_original_CMR_request=a,
             replay_CMR_request=b, CMR_envelope_sha_identical=(a==b),
             clock_restored_after_unrelated_legacy_import=True))
    return sha256(locked).hexdigest()


def run(archive, chart):
    study = original_run_path(str(HERE / "study.py"))
    scope = study["run"].__globals__
    original_save = scope["save"]
    with patch.object(runpy, "run_path", isolated_run_path), patch.dict(scope,
            {"save":lambda n,v:replayed_save(original_save,n,v)}):
        scope["run"](archive, chart)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("chart", type=Path)
    arguments = parser.parse_args()
    run(arguments.archive, arguments.chart)
