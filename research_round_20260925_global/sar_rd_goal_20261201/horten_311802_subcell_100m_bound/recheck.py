"""Re-run the fixed stationary geometry with half-size offsets, avoiding waveform reads."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "horten_311802_subcell_geometry" / "study.py"


def run():
    study = runpy.run_path(str(PARENT))
    audit = study["audit"]
    offsets = {name: (xy[0] / 2, xy[1] / 2) for name, xy in study["OFFSETS"].items()}
    grid = runpy.run_path(str(study["GRID"] / "geometry.py"))
    data = []
    with patch.dict(audit.__globals__, {"OFFSETS": offsets}):
        grid["apply_to_grid"](lambda rows, context: data.append(audit(rows, context)))
    values, = data
    values["parent_protocol_sha256"] = values.pop("protocol_sha256")
    values["controlled_half_offsets_never_used_to_select_new_windows"] = True
    values["parent_code_sha256"] = sha256(PARENT.read_bytes()).hexdigest()
    values["interpretation_scope"] = "fixed old 200m center and aperture, virtual +/-50m offsets"
    return values


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open("xb") as out:
        out.write((json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
