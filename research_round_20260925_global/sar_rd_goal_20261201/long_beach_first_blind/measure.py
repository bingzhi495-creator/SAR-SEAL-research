"""Lock six short-aperture comparisons on a new independently sourced port."""
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATA = HERE.parents[1] / HERE.name
SOURCE = PUBLIC / "independent_us_port_reference" / "radar.json"
COUNTIES = ("06037", "06059")
EPSG = 32611
sys.path.insert(0, str(PUBLIC / "phase_history_rd"))
import plane
import water


def lock():
    data = json.loads(SOURCE.read_bytes())
    assert data["start_utc"] == "2025-01-09T18:05:22.000000Z" and data["equal_core_name_and_start"]
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / "plane_cache.npz"
    plane.main(Namespace(url=data["CPHD"], gec=data["GEC"], out=HERE / "plane.json", spacing=24., cache=cache))
    water.lock(Namespace(plane=cache, out=HERE / "blind.json", output_dir=DATA, water_cache=DATA,
                         counties=COUNTIES, epsg=EPSG))
    blind = json.loads((HERE / "blind.json").read_bytes())
    assert blind["frozen_no_labels"]
    assert blind["positions_sha256"] == sha256((DATA / "water_blind.npz").read_bytes()).hexdigest()


if __name__ == "__main__":
    lock()
