"""Use the prior two-port measurement and search recipes on a distinct, historical collection."""
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/HERE.name
sys.path.insert(0,str(HERE.parent/"phase_history_rd"))
PROJECT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
sys.path.insert(0,str(PROJECT/"tools_local"))
import plane
import water


def measure():
    DATA.mkdir(parents=True,exist_ok=True)
    meta=json.loads((HERE.parent/"independent_us_port_reference/radar_supplement.json").read_bytes())
    assert meta["start_utc"]=="2025-01-12T03:08:29.000000Z" and meta["equal_core_name_and_start"]
    cache=DATA/"plane_cache.npz"
    plane.main(Namespace(url=meta["CPHD"],gec=meta["GEC"],out=HERE/"plane.json",spacing=24.,cache=cache))
    water.lock(Namespace(plane=cache,out=HERE/"blind.json",output_dir=DATA,
                         water_cache=HERE.parents[1]/"public_xband_phase_history/private",
                         counties=("13051","45053"),epsg=32617))
    digest=sha256((DATA/"water_blind.npz").read_bytes()).hexdigest()
    assert digest==json.loads((HERE/"blind.json").read_bytes())["positions_sha256"]


if __name__=="__main__":
    measure()

