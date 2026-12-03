"""Reproduce the archived geometry and experimental summaries without new waveform downloads."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from measure import HERE, compute, load, save
from transfer import run

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--project",type=Path,required=True)
p.add_argument("--group10",type=Path,required=True)
p.add_argument("--group25",type=Path)
p.add_argument("--output",type=Path,default=HERE/"verification.json")
a=p.parse_args()
tested={}
with TemporaryDirectory(prefix="october_illumination_verify_") as tmp:
    path=Path(tmp)/"results.json"
    compute(a.project,HERE/"lock.json",a.group10,path)
    content=path.read_bytes()
    assert content == (HERE/path.name).read_bytes()
    primary=load(path)
    assert primary["measured_land_points"]==15
    assert not primary["ais_or_target_labels_used"] and not primary["formal_confirmation_scored"]
    tested[path.name]=sha256(content).hexdigest()
    if a.group25 is not None:
        path=Path(tmp)/"transfer_results.json"
        run(a.project,a.group25,a.group10,path)
        body=path.read_bytes()
        assert body == (HERE/path.name).read_bytes()
        stage=load(path)
        assert stage["no_AIS_labels"] and not stage["formal_confirmation_scored"]
        tested[path.name]=sha256(body).hexdigest()
save(a.output,dict(byte_exact=tested,derived_public_signals_reused=True,
                   independently_qualified_ground_ship_corrections=0,formal_confirmation_scored=False))

