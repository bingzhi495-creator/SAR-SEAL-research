"""Read matched same-pass GRD windows at two verified stationary-model positions."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INVERSE = ROOT/"annaba_473c_residual_peak_geolocation"
LOOK = ROOT/"annaba_473c_dualpol_grd"
VV = ROOT/"annaba_473c_grd_fixed_check"
GEO = runpy.run_path(str(INVERSE/"study.py"))
GRD = runpy.run_path(str(LOOK/"measure.py"))
RAW = GEO["RAW"]
FILES = ("lock.json","results.json")


def selected_geometry():
    selected=[]
    solver=GEO["solve_xy"]

    def capture(*args, **kwargs):
        value=solver(*args,**kwargs)
        selected.append(value[0].copy())
        return value

    fn=GEO["run"]
    with TemporaryDirectory(prefix="inverse_memory_receipts_", dir=HERE) as path:
        with patch.dict(fn.__globals__, solve_xy=capture):
            fn(Path(path))
        for f in FILES:
            if (Path(path)/f).read_bytes()!=(INVERSE/f).read_bytes():
                raise ValueError("Parent stationary inversion changed")
    # Solves iterate event, clock, height, segment, then center and four corners.
    array=np.asarray(selected).reshape(2,2,3,3,5,2)
    centre=np.asarray(GEO["TO_LOCAL"].transform(*RAW["locations"]()[1]))
    return array[:,0,1,1,0]+centre


def evaluate(centres,vv_geometry,prior,vh_ties,vh_geometry):
    vv=GRD["vv"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        v=pool.submit(vv.reads,vv_geometry,centres)
        h=pool.submit(GRD["vh_windows"],vh_ties,centres,vh_geometry,prior)
        views_vv,proof_vv=v.result()
        views_vh,proof_vh,similar=h.result()
    for entry in (views_vv, views_vh):
        vv.contrasts(entry,["minus","plus","jetty"],[str(i) for i in range(9)])
    output={}
    for polar,records in (("VV",views_vv),("VH",views_vh)):
        output[polar]={}
        for k,v in records.items():
            output[polar][k]={"relative_dn":v["relative_to_nine_sea_windows"],
                              "stats":{name:raw["windows"] for name,raw in v["locations"].items()}}
    rates={name: {k:v for k,v in p.items() if k not in ("byte_receipts",)}
           for name,p in (("VV",proof_vv),("VH",proof_vh))}
    return output,rates,similar


def run(output):
    chosen=selected_geometry()
    points,fixed,water,catalogue=GRD["vv"].get_centres()
    centres={"minus":chosen[0],"plus":chosen[1],"jetty":points[fixed[1]],
             **{str(i):points[name] for i,name in enumerate(water)}}
    ref=GRD["vv"].read_json(VV/"receipt.json")
    with ThreadPoolExecutor(max_workers=2) as pool:
        vh_job=pool.submit(GRD["vh_annotation"],catalogue)
        vv_job=pool.submit(GRD["vv"].annotation)
        vh_ties,vh_geometry=vh_job.result()
        vv_geometry=vv_job.result()
    vv_ties=vv_geometry[0]
    models={"near_zero_height":np.abs(vv_ties[:,4])<=2,"all_ties":np.ones(len(vv_ties),dtype=bool)}
    prior={"geolocation":ref["geolocation"],"models":{}}
    for name,mask in models.items():
        expected=GRD["vv"].positions(vv_ties,centres,mask)
        for v in expected["locations"].values():
            v["windows"]={str(size):{"n":size*size} for size in (7,11,17)}
        prior["models"][name]=expected
    lead=RAW["save"](output,"lock.json",{
      "protocol_sha256":RAW["digest"](HERE/"PROTOCOL_ZH.md"),
      "source_code_sha256":RAW["digest"](Path(__file__)),
      "inverse_sha256":RAW["digest"](INVERSE/"results.json"),
      "public_vv_reference_sha256":RAW["digest"](VV/"receipt.json"),
      "public_vh_reference_sha256":RAW["digest"](LOOK/"receipt.json"),
      "matched_control_count":len(water),"heights_m":[35],"primary_clock":"rank_PRI", "positions_stored":False})
    result,proof,both=evaluate(centres,vv_geometry,prior,vh_ties,vh_geometry)
    focus={"lock_sha256":lead,"by_pol":result,"public_focused_receipts":proof,
           "grid_equality_control":both,"formal_confirmation_scored":False,"candidate_ground_positions_saved":False}
    RAW["save"](output,"results.json",focus)
    print({p:{site: x["near_zero_height"]["relative_dn"][site]["11"] for site in ("minus","plus","jetty")}
           for p,x in result.items()},flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    opts=parser.parse_args()
    if opts.verify:
        with TemporaryDirectory(prefix="grd_peak_replay_",dir=HERE) as path:
            task=Path(path)
            run(task)
            if any((HERE/f).read_bytes()!=(task/f).read_bytes() for f in FILES):
                raise ValueError("Independent focused-source replay changed")
        RAW["save"](HERE,"verification.json",{"byte_exact":{f:RAW["digest"](HERE/f) for f in FILES}})
    else:
        run(HERE)
