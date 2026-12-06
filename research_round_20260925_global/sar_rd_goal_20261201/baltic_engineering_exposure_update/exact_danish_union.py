"""Recreate fixed group 1 and 4 water masks and count the exact same-pass overlap."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import sleep

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
GROUP1 = BASE/"baltic_44a7_group1_blind_water"
GROUP4 = BASE/"baltic_44a7_group4_blind_transfer"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def admit(function,*args):
    for i in range(3):
        try:
            return function(*args)
        except OSError:
            if i == 2:
                raise
            sleep(1+i)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("official_ocean_chart",type=Path)
    args = parser.parse_args()
    search = runpy.run_path(str(GROUP1/"study.py"))
    extension = runpy.run_path(str(GROUP4/"study.py"))
    prior = runpy.run_path(str(search["EARLIER"]/"study.py"))
    nor = runpy.run_path(str(search["OLD"]))
    fixed_1 = read(GROUP1/"prelock.json")
    fixed_4 = read(GROUP4/"prelock.json")
    ordinary = args.official_ocean_chart
    geo, src, n, prod, poly, grid, origin, sizes, *others = admit(search["admission"],prior,ordinary)
    supported = search["native_support"](geo,n,prod,grid,origin,nor["LOS_SPEED"])
    (x,domain1,_,starts,objects),_ = search["stripe"](n,supported,sizes)
    assert fixed_1["frozen_domain_sha256"]==search["fingerprint"](sorted((k,v) for k,v in domain1.items()))
    assert fixed_1["chosen_fast_chunk_columns"]==list(range(x,x+3))
    assert fixed_1["chosen_water_cells"]==len(domain1)
    assert fixed_1["exact_objects"]==[list(v) for v in sorted((a,b,sizes[a,b]) for a,b in objects)]
    print("Group 1 frozen geometry and exact signal block plan verified",len(domain1),flush=True)
    geo, src, n, prod, poly, grid, origin, sizes, *others = admit(extension["admission"],search,prior,ordinary)
    supported = search["native_support"](geo,n,prod,grid,origin,nor["LOS_SPEED"])
    plans,_ = extension["choose"](search,n,supported,sizes)
    domain4 = set()
    for x,domain,_,starts,objects,nbytes in plans:
        info = fixed_4["registered_stripes"][str(x)]
        assert info["geometry_and_native_window_sha256"]==search["fingerprint"](sorted((c,v) for c,v in domain.items()))
        assert info["object_bytes"]==[list(v) for v in sorted((y,j,sizes[y,j]) for y,j in objects)]
        assert len(domain)==info["cells"]
        domain4.update(domain)
    overlap = set(domain1)&domain4
    union = set(domain1)|domain4
    record = dict(equal_area_grid_m=250, groups_same_mother_acquisition=True,
          per_group_count={1:len(domain1),4:len(domain4)}, individual_frozen_geometry_hashes_exact=True,
          union_count=len(union), overlapping_count=len(overlap), surveyed_union_km2=len(union)*.0625,
          overlapping_km2=len(overlap)*.0625, read_echo_or_reference=False,
          immutable_plan_receipts_sha256={1:sha(GROUP1/"prelock.json"),4:sha(GROUP4/"prelock.json")},
          formal_confirmation_scored=False)
    body = (json.dumps(record,indent=2,sort_keys=True)+"\n").encode()
    target = HERE/"exact_danish_union.json"
    if target.exists():
        assert target.read_bytes()==body
    else:
        target.write_bytes(body)
    print(record,flush=True)


if __name__=="__main__":
    main()
