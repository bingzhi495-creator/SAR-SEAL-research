"""Replay the frozen study while reporting upstream catalogue transport differences."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent


def differences(x, y, path=()):
    if x == y:
        return []
    if isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys():
        return [d for k in sorted(x) for d in differences(x[k], y[k], path + (k,))]
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return [d for k,(a,b) in enumerate(zip(x,y,strict=True))
                for d in differences(a,b,path + (k,))]
    return [(path,x,y)]


def main(args):
    run = runpy.run_path(str(HERE / "study.py"))["run"]
    comparisons = {}

    def compare(parent, name, result):
        raw = (parent/name).read_bytes()
        current = json.loads(json.dumps(result, sort_keys=True, allow_nan=False))
        old = json.loads(raw)
        changes = differences(old, current)
        stable = sha256(raw).hexdigest()
        comparisons[name] = dict(original_sha256=stable, equal=not changes,
                                 transport_differences=changes)
        print("Replay comparison",name,json.dumps(comparisons[name],sort_keys=True), flush=True)
        for path, _, _ in changes:
            ref = old
            for key in path[:-1]:
                ref = ref[key]
            if (name != "prelock.json" or path[-1] not in {"sha256","bytes"} or not isinstance(ref, dict)
                    or ref.get("url") not in {"https://cmr.earthdata.nasa.gov/search/granules.json",
                                             "https://cmr.earthdata.nasa.gov/search/granules.umm_json"}):
                raise ValueError(f"Science input or receipt diverged at {path}")
        return stable, not changes

    run.__globals__["save"] = compare
    run(SimpleNamespace(ais=args.ais,ocean=args.ocean,overlap=False,lock_only=False))
    result = dict(protocol_unchanged=True, independent_full_public_replay=True,
                  blind_and_ais_bit_exact=all(comparisons[n]["equal"] for n in ("blind.json","ais.json")),
                  receipts=comparisons)
    (HERE/"replay.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ais",type=Path,required=True)
    cli.add_argument("--ocean",type=Path)
    main(cli.parse_args())
