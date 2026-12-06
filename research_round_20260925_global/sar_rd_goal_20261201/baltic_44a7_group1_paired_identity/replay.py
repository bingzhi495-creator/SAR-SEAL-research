"""Normalize the reproducible public receipt's JSON group-key type before equality."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from unittest.mock import patch


HERE = Path(__file__).resolve().parent


def run(archive, chart):
    stage = runpy.run_path(str(HERE / "study.py"))
    scope = stage["run"].__globals__
    reference_join = scope["after_replay"]

    def normalize_committed_group_keys(*args):
        old = deepcopy(args[-1])
        official = old["sparse_reference_source"]
        official["stats"] = {int(k):v for k,v in official["stats"].items()}
        return reference_join(*args[:-1],old)

    with patch.dict(scope, {"after_replay":normalize_committed_group_keys}):
        scope["run"](archive, chart)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("official_ordinary_archive",type=Path)
    parser.add_argument("verified_public_ocean",type=Path)
    args = parser.parse_args()
    run(args.official_ordinary_archive,args.verified_public_ocean)
