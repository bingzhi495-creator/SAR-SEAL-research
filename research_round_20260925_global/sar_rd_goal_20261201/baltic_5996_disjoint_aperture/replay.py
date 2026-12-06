"""Independently reproduce the public split-aperture outputs in ephemeral storage."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ARTIFACTS = ("lock.json", "alerts.json", "reference.json")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_scratch_root", type=Path)
    args = parser.parse_args()
    root = args.ordinary_scratch_root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    original = (HERE/"PROTOCOL_ZH.md").read_bytes()
    namespace = runpy.run_path(str(HERE/"study.py"))
    with TemporaryDirectory(prefix="baltic_5996_split_replay_",dir=root) as tmp:
        work = Path(tmp)
        (work/"PROTOCOL_ZH.md").write_bytes(original)
        namespace["main"].__globals__["HERE"] = work
        namespace["main"]()
        hashes = {}
        for name in ARTIFACTS:
            full = (work/name).read_bytes()
            if full != (HERE/name).read_bytes():
                raise ValueError(f"Anonymous replay is not byte identical: {name}")
            hashes[name] = sha256(full).hexdigest()
    (HERE/"replay_receipt.json").write_text(
        json.dumps(dict(anonymous_replay_byte_exact=True, sha256=hashes,
                        formal_confirmation_scored=False), indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
