"""Independently refetch the public archives and compare scientific aggregates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def canonical(result):
    changing_sources = [result["ulsan_mv2"]["receipt"],
                        result["barcelona_raw_delivery"]["cmr_record"]]
    changing_sources.extend(query["receipt"] for query in result["raw_cmr"])
    for receipt in changing_sources:
        del receipt["sha256"], receipt["bytes"]
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog_cache", type=Path)
    args = parser.parse_args()
    source = (HERE / "admission.json").read_bytes()
    with TemporaryDirectory(prefix="nonais_harbor_recheck_", dir=HERE.parent.parent) as scratch:
        rerun_path = Path(scratch) / "admission.json"
        subprocess.run([sys.executable, "-B", str(HERE / "probe.py"), str(args.catalog_cache),
                        str(rerun_path)], check=True)
        rerun = rerun_path.read_bytes()
        if canonical(json.loads(source)) != canonical(json.loads(rerun)):
            raise ValueError("Replayed non-AIS admission changed")
    result = {
        "admission_sha256": sha256(source).hexdigest(),
        "aggregate_exact_with_dynamic_html_and_cmr_receipts_excluded": True,
        "formal_independent_score": False,
        "full_receipts_byte_equal": source == rerun,
    }
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n",
                                            encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()

