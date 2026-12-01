"""Recount the authors' two box types and reconcile splits without exporting annotations."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from archive import HERE, from_blob, index, read_range


def main(cache):
    members = index(cache)
    with (cache/"metadata.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    splits = {r["file_name"][:-4]:r["split"] for r in rows}
    assert len(rows)==len(splits)
    result={}
    for kind in ("aabb","rbb"):
        directory="Metadata_"+kind
        selected=[x for x in members.values() if x.filename.startswith(directory+"/") and x.filename.endswith(".txt")]
        first=min(x.header_offset for x in selected)
        last=max(x.header_offset+x.compress_size+256 for x in selected)
        assert last-first < 12*1024**2
        blob=read_range(first,last)
        counts,declared,unknown=Counter(),Counter(),set()
        widths=Counter()
        mismatched=Counter()
        zeros=Counter()
        seen=set()
        for row in selected:
            tile=row.filename.split("/")[-1].removeprefix(directory+"_")[:-4]
            if tile not in splits:
                unknown.add(tile)
                continue
            assert tile not in seen
            seen.add(tile)
            parts=from_blob(row,blob,first).splitlines()
            n=int(parts[0])
            actual=[s.split() for s in parts[1:] if s.strip()]
            for tokens in actual:
                # Some AABB members omit the two derived centre columns.
                assert len(tokens) in ((5,7) if kind=="aabb" else (11,))
                assert float(tokens[0]).is_integer() and all(math.isfinite(float(v)) for v in tokens)
                widths[len(tokens)]+=1
            counts[splits[tile]]+=len(actual)
            declared[splits[tile]]+=n
            mismatched[splits[tile]]+=int(n!=len(actual))
            zeros[splits[tile]]+=int(not actual)
        result[kind]=dict(members=len(selected), matched_tiles=len(seen), total=sum(counts.values()),
                          boxes_by_split=dict(counts), declared_box_totals_by_split=dict(declared),
                          member_header_mismatches_by_split=dict(mismatched),zero_box_chips_by_split=dict(zeros),
                          record_width_counts=dict(widths),
                          extra_label_members=len(unknown), metadata_rows_without_labels=len(splits.keys()-seen))
    result["metadata_chip_counts"] = dict(Counter(splits.values()))
    result["complete_metadata_rows"] = len(rows)
    (HERE/"release_counts.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    main(p.parse_args().cache)
