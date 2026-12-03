"""Check point-file page pruning support from already identified footer ranges."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import requests

from geoparquet_footer import POINT_COLUMNS, footer

HERE = Path(__file__).resolve().parent


def review(expected):
    with requests.Session() as session:
        session.trust_env = False
        meta, size, etag, metadata_bytes = footer(session, expected["url"])
    if (size, etag, metadata_bytes) != (expected["object_bytes"], expected["etag"], expected["footer_bytes"]):
        raise ValueError("Daily point file changed since the initial verified footer")
    groups = {}
    for group_id in sorted({group for case in expected["cases"] for group in case["retained_row_groups"]}):
        group = meta.row_group(group_id)
        columns = {}
        for index in range(group.num_columns):
            col = group.column(index)
            if col.path_in_schema not in POINT_COLUMNS:
                continue
            offsets = [col.data_page_offset]
            if col.has_dictionary_page:
                offsets.append(col.dictionary_page_offset)
            start = min(offsets)
            stop = start + col.total_compressed_size
            if not 4 <= start < stop <= size - metadata_bytes - 8:
                raise ValueError("Column chunk lies outside the verified data region")
            columns[col.path_in_schema] = dict(start=start, end_inclusive=stop-1,
                                              offset_index=col.has_offset_index, column_index=col.has_column_index,
                                              compression=col.compression)
        groups[str(group_id)] = dict(rows=group.num_rows, columns=columns,
                                   sorting_columns=[{
                                       "column_index": s.column_index,
                                       "descending": s.descending,
                                       "nulls_first": s.nulls_first,
                                   } for s in getattr(group, "sorting_columns", ())])
    return dict(day=expected["day"], etag=etag, object_bytes=size, footer_and_trailer_bytes=metadata_bytes+8,
                groups=groups, point_rows_read=0)


def main():
    source = json.loads((HERE / "geoparquet_footer.json").read_bytes())["daily_paths"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(review, source))
    path = HERE / "geoparquet_page_probe.json"
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps({"daily_paths": reports, "point_rows_read": 0}, indent=2, sort_keys=True) + "\n")
    for report in reports:
        groups = list(report["groups"].values())
        cols = [column for group in groups for column in group["columns"].values()]
        print(report["day"], len(groups), len(cols), sum(c["column_index"] for c in cols),
              sum(c["offset_index"] for c in cols), sum(bool(x["sorting_columns"]) for x in groups), flush=True)


if __name__ == "__main__":
    main()
