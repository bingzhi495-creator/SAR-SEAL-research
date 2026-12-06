"""Write blank local reader worksheets, with one row per immutable lattice tile."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path


def write_worksheets(coverage, out):
    report = json.loads(coverage.read_bytes())
    if report["review_has_started"] or report["formal_confirmation_scored"]:
        raise ValueError("A blank worksheet requires unopened blind inputs")
    with (out / "tile_status.csv").open("x", newline="", encoding="utf8") as csv_file:
        table = csv.writer(csv_file)
        table.writerow(("tile_id", "image", "registered_water_pixels", "joint_valid_water_pixels",
                        "status", "visibility", "mark_count", "reviewer_notes"))
        for tile in report["preview_panel_metadata"]:
            table.writerow((tile["key"], tile["key"] + ".png", tile["declared_water_pixels"],
                            tile["joint_valid_pixels"], "", "", "", ""))
    with (out / "marks.csv").open("x", newline="", encoding="utf8") as csv_file:
        csv.writer(csv_file).writerow(("tile_id", "column_x_px", "row_y_px", "visible_polarization",
                                        "classification", "confidence", "visual_evidence",
                                        "possible_duplicate_tile", "reviewer_notes"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=Path)
    parser.add_argument("local_only_previews", type=Path)
    args = parser.parse_args()
    write_worksheets(args.coverage, args.local_only_previews)
