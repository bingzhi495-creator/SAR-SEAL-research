"""Apply the archived five-acquisition detector to July focused VH amplitude without upstream labels."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0,str(ROOT))
from focused_reference import main


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates",nargs="*",choices=("20200706","20200719"))
    dates=parser.parse_args().dates
    for day in dates:
        folder=OUT/"private"/day
        main(SimpleNamespace(teacher=ROOT/"rolling_origin/private/last.pt",projection=folder/"slc",
            projection_roster=ROOT/"third_development_footprint/additional"/day/"private/selection.json",
            out=folder/"focused_boxes.json"))
