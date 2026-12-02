"""Run the same early training recipe on fixed relaxed exceedance features."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"west_local_joint_tail"))
import study

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    study.HERE=HERE
    study.run(args.stage,args.data)

