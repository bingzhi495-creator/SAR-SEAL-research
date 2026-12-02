"""Reuse the original two-date calibration and independently checked 200 m one-to-one scoring."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
import evaluate_heads

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("calibrate","evaluate"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    evaluate_heads.HERE=HERE
    getattr(evaluate_heads,args.stage)(args.data)

