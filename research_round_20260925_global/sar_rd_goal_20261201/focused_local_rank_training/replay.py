"""Use previous identical stage-specific scanning and scoring, with only this study's weights and methods."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ARMS=("ordinary","aligned_rank","rotated_rank")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("scan_early","calibrate","scan_late","evaluate","verify"))
    parser.add_argument("data",type=Path)
    a=parser.parse_args()
    if a.action.startswith("scan_"):
        sys.path.insert(0,str(HERE.parent/"track_axis_center_training"))
        import scan_axis as scanner
        scanner.HERE,scanner.ARMS=HERE,ARMS
        early=a.action=="scan_early"
        if not early:
            assert (HERE/"thresholds.json").is_file()
        for d in scanner.EARLY if early else scanner.LATER:
            scanner.scan_day(a.data,d)
    elif a.action=="verify":
        sys.path.insert(0,str(HERE.parent/"track_axis_center_training"))
        from scoring_verify import check
        check(a.data)
    else:
        sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
        import evaluate_heads as score
        score.HERE=HERE
        getattr(score,a.action)(a.data)

