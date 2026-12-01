"""Reconstruct the selected historical Finnish VV burst with the registered 64-pulse power estimator."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from select_area import HERE, SOURCE, read
sys.path.insert(0,str(HERE.parent/"norway_rd_search"))
from signals import acquire_measured

EPOCH=datetime(2021,9,22,15,49,39,tzinfo=timezone.utc)
FS=4*37.53472224e6*3/7

def main(data):
    rec=read(HERE/"extension.json")
    assert not rec["read_any_ship_reference"] and rec["source"]==SOURCE
    sel=rec["selection"]
    assert sel["swath"]=="IW1"
    g=sel["group"]
    folder=data/HERE.name
    acquire_measured(g,SOURCE,folder/"metadata"/SOURCE,EPOCH,folder/"private"/str(g),HERE/"signal.json",
         (sel["raw_pulses"],sel["raw_fast_samples"]),10,8,FS)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)
