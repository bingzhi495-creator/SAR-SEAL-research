"""Export acquisition-only power fixtures, then independently project the real power arrays."""

import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "local_rd_input"))
sys.path.insert(0, str(STUDY / "power_rd_projection"))
from bridge import headers
from frames import analyze
from project_power import project


def header_before_objects(path):
    with path.open("rb") as stream:
        root = None
        for action, node in ET.iterparse(stream, events=("start", "end")):
            if root is None:
                root = node
            if action == "end" and node.tag == "Corner_Coord":
                return headers(root)
    raise ValueError("Missing acquisition header")


def export(args):
    source = {}
    if args.split == "train":
        records = json.loads(args.training_records.read_text())
        for row in records:
            key = row["id"]
            if args.pol == "vh":
                raw, xml = Path(row["rc"]), Path(row["xml"])
            else:
                raw, xml = args.vv / (key + ".npy"), args.vv / (key + ".xml")
            source[key] = raw, xml, header_before_objects(Path(row["xml"]))
        expected = 240
    else:
        if args.pol != "vv":
            raise ValueError("Reuse the established VH power validation fixture")
        for path in args.validation_vh.glob("*.npz"):
            key = path.stem
            with np.load(path, allow_pickle=False) as vh:
                header = str(vh["header"].item())
            source[key] = args.vv / (key + ".npy"), args.vv / (key + ".xml"), header
        expected = 311
    if len(source) != expected:
        raise ValueError("Incomplete power fixture")
    args.out.mkdir(parents=True, exist_ok=True)
    for key, (raw_path, xml_path, partner_header) in source.items():
        clean = header_before_objects(xml_path)
        if clean != partner_header:
            raise ValueError("VV and VH fixture headers differ")
        raw = np.load(raw_path, allow_pickle=False)
        spectra, centers = analyze(raw)
        power = np.square(np.abs(spectra)).astype(np.float32)
        np.savez(args.out / (key + ".npz"), power=power, centers=centers, sample_count=len(raw), header=clean)
    print(args.split, args.pol, "power arrays", len(source), flush=True)


def project_channel(args):
    config = json.loads(args.selection.read_text())["selected"]
    paths = sorted(args.packs.glob("*.npz"))
    if len(paths) != (240 if args.split == "train" else 311):
        raise ValueError("Incomplete pure-power cohort")
    checked_sensors = set()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with np.load(path, allow_pickle=False) as bundle:
            if set(bundle.files) != {"power", "centers", "sample_count", "header"}:
                raise ValueError("Unexpected field in power input")
            power, centers = bundle["power"], bundle["centers"]
            count = int(bundle["sample_count"].item())
            header = ET.fromstring(str(bundle["header"].item()))
        scene, swath = header.findtext("SARData/SARProduct"), header.findtext("SARData/SLCSwath")
        if (scene, swath) not in checked_sensors:
            annotation = args.safe / scene / ("IW" + swath + ".xml")
            if ET.parse(annotation).findtext(".//adsHeader/polarisation") != args.pol.upper():
                raise ValueError("Wrong polarization on SAFE sensor annotation")
            checked_sensors.add((scene, swath))
        image = project(power, centers, count, header, args.safe, config["sign"], config["migrate"], config["bandwidth"])
        np.save(args.out / (path.stem + ".npy"), image, allow_pickle=False)
    print(args.split, args.pol, "projected", len(paths), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    write = sub.add_parser("export")
    read = sub.add_parser("project")
    for p in (write, read):
        p.add_argument("--split", choices=("train", "val"), required=True)
        p.add_argument("--pol", choices=("vv", "vh"), required=True)
        p.add_argument("--out", type=Path, required=True)
    for name in ("training-records", "validation-vh", "vv"):
        write.add_argument("--" + name, type=Path)
    for name in ("safe", "selection", "packs"):
        read.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    (export if a.action == "export" else project_channel)(a)
