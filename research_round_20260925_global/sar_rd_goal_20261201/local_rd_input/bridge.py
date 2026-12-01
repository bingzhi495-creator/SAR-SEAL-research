"""Export offline evaluation frames or reconstruct image coordinates from the frames alone."""
import argparse
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from frames import analyze, synthesize


def headers(root):
    paths=["SARData/SARProduct","SARData/SLCSwath"]+[
        "ProcessingData/Corner_Coord/"+k for k in ("SARData_Line","SARData_Sample","Latitude","Longitude")]
    clean=ET.Element("metadata")
    for path in paths:
        text=root.findtext(path)
        if text is None:
            raise ValueError("Missing acquisition metadata "+path)
        node=clean
        for key in path.split("/"):
            child=node.find(key)
            node=child if child is not None else ET.SubElement(node,key)
        node.text=text
    return ET.tostring(clean,encoding="unicode")


def export(a):
    a.frames.mkdir(exist_ok=True,parents=True)
    files=sorted(a.charts.glob("*-vh-*-VD_*_rescaled.npy"))
    if len(files)!=311:
        raise ValueError("The registered validation fixture requires all 311 VH charts")
    errors=[]
    for path in files:
        idx=re.search(r"VD_(\d+)_rescaled",path.name)[1]
        z=np.load(path,allow_pickle=False)
        spec,centers=analyze(z)
        xml=ET.parse(a.charts/("DB_OPENSAR_VD_"+idx+".xml")).getroot()
        dest=a.frames/(idx+".npz")
        np.savez(dest,spectrum=spec,centers=centers,sample_count=z.shape[0],header=headers(xml))
        restored=synthesize(spec,centers,z.shape[0])
        scale=np.sqrt(np.mean(abs(z)**2,dtype=np.float64))
        errors.append(float(np.sqrt(np.mean(abs(restored-z)**2,dtype=np.float64))/max(scale,1.e-30)))
    summary={"split":"validation","n":len(errors),"relative_signal_rmse_max":max(errors),
             "relative_signal_rmse_median":float(np.median(errors)),
             "spectral_order":"frame x fftshifted Doppler x rescaled slant range"}
    a.summary.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


def project_frames(a):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from phase_projection import project
    recipe=json.loads(a.selection.read_text(encoding="utf-8"))["selected"]
    a.output.mkdir(exist_ok=True,parents=True)
    files=sorted(a.frames.glob("*.npz"))
    if not files:
        raise ValueError("No local complex RD input frames")
    for path in files:
        with np.load(path,allow_pickle=False) as pack:
            if set(pack.files)!={"spectrum","centers","sample_count","header"}:
                raise ValueError("Unexpected fields in RD input")
            signal=synthesize(pack["spectrum"],pack["centers"],int(pack["sample_count"].item()))
            geom=ET.fromstring(str(pack["header"].item()))
        out=project(signal,geom,a.safe,recipe["sign"],recipe["migrate"])
        np.save(a.output/(path.stem+".npy"),out,allow_pickle=False)
    print("RD input projections",len(files),flush=True)


def export_power(a):
    a.output.mkdir(exist_ok=True,parents=True)
    files=sorted(a.frames.glob("*.npz"))
    if len(files)!=311:
        raise ValueError("Expected all registered validation spectra")
    for path in files:
        with np.load(path,allow_pickle=False) as pack:
            np.savez(a.output/path.name,power=np.square(np.abs(pack["spectrum"])),centers=pack["centers"],
                     sample_count=pack["sample_count"],header=pack["header"])
    print("Power-only RD charts",len(files),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    parts=cli.add_subparsers(dest="action",required=True)
    e=parts.add_parser("export")
    for n in ("charts","frames","summary"):
        e.add_argument("--"+n,required=True,type=Path)
    p=parts.add_parser("project")
    for n in ("frames","safe","selection","output"):
        p.add_argument("--"+n,required=True,type=Path)
    m=parts.add_parser("power")
    for n in ("frames","output"):
        m.add_argument("--"+n,required=True,type=Path)
    args=cli.parse_args()
    {"export":export,"project":project_frames,"power":export_power}[args.action](args)
