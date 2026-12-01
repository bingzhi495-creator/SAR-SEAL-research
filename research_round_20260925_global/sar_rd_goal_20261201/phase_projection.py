"""Project complex azimuth RD to an approximate focused amplitude using SAFE acquisition timing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import torch
import numpy as np
from scipy.ndimage import uniform_filter
import tifffile

from rc_geolocation import ChipGeometry, _annotation, _epoch


@torch.inference_mode()
def project(rc, xml, safe, sign, migrate, segments=4, device="cuda"):
    g = ChipGeometry.from_metadata(xml, safe, rc.shape)
    a = _annotation(g.safe_path)
    burst = int(xml.findtext("ProcessingData/Corner_Coord/SARData_Line").split()[0]) // len(g.first_valid)
    item = a.findall(".//burstList/burst")[burst]
    prf = float(a.findtext(".//prf"))
    h, width = rc.shape
    wl = 299792458 / float(a.findtext(".//radarFrequency"))
    dr = float(a.findtext(".//rangePixelSpacing"))
    tau_start = float(a.findtext(".//imageInformation/slantRangeTime"))
    curve = a.findall(".//azimuthFmRate")[burst]
    coeff = np.fromstring(curve.findtext("azimuthFmRatePolynomial"), sep=" ")
    tau0 = float(curve.findtext("t0"))
    raw_first = _epoch(item, "sensingTime") - _epoch(item, "azimuthTime") + (g.cropped_start-1)/prf
    y = np.arange(512, dtype=np.float64)
    focus_time = (g.burst_row + y) * g.line_interval
    t = np.arange(h, dtype=np.float64)
    dt = raw_first + t[None, :]/prf - focus_time[:, None]
    center = g.raw_at_first - g.cropped_start + y*g.slope
    relative = (t[None, :] - center[:, None])/g.aperture
    taper = np.where(abs(relative) < .5, .5+.5*np.cos(2*np.pi*relative), 0)
    norm = np.sqrt(np.square(taper).sum(1)).clip(1)
    spectrum = torch.fft.fft(torch.as_tensor(rc, device=device), dim=0, norm="ortho")
    out = torch.zeros((512,width), device=device, dtype=torch.complex64)
    # The interpolation guard accommodates squint-related range migration at chip edges.
    guard = 96
    for left in range(0, width, 128):
        right = min(left+128, width)
        start, stop = max(0, left-guard), min(width, right+guard)
        col = np.arange(left,right)[None,:]
        midtau = tau_start + 2*(g.first_sample-1+(left+right-1)/2)*dr/299792458
        ka = np.polynomial.polynomial.polyval(midtau-tau0, coeff)
        phase = np.exp(-1j*sign*np.pi*ka*dt*dt)
        for n in range(segments):
            u0, u1 = n/segments-.5, (n+1)/segments-.5
            window = taper * ((relative >= u0) & (relative < u1)) / norm[:,None]
            weights = torch.as_tensor((window*phase).astype("complex64"), device=device)
            # Transform the analysis filters as well as the RC data. The inner product
            # runs over the retained complex Doppler bins at each slant-range sample.
            filters = torch.fft.fft(weights.conj(),dim=1,norm="ortho").conj()
            sub = filters @ spectrum[:,start:stop]
            time_at_mid = raw_first + (center+g.aperture*(u0+u1)/2)/prf - focus_time
            offset = -wl*ka*time_at_mid**2/(4*dr) if migrate else np.zeros(512)
            src = col + offset[:,None] - start
            low = np.floor(src).astype(int)
            frac = torch.as_tensor((src-low).astype("float32"),device=device)
            valid = torch.as_tensor((low>=0)&(low+1<stop-start),device=device)
            low = torch.as_tensor(low.clip(0, stop-start-2),dtype=torch.long,device=device)
            out[:,left:right] += valid*((1-frac)*sub.gather(1,low)+frac*sub.gather(1,low+1))
    return out.abs().cpu().numpy()


def agreement(a, b):
    def aggregate(z):
        energy = uniform_filter(z.astype("float32")**2, 9)[4::8,4::8]
        return np.log(np.maximum(energy, max(float(np.median(energy))*1e-5,1e-12)))[3:-3,3:-3]
    x,y=aggregate(a),aggregate(b)
    if x.std()<=1e-5 or y.std()<=1e-5:
        return None
    x = x.astype(np.float64) - x.mean(dtype=np.float64)
    y = y.astype(np.float64) - y.mean(dtype=np.float64)
    return float(np.mean(x*y) / np.sqrt(np.mean(x*x)*np.mean(y*y)))


def main(args):
    if args.validation:
        files = sorted(args.rc.glob("*-vh-*-VD_*_rescaled.npy"))
        if len(files) != 311:
            raise ValueError("Validation requires every source patch")
        if not args.selection:
            raise ValueError("Training-only phase convention selection required")
        recipe=json.loads(args.selection.read_text(encoding="utf-8"))["selected"]
        args.output.mkdir(exist_ok=True,parents=True)
        for path in files:
            idx = re.search(r"VD_(\d+)_rescaled",path.name)[1]
            xml = ET.parse(path.parent / f"DB_OPENSAR_VD_{idx}.xml").getroot()
            z = project(np.load(path,allow_pickle=False),xml,args.safe,recipe["sign"],recipe["migrate"])
            np.save(args.output/(idx+".npy"),z,allow_pickle=False)
        print("Projected validation",len(files),flush=True)
        return
    if not args.slc:
        raise ValueError("Need paired calibration SLC")
    entries = defaultdict(list)
    for path in sorted(args.rc.glob("*-vh-*-VD_*_rescaled.npy")):
        idx = re.search(r"VD_(\d+)_rescaled",path.name)[1]
        s = args.slc / f"DB_OPENSAR_VD_{idx}_SLC_VH.tiff"
        if not s.is_file():
            continue
        root = ET.parse(path.parent / f"DB_OPENSAR_VD_{idx}.xml").getroot()
        scene = root.findtext("SARData/SARProduct")
        swath = root.findtext("SARData/SLCSwath")
        entries[(scene, swath)].append((idx,path,root,s))
    # First chart, in filename order, for each train scene/swath present.
    # Reproduction can use the explicit calibration chart IDs from the aggregate result.
    used = set(json.loads(args.repeat.read_text(encoding="utf-8"))["training_chart_ids"]) if args.repeat else None
    chosen = ([i for row in sorted(entries) for i in entries[row] if i[0] in used] if used is not None
              else [v[0] for k,v in sorted(entries.items())])
    if not chosen:
        raise ValueError("No paired training charts")
    trials = []
    for sign, migrate in ((1,False),(1,True),(-1,False),(-1,True)):
        values=[]
        for idx,path,xml,s in chosen:
            pred = project(np.load(path,allow_pickle=False),xml,args.safe,sign,migrate)
            values.append(agreement(pred,abs(tifffile.imread(s))))
        finite = [v for v in values if v is not None]
        trials.append(dict(sign=sign,migrate=migrate,median=float(np.median(finite)),n=len(finite)))
    selected=max(trials,key=lambda r:r["median"])
    out=dict(training_chart_ids=[v[0] for v in chosen],trials=trials,selected=selected,
             metric="train-only Pearson of log power after nine-pixel averaging, eight-pixel stride")
    args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("rc","safe","output"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("slc","repeat","selection"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--validation",action="store_true")
    main(p.parse_args())
