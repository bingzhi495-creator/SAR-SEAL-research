"""Project confirmed native VH samples and replay a previously frozen detector on complete cohorts."""
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0,str(ROOT/"local_rd_input"))
sys.path.insert(0,str(ROOT/"power_rd_projection"))
sys.path.insert(0,str(ROOT/"third_development_signal"))
from frames import analyze
from project_power import project
from infer import load_chart, build_model


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value, compact=False):
    path.write_text(json.dumps(value, indent=None if compact else 2, allow_nan=False)+"\n",encoding="utf8")


def output_image(path, annotation, recipe):
    raw = np.load(path, allow_pickle=False)
    spectrum, centers = analyze(raw)
    powers = np.square(np.abs(spectrum)).astype(np.float32)
    return project(powers, centers, len(raw), ET.parse(annotation).getroot(), ROOT/"engineering_local/safe_annotations",
                   recipe["sign"], recipe["migrate"], recipe["bandwidth"])


def files_in(native, ids):
    files = {re.search(r"VD_(\d+)_rescaled",f.name)[1]:f for f in native.glob("*-vh-*-VD_*_rescaled.npy")}
    if set(files)!=set(ids):
        raise ValueError("Mismatch between registered and extracted chart IDs")
    return files


def detector():
    network,_,_ = build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    network.load_state_dict(torch.load(ROOT/"rolling_origin/private/last.pt",map_location="cpu",weights_only=True))
    network.roi_heads.score_thresh=0.
    network.roi_heads.detections_per_img=100
    return network.eval().cuda()


@torch.inference_mode()
def scan(net, images, ids):
    records = {}
    keys = sorted(ids)
    for start in range(0,len(keys),4):
        batch = keys[start:start+4]
        for k,out in zip(batch,net([load_chart(images/(k+".npy")) for k in batch])):
            records[k] = {field:out[field].cpu().tolist() for field in ("boxes","scores")}
    return records


def run():
    torch.set_num_threads(2)
    recipe = read(ROOT/"early_disjoint/calibrate/result.json")["selected"]
    controls = ROOT/"third_development_signal/additional/20200719/private"
    prior = read(ROOT/"rolling_proposals/expanded/20200719/private/zero100.json")
    net = detector()
    replay = scan(net,controls/"images",prior.keys())
    if replay != prior:
        raise ValueError("Stock forward did not reproduce prior blind candidate file")
    native = files_in(controls/"native", prior)
    control = next(k for k in sorted(prior) if np.load(controls/"images"/(k+".npy"),allow_pickle=False).any())
    result = output_image(native[control],controls/"native"/("DB_OPENSAR_VD_"+control+".xml"),recipe)
    error = float(np.abs(result-np.load(controls/"images"/(control+".npy"),allow_pickle=False)).max())
    if error!=0.:
        raise ValueError("Pure-power projection did not reproduce the published image")
    save(OUT/"replay.json",dict(date="20200719",charts=len(prior),boxes=sum(len(r["boxes"]) for r in prior.values()),
         exact_box_and_score_replay=True,power_replay_nonzero_chart_max_abs_error=error))
    for record in read(OUT/"admission.json")["cohorts"]:
        day=record["date"]
        work=OUT/day/"private"
        selected=read(work/"selection.json")
        ids=selected["chart_ids"]
        paths=files_in(work/"native",ids)
        shapes=read(work/"native"/"native_shapes.json") if (work/"native"/"native_shapes.json").exists() else read(work/"native_shapes.json")
        if set(shapes)!=set(ids):
            raise ValueError("Incomplete independently checked native shapes")
        images=work/"images"
        images.mkdir(exist_ok=True)
        nonzero=0
        for k in ids:
            xml=work/"native"/("DB_OPENSAR_VD_"+k+".xml")
            if ET.parse(xml).findtext("SARData/SARProduct")!=selected["product"]:
                raise ValueError("Unexpected acquisition in native header")
            array=output_image(paths[k],xml,recipe)
            if array.shape!=(512,512) or not np.isfinite(array).all() or array.min()<0:
                raise ValueError("Invalid projected amplitude")
            np.save(images/(k+".npy"),array,allow_pickle=False)
            nonzero += int(array.any())
        output=scan(net,images,ids)
        save(work/"base_zero100.json",output,True)
        save(OUT/day/"scan.json",dict(charts=len(ids),nonzero_charts=nonzero,score_floor=0,per_chart_cap=100,
             blind_candidates=sum(len(r["boxes"]) for r in output.values()),label_input=False))
        print(day,len(ids),nonzero,flush=True)


if __name__=="__main__":
    run()
