"""Check that the bounded-memory whole-scene extraction preserves the public reference algorithm."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluate import HERE,BASE,detections


def main():
    path=BASE/"model/inference/postprocessing.py"
    spec=importlib.util.spec_from_file_location("reference_postprocess",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng=np.random.default_rng(121)
    center=rng.integers(0,101,(459,117),dtype=np.uint8)
    center[0,:3]=101
    center[124:132,44:47]=152
    center[255,101]=147
    center[257,103]=201
    center[455:459,110:117]=199
    vessel=rng.integers(0,251,center.shape,dtype=np.uint8)
    vessel[120:140,39:57]=0
    masks=dict(center_mask=center,vessel_mask=vessel,fishing_mask=vessel,length_mask=np.ones_like(vessel))
    ref=module.process_confidence("fixture",None,masks)
    expected=sorted((r[0],r[1],r[11],bool(r[3] or r[8]>90)) for r in ref)
    with TemporaryDirectory(dir=BASE) as scratch:
        actual=sorted(zip(*detections(center,vessel,Path(scratch))))
    if actual!=expected:raise ValueError("Component thresholds or coordinates disagree")
    (HERE/"component_parity.json").write_text(json.dumps(dict(components_equal=len(actual),
        includes_image_edges=True,includes_processing_stripe_seams=True,includes_diagonal=True),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()
