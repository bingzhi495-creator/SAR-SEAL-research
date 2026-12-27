"""Numerical parity only. Run from this directory after training, with local/host built."""
from pathlib import Path
import json
import os
import subprocess
import numpy as np
import onnx
import onnxruntime as ort

root = Path("local")
data = np.load(root / "replay.npz")
x, ref = data["x"], data["logits"]
model = str(root / "lp1.onnx")
onnx.checker.check_model(model)
session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
out = np.concatenate([session.run(None, {"window": w[None]})[0] for w in x])
exe = root / ("host.exe" if os.name == "nt" else "host")
run = subprocess.run([str(exe)], input=" ".join(map(str, x.ravel())), text=True,
                     capture_output=True, check=True)
scores = np.array([list(map(float, row.split())) for row in run.stdout.splitlines()])
assert np.array_equal(scores[:, 0], scores[:, 1:].argmax(axis=1))
metrics = {"onnx": onnx.__version__, "ort": ort.__version__, "windows": len(x)}
for name, ys in [("ORT_CPU", out), ("C_host", scores[:, 1:])]:
    assert ys.shape == ref.shape and np.isfinite(ys).all()
    err = float(np.abs(ys-ref).max())
    flips = int((ys.argmax(1) != ref.argmax(1)).sum())
    metrics[name] = {"max_abs_logit_diff": err, "flips": flips}
    assert flips == 0 and err < 1e-3, metrics
(root / "parity.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(metrics)
