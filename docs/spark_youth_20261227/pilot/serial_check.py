"""Optional bench test, requires pyserial, correct board port and the compiled sketch.
Run from pilot/. Never use with equipment attached to actuators.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import serial

p = argparse.ArgumentParser()
p.add_argument("--port", required=True)
p.add_argument("--rounds", type=int, default=3)
args = p.parse_args()
if args.rounds < 1:
    p.error("rounds must be positive")
d = np.load("local/replay.npz")
times, elapsed, diffs, flips = [], [], [], 0
with serial.Serial(args.port, 115200, timeout=3, write_timeout=3) as board:
    time.sleep(2)
    board.reset_input_buffer()
    for _ in range(args.rounds):
        for x, y in zip(d["x"], d["logits"]):
            line = " ".join(str(int(f)) for f in x.ravel()) + "\n"
            t = time.perf_counter()
            board.write(line.encode("ascii"))
            row = board.readline().decode("ascii").split()
            elapsed.append((time.perf_counter() - t)*1e3)
            if len(row) != 6:
                raise RuntimeError(f"Missing/bad reply at window {len(elapsed)}: {row}")
            logits = np.array(row[1:5], dtype=float)
            if not np.isfinite(logits).all() or logits.argmax() != int(row[0]):
                raise ValueError("Invalid MCU scores or inconsistent prediction")
            flips += int(int(row[0]) != y.argmax())
            diffs.append(float(np.abs(logits-y).max()))
            times.append(int(row[5]))
report = {"windows": len(times), "flips": flips, "max_abs_logit_diff": max(diffs),
          "inference_us_p50_p95": np.percentile(times, [50, 95]).tolist(),
          "host_roundtrip_ms_p50_p95": np.percentile(elapsed, [50, 95]).tolist()}
print(report)
Path("local/board_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
if flips or max(diffs) >= 1e-3:
    raise SystemExit("Parity check failed")
