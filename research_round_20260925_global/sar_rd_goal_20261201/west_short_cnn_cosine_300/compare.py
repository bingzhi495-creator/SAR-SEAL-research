"""Compare a fixed and cosine learning rate at the same RD exposure."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ORIGINAL = PUBLIC / "west_short_cnn_scene"
sys.path[:0] = [str(ORIGINAL), str(PUBLIC / "west_short_cnn_500_extension")]

import scene_train as scene
from extend import emit, unchanged


def run(project, data, verify):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    rd = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    old_lock = json.loads((ORIGINAL / "lock.json").read_bytes())
    old_results = json.loads((ORIGINAL / "results.json").read_bytes())
    loop_seconds = {}
    models, fit = scene.fit(rd, project, data, cosine=True, loop_seconds=loop_seconds)
    unchanged(fit, old_lock["fit"], ("fit",))
    fixed = fit["arms"]["cnn_300_lower"]
    cosine = fit["arms"][scene.COSINE_ARM]
    for key in ("lr", "updates", "sample_slots", "exposure_per_fit_sample"):
        if fixed[key] != cosine[key]:
            raise ValueError(f"Schedule contrast changed {key}")
    if not math.isclose(cosine["last_update_lr"], fixed["lr"] * .01, rel_tol=1e-12):
        raise ValueError("Last optimizer update missed the declared cosine endpoint")

    if not verify:
        runtime = {"training_loop_seconds": {
            name: [round(x, 3) for x in loop_seconds[name]]
            for name in ("cnn_300_lower", scene.COSINE_ARM)},
            "device": "local CPU", "torch_threads": 2,
            "seeds": list(scene.SEEDS), "includes_fit_checkpoints": True}
        emit(HERE / "runtime.json", runtime, False)
    print("Matched-update fitting complete", flush=True)
    scene.ARMS = (*scene.ARMS, scene.COSINE_ARM)
    early = {d: scene.make_frames(rd, cfar, project, data, d, ("full",), models)["full"]
             for d in scene.DATES[:2]}
    lock = scene.freeze(rd, cfar, early)
    unchanged(lock["arms"], old_lock["arms"], ("calibration",))
    unchanged(lock["original_early"], old_lock["original_early"], ("original_calibration",))
    unchanged([row[:-1] for row in lock["scale"]], old_lock["scale"], ("scale",))
    lock.update(fit=fit, protocol_sha256=scene.digest(HERE / "PROTOCOL_ZH.md"),
                prior_lock_sha256=scene.digest(ORIGINAL / "lock.json"),
                late_read_before_lock=False, weights_written=False, formal_confirmation_scored=False)
    lock_id = emit(HERE / "lock.json", lock, verify)
    print("July lock", lock_id, flush=True)

    late = {d: scene.make_frames(rd, cfar, project, data, d, tuple(rd.engine.SCOPES), models)
            for d in scene.DATES[2:]}
    scopes = {scope: scene.replay(rd, cfar, data, scope,
                                 {date: frames[scope] for date, frames in late.items()},
                                 n, area, lock)
              for scope, (area, n) in rd.engine.SCOPES.items()}
    unchanged(scopes, old_results["scopes"], ("historical_replay",))
    result_id = emit(HERE / "results.json", dict(scopes=scopes, lock_sha256=lock_id,
                     historical_fit_calibration_and_evaluation_exact=True,
                     formal_confirmation_scored=False), verify)
    if verify:
        emit(HERE / "verification.json", dict(byte_exact={"lock.json": lock_id, "results.json": result_id},
                                             formal_confirmation_scored=False), False)
    print("Results", result_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.project, args.data, args.verify)
