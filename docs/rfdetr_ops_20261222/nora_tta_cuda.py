"""Replay nora_tta using the original fusion driver's CUDA interpolation mode.

Historical ROH fitting enables deterministic algorithms. The fusion driver
uses PyTorch defaults. Keep the original CPU feature path and require exact
fused raster recovery when the CUDA posterior is needed.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nora_tta
from nora_tta import nora, np, torch, require


def fused_posterior(plane, stock, ordinal, rank, stats):
    try:
        return nora.ctx.feat.render_posterior(torch, np, nora.ctx.post, plane, stock)
    except ValueError as exc:
        if str(exc) != "Exact native stock parity" or not nora.args.cuda_repair:
            raise
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        with torch.no_grad():
            y = torch.nn.functional.interpolate(torch.from_numpy(plane)[None, None].cuda(),
                    size=(800, 800), mode="bilinear", align_corners=False)[0, 0]
            require(np.array_equal((y > 0).cpu().numpy(), stock),
                    f"Fused CUDA raster differs at ordinal {ordinal}, rank {rank}")
            p = y.sigmoid().cpu().numpy()
    finally:
        torch.set_deterministic_debug_mode(mode)
    stats["cuda_probability_repairs"] += 1
    return p


# Installed in this process and each Windows spawn worker only.
nora.posterior = fused_posterior
if __name__ == "__main__":
    nora_tta.main()
