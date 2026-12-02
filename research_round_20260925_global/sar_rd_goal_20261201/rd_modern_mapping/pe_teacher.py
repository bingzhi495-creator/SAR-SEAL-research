"""Load the official PE-Core-T16-384 visual tower using only ordinary local files.

Place PE-Core-T16-384.pt from https://huggingface.co/facebook/PE-Core-T16-384
at MODEL_COMMIT in model_dir. Under model_dir/upstream, place the five CODE paths
from https://github.com/facebookresearch/perception_models at CODE_COMMIT.
Meta releases the checkpoint and its official PE code under Apache-2.0.
The CPU evaluation used torch 2.2.2, torchvision 0.17.2, einops 0.8.1, timm
1.0.15 and safetensors 0.4.5. The last three may reside in model_dir/deps.
The author code imports huggingface_hub, but model instantiation is offline.
To reproduce the smoke test, run this module with the local model_dir argument.
"""
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

MODEL = "PE-Core-T16-384"
WEIGHTS = "868f89f066b7c1ae51add02d2cb7b925fd051076282773f2ec3c71359fbdaf3b"
CODE_COMMIT = "3e352cca660658d4b5c90f42a7808b11469e4c66"
MODEL_COMMIT = "8b4722741a516c18e7d311f158f13c600fea6c78"
CODE = {
    "core/vision_encoder/pe.py":"36b62204c4cf12a709946facce2df8980e0880bf06deb6e49a2aa288158c3d53",
    "core/vision_encoder/rope.py":"85a16113138f26389ea35fccd313f2aca12945c7ed2eb24e5d52dbe680dad121",
    "core/vision_encoder/config.py":"37c10ea7b68889241c8d9ebce27c62577c7379a33c444f9b0129bc90946aaff5",
    "core/vision_encoder/transforms.py":"ded9fdbd3a2e3a1d46e05d83f64074281e9c3b6f630257d051308d27e74bd7d3",
    "LICENSE.PE":"c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}

def file_sha256(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024),b""):
            checksum.update(block)
    return checksum.hexdigest()

def patch_mean(model, normalized_rgb):
    patches = model.forward_features(normalized_rgb, norm=False, layer_idx=-1, strip_cls_token=True)
    return patches.mean(dim=1)

def load_teacher(model_dir):
    """Return frozen model, input side, RGB mean/std, and the patch-vector readout."""
    folder = Path(model_dir)
    upstream = folder/"upstream"
    for name, expected in CODE.items():
        if file_sha256(upstream/name) != expected:
            raise ValueError(f"Unexpected upstream revision or file contents in {name}")
    weights = folder/f"{MODEL}.pt"
    if weights.stat().st_size != 278284008 or file_sha256(weights) != WEIGHTS:
        raise ValueError("The local checkpoint differs from the pinned official PE release.")
    # The official code imports the Hub library. Only the local checkpoint is used.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    sys.path[:0] = [str(upstream),str(folder/"deps")]
    pe = importlib.import_module("core.vision_encoder.pe")
    if Path(pe.__file__).resolve() != (upstream/"core/vision_encoder/pe.py").resolve():
        raise ImportError("A different Perception Encoder package is already loaded.")
    model = pe.VisionTransformer.from_config(MODEL,pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    for wrapper in ("state_dict","weights"):
        if wrapper in state:
            state = state[wrapper]
            break
    vision = {k.removeprefix("module.").removeprefix("visual."):v for k,v in state.items()
              if k.removeprefix("module.").startswith("visual.")}
    model.load_state_dict(vision,strict=True)
    model.eval().requires_grad_(False)
    return model, 128, (0.5,)*3, (0.5,)*3, patch_mean

def check(model_dir):
    """Test native, interpolated, and rectangular grids using two deterministic images."""
    import json
    from importlib.metadata import version

    torch.set_num_threads(3)
    model, side, mean, std, encode = load_teacher(model_dir)
    axis = torch.linspace(-1.,1.,64)
    row,col = torch.meshgrid(axis,axis,indexing="ij")
    raw = (0.2*row + torch.exp(-((row+.4)**2+(col-.25)**2)*16)).clamp(-1,1)
    images = torch.stack((raw,raw.flip(1))).unsqueeze(1).expand(-1,3,-1,-1)
    checks = []
    with torch.inference_mode():
        for h,w in [(384,384),(256,256),(128,128),(128,256)]:
            im = F.interpolate(images,size=(h,w),mode="bilinear",align_corners=False)
            grid_h,grid_w = h//16,w//16
            emb = model._sample_abs_posemb(grid_h,grid_w)[0]
            reference = model.positional_embedding
            if (h,w)==(384,384):
                torch.testing.assert_close(emb,reference,rtol=0,atol=0)
            # Independently reproduce bilinear sampling at three exact token positions.
            errors = []
            for y,x in ((0,0),(grid_h//2,grid_w//2),(grid_h-1,grid_w-1)):
                v = ((y+.5)*24/grid_h-.5)
                u = ((x+.5)*24/grid_w-.5)
                a,b = int(v),int(u)
                index = reference[1:].reshape(24,24,-1)
                expected = sum(weight*index[min(23,iy),min(23,ix)] for iy,wy in [(a,1-(v-a)),(a+1,v-a)]
                               for ix,wx in [(b,1-(u-b)),(b+1,u-b)] for weight in [wy*wx])
                errors.append(float((expected-emb[1+y*grid_w+x]).abs().max()))
            assert torch.equal(emb[0],reference[0]) and max(errors)<1.e-5
            features = model.forward_features(im,norm=False,strip_cls_token=True)
            assert features.shape==(2,grid_h*grid_w,192) and features.isfinite().all()
            mean_features = encode(model,im)
            torch.testing.assert_close(features.mean(1),mean_features)
            contrast = float(torch.linalg.vector_norm(mean_features[0]-mean_features[1]))
            assert contrast>1.e-4
            checks.append(dict(input_shape=[h,w],patch_token_shape=list(features.shape),
                               maximum_position_error=max(errors),image_pair_l2_difference=contrast))
    out = dict(model=MODEL,source_revision=CODE_COMMIT,weight_revision=MODEL_COMMIT,weight_sha256=WEIGHTS,
               complete_checkpoint_bytes=278284008,strictly_loaded_visual_state_tensors=len(model.state_dict()),
               frozen_visual_parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
               evaluation_side=side,mean=mean,std=std,readout="mean of final residual patch tokens before ln_post, excluding CLS",
               dependencies={p:version(p) for p in ("torch","torchvision","einops","timm","safetensors","huggingface_hub")},
               license="Apache-2.0",smoke_input="two deterministic synthetic asymmetric images; no measurement or identity labels",checks=checks)
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=="__main__":
    check(sys.argv[1])
