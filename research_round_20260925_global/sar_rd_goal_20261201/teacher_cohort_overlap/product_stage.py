"""Verify a materialized two-stage SNAP product and run the pinned image/teacher stage on its own folder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
TEACHER=HERE.parent/"denmark_sar_teacher"
sys.path.insert(0,str(TEACHER))
from verify_orbit import run as verify

DAYS=("20200719","20200724")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def process(day,stage,gpu_python,variant):
    source=HERE/"private"/day
    work=source/"official" if variant=="official" else source
    work.mkdir(exist_ok=True)
    manifest=source/"product.SAFE/manifest.safe"
    orbit=HERE/"private/auxiliary/Orbits"
    if not (source/"ground_orbit_check.json").is_file():
        raise ValueError("Two-stage SNAP and end-of-write checks are still pending")
    p=verify(source/"precise.dim",orbit,manifest)
    g=verify(source/"ground.dim",orbit,manifest)
    if not (p==g and g["source_manifest_identity_checked"]):
        raise ValueError("Precise and terrain-corrected metadata must reproduce the same source orbit")
    out=dict(day=day,source=read(HERE/"measured_source.json")[day]["product"],
        source_and_ground_orbit=g,standard_terrain_processing="two materialized products; 20 m bilinear SRTM GL1",
        missing_publisher_DEM_tiles=len(read(HERE/("aux_"+day+".json"))["missing_publisher_tiles"]))
    if stage=="project":
        epsg=read(HERE/("aux_"+day+".json"))["epsg"]
        cmd=[sys.executable,str(TEACHER/"project.py"),"--work",str(work),"--utm-epsg",str(epsg)]
        if variant=="official":
            cmd.extend(["--source-work",str(source),"--recipe","reference"])
        else:
            cmd.extend(["--recipe","legacy"])
        subprocess.run(cmd,check=True)
    image=read(work/"image.json")
    for k in ("source_pixel_grid","shape","epsg","terrain_correction_m","final_spacing_m","post_dB_reprojection","data_type","valid_pixel_counts"):
        out[k]=image[k]
    if stage=="detect":
        if gpu_python is None:
            raise ValueError("Supply the established CUDA Python runtime")
        subprocess.run([str(gpu_python),str(TEACHER/"scan.py"),"--work",str(work),"--model-cache",str(TEACHER/"private")],check=True)
        scanned=read(work/"scan.json")
        out["scan"]={k:scanned[k] for k in ("tiles","extent","tile_size","overlap","half_precision","rotation_180","fit_scene_ids",
                     "validation_fold_77","strict_weight_keys","model_input")}
        if out["scan"]["extent"]!=image["shape"] or not out["scan"]["strict_weight_keys"]:
            raise ValueError("Teacher scan does not match processed image")
    out["variant"]=variant
    if variant=="official":
        out["projection_details"]={k:v for k,v in image.items() if k not in out and k!="affine"}
    prefix="processing_official_" if variant=="official" else "processing_"
    save(HERE/(prefix+day+".json"),out)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("day",choices=DAYS)
    cli.add_argument("stage",choices=("project","detect"))
    cli.add_argument("--gpu-python",type=Path)
    cli.add_argument("--variant",choices=("official","legacy"),default="legacy")
    args=cli.parse_args()
    process(args.day,args.stage,args.gpu_python,args.variant)
