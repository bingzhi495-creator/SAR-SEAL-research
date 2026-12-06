"""Fixed hydrographic follow-up for the already excluded coarse-mask A site."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Point

import coast
import study

HERE=Path(__file__).resolve().parent
FILES=("paired_lock.json","paired_results.json")


def run(data,out,verify):
    target,area,bounds=study.load_target(data)
    lon,lat=target[:2]
    dtm,proof=coast.download_dtm(coast.BOUNDS)
    row=coast.sample_raster(dtm,lon,lat,include_center=True)
    if row is None:
        raise ValueError("Predeclared local hydrographic map does not cover the original A site")
    before=json.loads((HERE/"coast.json").read_bytes())["site_comparisons"][0]
    center=row.pop("center_m_value")
    if row!=before["emodnet_2022"] or proof!=before["emodnet_receipt"]:
        raise ValueError("The originally released official hydrographic science differs")
    controls=[]
    for dist in (600,800,1200):
        for az in (90,0,270,180):
            point=study.GEO.fwd(lon,lat,az,dist)[:2]
            m=coast.sample_raster(dtm,*point,include_center=True)
            if m and m["center_m_value"] < -.5 and m["below_zero_3x3"]>=7 and area.covers(Point(*point)):
                controls.append(point)
    sites=[(lon,lat),*controls[:2]]
    lock=dict(protocol_sha256=study.receipt(HERE/"PAIRED_PROTOCOL_ZH.md"),
              coarse_original_lock_sha256=study.receipt(HERE/"lock.json"),dual_ref_mask_sha256=study.receipt(HERE/"coast.json"),
              hydrographic_controls_admitted=len(sites)-1,primary_below_minus_half_m=bool(center<-.5),
              required_control_count=1, full_two_control_lock_sha256=study.receipt(HERE/"harbor_lock.json"),case="A", original_group=study.GROUP, formal_confirmation_scored=False)
    window=None
    if center<-.5 and row["below_zero_3x3"]>=5 and len(sites)==2:
        geometry=study.calibrated(data,sites)
        if geometry:
            admit,window=study.plan(geometry,bounds,target)
            lock.update(geometry=admit,official_sources=geometry["stable_inputs"])
        else:
            lock["reason"]="Production GRD geolocation did not admit all fixed positions"
    else:
        lock["reason"]="Insufficient distinct wet control support"
    study.write(out/FILES[0],lock)
    if verify and (out/FILES[0]).read_bytes()!=(HERE/FILES[0]).read_bytes():
        raise ValueError("Independent hydrographic signal lock differs")
    print("Conditionally admitted fixed 64-pulse plan:",bool(window),flush=True)
    result=dict(lock_sha256=study.receipt(out/FILES[0]), signal=study.measure(window) if window else None,
                independently_scored_ship_count=0,independently_verified_water_area_km2=0, formal_confirmation_scored=False)
    study.write(out/FILES[1],result)
    print(json.dumps(result),flush=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    p=cli.parse_args()
    if any((HERE/f).exists()!=p.verify for f in FILES):
        raise ValueError("Existing output and verify mode disagree")
    with TemporaryDirectory(prefix="ancona_harbor_rd_",dir=p.data) as dest:
        out=Path(dest)
        run(p.data,out,p.verify)
        for f in FILES:
            if p.verify:
                if (HERE/f).read_bytes()!=(out/f).read_bytes():
                    raise ValueError(f"Independent harbor result differs in {f}")
            else:
                (out/f).replace(HERE/f)
    if p.verify:
        study.write(HERE/"paired_verification.json",dict(byte_exact={f:study.receipt(HERE/f) for f in FILES}))


if __name__=="__main__":
    main()
