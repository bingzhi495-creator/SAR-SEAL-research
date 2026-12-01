"""Render the local paired crops with fixed polarization-specific scales and no overlaid points."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

folder = Path(__file__).resolve().parent / "private"
records = json.loads((folder/"seed_manifest.json").read_text(encoding="utf8"))["records"]
sites = sorted({r["site"] for r in records})
dates = sorted({r["acquisition_utc"][:10] for r in records})
size = 134
canvas = Image.new("RGB",(60+6*size,30+len(sites)*size),(250,247,241))
draw = ImageDraw.Draw(canvas)
for j,date in enumerate(dates):
    for k,pol in enumerate(("vv","vh")):
        draw.text((60+(j*2+k)*size,7),f"{date} {pol.upper()}",fill="black")
for i,site in enumerate(sites):
    y = 30+i*size
    draw.text((5,y+57),f"ID {site:02}",fill="black")
    for j,date in enumerate(dates):
        rec = next(r for r in records if r["site"]==site and r["acquisition_utc"].startswith(date))
        with np.load(folder/rec["path"]) as src:
            for k,(pol,low,high) in enumerate((("vv",-30,0),("vh",-36,-6))):
                db = 10*np.log10(src[f"{pol}_sigma0_power"])
                pixels = np.uint8(np.clip((db-low)/(high-low),0,1)*255)
                tile = Image.fromarray(pixels).resize((126,126),resample=Image.Resampling.NEAREST)
                canvas.paste(tile,(60+(2*j+k)*size,y))
canvas.save(folder/"review_contact.png")

def stats(numbers):
    return dict(min=float(np.min(numbers)), median=float(np.median(numbers)), max=float(np.max(numbers)))


known = [r for r in records if r["label_support"] == "point_only"]
report = dict(
    confirmed_local_arrays=0, pre_removal_points=len(known), unique_points=len(sites),
    independent_site_units=len(sites), date_groups=len(dates), diagnostics_only=len(records)-len(known),
    display="VV -30 to 0 dB; VH -36 to -6 dB; all dates share each channel's scale",
    product_range_byte_total=sum(p[k]["range_bytes"] for p in json.loads(
        (folder.parent/"admission.json").read_text(encoding="utf8"))["products"].values() for k in ("vv","vh")))
for rec in records:
    with np.load(folder/rec["path"]) as src:
        assert len(src.files)==4 and all(src[k].shape==(97,97) and np.isfinite(src[k]).all() for k in src.files)
        report["confirmed_local_arrays"]+=1
for pol in ("vv","vh"):
    vals = np.array([[next(r[f"{pol}_peak_offset_px"] for r in known
        if r["site"]==site and r["acquisition_utc"].startswith(date)) for date in dates[:2]] for site in sites])
    report[pol] = dict(nearby_peak_offset_from_registry_center_px=stats(np.linalg.norm(vals,axis=2)),
        interdate_peak_offset_difference_px=stats(np.linalg.norm(vals[:,0]-vals[:,1],axis=1)))
(folder.parent/"appearance_review.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
