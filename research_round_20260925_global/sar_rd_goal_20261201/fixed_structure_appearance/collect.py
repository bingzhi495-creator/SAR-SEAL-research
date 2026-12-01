"""Pair a small 2018 civil SAR cohort with agency records of subsequently removed platforms."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
import json
import math
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Point, shape
import tifffile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "tools_local"))
sys.path.insert(0, str(ROOT / "third_development_footprint"))
import shapefile
from pyproj.aoi import AreaOfInterest
from pyproj.transformer import TransformerGroup
from admit import safe_coverage

BASE = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/"
PRODUCTS = (
    "2018/6/3/IW/DV/S1A_IW_GRDH_1SDV_20180603T000940_20180603T001005_022185_026650_A1D3",
    "2018/6/15/IW/DV/S1A_IW_GRDH_1SDV_20180615T000941_20180615T001006_022360_026BC0_FC76",
    "2020/2/29/IW/DV/S1A_IW_GRDH_1SDV_20200229T000950_20200229T001015_031460_039F50_A2E2",
)
SITES_URL = "https://www.data.bsee.gov/Mapping/Files/platform.zip"
STRUCT_URL = "https://www.data.bsee.gov/Platform/Files/platstrufixed.zip"
PRIVATE = OUT / "private"
RADIUS = 48


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read_url(url, byte_range=None):
    headers, params = {}, {}
    if byte_range:
        low, high = byte_range
        headers["Range"] = f"bytes={low}-{high}"
        params["window"] = f"{low}-{high}"
    response = requests.get(url, params=params, headers=headers, timeout=(12, 60))
    response.raise_for_status()
    if byte_range:
        assert response.status_code == 206
        assert response.headers["Content-Range"].startswith(f"bytes {low}-{high}/")
        assert len(response.content) == high - low + 1
    return response.content


def registry(common):
    transform = next(t for t in TransformerGroup(4267,4326,always_xy=True,
        area_of_interest=AreaOfInterest(-93,27,-90,30)).transformers if "(81)" in t.description)
    with ZipFile(BytesIO(read_url(STRUCT_URL))) as arc:
        details = {}
        for row in arc.read(arc.namelist()[0]).decode("latin1").splitlines():
            if row[84:89].strip() != "FIXED" or not row[43:54].endswith("2019"):
                continue
            key = int(row[8:16]), int(row[81:84])
            details[key] = (datetime.strptime(row[19:30], "%d-%b-%Y").date(),
                datetime.strptime(row[43:54], "%d-%b-%Y").date(), int(row[16:18].strip() or "0"))
    with ZipFile(BytesIO(read_url(SITES_URL))) as arc:
        assert b"GCS_North_American_1927" in arc.read("platform.prj")
        files = {ext:BytesIO(arc.read(f"platform.{ext}")) for ext in ("shp","shx","dbf")}
        with shapefile.Reader(**files) as reader:
            rows = []
            occupied = []
            for feature in reader.iterShapeRecords():
                rec = feature.record.as_dict()
                installed, removed = rec["INSTALL_DA"], rec["REMOVAL_DA"]
                if not installed or installed >= date(2018,6,3) or (removed and removed < date(2018,6,15)):
                    continue
                x,y = transform.transform(*feature.shape.points[0])
                if not common.contains(Point(x,y)):
                    continue
                key = rec["COMPLEX_ID"], rec["STRUCTURE_"]
                occupied.append((key,x,y))
                if key not in details or installed >= date(2017,1,1):
                    continue
                start, end, decks = details[key]
                if installed == start and removed == end and decks >= 1:
                    rows.append(dict(key=key,lon=x,lat=y,installed=start.isoformat(),removed=end.isoformat(),decks=decks))
    # Preselect by register and spatial isolation only, before reading image values.
    candidates = []
    for row in sorted(rows, key=lambda r:r["key"]):
        xx,yy = row["lon"], row["lat"]
        nearest = min((math.hypot((x-xx)*111300*math.cos(math.radians(yy)),(y-yy)*111300)
                      for k,x,y in occupied if k!=row["key"]), default=float("inf"))
        if nearest >= 850:
            candidates.append(row)
    assert len({r["key"] for r in candidates}) == len(candidates)
    return candidates[:12], len(candidates), transform.description


def crop_channel(base, pol, rows):
    annotation = ET.fromstring(read_url(base + f"/annotation/iw-{pol}.xml"))
    cal = ET.fromstring(read_url(base + f"/annotation/calibration/calibration-iw-{pol}.xml"))
    assert annotation.findtext(".//polarisation").lower() == pol
    ctrl = annotation.findall(".//geolocationGridPoint")
    lonlat = [[float(c.findtext(k)) for k in ("longitude","latitude")] for c in ctrl]
    pixels = [[float(c.findtext(k)) for k in ("line","pixel")] for c in ctrl]
    inverse = LinearNDInterpolator(lonlat, pixels)
    cv = cal.findall(".//calibrationVector")
    cal_lines = np.array([float(v.findtext("line")) for v in cv])
    u = base + f"/measurement/iw-{pol}.tiff"
    with tifffile.TiffFile(BytesIO(read_url(u,(0,65535)))) as tiff:
        page = tiff.pages[0]
        assert page.shape == (int(annotation.findtext(".//numberOfLines")),int(annotation.findtext(".//numberOfSamples")))
        th,tw = page.tilelength,page.tilewidth
        per_row = math.ceil(page.shape[1]/tw)
        cache = {}
        out = []
        image_bytes = 65536
        for row in rows:
            center = inverse(row["lon"],row["lat"]).reshape(2)
            cy,cx = np.rint(center).astype(int)
            ys,xs = np.arange(cy-RADIUS,cy+RADIUS+1),np.arange(cx-RADIUS,cx+RADIUS+1)
            assert 0 <= ys[0] and ys[-1] < page.shape[0] and 0 <= xs[0] and xs[-1] < page.shape[1]
            chip = np.empty((len(ys),len(xs)),np.uint16)
            for y in set(ys//th):
                for x in set(xs//tw):
                    tile = int(y*per_row+x)
                    if tile not in cache:
                        first,size = page.dataoffsets[tile],page.databytecounts[tile]
                        raw = read_url(u,(first,first+size-1))
                        image_bytes += len(raw)
                        cache[tile] = page.decode(raw,tile)[0][0,:,:,0]
                    ysel,xsel = ys//th==y, xs//tw==x
                    chip[np.ix_(ysel,xsel)] = cache[tile][np.ix_(ys[ysel]%th,xs[xsel]%tw)]
            assert chip.min()>0
            horizontal = np.asarray([np.interp(xs,np.fromstring(v.findtext("pixel"),sep=" "),
                np.fromstring(v.findtext("sigmaNought"),sep=" ")) for v in cv])
            lut = np.column_stack([np.interp(ys,cal_lines,horizontal[:,j]) for j in range(len(xs))])
            power = (chip/lut)**2
            assert np.isfinite(power).all() and power.min()>0
            yy,xx = np.ogrid[-RADIUS:RADIUS+1,-RADIUS:RADIUS+1]
            d = np.hypot(yy,xx)
            high = np.max(power[d<=10])
            sky = np.quantile(power[(d>=18)&(d<=32)],.90)
            peak = np.unravel_index(np.argmax(np.where(d<=10,power,-np.inf)),power.shape)
            out.append(dict(dn=chip,power=power.astype("float32"),center=center.tolist(),
                peak=[int(q)-RADIUS for q in peak],contrast_db=float(10*np.log10(high/sky))))
    return out, dict(verified_range_status=206,range_bytes=image_bytes,tiles=len(cache),
        sampling_m=[float(annotation.findtext(".//"+k)) for k in ("azimuthPixelSpacing","rangePixelSpacing")],
        thermal_noise_correction=annotation.findtext(".//thermalNoiseCorrectionPerformed"))


def main():
    PRIVATE.mkdir(exist_ok=True)
    infos = [json.loads(read_url(BASE+p+"/productInfo.json")) for p in PRODUCTS]
    polys = [shape(j["footprint"]) for j in infos]
    common = polys[0].intersection(polys[1]).intersection(polys[2]).buffer(-.01)
    dev = list(json.loads((ROOT/"validation_reference_intake/optical_intake.json").read_text()))
    dev += list(json.loads((ROOT/"third_development_footprint/geographic_audit.json").read_text())["by_product"])
    train = list(json.loads((ROOT/"early_disjoint/admission.json").read_text())["training_products"])
    assert len(dev)==6 and len(train)==2
    for product in dev+train:
        footprint = safe_coverage(product)
        assert all(not p.intersects(footprint) for p in polys)
    rows,total,datum = registry(common)
    assert len(rows)>0
    summary = dict(prior_geometry_only=True,eligible_isolated=total,unique_sites=len(rows),crops_per_site=3,
        size_px=[97,97],pre_removal_dates=["2018-06-03","2018-06-15"],post_removal_date="2020-02-29",
        whole_external_footprints_disjoint_from_development=6,whole_external_footprints_disjoint_from_early_train=2,
        datum=datum,products={},labels="agency-registered point, local exterior unreviewed")
    data = []
    for p,info in zip(PRODUCTS, infos):
        dt = info["startTime"][:10]
        base = BASE+p
        with ThreadPoolExecutor(2) as ex:
            result = list(ex.map(lambda pol:crop_channel(base,pol,rows), ("vv","vh")))
        summary["products"][dt] = dict(product=info["id"], start=info["startTime"], end=info["stopTime"],
            vv=result[0][1],vh=result[1][1])
        for i,site in enumerate(rows):
            b = [r[0][i] for r in result]
            assert np.max(np.abs(np.subtract(b[0]["center"],b[1]["center"]))) < 0.1
            fname=f"site_{i+1:02d}_{dt}.npz"
            np.savez_compressed(PRIVATE/fname, vv_dn=b[0]["dn"],vh_dn=b[1]["dn"],
                vv_sigma0_power=b[0]["power"],vh_sigma0_power=b[1]["power"])
            data.append(dict(path=fname,site=i+1,acquisition_utc=info["startTime"],product=info["id"],
                facility=site,registered_object="historical_fixed_platform" if dt[:4]=="2018" else "previous_site_after_removal",
                label_support="point_only" if dt[:4]=="2018" else "diagnostic_unlabeled",
                raster_center_rc=b[0]["center"],vv_peak_offset_px=b[0]["peak"],vh_peak_offset_px=b[1]["peak"],
                vv_contrast_db=b[0]["contrast_db"],vh_contrast_db=b[1]["contrast_db"]))
    save(PRIVATE/"seed_manifest.json",dict(reference_vector=SITES_URL,reference_log=STRUCT_URL,records=data,
        imagery_license="Copernicus Sentinel data terms; Contains modified Copernicus Sentinel data 2018 and 2020",
        units="DN amplitude or calibrated linear sigma0 power before optional noise subtraction", datum=datum))
    for pol in ("vv","vh"):
        key = f"{pol}_contrast_db"
        arr=np.array([[r[key] for r in data if r["site"]==i+1] for i in range(len(rows))])
        # Descriptive before/after check. No labels are inferred from thresholds or the later sea image.
        summary[pol+"_contrast_db"]={"per_date_median":np.median(arr,axis=0).tolist(),
            "sites_brighter_on_both_before_than_after":int(np.sum(arr[:,:2].min(axis=1)>arr[:,2])),
            "sites_above_8dB_both_before":int(np.sum(arr[:,:2].min(axis=1)>8))}
    save(OUT/"admission.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
