"""Bounded anonymous historical Sentinel-1 GRD provider for Horten–Moss."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
from time import sleep
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
import requests
from scipy.interpolate import LinearNDInterpolator
import shapely
import tifffile

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GRID = PUBLIC / "horten_311802_blind_grid_geometry"
DENSE = PUBLIC / "horten_311802_dense_blind_grid"
CATALOG = "https://earth-search.aws.element84.com/v1/search"
AWS = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"
BOX = "10.480,59.405,10.667,59.440"
TARGET = "S1D_IW_GRDH_1SDV_20261206T165347_20261206T165412_005787_00B231_FC59"
MAIN = ("S1D_IW_GRDH_1SDV_20261124T165348_20261124T165413_005612_00AC24_CF89",
        "S1D_IW_GRDH_1SDV_20261112T165348_20261112T165413_005437_00A613_591B")
CROSS_PLATFORM = "S1C_IW_GRDH_1SDV_20261130T165324_20261130T165349_010569_015236_EB12"
POLARIZATIONS = ("vh", "vv")
CAP = 20_000_000
PREFIX = 65_536
SHIFTS = np.array(((0,0),(400,0),(-400,0)))
STENCIL = np.stack(np.meshgrid(np.arange(-160,161,20),np.arange(-160,161,20)),axis=-1).reshape(-1,2)
CENTRE = (abs(STENCIL)<=40).all(axis=1)
RING = np.isin(np.sum(STENCIL**2,axis=1),np.arange(80**2,160**2+1))
STENCIL = STENCIL[CENTRE | RING]
CENTRE = (abs(STENCIL)<=40).all(axis=1)
RING = ~CENTRE
STENCIL_CENTRE = np.flatnonzero(np.all(STENCIL==0,axis=1))[0]


def get(url, cap, *, params=None, span=None):
    options = {"Accept-Encoding":"identity"}
    if span is not None:
        options["Range"] = f"bytes={span[0]}-{span[1]}"
    for attempt in range(3):
        try:
            with requests.get(url, params=params, headers=options, auth=lambda r:r,
                              allow_redirects=False, stream=True, timeout=(8,17)) as response:
                expected = 206 if span is not None else 200
                cr = response.headers.get("Content-Range")
                if response.status_code != expected:
                    raise RuntimeError(f"Public asset response {response.status_code}: {url}")
                body = response.raw.read(cap+1)
                if len(body)>cap:
                    raise ValueError(f"Public metadata/read exceeds budget: {url}")
                if span is not None and (len(body)!=span[1]-span[0]+1 or
                        re.fullmatch(rf"bytes {span[0]}-{span[1]}/\d+", cr or "") is None):
                    raise ValueError("Public asset did not return the exact approved range")
                return body,dict(url=response.url,bytes=len(body),status=response.status_code,
                                 content_range=cr,sha256=sha256(body).hexdigest())
        except requests.RequestException:
            if attempt==2:
                raise
            sleep(.5+attempt)


def inventory():
    body, proof = get(CATALOG,420_000,params=dict(collections="sentinel-1-grd",bbox=BOX,
                       datetime="2026-10-22T00:00:00Z/2026-12-06T23:59:59Z",limit=100))
    adverts = json.loads(body)
    if adverts.get("numberMatched")!=len(adverts["features"]) or adverts.get("numberReturned")!=len(adverts["features"]):
        raise ValueError("Catalogue is incomplete at the bounded collection query")
    found = {x["id"]:x for x in adverts["features"]}
    examples = (TARGET,*MAIN,CROSS_PLATFORM)
    result = {}
    for name in examples:
        row = found[name.rsplit("_",1)[0]]
        p = row["properties"]
        assert (p["sat:relative_orbit"],p["sat:orbit_state"],p["sar:instrument_mode"],
                p["platform"]) == (146,"ascending","IW",("sentinel-1c" if name==CROSS_PLATFORM else "sentinel-1d"))
        assert set(p["sar:polarizations"])=={"VV","VH"}
        paths = {}
        for pol in POLARIZATIONS:
            parsed = urlsplit(row["assets"][pol]["href"])
            if parsed.scheme!="s3" or parsed.netloc!="sentinel-s1-l1c" or f"/{name}/measurement/" not in parsed.path:
                raise ValueError("Unexpected exact public COG path")
            paths[pol] = AWS + parsed.path
        result[name] = dict(urls=paths,start=p["start_datetime"],stop=p["end_datetime"],
                            platform=p["platform"],absolute_orbit=p["sat:absolute_orbit"],
                            relative_orbit=p["sat:relative_orbit"],direction=p["sat:orbit_state"], product=name)
    t = lambda item: datetime.fromisoformat(item["start"].replace("Z","+00:00"))
    origin = t(result[TARGET])
    ages = [round((origin-t(result[name])).total_seconds()/86400,5) for name in MAIN]
    assert ages==sorted(ages) and all(0<a<45 for a in ages)
    return result,proof,ages


def native_geometry(xml, coords):
    """Map ground points with the official geolocation tie cells, then invert bilinearly."""
    records = np.asarray(sorted((int(n.findtext("line")),int(n.findtext("pixel")),
             float(n.findtext("longitude")),float(n.findtext("latitude")))
             for n in xml.findall(".//geolocationGridPoint")))
    rr,cc = np.unique(records[:,0]),np.unique(records[:,1])
    ties = records[:,2:].reshape(len(rr),len(cc),2)
    y,x = np.meshgrid(rr,cc,indexing="ij")
    assert np.array_equal(records[:,:2],np.column_stack((y.ravel(),x.ravel())))
    estimate = LinearNDInterpolator(records[:,2:],records[:,:2])(coords)
    valid = np.isfinite(estimate).all(1)
    loc = estimate[valid]
    for _ in range(3):
        j = np.clip(np.searchsorted(rr,loc[:,0])-1,0,len(rr)-2)
        k = np.clip(np.searchsorted(cc,loc[:,1])-1,0,len(cc)-2)
        dy,dx = rr[j+1]-rr[j],cc[k+1]-cc[k]
        wy,wx = (loc[:,0]-rr[j])/dy,(loc[:,1]-cc[k])/dx
        a,b,c,d = ties[j,k],ties[j,k+1],ties[j+1,k],ties[j+1,k+1]
        top = a+(b-a)*wx[:,None]
        bottom = c+(d-c)*wx[:,None]
        jac0 = (bottom-top)/dy[:,None]
        jac1 = ((b-a)*(1-wy[:,None])+(d-c)*wy[:,None])/dx[:,None]
        delta = coords[valid]-top-(bottom-top)*wy[:,None]
        jac = np.stack((jac0,jac1),axis=2)
        loc += np.linalg.solve(jac,delta[...,None])[...,0]
    estimate[valid] = loc
    return estimate


def map_asset(item, pol, xy):
    url = item["urls"][pol]
    annotation_url = url.split("/measurement/")[0]+f"/annotation/iw-{pol}.xml"
    metadata, proof = get(annotation_url,2_300_000)
    xml = ET.fromstring(metadata)
    head = xml.find(".//adsHeader")
    assert (head.findtext("missionId"),head.findtext("polarisation"),int(head.findtext("absoluteOrbitNumber"))) == (
        "S1D" if item["platform"]=="sentinel-1d" else "S1C",pol.upper(),item["absolute_orbit"])
    header, head_proof = get(url,PREFIX,span=(0,PREFIX-1))
    tif = tifffile.TiffFile(BytesIO(header))
    page = tif.pages[0]
    height,width = map(int,page.shape)
    assert (height,width) == tuple(int(xml.findtext(".//"+key)) for key in ("numberOfLines","numberOfSamples"))
    assert page.is_tiled and page.dtype==np.dtype("uint16")
    inverse = Transformer.from_crs("EPSG:25832","EPSG:4326",always_xy=True)
    coords = np.column_stack(inverse.transform(*xy.T))
    guesses = native_geometry(xml, coords)
    supported = np.isfinite(guesses).all(axis=1)
    native = np.rint(np.nan_to_num(guesses,nan=-100)).astype(int)
    y,x = native.T
    supported &= (y>=0)&(x>=0)&(y<height)&(x<width)
    hh,ww = page.tilelength,page.tilewidth
    across = (width+ww-1)//ww
    index = (y//hh)*across+(x//ww)
    index[~supported]=-1
    indices = [int(i) for i in np.unique(index) if i>=0]
    sizes = {i:int(page.databytecounts[i]) for i in indices}
    assert all(0<n<=4_000_000 for n in sizes.values())
    tax = xml.findtext(".//thermalNoiseCorrectionPerformed")
    report = dict(annotation=proof,tiff_header=head_proof,in_image_points=int(supported.sum()),
                  image_shape=[height,width],tiles_requested=len(indices),
                  thermal_noise_preprocessed=tax, tile_planned_bytes=sum(sizes.values()))
    return {"page":page,"file":tif,"url":url,"index":index,"y":y%hh,"x":x%ww,
            "sizes":sizes,"report":report}


def decode_asset(asset):
    dn = np.full(len(asset["index"]),np.nan)
    proven = []
    for tile,n in asset["sizes"].items():
        a = asset["page"].dataoffsets[tile]
        payload,proof = get(asset["url"],n,span=(a,a+n-1))
        sample,_,_ = asset["page"].decode(payload,tile)
        selected = asset["index"]==tile
        d = sample[0,asset["y"][selected],asset["x"][selected],0]
        dn[selected] = np.where(d>0,d.astype(float)**2,np.nan)
        proven.append(proof)
    asset["file"].close()
    return dn,asset["report"]|dict(measurement_tile_bytes=sum(x["bytes"] for x in proven),
                  positive_dn_points=int(np.isfinite(dn).sum()),tiles=proven)


def windows_for(dn,banks,counts):
    windows = np.full(banks.shape,np.nan)
    good = banks>=0
    windows[good] = dn[banks[good]]
    centre, ring = windows[...,CENTRE],windows[...,RING]
    support = (np.isfinite(centre).sum(-1)==counts[...,0]) & (np.isfinite(ring).sum(-1)==counts[...,1])
    support &= (counts[...,0]>=(int(CENTRE.sum())+1)//2) & (counts[...,1]>=(int(RING.sum())+1)//2)
    support &= np.isfinite(windows[...,STENCIL_CENTRE])
    return windows,support


def xy_from_rows(rows):
    if isinstance(rows,np.ndarray):
        ll = np.asarray(rows,dtype=float)
    else:
        ll = np.asarray([(r.longitude,r.latitude) for r in rows],dtype=float)
    if ll.ndim != 2 or ll.shape[1]!=2 or not len(ll) or not np.isfinite(ll).all():
        raise ValueError("Expected an explicit table of grid longitude/latitude points")
    assert np.all((ll[:,0]>=10.47)&(ll[:,0]<=10.68)&(ll[:,1]>=59.40)&(ll[:,1]<=59.45))
    m = Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
    return np.column_stack(m.transform(*ll.T))


def apply_history(consumer, *, rows, historical_water=None, include_cross_platform=False):
    """Call consumer(history, context) once with projected 20 m DN² windows in RAM."""
    xy = xy_from_rows(rows)
    if historical_water is None:
        historical_water,water_receipt = runpy.run_path(str(GRID/"geometry.py"))["source_shapes"]()
    else:
        water_receipt = None
    xyz = xy[:,None,None,:]+SHIFTS[None,:,None,:]+STENCIL[None,None,:,:]
    rounded = np.round(xyz,3)
    points,inverse = np.unique(rounded.reshape(-1,2),axis=0,return_inverse=True)
    banks = inverse.reshape(xyz.shape[:-1])
    water = shapely.covers(historical_water,shapely.points(points))
    banks = np.where(water[banks],banks,-1)
    counts = np.stack(((banks[...,CENTRE]>=0).sum(-1),(banks[...,RING]>=0).sum(-1)),axis=-1)
    admitted = (banks[...,STENCIL_CENTRE]>=0) & (counts[...,0]>=(int(CENTRE.sum())+1)//2)
    admitted &= counts[...,1]>=(int(RING.sum())+1)//2
    banks = np.where(admitted[...,None],banks,-1)
    relevant = np.asarray(sorted(set(banks[banks>=0])),dtype=int)
    adjust = np.full(len(points),-1,dtype=int)
    adjust[relevant] = np.arange(len(relevant))
    banks = np.where(banks>=0,adjust[banks],-1)
    catalog, catalog_proof, ages = inventory()
    periods = (*MAIN,CROSS_PLATFORM) if include_cross_platform else MAIN
    with ThreadPoolExecutor(6) as work:
        jobs = {(name,pol):work.submit(map_asset,catalog[name],pol,points[relevant])
                for name in periods for pol in POLARIZATIONS}
        planned = {key:value.result() for key,value in jobs.items()}
        budget = sum(PREFIX+sum(v["sizes"].values()) for v in planned.values())
        if budget>CAP:
            raise ValueError(f"Actually required historical data plane exceeds {CAP} bytes: requesting {budget}")
        fetched = dict(zip(planned,work.map(decode_asset,planned.values()),strict=True))
    assembled = {}
    reads = {}
    for name in periods:
        arms = {}
        channels = {}
        for pol in POLARIZATIONS:
            dn,proof = fetched[name,pol]
            power,supported = windows_for(dn,banks,counts)
            arms[pol] = {"power_dn2":power,"supported":supported}
            channels[pol] = proof | dict(usable_windows_by_arm=supported.sum(axis=0).tolist())
        assembled[name] = arms
        reads[name] = catalog[name]|dict(channels=channels)
    measured = sum(x[1]["measurement_tile_bytes"]+PREFIX for x in fetched.values())
    if measured!=budget:
        raise ValueError("Planned historical on-wire measurement bytes did not close")
    context = dict(centre_mask=CENTRE,ring_mask=RING,arm_names=("origin","east400m","west400m"),history_names=periods,
                   history_primary_names=MAIN)
    consumer(assembled,context)
    return dict(metadata=catalog_proof,water_receipt=water_receipt,history_count=len(MAIN),products=reads,
                cross_platform_catalogue=catalog[CROSS_PLATFORM],target_catalogue=catalog[TARGET],
                history_age_days_approx=ages,grid_input_count=len(xy),admitted_water_windows_by_arm=admitted.sum(axis=0).tolist(),
                water_sample_points=len(relevant),centre_samples_per_window=int(CENTRE.sum()),
                ring_samples_per_window=int(RING.sum()),historical_cog_bytes=measured,cog_science_byte_cap=CAP,
                threshold_domain="relative 10*log10(DN^2 max centre / median ring), not absolute sigma0",
                protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),ais_bytes=0,raw_rd_bytes=0)


def measure(rows, *, historical_water=None):
    """Return [row, origin/east/west] minimum historical VH contrast and a source receipt."""
    output = []

    def receive(history, context):
        values = []
        for name in context["history_primary_names"]:
            record = history[name]["vh"]
            power = record["power_dn2"]
            keep = record["supported"]
            contrast = np.full(keep.shape,np.nan)
            good = power[keep]
            contrast[keep] = 10*np.log10(np.nanmax(good[:,CENTRE],axis=1) /
                                         np.nanmedian(good[:,RING],axis=1))
            values.append(contrast)
        output.append(np.minimum.reduce(values))

    receipt = apply_history(receive,rows=rows,historical_water=historical_water)
    result, = output
    receipt["common_three_arms_two_periods_rows"] = int(np.isfinite(result).all(axis=1).sum())
    receipt["finite_two_period_rows_by_arm"] = np.isfinite(result).sum(axis=0).tolist()
    return result,receipt


if __name__=="__main__":
    route = argparse.ArgumentParser(description=__doc__)
    route.add_argument("output",type=Path)
    opts=route.parse_args()
    grid = runpy.run_path(str(DENSE/"geometry.py"))
    reports = []
    grid["apply_to_grid"](lambda rows,_metadata: reports.append(measure(rows)[1]))
    report, = reports
    with opts.output.open("xb") as out:
        out.write((json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
