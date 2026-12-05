"""Test range sensitivity to national quasi-geoid offsets, without echo reads."""

from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import zlib

import numpy as np
import requests
import tifffile


HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "gdansk_gdynia_native_geometry"
GEOID = "https://cdn.proj.org/pl_gugik_geoid2021-PL-EVRF2007-NH.tif"


def grid_range(start,stop):
    with requests.get(GEOID,headers={"Range":f"bytes={start}-{stop-1}","Accept-Encoding":"identity"},
                      auth=lambda r:r,timeout=(7,12),stream=True) as r:
        interval = r.headers.get("Content-Range")
        if r.status_code!=206 or not re.fullmatch(fr"bytes {start}-{stop-1}/\d+",interval or ""):
            raise ValueError("Unexpected grid range response")
        data = r.raw.read(stop-start+1)
    if len(data)!=stop-start:
        raise ValueError("Grid range truncated")
    return data,dict(url=GEOID,http=206,content_range=interval,bytes=len(data),sha256=sha256(data).hexdigest())


def model_values(geometries):
    head, header_receipt = grid_range(0,16_384)
    with tifffile.TiffFile(BytesIO(head)) as tin:
        p = tin.pages[0]
        if (tuple(p.shape)!=(801,1201) or p.dtype!=np.dtype("float32") or p.predictor!=3 or
                p.compression!=8 or int(p.geotiff_tags["GTRasterTypeGeoKey"])!=2):
            raise ValueError("Expected the published PL-geoid2021 floating point grid")
        dx,dy,_ = p.tags[33550].value
        ai,aj,_,lon0,lat0,_ = p.tags[33922].value
        tilex,tiley = p.tilewidth,p.tilelength
        tilecols = (p.shape[1]+tilex-1)//tilex
        addresses = [(aj+(lat0-h.centroid.y)/dy,ai+(h.centroid.x-lon0)/dx) for h in geometries]
        if not all(int(row)//tiley==int(row+1)//tiley and int(col)//tilex==int(col+1)//tilex
                   for row,col in addresses):
            raise ValueError("Interpolation would require additional tiles")
        ids = {int(y)//tiley*tilecols+int(x)//tilex for y,x in addresses}
        tile, = ids
        start,payload_size = p.dataoffsets[tile],p.databytecounts[tile]
    compressed, tile_receipt = grid_range(start,start+payload_size)
    coded = np.frombuffer(zlib.decompress(compressed),dtype=np.uint8).reshape(tiley,tilex*4)
    recovered = np.cumsum(coded,axis=1,dtype=np.uint8).reshape(tiley,4,tilex).swapaxes(1,2)
    values = np.ascontiguousarray(recovered).view(">f4").reshape(tiley,tilex)
    results = []
    for y,x in addresses:
        y,x = y%tiley,x%tilex
        j,i = int(y),int(x)
        samples = values[j:j+2,i:i+2]
        if not np.all((samples>20)&(samples<60)):
            raise ValueError("Unexpected local height anomalies")
        result = [1-y+j,y-j]@samples@[1-x+i,x-i]
        results.append(float(result))
    return results,[header_receipt,tile_receipt]


def calculate(main, hulls, production_orbit):
    src = main["sources"]
    src.EPOCH = main["EPOCH"]
    kwargs = main["GROUPS"]
    lock = json.loads((MAIN/"LOCK.json").read_bytes())
    grouped = [hulls[kwargs[rec["group"]][1]] for rec in lock["geometry"]]
    anomaly, proof = model_values(grouped)
    report = []
    for rec,hull,offset in zip(lock["geometry"],grouped,anomaly):
        times = np.array([src.sec(t) for t in rec["acquisition_utc"]])
        # This exact IW1 echo carries rank 9 and the measured nominal PRI below.
        transmit = times-9*0.0005823674372819869
        cent = hull.centroid
        heights = np.array(main["PORT_HEIGHTS"])
        old = main["xyz"](cent.x+np.zeros_like(heights),cent.y+np.zeros_like(heights),heights)
        new = main["xyz"](cent.x+np.zeros_like(heights),cent.y+np.zeros_like(heights),heights+offset)
        first,_ = main["two_way"](production_orbit,old,transmit)
        alternate,_ = main["two_way"](production_orbit,new,transmit)
        change = alternate-first
        bins = change/rec["slant_sample_spacing_m"]
        report.append(dict(group=rec["group"],height_anomaly_m=offset,nominal_height_m=list(heights),
            shifted_two_way_range_m=[float(change.min()),float(change.max())],
            shifted_range_samples=[float(bins.min()),float(bins.max())],
            shifts_outside_nominal_ten_sample_center=bool(np.all(abs(bins)>10))))
    payload = dict(source_receipts=proof,metadata_bytes=sum(x["bytes"] for x in proof),sensitivity=report,
                   historical_geometry_rights="OpenStreetMap contributors, ODbL", signal_bytes=0,
                   original_scores_recomputed=False,plane_approximation="Anomaly added to each declared nominal normal height")
    (HERE/"receipt.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main = runpy.run_path(str(MAIN/"measure.py"))
    src = main["sources"]
    src.EPOCH,src.ORBIT,src.ORBIT_FILE = main["EPOCH"],main["ORBIT"],main["ORBIT_FILE"]
    orbit,_ = src.orbit()
    hulls,_ = main["historical_hulls"]()
    calculate(main,hulls,orbit)
