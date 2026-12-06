"""Read a bounded public World Bank COG window and check marine DNB conditions."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree as ET
import json
import math
import re
import runpy
import subprocess

import numpy as np
import shapely
from shapely.geometry import shape
import tifffile

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = "https://globalnightlight.s3.amazonaws.com/"
EOG = "https://eogdata.mines.edu/wwwdata/viirs_products/"
NPP = "npp_202104/"
RAW = "S1B_IW_RAW__0SDV_20210402T042314_20210402T042346_026283_032306_8E49"
WINDOW = "npp_d20210402_t0422189_e0427575_b48859"
CONTROL = "npp_d20210402_t0427588_e0433391_b48859"
DEFAULT_LIMIT = 262144
TILE_LIMIT = 512 * 1024


def fetch(url, limit=DEFAULT_LIMIT, range_=None):
    with TemporaryDirectory(prefix="viirs_cog_range_") as tmp:
        headers = Path(tmp) / "headers"
        command = ["curl.exe", "-q", "--silent", "--show-error", "--location",
                   "--proto", "=https", "--connect-timeout", "5", "--max-time", "15",
                   "--max-filesize", str(limit), "--dump-header", str(headers)]
        if range_:
            command.extend(("--range", f"{range_[0]}-{range_[1]}"))
        command.append(url)
        call = subprocess.run(command, capture_output=True, check=True)
        body = call.stdout
        blocks = re.split(rb"\r?\n\r?\n", headers.read_bytes())
    hops, fields, host = [], {}, urlsplit(url).netloc
    for block in blocks:
        lines = block.decode("iso-8859-1").splitlines()
        if not lines or not lines[0].startswith("HTTP/"):
            continue
        hops.append(int(lines[0].split()[1]))
        fields = {k.lower(): v.strip() for line in lines[1:] if ":" in line
                  for k,v in [line.split(":",1)]}
        if fields.get("location"):
            host = urlsplit(fields["location"]).netloc or host
    if not hops or len(body)>limit:
        raise ValueError("Incomplete bounded public response")
    if range_:
        start, stop = range_
        if hops[-1]!=206 or len(body)!=stop-start+1 or not fields.get("content-range","").startswith(f"bytes {start}-{stop}/"):
            raise ValueError("Did not receive the exact requested object bytes")
    return body, dict(status_chain=hops, host=host, bytes=len(body),
                      content_type=fields.get("content-type"),
                      content_range=fields.get("content-range"), sha256=sha256(body).hexdigest())


def listing(prefix, size=80, delimiter="/"):
    args = f"?list-type=2&prefix={quote(prefix)}&delimiter={quote(delimiter)}&max-keys={size}"
    raw, receipt = fetch(ORIGIN+args)
    tree = ET.fromstring(raw)
    entries = [node.text for node in tree.findall("./{*}Contents/{*}Key")]
    folders = [node.text for node in tree.findall("./{*}CommonPrefixes/{*}Prefix")]
    if tree.findtext("./{*}IsTruncated")!="false":
        raise ValueError("ListObjectsV2 results need a complete list")
    if int(tree.findtext("./{*}KeyCount"))!=len(entries)+len(folders):
        raise ValueError("ListObjectsV2 tally differs")
    return entries, folders, receipt


def eog():
    jobs = {
        "published_example_20120401": "idn/fnl/VBD_npp_d20120401_idn_noaa_ops_v23.csv",
        "outside_mission_19900101": "global-saa/fnl/VBD_npp_d19900101_global-saa_noaa_ops_v23.csv",
        "snpp_target_20210402": "global-saa/fnl/VBD_npp_d20210402_global-saa_noaa_ops_v23.csv",
        "noaa20_target_20190610": "global-saa/fnl/VBD_j01_d20190610_global-saa_noaa_ops_v23.csv",
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(lambda path: fetch(EOG+"vbd-pub/v23/"+path,16384),jobs.values()))
    return {name: dict(path=path, disposition="login_form" if b"login-pf" in body and proof["host"]=="eogauth.mines.edu"
                       else "other", **{k:v for k,v in proof.items() if k!="sha256"})
            for (name,path),(body,proof) in zip(jobs.items(),result)}


def prefix(key):
    url = ORIGIN + key
    header, receipt = fetch(url,131072,(0,131071))
    return tifffile.TiffFile(BytesIO(header)), receipt


def window_points(page, geom):
    tie, scale = (page.tags[tag].value for tag in ("ModelTiepointTag","ModelPixelScaleTag"))
    if tuple(tie[:3]) != (0,0,0) or scale[0]!=scale[1] or page.imagewidth<=0:
        raise ValueError("Unexpected COG geolocation")
    w,s,e,n = geom.bounds
    columns = np.arange(math.ceil((w-tie[3])/scale[0]-.5), math.floor((e-tie[3])/scale[0]-.5)+1)
    rows = np.arange(math.ceil((tie[4]-n)/scale[1]-.5), math.floor((tie[4]-s)/scale[1]-.5)+1)
    rows,columns = (a.ravel() for a in np.meshgrid(rows,columns,indexing="ij"))
    xx = tie[3]+(columns+.5)*scale[0]
    yy = tie[4]-(rows+.5)*scale[1]
    keep = shapely.covers(geom,shapely.points(xx,yy))
    return rows[keep],columns[keep], [tie[3],tie[4],scale[0],page.imagelength,page.imagewidth]


def masked_tiles(key, geometry):
    tif, head = prefix(key)
    with tif:
        page = tif.pages[0]
        rows, columns, matrix = window_points(page,geometry)
        if page.tilelength!=256 or page.tilewidth!=256 or min(rows)<0 or min(columns)<0:
            raise ValueError("Unexpected COG tile geometry")
        if max(rows)>=page.imagelength or max(columns)>=page.imagewidth:
            raise ValueError("Search geometry escapes COG grid")
        tile_cols=math.ceil(page.imagewidth/page.tilewidth)
        indices=(rows//256)*tile_cols+columns//256
        tiles=sorted(set(indices.tolist()))
        def read_tile(i):
            offset,n = page.dataoffsets[i],page.databytecounts[i]
            if not 0<n<=TILE_LIMIT:
                raise ValueError("COG tile compressed length is outside the declared cap")
            body, info = fetch(ORIGIN+key,TILE_LIMIT,(offset,offset+n-1))
            data = page.decode(body,i)[0]
            if data is None:
                raise ValueError("Unexpected COG tile decode")
            return i, data.reshape(256,256), dict(tile=i, **info)
        with ThreadPoolExecutor(max_workers=6) as pool:
            obs=list(pool.map(read_tile,tiles))
        values=np.zeros(len(rows),dtype=page.dtype)
        for i, tile, _ in obs:
            take=indices==i
            values[take]=tile[rows[take] % 256,columns[take] % 256]
        return values, dict(key=key,grid=matrix,head=head,tiles=[info for _,_,info in obs],point_count=len(values))


def main(cache):
    names,folders,catalog = listing("",600)
    j01 = sorted(p for p in folders if re.fullmatch(r"j01_\d{6}/",p))
    objects,_,local = listing(NPP+"SVDNB_npp_d20210402_t042")
    mask_objects,_,mask_list = listing(NPP+WINDOW)
    _,_,negative_list=listing("npp_199001/")
    day,_,legacy=listing("j01_201906/")
    if len(objects)!=4 or len(mask_objects)!=1 or day or not j01:
        raise ValueError("Public object cohort changed")
    keys = {}
    for ident in (WINDOW,CONTROL):
        [image] = [k for k in objects if ident in k and k.endswith(".tif")]
        geodata, geo_proof = fetch(ORIGIN+image[:-3]+"json",32768)
        metadata = json.loads(geodata)
        keys[ident] = image, shape(metadata["geometry"]), geo_proof
    registry=runpy.run_path(str(ROOT/"sarfish_holdout_honduras_reference/probe.py"))["registry"]
    mother=registry(cache)[RAW]
    ocean=shapely.make_valid(shape(json.loads((cache/"ocean.json").read_bytes())["features"][0]["geometry"]))
    ocean=shapely.make_valid(ocean.simplify(.025,preserve_topology=True))
    support=mother.intersection(ocean)
    if not support.area>0:
        raise ValueError("No nominal marine denominator")
    if support.difference(keys[WINDOW][1]).area != 0 or support.intersects(keys[CONTROL][1]):
        raise ValueError("Expected contrasting published outlines")
    tasks = {"radiance":keys[WINDOW][0],"condition_mask":mask_objects[0]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = {k:pool.submit(masked_tiles,v,support) for k,v in tasks.items()}
        (radiance, rad), (condition, flags)= (result[k].result() for k in tasks)
    if rad["grid"]!=flags["grid"] or rad["point_count"]!=flags["point_count"]:
        raise ValueError("Radiance and quality masks do not use common cell centers")
    quality=condition.astype(np.uint32)
    unsigned_no_data=(quality & np.uint32(1<<31))!=0
    day=(quality>>6)&3
    defined=(np.isfinite(radiance)) & (radiance>-1.5)
    dark=defined & ~unsigned_no_data & (day==2)
    def counts(mask):
        return {str(k):int(v) for k,v in sorted(Counter(day[mask].tolist()).items())}
    adjacent, adjacent_head=prefix(keys[CONTROL][0])
    adjacent.close()
    return dict(
        target=RAW, window=WINDOW, published_interval_utc=["2021-04-02T04:22:18.9Z","2021-04-02T04:27:57.5Z"],
        public_archive=dict(root_catalogue=catalog,noaa20_201906_listing=legacy,noaa20_first_public_month=j01[0],
                            target_listing=local,mask_listing=mask_list,negative_before_launch=negative_list,
                            adjacent_geographic_control=adjacent_head,
                            metadata={ident:item[2] for ident,item in keys.items()}),
        nominal_ocean_area_degrees_squared=support.area,
        actual_pixel_reads=dict(radiance=rad,flags=flags,total_target_cells=len(quality),
                                valid_radiance_cells=int(defined.sum()), no_data_flag_cells=int(unsigned_no_data.sum()),
                                illumination_flag_all=counts(np.ones_like(dark)),
                                illumination_flag_valid_radiance_with_no_no_data_flag=counts(defined & ~unsigned_no_data),
                                nighttime_valid_cells=int(dark.sum())),
        eog=eog(),
        scoreable_area_added_km2=0,
        collection_scope="Public World Bank gridded swath; does not provide exact scan-row UTC.")
if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("ordinary_catalogue_cache",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=main(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))
