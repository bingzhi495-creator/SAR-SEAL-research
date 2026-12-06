"""Recheck the only two near-time E642 positions against independent coast products."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math

import numpy as np
from PIL import Image
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union
import tifffile

import study

HERE=Path(__file__).resolve().parent
DTM="https://ows.emodnet-bathymetry.eu/wcs"
CTR="https://wmscartografia.regione.marche.it/geoserver/CTR/wms"
BOUNDS=(13.47,43.60,13.54,43.64)


def sample_raster(buf, lon, lat, include_center=False):
    with tifffile.TiffFile(BytesIO(buf)) as obj:
        tile=obj.pages[0]
        matrix=np.asarray(tile.tags[34264].value).reshape(4,4)
        if int(obj.geotiff_metadata["GeographicTypeGeoKey"]) != 4326 or int(obj.geotiff_metadata["GTRasterTypeGeoKey"]) != 1:
            raise ValueError("Expected geographic WGS84 pixel-area map")
        if matrix[0,1]!=0 or matrix[1,0]!=0 or not (matrix[0,0]>0 and matrix[1,1]<0):
            raise ValueError("Expected the official untwisted north-up raster")
        dx,dy,west,north=matrix[0,0],-matrix[1,1],matrix[0,3],matrix[1,3]
        data=tile.asarray()
        row,col=int(math.floor((north-lat)/dy)),int(math.floor((lon-west)/dx))
        if not (1<=row<data.shape[0]-1 and 1<=col<data.shape[1]-1):
            return None
        patch=data[row-1:row+2,col-1:col+2]
        valid=np.isfinite(patch)&(abs(patch)<500)
        return dict(**({"center_m_value":float(patch[1,1])} if include_center else {}),
                    grid_step_degrees=[dx,dy],center_m_binned_to_5m=(int(np.floor(patch[1,1]/5))*5
                    if valid[1,1] else None),center_sign=int(np.sign(patch[1,1])) if valid[1,1] else None,
                    valid_3x3=int(valid.sum()),below_zero_3x3=int((valid&(patch<0)).sum()),
                    above_zero_3x3=int((valid&(patch>0)).sum()))


def download_dtm(bounds):
    west,south,east,north=bounds
    r,proof=study.sources.read(DTM,2_000_000,params=dict(service="WCS",version="2.0.1",request="GetCoverage",
          coverageId="emodnet__mean_2022",subset=[f"Lat({south},{north})",f"Long({west},{east})"],format="image/tiff"))
    return r, dict(bytes=proof["bytes"],sha256=proof["sha256"],http=proof["http"])


def local_bounds(point):
    lon,lat=point
    # A large fixed-port window plus fixed geographic grid for non-port sites.
    if box(*BOUNDS).buffer(-.001).covers(Point(*point)):
        return BOUNDS
    x,y=(math.floor(v/.05)*.05 for v in (lon,lat))
    return tuple(round(n,5) for n in (x-.005,y-.005,x+.055,y+.055))


def map_sample(image,bounds,point):
    west,south,east,north=bounds
    lon,lat=point
    row,col= int((north-lat)/(north-south)*image.shape[0]),int((lon-west)/(east-west)*image.shape[1])
    if not(1<=row<image.shape[0]-1 and 1<=col<image.shape[1]-1):
        return None
    array=image[row-1:row+2,col-1:col+2].reshape(-1,3)
    return dict(pixel_center_rgb=array[4].tolist(), colors_3x3_distinct=len(np.unique(array,axis=0)),
                white_pixels_3x3=int(np.sum((array==255).all(axis=1))))


def run(data):
    _,groups=study.archive.geo(data)
    begin,end,area=groups[study.BURST]
    source,_=study.archive.fetch_member()
    initial=json.loads((study.archive.HERE/"result.json").read_bytes())
    if sha256(source).hexdigest()!=initial["archive_7z_sha256"]:
        raise ValueError("Public 7z differs from original pinned tally")
    rows,_,_=study.archive.selected_rows(source,study.archive.MID("2022-10-06T00:00:00Z"),
                                      study.archive.MID("2022-10-07T00:00:00Z"))
    records=sorted((max(begin-utc,utc-end,0),lon,lat,utc) for utc,key,lat,lon,kind in rows
                   if kind in study.archive.POSITION_TYPES and 200_000_000<=key<800_000_000
                   and max(begin-utc,utc-end,0)<=30 and area.covers(Point(lon,lat)))
    assert len(records)==2 and abs(records[0][0]-4.914)<.002 and 10<records[1][0]<=30
    ocean=data/"independent_pass_inventory/catalog_cache/ocean.json"
    local=box(*area.bounds).buffer(.06)
    sea=unary_union([q.intersection(local) for f in json.loads(ocean.read_bytes())["features"]
                    if (q:=shape(f["geometry"])).envelope.intersects(local)])
    sea_metric=transform(study.EQUAL_AREA,sea)
    by_site=[]
    for rank,(gap,lon,lat,utc) in enumerate(records,1):
        point=Point(*study.EQUAL_AREA(lon,lat))
        target=(lon,lat,utc,gap)
        sites,buffer,_,=study.prepare_wet(target,area,data)
        dtm_box=local_bounds((lon,lat))
        dtm,dp=download_dtm(dtm_box)
        render,wp=study.sources.read(CTR,2_000_000,params=dict(
            service="WMS",version="1.1.1",request="GetMap",layers="CTR2019color",srs="EPSG:4326",
            bbox=",".join(map(str,dtm_box)),width=600,height=500,format="image/png"))
        with Image.open(BytesIO(render)) as img:
            image=np.asarray(img.convert("RGB"))
        dtm_site=sample_raster(dtm,lon,lat)
        result=dict(id=rank, gap_s=round(gap,6), natural_earth_water=sea_metric.covers(point),
                    natural_earth_nearest_water_distance_100m_bin=int(sea_metric.distance(point)//100)*100,
                    natural_earth_100m_buffer=buffer,eligible_controls=max(0,len(sites)-1),
                    emodnet_2022=dtm_site,ctr_color=map_sample(image,dtm_box,(lon,lat)),
                    emodnet_receipt=dp,ctr_bytes=wp["bytes"],ctr_http=wp["http"])
        if rank==2 and len(sites)==3 and buffer and dtm_site is not None and dtm_site["center_sign"]==-1:
            geometry=study.calibrated(data,sites)
            if geometry:
                bounds,plan=study.plan(geometry,(begin,end),target)
                result.update(raw_geometry=bounds,official_sources=geometry["stable_inputs"])
                if plan is not None:
                    # The first-stage run never opens signal before both spatial branches are fixed.
                    result["eligible_fixed_rd_window"]=True
        by_site.append(result)
    return dict(protocol_sha256=study.receipt(HERE/"COAST_PROTOCOL_ZH.md"),
                published_primary_lock_sha256=study.receipt(HERE/"lock.json"),
                qualified_civilian_identity_count=0,formal_confirmation_scored=False,
                independent_verified_water_area_km2=0,site_comparisons=by_site)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    output=HERE/"coast.json"
    value=run(args.data)
    raw=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if args.verify:
        if output.read_bytes()!=raw:
            raise ValueError("Independent coast read changed aggregate")
        study.write(HERE/"coast_verification.json",dict(byte_exact=True,out_sha256=sha256(raw).hexdigest()))
    else:
        with output.open("xb") as f:
            f.write(raw)
    print(raw.decode())


if __name__=="__main__":
    main()
