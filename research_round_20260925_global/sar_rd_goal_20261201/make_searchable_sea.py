"""Construct searchable WGS84 ocean footprints and compare two independent coastline products."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import shapefile
from pyproj import Transformer
from shapely.geometry import box, mapping, shape
from shapely.ops import transform, unary_union


TO_METERS = Transformer.from_crs(4326,6933,always_xy=True).transform
TO_DEGREES = Transformer.from_crs(6933,4326,always_xy=True).transform


def mask_from_reader(reader, roi):
    window=box(*roi.bounds)
    polygons=[]
    for record in reader.iterShapes(bbox=window.bounds):
        geom=shape(record.__geo_interface__)
        if not geom.is_valid:
            geom=geom.buffer(0)
        if geom.intersects(window):
            part=geom.intersection(window)
            if not part.is_empty:
                polygons.append(transform(TO_METERS,part))
    return unary_union(polygons)


def gshhg_layer(archive,resolution,level,roi):
    prefix=f"GSHHS_shp/{resolution}/GSHHS_{resolution}_L{level}"
    streams={suffix:io.BytesIO(archive.read(prefix+"."+suffix)) for suffix in ("shp","shx","dbf")}
    with shapefile.Reader(**streams) as reader:
        return mask_from_reader(reader,roi)


def export(path, data):
    path.write_text(json.dumps({"type":"FeatureCollection","features":data}),encoding="utf8")


def feature(geom,product,source):
    return {"type":"Feature","geometry":mapping(transform(TO_DEGREES,geom)),
            "properties":{"product":product,"area_km2":geom.area/1e6,"mask":source}}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features",type=Path,required=True)
    cli.add_argument("--natural-earth",type=Path,required=True)
    cli.add_argument("--water",type=Path,required=True)
    cli.add_argument("--summary",type=Path,required=True)
    cli.add_argument("--gshhg",type=Path)
    cli.add_argument("--gshhg-water",type=Path)
    cli.add_argument("--resolution",choices=["h","f"],default="h")
    args=cli.parse_args()
    groups=defaultdict(list)
    for f in json.loads(args.features.read_text())["features"]:
        groups[f["properties"]["product"]].append(shape(f["geometry"]))
    footprints={p:unary_union(shapes) for p,shapes in groups.items()}
    roi=unary_union(list(footprints.values()))
    with shapefile.Reader(str(args.natural_earth)) as reader:
        land=mask_from_reader(reader,roi)
    projected={p:transform(TO_METERS,v) for p,v in footprints.items()}
    coastal={p:g.difference(land) for p,g in projected.items()}
    export(args.water,[feature(v,k,"Natural Earth 1:10m") for k,v in coastal.items()])
    report={k:{"searchable_before_coast_km2":v.area/1e6,
               "natural_earth_water_km2":coastal[k].area/1e6} for k,v in projected.items()}
    if args.gshhg:
        if args.gshhg_water is None:
            cli.error("--gshhg-water required with --gshhg")
        with zipfile.ZipFile(args.gshhg) as archive:
            levels={i:gshhg_layer(archive,args.resolution,i,roi) for i in range(1,5)}
        gsh_sea={p:g.difference(levels[1]) for p,g in projected.items()}
        inland=levels[2].difference(levels[3]).union(levels[4])
        export(args.gshhg_water,[feature(v,k,"GSHHG 2.3.7 "+args.resolution+" ocean") for k,v in gsh_sea.items()])
        for p,sea in gsh_sea.items():
            agree=sea.intersection(coastal[p])
            report[p].update(gshhg_ocean_km2=sea.area/1e6,
                             both_ocean_km2=agree.area/1e6,
                             ne_only_water_km2=coastal[p].difference(sea).area/1e6,
                             gshhg_only_ocean_km2=sea.difference(coastal[p]).area/1e6,
                             gshhg_inland_water_km2=projected[p].intersection(inland).area/1e6)
    result={"geographic_export":"RFC7946 WGS84 longitude latitude","area_crs":"EPSG:6933",
            "natural_earth_sha256":hashlib.sha256(args.natural_earth.read_bytes()).hexdigest(),
            "scenes":report}
    if args.gshhg:
        result["gshhg"]={"version":"2.3.7","resolution":args.resolution,
                          "sha256":hashlib.sha256(args.gshhg.read_bytes()).hexdigest()}
    args.summary.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
