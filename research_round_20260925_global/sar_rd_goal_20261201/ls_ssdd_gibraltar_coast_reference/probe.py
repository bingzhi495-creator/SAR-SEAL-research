"""Check independent source availability and conditioned nominal shoreline coverage."""
import csv
import gzip
import hashlib
import io
import json
import re
import struct
import sys
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests
import shapely
from shapely.geometry import Polygon, shape

HERE = Path(__file__).resolve().parent
REGISTRATION = HERE.parent / "ls_ssdd_gibraltar_registration"
sys.path.insert(0, str(REGISTRATION))
import source
from source import SCOPE

sys.path.insert(0, str(HERE.parent / "iss_optical_overlap_probe"))
import tiles

ARC = ("https://services7.arcgis.com/WSiUmUhlFx4CtMBB/arcgis/rest/services/"
       "GSHHS_GlobalCoastlines_HighResolution/FeatureServer/0/query")
IGN = "https://servicios.idee.es/wfs-inspire/hidrografia"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
LS = "https://earth-search.aws.element84.com/v1/search"
SARFISH = ("https://raw.githubusercontent.com/DIUx-xView/SARFish/"
           "bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv")
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
GRANULE = "G1856791004-ASF"
DIRECTORY_LENGTH = 2_338_792
START = datetime.fromisoformat("2020-06-16T18:18:12.428320+00:00")
END = datetime.fromisoformat("2020-06-16T18:18:37.425762+00:00")
RECT = (-6.28816, 34.90386, -3.15329, 36.81074)
PORT = (-5.50, 36.09, -5.33, 36.22)


def retrieve(url, params, cap, compressed=False):
    hdr={"Accept-Encoding":"gzip" if compressed else "identity"}
    with SCOPE["SOURCE"]["PublicSession"]() as s, s.get(url,params=params,
            headers=hdr,stream=True,timeout=(6,22)) as r:
        r.raise_for_status()
        b=r.raw.read(cap+1)
        if len(b)>cap:
            raise ValueError("Public query exceeds expected byte ceiling")
        if r.headers.get("Content-Encoding")=="gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(b)) as f:
                content=f.read(8_000_001)
            if len(content)>8_000_000:
                raise ValueError("Decoded public query exceeds its byte ceiling")
        else:
            content=b
        return content,{"status":r.status_code,"received_bytes":len(b),"decoded_bytes":len(content)}


def document(url, params, cap, compressed=False):
    b,h=retrieve(url,params,cap,compressed)
    return json.loads(b),h


def xystr(bounds):
    return ",".join(map(str,bounds))


def raw_geometry():
    d,h=document(CMR,{"concept_id":GRANULE},30_000)
    (item,)=d["items"]
    a=item["umm"]
    if "_8D3A" not in a["GranuleUR"]:
        raise ValueError("Wrong Level-0 catalogue record")
    polygons=[Polygon([(p["Longitude"],p["Latitude"]) for p in x["Boundary"]["Points"]])
              for x in a["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]]
    return shapely.union_all(polygons),h|{"granule":GRANULE}


def grd_outline(model):
    lines, pixels=model.grid
    outer=([(lines[0],p) for p in pixels]+[(r,pixels[-1]) for r in lines[1:]]
           +[(lines[-1],p) for p in pixels[-2::-1]]+[(r,pixels[0]) for r in lines[-2:0:-1]])
    return Polygon(model(np.asarray(outer)))


def original_boxes(author_index):
    provider=SCOPE["SOURCE"]
    start=provider["ARCHIVE_BYTES"]-DIRECTORY_LENGTH
    with Path(author_index).open("rb") as f:
        f.seek(-DIRECTORY_LENGTH,2)
        directory=f.read(DIRECTORY_LENGTH)
    with zipfile.ZipFile(io.BytesIO(directory)) as archive:
        doc=archive.getinfo("LS-SSDD-v1.0-OPEN/Annotations/15.xml")
    xml=provider["author_member"](doc,start)
    nodes=ElementTree.fromstring(xml).findall("object")
    coords=[]
    for node in nodes:
        if node.findtext("name").strip().lower()!="ship":
            raise ValueError("Unexpected source class")
        x1,y1,x2,y2=[int(node.findtext("bndbox/"+k))-1 for k in ("xmin","ymin","xmax","ymax")]
        if not(0<=x1<=x2<24000 and 0<=y1<=y2<16000):
            raise ValueError("Author box outside image")
        coords.append([[x1,y1],[x2,y1],[x2,y2],[x1,y2],[(x1+x2)/2,(y1+y2)/2]])
    if len(coords)!=248:
        raise ValueError("Author test package changed")
    return np.array(coords),{"xml_crc32":doc.CRC,"source_scene":15,"source_boxes":len(coords)}


def coast_geometry():
    params={"where":"level_=1","geometry":xystr(RECT),"geometryType":"esriGeometryEnvelope","inSR":4326}
    count,ct=document(ARC,params|{"f":"json","returnCountOnly":"true"},10_000)
    a,sh=document(ARC,params|{"f":"geojson","outSR":4326,"outFields":"OBJECTID,level_,source",
                              "maxAllowableOffset":0.00035,"geometryPrecision":6},1_500_000,True)
    if len(a["features"])!=count["count"]:
        raise ValueError("Partial shoreline collection")
    domain=shapely.box(*RECT)
    land=shapely.union_all([shapely.make_valid(shape(x["geometry"])).intersection(domain)
                           for x in a["features"]])
    return land,{"matches":count["count"],"count":ct,"geometry":sh,"server_tolerance_deg":0.00035}


def equal_area(geo):
    flattening=1/298.257223563
    a=6378137.
    eccentricity=np.sqrt(flattening*(2-flattening))
    latitude_true_scale=np.pi/6
    k=np.cos(latitude_true_scale)/np.sqrt(1-(eccentricity*np.sin(latitude_true_scale))**2)
    def project(xy):
        l, p=np.deg2rad(xy).T
        s=np.sin(p)
        z=eccentricity*s
        q=(1-eccentricity**2)*(s/(1-z*z)-np.log((1-z)/(1+z))/(2*eccentricity))
        return np.column_stack([a*k*l, a*q/(2*k)])
    return shapely.transform(shapely.segmentize(geo,.007),project)


def area_stats(author_index, land, geo, raw):
    src=(REGISTRATION/"native.json").read_bytes()
    d=json.loads(src)
    key="analytic_horizontal_flip_resize"
    accepted=d["summary"][key]
    if accepted["qualified"]!=4 or accepted["within_120_m"]!=4:
        raise ValueError("The accepted native map has changed")
    m=np.array(d["transforms"][key],dtype=float)
    boxes, label=original_boxes(author_index)
    x=boxes.reshape(-1,2)
    xx=np.column_stack([x,np.ones(len(x))])@m.T
    native=xx[:,:2]/xx[:,2:3]
    world=geo(native[:,::-1]).reshape(-1,5,2)
    if not np.isfinite(world).all():
        raise ValueError("The nominal author footprint did not cover all boxes")
    domain=raw.intersection(grd_outline(geo))
    land=land.intersection(shapely.box(*RECT))
    projected_coast=equal_area(land.boundary.difference(shapely.box(*RECT).boundary))
    land_within=equal_area(domain.intersection(land)).area/1e6
    total=equal_area(domain).area/1e6
    pts=shapely.points(world.reshape(-1,2)).reshape(-1,5)
    supported=np.all(shapely.covers(domain,pts),axis=1)
    centers=pts[:,4]
    land_centers=shapely.covers(land,centers)
    rings=shapely.polygons(world[:,:4,:])
    crossing_land=shapely.intersects(land,rings)
    coast_distance=shapely.distance(equal_area(centers),projected_coast)
    def aggregate(sel):
        return {"author_boxes":int(sel.sum()),"land_center":int((sel&land_centers).sum()),
                "water_center":int((sel&~land_centers).sum()),
                "box_intersects_land":int((sel&crossing_land).sum()),
                "center_within_shoreline_m":{str(a):int((sel&(coast_distance<=a)).sum()) for a in (50,150,250)},
                "land_center_beyond_150m":int((sel&land_centers&(coast_distance>150)).sum())}
    summary={"author":label,"native_digest_sha256":hashlib.sha256(src).hexdigest(),
            "nominal_overlap_km2":total,"land_polygon_intersection_km2":land_within,
            "marine_complement_km2":total-land_within,
            "area_projection":"WGS84 ellipsoidal cylindrical equal-area, 30 deg standard parallel",
            "all_author_boxes":aggregate(np.full(len(boxes),True)),
            "center_and_corners_inside_nominal_common_ground":aggregate(supported),
            "time_resolved_ship_truth_from_coastline":False}
    return summary, world[supported&land_centers&(coast_distance>150),4,:]


def worldcover(points):
    """Check only the land-side audit cases against actual 2020 10 m raster cells."""
    root="https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map"
    datasets={}
    cached={}
    transfers=0
    classes=[]
    get=SCOPE["s3_range"]
    for lon,lat in points:
        west=int(np.floor(lon/3)*3)
        south=int(np.floor(lat/3)*3)
        grid=f"N{south:02}W{-west:03}"
        if grid not in datasets:
            url=f"{root}/ESA_WorldCover_10m_2020_v100_{grid}_Map.tif"
            prefix,h=get(url,0,65_535)
            page=source.ifds(prefix)[0]
            dims=[page[k][2] for k in (256,257,258,259,317,322,323)]
            if dims!=[36000,36000,8,8,1,1024,1024]:
                raise ValueError("Unsupported WorldCover native raster")
            scale=struct.unpack_from("<3d",prefix,page[33550][2])
            tie=struct.unpack_from("<6d",prefix,page[33922][2])
            if list(tie[:2])!=[0.,0.] or abs(tie[3]-west)>1e-8 or abs(tie[4]-south-3)>1e-8:
                raise ValueError("WorldCover origin changed")
            offsets,counts=(source.values(prefix,page,k) for k in (324,325))
            datasets[grid]=url,h["object_bytes"],scale,tie,offsets,counts
            transfers+=len(prefix)
        url,total,scale,tie,offsets,counts=datasets[grid]
        px,py=int(np.floor((lon-tie[3])/scale[0])),int(np.floor((tie[4]-lat)/scale[1]))
        if not(0<=px<36000 and 0<=py<36000):
            raise ValueError("Image coordinate is outside the selected grid")
        number=(py//1024)*36+px//1024
        if (grid,number) not in cached:
            o,n=offsets[number],counts[number]
            if transfers+n>1_300_000:
                raise ValueError("WorldCover native audit exceeded fixed byte ceiling")
            raw,_=get(url,o,o+n-1,total)
            dec=zlib.decompressobj()
            tile=dec.decompress(raw,1024**2+1)
            if len(tile)!=1024**2 or not dec.eof or dec.unused_data:
                raise ValueError("Invalid WorldCover native class block")
            cached[grid,number]=np.frombuffer(tile,dtype="uint8").reshape(1024,1024)
            transfers+=len(raw)
        classes.append(int(cached[grid,number][py%1024,px%1024]))
    return {"case_selection":"nominal common coverage, GSHHG land center and distance beyond 150 m",
            "selected_box_centers":len(points),"true_ground_pixel_values_not_exported":True,
            "class_counts":dict(sorted(Counter(classes).items())),
            "water_class":80,"native_blocks":len(cached),"metadata_headers":len(datasets),
            "range_bytes":transfers}


def optical():
    w,s,e,n=RECT
    ring=f"{w} {s},{e} {s},{e} {n},{w} {n},{w} {s}"
    def s2(a,b):
        f=("Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL2A') and "
            f"ContentDate/Start gt {a}T00:00:00Z and ContentDate/Start lt {b}T00:00:00Z and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({ring}))')")
        v,h=document(CDSE,{"$filter":f,"$select":"Name,ContentDate","$top":100},130_000)
        if v.get("@odata.nextLink"):
            raise ValueError("Optical catalogue result was not complete")
        return dict(h,records=len(v["value"]),start_times=sorted({x["ContentDate"]["Start"] for x in v["value"]}))
    def landsat(a,b):
        v,h=document(LS,{"collections":"landsat-c2-l2","bbox":xystr(RECT),
                       "datetime":f"{a}T00:00:00Z/{b}T23:59:59Z","limit":85},450_000,True)
        if v["numberMatched"]!=len(v["features"]):
            raise ValueError("Landsat catalogue result was not complete")
        return dict(h,records=len(v["features"]),start_times=sorted({x["properties"]["datetime"] for x in v["features"]}))
    return {"sentinel2_same_utc_day":s2("2020-06-16","2020-06-17"),
            "sentinel2_neighbor_control":s2("2020-06-14","2020-06-19"),
            "landsat_same_utc_day":landsat("2020-06-16","2020-06-16"),
            "landsat_neighbor_control":landsat("2020-06-13","2020-06-23")}


def ign_port():
    srs="urn:ogc:def:crs:OGC:1.3:CRS84"
    def probe(kind):
        p={"service":"WFS","version":"2.0.0","request":"GetFeature","typeNames":"hy-p:"+kind,
           "srsName":srs,"bbox":xystr(PORT)+","+srs}
        hits,h=retrieve(IGN,p|{"resultType":"hits"},14_000)
        first,g=retrieve(IGN,p|{"count":2},135_000)
        meta=ElementTree.fromstring(hits)
        rows=ElementTree.fromstring(first)
        return kind,{"count":int(meta.attrib["numberMatched"]),"geometry_sample_returned":int(rows.attrib["numberReturned"]),
                     "hits_http":h,"geometry_http":g}
    with ThreadPoolExecutor(2) as pool:
        return dict(pool.map(probe,("LandWaterBoundary","ShorelineConstruction")))


def other_label_catalogue():
    b,h=retrieve(SARFISH,{},250_000,True)
    rows=list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
    exact=source.PRODUCT
    relevant="_033046_03D3F4"
    return h|{"published_rows":len(rows),
              "same_utc_day_grd_rows":sum("20200616T" in r["GRD_product_identifier"] for r in rows),
              "same_take_rows":sum(relevant in r["GRD_product_identifier"]+r["SLC_product_identifier"] for r in rows),
              "exact_grd_rows":sum(exact in r["GRD_product_identifier"] for r in rows)}


def astronaut():
    w,s,e,n=RECT
    z=7
    x0,y0=tiles.tile_point(w,n,z)
    x1,y1=tiles.tile_point(e,s,z)
    wanted=[(z,x,y) for x in range(int(x0),int(x1)+1) for y in range(int(y0),int(y1)+1)]
    with ThreadPoolExecutor(5) as pool:
        got=list(pool.map(lambda k:tiles.tile(*k,300_000),wanted))
    domain=shapely.box(*RECT)
    candidates={}
    for (z,x,y),(h,contents) in zip(wanted,got):
        for _,ext,features in contents:
            for p,kind,geom in features:
                if kind!=3 or not p.get("epoch_time") or not p.get("MRF"):
                    continue
                instant=datetime.fromtimestamp(p["epoch_time"],timezone.utc)
                gap=max(0.,(START-instant).total_seconds(),(instant-END).total_seconds())
                if gap>86_400:
                    continue
                footprint=tiles.ring_polygon(geom,z,x,y,ext)
                if footprint is not None and footprint.intersects(domain):
                    candidates[p["MRF"]]={"utc":instant.isoformat(),"gap_s":gap}
    return {"tiles":[h|{"xyz_zxy":list(k)} for k,(h,_) in zip(wanted,got)],
            "rect_overlap_within_24h":len(candidates),"rect_overlap_within_180s":sum(x["gap_s"]<=180 for x in candidates.values()),
            "closest_24h":min(candidates.values(),key=lambda x:x["gap_s"],default=None),
            "published_georeferenced_subset_only":True}


def main():
    with ThreadPoolExecutor(8) as p:
        refs={fun.__name__:p.submit(fun) for fun in (optical,ign_port,astronaut,other_label_catalogue)}
        land_f=p.submit(coast_geometry)
        geo_f=p.submit(source.geolocation)
        raw_f=p.submit(raw_geometry)
        land,coast_meta=land_f.result()
        geo,geo_meta=geo_f.result()
        raw,raw_meta=raw_f.result()
        counts, check_points=area_stats(sys.argv[1],land,geo,raw)
        output={"nominal":counts,"official_sources":{
            "gshhg":coast_meta,"grd":geo_meta,"raw":raw_meta}}
        try:
            output["worldcover_2020"]=worldcover(check_points)
        except (requests.RequestException,ValueError,KeyError) as e:
            output["worldcover_2020"]={"error":type(e).__name__,"detail":str(e)}
        for k,v in refs.items():
            try:
                output[k]=v.result()
            except (requests.RequestException,ValueError) as e:
                output[k]={"error":type(e).__name__}
    (HERE/"receipt.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(output))


if __name__=="__main__":
    main()
