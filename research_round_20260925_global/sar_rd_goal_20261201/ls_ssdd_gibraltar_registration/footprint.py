"""Check only anonymous counts against the matching Level-0 catalogue polygon."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile
from xml.etree import ElementTree

import numpy as np
import shapely
from shapely.ops import orient

import source
from register import GEOD, points, save

HERE = Path(__file__).resolve().parent
NAME = "S1A_IW_RAW__0SDV_20200616T181808_20200616T181841_033046_03D3F4_8D3A"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
GRANULE = "G1856791004-ASF"
DIRECTORY = 2_338_792


def read_labels():
    provider = source.SCOPE["SOURCE"]
    end = provider["ARCHIVE_BYTES"]
    begin = end-DIRECTORY
    zone = provider["archive_range"](begin,end-1)
    with zipfile.ZipFile(io.BytesIO(zone)) as bundle:
        member = bundle.getinfo("LS-SSDD-v1.0-OPEN/Annotations/15.xml")
    buf = provider["author_member"](member,begin)
    root = ElementTree.fromstring(buf)
    count = len(root.findall("object"))
    if count != 248:
        raise ValueError("Author's test scene count changed")
    boxes = []
    for object in root.findall("object"):
        if object.findtext("name").strip().lower()!="ship":
            raise ValueError("Unexpected author class")
        b=object.find("bndbox")
        x1,y1,x2,y2=[int(b.findtext(k))-1 for k in ("xmin","ymin","xmax","ymax")]
        if not (0<=x1<=x2<24000 and 0<=y1<=y2<16000):
            raise ValueError("Author box exceeded JPEG bounds")
        boxes.append([[x1,y1],[x2,y1],[x2,y2],[x1,y2],[(x1+x2)/2,(y1+y2)/2]])
    return np.asarray(boxes),dict(author_directory_bytes=DIRECTORY,annotation_sha256=sha256(buf).hexdigest(),
                                  annotation_crc32=member.CRC)


def outline(geo):
    # Include every edge of the official pixel-domain lattice.
    y, x = geo.grid
    bound = ([(y[0], a) for a in x]+[(a,x[-1]) for a in y[1:]]
             +[(y[-1],a) for a in x[-2::-1]]+[(a,x[0]) for a in y[-2:0:-1]])
    return shapely.Polygon(geo(np.asarray(bound)))


def read_raw_catalogue():
    blob,h = source.SCOPE["SOURCE"]["bounded"](CMR,50_000,params={"concept_id":GRANULE})
    if h["status"]!=200:
        raise ValueError("No current exact official Level-0 record")
    item, = json.loads(blob)["items"]
    umm = item["umm"]
    if umm["GranuleUR"] not in (NAME, NAME+"-RAW"):
        raise ValueError("Expected the exact LS-SSDD-15 RAW granule")
    geometries = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    polygons = [shapely.Polygon([(p["Longitude"],p["Latitude"]) for p in a["Boundary"]["Points"]]) for a in geometries]
    return shapely.union_all(polygons), dict(granule=GRANULE, granule_ur=umm["GranuleUR"], cmr_bytes=len(blob))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native_validation",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("Use a new footprint receipt")
    native_bytes = a.native_validation.read_bytes()
    native = json.loads(native_bytes)
    model_id = "analytic_horizontal_flip_resize"
    accepted = native["summary"][model_id]
    if accepted["qualified"]<4 or accepted["within_120_m"]!=accepted["qualified"]:
        raise ValueError("The fixed native mapping is not admitted")
    model = np.array(native["transforms"][model_id])
    geo, meta = source.geolocation()
    raw, raw_receipt = read_raw_catalogue()
    cog = outline(geo)
    overlap = cog.intersection(raw)
    if not cog.is_valid or not raw.is_valid:
        raise ValueError("Invalid catalogue polygon")
    print("Mapping and official polygons evaluated before opening author ship boxes.",flush=True)
    boxes, authors = read_labels()
    native_xy=points(model,boxes.reshape(-1,2))
    world=geo(native_xy[:,::-1]).reshape(-1,5,2)
    if not np.isfinite(world).all():
        raise ValueError("A mapped author's pixel rectangle did not have source grid support")
    inside_centers = int(shapely.covers(raw,shapely.points(world[:,4,:])).sum())
    inside_corners = int(shapely.covers(raw,shapely.points(world[:,:4,:].reshape(-1,2))).reshape(-1,4).all(axis=1).sum())
    # Use the ellipsoid for scene area; these remain nominal geographical footprints.
    area=lambda g:abs(GEOD.geometry_area_perimeter(orient(g))[0])/1e6
    save(a.output,dict(protocol_sha256=sha256((HERE/"FOOTPRINT_PROTOCOL_ZH.md").read_bytes()).hexdigest(),
         native_validation_sha256=sha256(native_bytes).hexdigest(), code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
         author=authors, geolocation=meta, raw_catalogue=raw_receipt, box_count=len(world),
         finite_box_centers=len(world), box_centers_inside_nominal_level0=inside_centers,
         all_four_corners_inside_nominal_level0=inside_corners, cog_nominal_km2=area(cog),
         raw_nominal_km2=area(raw), nominal_overlap_km2=area(overlap),
         actual_rd_searched_km2=None, independent_rd_scored=False))


if __name__=="__main__":
    main()
