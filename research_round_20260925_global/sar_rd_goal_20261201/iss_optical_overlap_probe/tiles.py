"""Inspect publicly served NASA astronaut image map tiles without collecting images."""
import gzip
import math
import struct

import requests
from shapely.geometry import Polygon
from shapely.validation import make_valid

TILE_URI = "https://eol.jsc.nasa.gov/images/MapTiles/footprints_pbf_drop_dense/{}/{}/{}.pbf"


def varint(data, position):
    result = 0
    for shift in range(0, 70, 7):
        byte = data[position]
        position += 1
        result |= (byte & 0x7f) << shift
        if byte < 0x80:
            return result, position
    raise ValueError("Overlong protobuf integer")


def fields(data):
    position = 0
    while position < len(data):
        key, position = varint(data, position)
        number, wire = divmod(key, 8)
        if wire == 0:
            value, position = varint(data, position)
        elif wire == 2:
            length, position = varint(data, position)
            value = data[position:position + length]
            position += length
        elif wire in (1, 5):
            length = 8 if wire == 1 else 4
            value = struct.unpack("<d" if wire == 1 else "<f", data[position:position+length])[0]
            position += length
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield number, value


def packed(data):
    position = 0
    while position < len(data):
        value, position = varint(data, position)
        yield value


def read_layers(blob):
    for number, body in fields(blob):
        if number != 3:
            continue
        keys, vals, encoded = [], [], []
        name, extent = "", 4096
        for tag, val in fields(body):
            if tag == 1:
                name = val.decode()
            elif tag == 2:
                encoded.append(dict(fields(val)))
            elif tag == 3:
                keys.append(val.decode())
            elif tag == 4:
                value_tag, value = next(fields(val))
                vals.append(value.decode() if value_tag == 1 else value)
            elif tag == 5:
                extent = val
        features = []
        for feature in encoded:
            values = iter(packed(feature.get(2, b"")))
            props = {keys[k]:vals[v] for k,v in zip(values,values)}
            features.append((props, feature.get(3, 0), feature.get(4,b"")))
        yield name, extent, features


def tile_point(lon, lat, z):
    scale = 1 << z
    return ((lon + 180.) * scale / 360.,
            (1. - math.asinh(math.tan(math.radians(lat))) / math.pi) * scale / 2.)


def ring_polygon(data, z, x, y, extent):
    def zigzag(n):
        return (n >> 1) ^ -(n & 1)
    def to_wgs84(i,j):
        col,row = x+i/extent,y+j/extent
        return (col*360./(1<<z)-180.,
                math.degrees(math.atan(math.sinh(math.pi*(1-2*row/(1<<z))))))
    items=iter(packed(data))
    px,py=0,0
    rings=[]
    for n in items:
        op,count=n&7,n>>3
        if op in (1,2):
            if op==1:
                rings.append([])
            for _ in range(count):
                px+=zigzag(next(items))
                py+=zigzag(next(items))
                rings[-1].append(to_wgs84(px,py))
        elif op!=7:
            raise ValueError("Unexpected MVT geometry command")
    rings=[r for r in rings if len(r)>2]
    if rings:
        return make_valid(Polygon(rings[0], rings[1:]))


def tile(z, x, y, limit=265000):
    endpoint=TILE_URI.format(z,x,y)
    with requests.Session() as sess:
        sess.trust_env=False
        sess.auth=lambda req:req
        with sess.get(endpoint,stream=True,allow_redirects=False,headers={"Accept-Encoding":"identity"},timeout=(5,14)) as r:
            data=r.raw.read(limit+1)
            status=r.status_code
    h={"status":status,"bytes":len(data),"truncated":len(data)>limit}
    if status not in (200,404) or len(data)>limit:
        return h, []
    if status==404:
        return h,[]
    if data[:2]==b"\x1f\x8b":
        # The public layer may be stored gzip-compressed. Cap decompressed size.
        import io
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
            data=f.read(2*1024*1024+1)
        if len(data)>2*1024*1024:
            return dict(h,truncated=True),[]
    return h,list(read_layers(data))
