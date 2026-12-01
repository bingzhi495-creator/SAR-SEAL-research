"""Check positive cells in the native NOAA 100 m annual GeoTIFFs, including 2019."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from io import BytesIO
import argparse
import math
import struct

import tifffile
from PIL import Image
from shapely import intersects_xy,segmentize
from shapely.ops import transform
from annual import project
from coverage import HERE,Path,PublicSession,box,footprints,json,np,write_atomic

BASE="https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais/aistransit/"


def decode_block(data,page):
    # Pillow's bundled libtiff accepts the original compressed tile as a one-strip TIFF.
    ntag=11
    after_header=8+2+12*ntag+4
    tags=[(256,4,page.tilewidth),(257,4,page.tilelength),(258,3,page.bitspersample),
          (259,3,int(page.compression)),(262,3,int(page.photometric)),(273,4,after_header),
          (277,3,1),(278,4,page.tilelength),(279,4,len(data)),
          (317,3,int(page.predictor)),(339,3,int(page.sampleformat))]
    assert page.parent.byteorder=="<" and page.dtype.name=="uint32"
    ifd=b"".join(struct.pack("<HHII",tag,kind,1,int(value)) for tag,kind,value in tags)
    header=b"II"+struct.pack("<HIH",42,8,ntag)+ifd+b"\0"*4
    assert len(header)==after_header
    return np.asarray(Image.open(BytesIO(header+data))).astype(np.uint32,copy=False)


def part(url,first,after,path):
    if not path.is_file():
        with PublicSession() as sess:
            for attempt in range(3):
                try:
                    param=f"{first}-{after-1}"
                    r=sess.get(url,params={"cover_range":param},headers={"Range":"bytes="+param},timeout=(10,75))
                    r.raise_for_status()
                    assert r.status_code==206 and len(r.content)==after-first and r.headers["Content-Range"].startswith(f"bytes {param}/")
                    break
                except OSError:
                    if attempt==2:raise
        write_atomic(path,r.content)
    return path.read_bytes()


def annual(year,rows,root):
    cache=root/f"annual_source_{year}";cache.mkdir(exist_ok=True)
    url=BASE+f"ais-transit-count-{year}.tif"
    header=part(url,0,2**21,cache/"header.bin")
    with tifffile.TiffFile(BytesIO(header)) as tif:
        page=tif.pages[0]
        assert page.tags[33550].value[:2]==(100.,100.) and page.tags[42113].value=="0"
        assert "Pseudo-Mercator" in page.tags[34737].value
        x,y=page.tags[33922].value[3:5]
        nr,nc=page.shape
        h,w=page.tilelength,page.tilewidth
        nx=(nc+w-1)//w
        extent=box(x,y-100*nr,x+100*nc,y)
        which={}
        measurements={}
        for k,p in rows:
            g=transform(project,segmentize(p,max_segment_length=.03))
            expanded=g.buffer(100).intersection(extent)
            g=g.intersection(extent)
            measurements[k]=dict(overlap=g.area>0,positive_cells=0,positive_cells_with_one_pixel_margin=0)
            if expanded.area<=0:continue
            x0,y0,x1,y1=expanded.bounds
            for rr in range(max(0,int((y-y1)/(100*h))),min((nr-1)//h,int((y-y0)/(100*h)))+1):
                for cc in range(max(0,int((x0-x)/(100*w))),min(nx-1,int((x1-x)/(100*w)))+1):
                    tile=box(x+100*w*cc,y-100*h*(rr+1),x+100*w*(cc+1),y-100*h*rr)
                    if expanded.intersection(tile).area>0:which.setdefault(rr*nx+cc,[]).append((k,g,expanded))
        ids=sorted((i for i in which if page.databytecounts[i]>0),key=lambda i:page.dataoffsets[i])
        requests=[]
        for idx in ids:
            a=page.dataoffsets[idx];b=a+page.databytecounts[idx]
            if requests and a-requests[-1][1]<32768 and b-requests[-1][0]<=2**21:
                requests[-1][1]=b;requests[-1][2].append(idx)
            else:requests.append([a,b,[idx]])
        def check(batch):
            a,b,tile_ids=batch
            block=part(url,a,b,cache/f"{a}-{b}.bin")
            counts=Counter()
            for idx in tile_ids:
                start=page.dataoffsets[idx]-a
                data=block[start:start+page.databytecounts[idx]]
                tile=decode_block(data,page)
                assert tile.shape==(h,w)
                rr,cc=np.nonzero(tile>0)
                if not len(rr):continue
                east=x+100*((idx%nx)*w+cc+.5)
                north=y-100*((idx//nx)*h+rr+.5)
                for k,g,expanded in which[idx]:
                    counts[k,"positive_cells"]+=int(intersects_xy(g,east,north).sum())
                    counts[k,"positive_cells_with_one_pixel_margin"]+=int(intersects_xy(expanded,east,north).sum())
            return counts
        with ThreadPoolExecutor(5) as pool:
            for counts in pool.map(check,requests):
                for (k,metric),n in counts.items():measurements[k][metric]+=n
    return measurements,dict(intersecting_source_tiles=len(which),nonempty_encoded_tiles=len(ids),
                             HTTP_ranges_besides_header=len(requests),verified_file_prefix_bytes=len(header))


def run(old,root):
    all_rows=footprints(old)
    years=sorted({r["start"][:4] for r in all_rows})
    result={};detail={}
    for year in years:
        rows=[(r["start"],r["geometry"]) for r in all_rows if r["start"].startswith(year)]
        if year=="2024":rows.append(("positive_control",box(-74.1,40.5,-73.9,40.7)))
        rr,n=annual(year,rows,root)
        result.update(rr);detail[year]=n
    positive=result.pop("positive_control")
    assert positive["positive_cells"]>0 and len(result)==len(all_rows)
    rows=list(result.values())
    out=dict(years=years,checked=len(rows),within_dated_raster_extent=sum(r["overlap"] for r in rows),
        outside_dated_raster_extent=sum(not r["overlap"] for r in rows),
        with_any_positive_native_cell=sum(r["positive_cells"]>0 for r in rows),
        with_any_positive_native_cell_including_100m_margin=sum(r["positive_cells_with_one_pixel_margin"]>0 for r in rows),
        positive_control_cells=positive["positive_cells"],projected_native_pixel_m=100,
        years_with_missing_source=[],source_io=detail)
    write_atomic(root/"native_coverage_per_product.json",json.dumps(result).encode())
    write_atomic(HERE/"native_noaa.json",(json.dumps(out,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--inventory-cache",required=True,type=Path);ap.add_argument("--cache",required=True,type=Path)
    p=ap.parse_args();run(p.inventory_cache,p.cache)
