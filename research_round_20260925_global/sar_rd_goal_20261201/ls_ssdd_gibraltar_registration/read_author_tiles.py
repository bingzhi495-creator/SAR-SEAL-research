"""Retrieve a bounded lattice of original LS-SSDD #15 VV author tiles for local registration."""
import argparse
import hashlib
import io
import json
import re
import runpy
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image
import requests

ZIP_LENGTH=8_330_179_676
DIRECTORY_LENGTH=2_338_792
ROW_NUMBERS=(1,4,7,10,13,16,20)
COL_NUMBERS=(1,5,9,13,17,21,25,30)
TOTAL_MAX=35_000_000
ENDPOINT="https://drive.usercontent.google.com/download"
ARCHIVE_ID="1-fSKYsKr5wuYuXJE2CDX_Yfr4Ylwjfqm"
PREFIX=r"/JPEGImages_sub/(15_(\d+)_(\d+))\.jpg$"


class Anonymous(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth=lambda req:req

    def rebuild_auth(self, req, response):
        req.headers.pop("Authorization",None)


def get(index, output_dir):
    start=index["offset"]
    length=index["compressed_bytes"]+160
    end=start+length-1
    with Anonymous() as session, session.get(ENDPOINT, params={"id":ARCHIVE_ID,"export":"download",
            "confirm":"t","slice":f"{start}-{end}"},
            headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
            stream=True,timeout=(7,24)) as resp:
        if resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{ZIP_LENGTH}":
            raise ValueError(f"Unusable archived member transport HTTP {resp.status_code}")
        blob=resp.raw.read(length+1)
    if len(blob)!=length:
        raise ValueError("Archive member range byte length mismatch")
    sig,*_,name_n,ext_n=struct.unpack_from("<4s5H3L2H",blob)
    if sig!=b"PK\x03\x04" or blob[30:30+name_n].decode()!=index["member"]:
        raise ValueError("Archive member identity mismatch")
    offset=30+name_n+ext_n
    compressed=blob[offset:offset+index["compressed_bytes"]]
    jpeg=zlib.decompress(compressed,-15) if index["zip_method"]==8 else compressed
    if len(jpeg)!=index["uncompressed_bytes"] or zlib.crc32(jpeg)&0xffffffff!=index["zip_crc32"]:
        raise ValueError("ZIP member integrity mismatch")
    with Image.open(io.BytesIO(jpeg)) as image:
        if image.size!=(800,800) or image.format!="JPEG":
            raise ValueError("Unexpected original author image metadata")
        image.load()
    folder=output_dir/"author_vv"
    path=folder/(index["id"]+".jpg")
    path.write_bytes(jpeg)
    return {"file":str(path.relative_to(output_dir)), "bytes":len(jpeg), "sha256":hashlib.sha256(jpeg).hexdigest(),
            "range_read_bytes":len(blob)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir",type=Path)
    parser.add_argument("--archive-directory",type=Path,help="reuse a public ZIP directory suffix")
    args=parser.parse_args()
    source=args.archive_directory
    output_dir=args.output_dir.resolve()
    output_dir.mkdir(exist_ok=True)
    if (output_dir/"source_manifest.json").exists():
        raise FileExistsError("Use a new temporary destination for the retrieved chips")
    if source is None:
        helper=runpy.run_path(str(Path(__file__).resolve().parent.parent/"ls_ssdd_whole_scene_l0_admission/probe.py"))
        directory=helper["archive_range"](ZIP_LENGTH-DIRECTORY_LENGTH,ZIP_LENGTH-1)
    else:
        with source.open("rb") as f:
            f.seek(-DIRECTORY_LENGTH,2)
            directory=f.read(DIRECTORY_LENGTH)
    with zipfile.ZipFile(io.BytesIO(directory)) as z:
        table={}
        for m in z.infolist():
            found=re.search(PREFIX,m.filename)
            if not found:
                continue
            name,row,col=found[1],int(found[2]),int(found[3])
            if (row,col) in table:
                raise ValueError("Nonunique author chip ID")
            table[row,col]={"id":name,"row_1based":row,"col_1based":col,
                "origin_xy0":[(col-1)*800,(row-1)*800],
                "member":m.filename,"offset":ZIP_LENGTH-DIRECTORY_LENGTH+m.header_offset,
                "compressed_bytes":m.compress_size,"uncompressed_bytes":m.file_size,
                "zip_crc32":m.CRC,"zip_method":m.compress_type}
    if len(table)!=600:
        raise ValueError("Author VV test case did not contain the full 20-by-30 inventory")
    chosen=[table[r,c] for r in ROW_NUMBERS for c in COL_NUMBERS]
    spend=sum(t["compressed_bytes"]+160 for t in chosen)
    if spend>TOTAL_MAX:
        raise ValueError("Archive range plan crossed its budget")
    folder=output_dir/"author_vv"
    folder.mkdir(exist_ok=True)
    source_manifest=output_dir/"source_manifest.json"
    doc={"source":"LS-SSDD author release archive","test_scene":"15","polarization":"VV",
         "source_scene_wh":[24000,16000],"tile_wh":[800,800],"planned_tiles":len(chosen),
         "total_range_plan_bytes":spend,"author_source_atlas_is_sparse":True,"tiles":chosen}
    def save():
        next_path=source_manifest.with_suffix(".pending")
        next_path.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8")
        next_path.replace(source_manifest)
    save()
    print(json.dumps({"tiles":len(chosen),"planned_transfer":spend}),flush=True)
    with ThreadPoolExecutor(10) as pool:
        tasks={pool.submit(get,t,output_dir):t for t in chosen}
        for n,f in enumerate(as_completed(tasks),1):
            index=tasks[f]
            try:
                result=f.result()
                index["completed"]=result
            except (ValueError,requests.RequestException,OSError) as err:
                index["error"]=type(err).__name__+": "+str(err)
            if n%8==0 or n==len(chosen):
                save()
                print(json.dumps({"terminal":n,"valid":sum("completed" in t for t in chosen)}),flush=True)
    doc["actual_valid_jpegs"]=sum("completed" in t for t in chosen)
    doc["actual_valid_range_bytes"]=sum(t["completed"]["range_read_bytes"] for t in chosen if "completed" in t)
    save()
    if doc["actual_valid_jpegs"]!=len(chosen):
        raise ValueError("Some bounded original image pieces did not complete")


if __name__=="__main__":
    main()
