
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json,re,tarfile
from pathlib import Path
from urllib.parse import urljoin
import requests,zstandard
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parent
base="https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/"
url=base+"test/test_range_compressed_rescaled.tar.zst"
N=4226758338
L=92*1024**2
def raw(u,span,cap=None):
    with requests.get(u,headers={"Range":span,"Accept-Encoding":"identity"} if span else None,stream=True,auth=lambda z:z,timeout=(7,30)) as r:
        b=r.raw.read((cap or L)+1,decode_content=True)
    return b,{"status":r.status_code,"sha256":sha256(b).hexdigest(),"bytes":len(b),"range":r.headers.get("Content-Range"),"url":u}
def prefix():
    b,pr=raw(url,f"bytes=0-{L-1}",L)
    if pr["range"]!=f"bytes 0-{L-1}/{N}" or pr["status"]!=206 or len(b)!=L:
        raise ValueError("Unexpected archive prefix")
    frame=zstandard.get_frame_parameters(b)
    header_length=zstandard.frame_header_size(b)
    offset=header_length
    checked=0
    last=False
    while len(b)-offset>=3:
        head=int.from_bytes(b[offset:offset+3],"little")
        last=bool(head&1)
        kind=(head>>1)&3
        length=head>>3
        if kind==3 or length>128*1024:raise ValueError("Invalid Zstd block header")
        stored=1 if kind==1 else length
        end=offset+3+stored
        if end>len(b):break
        checked+=1
        offset=end
        if last:break
    ss,remainder={},None
    current=None
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(b)) as reader,tarfile.open(fileobj=reader,mode="r|") as tf:
        try:
            for m in tf:
                if not m.isfile():continue
                current=m.name
                pulse_body=tf.extractfile(m).read()
                if len(pulse_body)!=m.size:raise ValueError("TAR size")
                match=re.search(r"(\d{8})t\d{6}-\d{8}t\d{6}-(\d+)-([0-9a-f]+)-IW([123])",m.name)
                if match is None:raise ValueError("invalid date")
                key="/".join(match.group(1,2,3,4))
                ss[key]=ss.get(key,0)+1
                current=None
        except tarfile.ReadError as e:
            if "unexpected end" not in str(e).lower():raise
            remainder=current
    return pr|{"complete_files_by_date_orbit_take_swath":ss,"trailing_incomplete":remainder,
               "first_zstd_frame_header_bytes":header_length,"first_zstd_frame_window_bytes":frame.window_size,
               "first_zstd_frame_has_checksum":frame.has_checksum,
               "first_zstd_frame_terminal_block_seen":last, "complete_blocks_in_first_frame":checked,
               "first_frame_verified_through_offset":offset}
def web(u):
    b,p=raw(u,None,200000)
    doc=BeautifulSoup(b,"html.parser")
    targets=[]
    for a in doc.select("a[href]"):
        url=urljoin(u,a["href"])
        if re.search(r"https?://",url) and re.search(r"data|github|zenodo|huggingface|download|share",url,re.I):
            targets.append(url)
    return p|{"qualified_links":sorted(set(targets))}
u2="https://opensarinsightweb.web.uah.es/dark_vessel.html"
with ThreadPoolExecutor(2) as x:
    f=x.submit(prefix)
    g=x.submit(web,u2)
    res={"prefix":f.result(),"project_page":g.result()}
ROOT.joinpath("prefix_inspection.json").write_text(json.dumps(res,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print(json.dumps(res),flush=True)

