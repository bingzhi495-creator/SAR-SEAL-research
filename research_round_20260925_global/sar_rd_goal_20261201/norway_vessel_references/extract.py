"""Stream annually packaged public VMS rows, selecting only four days and caching the 65-minute windows."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timedelta
from hashlib import blake2b,sha256
import io
import json
from pathlib import Path
import re
import struct
from time import sleep
from zipfile import ZipFile
import zlib

import numpy as np
import requests
from vms_sources import links

HERE=Path(__file__).resolve().parent
DAYS=("2019-03-10","2019-06-10","2021-07-30","2024-03-11")


def observed(project):
    path=project/"independent_pass_inventory/inventory.csv"
    rows=list(csv.DictReader(path.open(encoding="utf8")))
    out={}
    for d in DAYS:
        r,=[r for r in rows if r["date_utc"]==d]
        a,b=[datetime.strptime(v,"%Y%m%dt%H%M%S") for v in r["official_echo_collection"].split("-")[5:7]]
        out[d]=(a,b,a+(b-a)/2)
    return out


def read_range(url,start,end):
    args=dict(headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},timeout=(15,65))
    for attempt in range(4):
        try:
            sess=requests.Session();sess.trust_env=False
            with sess.get(url,**args) as resp:
                resp.raise_for_status()
                m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",resp.headers["Content-Range"])
                assert tuple(map(int,m.groups()[:2]))==(start,end)
                data=resp.content
                assert len(data)==end-start+1
                return data,int(m[3])
        except (requests.RequestException,KeyError):
            if attempt==3:raise
            sleep(1+attempt)


def remote_lines(url):
    one,size=read_range(url,0,0)
    tail,_=read_range(url,size-65536,size-1)
    with ZipFile(io.BytesIO(tail)) as z:
        member,=z.infolist()
    assert member.filename=="2024-VMS.csv" and member.compress_type==8
    head,_=read_range(url,0,1023)
    header=struct.unpack_from("<4s5H3I2H",head)
    assert header[0]==b"PK\x03\x04" and header[3]==8
    first=30+header[-1]+header[-2];stop=first+member.compress_size
    step=8*2**20
    starts=iter(range(first,stop,step))
    dec=zlib.decompressobj(-15)
    crc=0;total=0;tail=b""
    def get(a):return read_range(url,a,min(a+step,stop)-1)
    with ThreadPoolExecutor(6) as pool:
        pending=[]
        for _ in range(6):
            a=next(starts,None)
            if a is not None:pending.append(pool.submit(get,a))
        while pending:
            compressed,remote_size=pending.pop(0).result()
            assert size==remote_size
            a=next(starts,None)
            if a is not None:pending.append(pool.submit(get,a))
            chunk=dec.decompress(compressed)
            crc=zlib.crc32(chunk,crc);total+=len(chunk)
            parts=(tail+chunk).split(b"\n")
            tail=parts.pop()
            yield from parts
    assert dec.eof and not dec.unused_data and total==member.file_size and crc==member.CRC
    if tail:yield tail
    print("Annual remote member CRC and size checked",size,total,flush=True)


def select(lines,year,pass_times):
    head=next(lines).decode("utf-8-sig").strip()
    names=next(csv.reader([head],delimiter=";"))
    keys={k.replace(" ",""):i for i,k in enumerate(names)}
    required=["Tidspunkt(UTC)","Breddegrad","Lengdegrad","Radiokallesignal","Fartøytype","Meldingstype(kode)"]
    assert set(required)<=set(keys)
    selected={d:[] for d in pass_times if int(d[:4])==year}
    summary={d:dict(day_rows=0,valid_timed_position_rows=0,unique_before_time_filter=set(),roles=Counter(),
                    second_nonzero_rows=0) for d in selected}
    formats={d:datetime.fromisoformat(d).strftime("%d-%b-%y" if year==2024 else "%d.%m.%Y").upper().encode() for d in selected}
    for line in lines:
        day=next((d for d,prefix in formats.items() if prefix in line),None)
        if day is None:continue
        row=next(csv.reader([line.decode("utf8").strip()],delimiter=";"))
        if len(row)!=len(names):continue
        utc,lat,lon,token,role,code=(row[keys[k]].strip() for k in required)
        if not utc.upper().startswith(formats[day].decode()) or code.upper()!="POS":continue
        dest=summary[day];dest["day_rows"]+=1
        try:
            if year==2024:
                value=utc.split()[1].split(".")
                hh,mm,ss=map(int,value[:3]);frac=float("0."+value[3]) if len(value)>3 else 0.
                secs=hh*3600+mm*60+ss+frac
            else:
                hh,mm,ss=map(int,utc.split()[1].split(":"));secs=hh*3600+mm*60+ss
            a,b=float(lon.replace(",",".")),float(lat.replace(",","."))
        except (IndexError,ValueError):continue
        if not(-180<=a<=180 and -90<=b<=90 and 0<=secs<86400):continue
        if token:
            resolved=token
        else:
            reg=row[keys["Registreringsmerke"]].strip()
            resolved="REG/"+reg if reg else ""
        who=blake2b(resolved.encode(),digest_size=12).hexdigest() if resolved else ""
        dest["valid_timed_position_rows"]+=1
        if who:dest["unique_before_time_filter"].add(who)
        else:dest["without_platform_key"]=dest.get("without_platform_key",0)+1
        dest["roles"][role]+=1
        dest["second_nonzero_rows"]+=int(secs%60!=0)
        t=(pass_times[day][2]-datetime.fromisoformat(day)).total_seconds()
        if abs(secs-t)<=3900:
            selected[day].append((secs,a,b,who,role))
    for dest in summary.values():
        dest["unique_before_time_filter"]=len(dest["unique_before_time_filter"])
        dest["roles"]=dict(dest["roles"])
    return selected,summary


def run(project,data,year):
    cache=data/HERE.name;cache.mkdir(parents=True,exist_ok=True)
    times=observed(project)
    if year==2024:
        selected,meta=select(iter(remote_lines(links()[year])),year,times)
    else:
        with ZipFile(cache/f"{year}.zip") as z:
            info,=z.infolist()
            with z.open(info) as src:
                selected,meta=select(iter(src),year,times)
    for d,rows in selected.items():
        values=list(zip(*rows))
        assert len(values)==5
        target=cache/(d+"_sample.npz")
        with target.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(fp,utc=np.array(values[0]),lon=np.array(values[1]),lat=np.array(values[2]),
                               token=np.array(values[3]),role=np.array(values[4]))
        target.with_suffix(".part").replace(target)
    (cache/f"{year}_intake.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(year,{d:(meta[d]["day_rows"],len(v)) for d,v in selected.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("year",type=int,choices=(2019,2021,2024));a=p.parse_args();run(a.project,a.data,a.year)
