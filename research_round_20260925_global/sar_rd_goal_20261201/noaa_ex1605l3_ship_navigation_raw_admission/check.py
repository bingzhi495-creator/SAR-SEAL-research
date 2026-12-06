"""Bounded public NOAA navigation archive and Sentinel-1 mother-catalogue admission."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import RawIOBase
import json
from pathlib import Path
import re
import runpy
from zipfile import ZipFile

import requests
from shapely.geometry import box


HERE=Path(__file__).resolve().parent
OFFICIAL=runpy.run_path(str(HERE.parent/'seepersea_native_clock_admission'/'check.py'))
ZIP='https://oer.hpc.msstate.edu/okeanos/ex1605l3/ex1605l3-Ship-Nav-Data.zip'
ZIP_BYTES=323_349_260
MAX_BYTES=24_000_000
BBOX=(143,12,148,22)
FIRST=datetime(2016,6,17,tzinfo=timezone.utc)
LAST=datetime(2016,7,11,tzinfo=timezone.utc)
GGA_SAMPLE='NAV/CNAV-GGA_20160710-014327.Raw'


class HttpRangeArchive(RawIOBase):
    def __init__(self):
        self.position=0
        self.reads=[]
        self.received=0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self,offset,where=0):
        self.position=(self.position if where==1 else ZIP_BYTES if where==2 else 0)+offset
        return self.position

    def read(self,size=-1):
        remaining=ZIP_BYTES-self.position
        size=remaining if size<0 else min(remaining,size)
        if not size:
            return b''
        first,last=self.position,self.position+size-1
        assert self.received+size<=MAX_BYTES
        for attempt in range(3):
            try:
                headers={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'}
                with requests.get(ZIP,params={'r':first},headers=headers,timeout=(8,15),
                                  auth=lambda r:r,stream=True) as response:
                    wanted=f'bytes {first}-{last}/{ZIP_BYTES}'
                    if (response.status_code,response.headers.get('Content-Range'))!=(206,wanted):
                        raise OSError(f'Unexpected ZIP byte range status {response.status_code}')
                    body=response.raw.read(size+1,decode_content=False)
                break
            except requests.RequestException as err:
                if attempt==2:
                    raise OSError(f'Public ZIP transport failed: {type(err).__name__}') from None
        assert len(body)==size
        self.position+=size
        self.received+=size
        self.reads.append(dict(range=wanted,status=206,bytes=size,sha256=sha256(body).hexdigest()))
        return body


def gga_probe():
    with HttpRangeArchive() as stream, ZipFile(stream) as archive:
        items=archive.infolist()
        member=archive.getinfo(GGA_SAMPLE)
        body=archive.read(member)
        gga=[s for s in items if s.filename.startswith('NAV/CNAV-GGA_')]
        chunks={}
        for s in gga:
            day=s.filename.split('_')[1].split('-')[0]
            chunks.setdefault(day,0)
            chunks[day]+=1
        all_reads=stream.reads.copy()
        total=stream.received
    lines=body.decode('ascii').splitlines()
    valid_times=[]
    years=[]
    prefixes=set()
    for line in lines:
        prefix,sep,nmea=line.partition('$')
        if not sep:
            continue
        payload,_,check=nmea.partition('*')
        checksum=0
        for character in payload:
            checksum^=ord(character)
        fields=payload.split(',')
        if not fields[0].endswith('GGA') or not check or checksum!=int(check[:2],16):
            continue
        if fields[6] in ('','0') or not fields[2] or not fields[4]:
            continue
        valid_times.append(fields[1])
        prefixes.add(''.join('0' if c.isdigit() else c for c in prefix.strip()))
        years.extend(re.findall(r'20[0-9]{2}',prefix))
    return dict(source=ZIP,source_total_bytes=ZIP_BYTES,anonymous_reads=all_reads,anonymous_bytes=total,
                zip_member_count=len(items),cnav_gga_member_counts_by_date=chunks, probe_member=member.filename,
                probe_compressed_bytes=member.compress_size,probe_uncompressed_bytes=len(body),
                probe_uncompressed_sha256=sha256(body).hexdigest(),probe_row_count=len(lines),
                probe_valid_nmea_fix_count=len(valid_times),probe_nmea_time_of_day_first_last=[min(valid_times),max(valid_times)] if valid_times else [],
                probe_ascii_record_prefix_formats=sorted(prefixes),probe_ascii_record_year_candidates=sorted(set(years)))


def asf_catalogue(lo,hi,collection):
    params=dict(collection_concept_id=collection,bounding_box=','.join(map(str,BBOX)),
                temporal=OFFICIAL['iso'](lo)+','+OFFICIAL['iso'](hi),page_size=68)
    raw,proof=OFFICIAL['PUBLIC']['public'](OFFICIAL['ASF'],350_000,params=params)
    rows=json.loads(raw)['feed']['entry']
    assert len(rows)<68
    titles=sorted(r['title'].removesuffix('-RAW') for r in rows if r['title'].endswith('-RAW'))
    return dict(transport=proof,products=[name for name in titles if '_IW_RAW_' in name],
                other_raw_modes=[name for name in titles if '_IW_RAW_' not in name],collection=collection)


def main():
    local=box(*BBOX)
    broad_start=datetime(2017,6,17,tzinfo=timezone.utc)
    broad_end=datetime(2017,7,11,tzinfo=timezone.utc)
    with ThreadPoolExecutor(7) as pool:
        ground=pool.submit(gga_probe)
        jobs={}
        for label,lo,hi in (('nominal_expedition',FIRST,LAST),('same_season_next_year',broad_start,broad_end)):
            jobs[(label,'ASF_A')]=pool.submit(asf_catalogue,lo,hi,'C1214470561-ASF')
            jobs[(label,'ASF_B')]=pool.submit(asf_catalogue,lo,hi,'C1327985647-ASF')
            jobs[(label,'CDSE')]=pool.submit(OFFICIAL['catalogue'],'CDSE',local,lo,hi)
        queried={}
        for (label,source),future in jobs.items():
            value=future.result()
            if source=='CDSE':
                rows,proof=value
                value=dict(transport=proof,products=[r[0] for r in rows])
            queried.setdefault(label,{})[source]=value
        receipt=dict(noaa_actual_gga=ground.result(),official=queried,
                     geography='Mariana Islands geographic search rectangle; not a validated water support mask',
                     archive_files_saved=False, satellite_echo_bytes=0, independent_scoring=False,
                     strict_target_compare_executed=False,
                     protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest())
    (HERE/'receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
