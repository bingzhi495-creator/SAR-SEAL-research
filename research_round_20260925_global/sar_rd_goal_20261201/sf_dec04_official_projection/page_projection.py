"""Read flat Parquet page extents and decode a selected page with PyArrow."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from struct import pack
import time

import pyarrow.parquet as pq

STOP, TRUE, FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = range(13)
DATA_PAGE, DICTIONARY_PAGE, DATA_PAGE_V2 = 0, 2, 3
PLAIN, PLAIN_DICTIONARY, RLE, RLE_DICTIONARY = 0, 2, 3, 8
SNAPPY = 1
PHYSICAL_TYPES = {'INT32':1,'INT64':2,'FLOAT':4,'BYTE_ARRAY':6}


class CompactReader:
    def __init__(self, data):
        self.data = data
        self.offset = 0

    def raw(self, length):
        stop = self.offset + length
        if stop > len(self.data):
            raise ValueError('Compact Thrift header exceeds the range')
        part = self.data[self.offset:stop]
        self.offset = stop
        return part

    def byte(self):
        return self.raw(1)[0]

    def unsigned(self):
        value = 0
        for shift in range(0,70,7):
            byte = self.byte()
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError('Invalid Compact Thrift integer')

    def integer(self):
        n = self.unsigned()
        return (n >> 1) ^ -(n & 1)

    def value(self, kind):
        if kind == STRUCT:
            return self.fields()
        if kind in (I16,I32,I64):
            return self.integer()
        if kind == BINARY:
            return self.raw(self.unsigned())
        if kind in (TRUE,FALSE):
            return kind == TRUE
        if kind in (BYTE,DOUBLE):
            return self.raw(1 if kind == BYTE else 8)
        if kind in (LIST,SET):
            marker = self.byte()
            length = marker >> 4
            length = self.unsigned() if length == 15 else length
            if length>4096:
                raise ValueError('Unexpectedly large page-header list')
            return [self.value(marker & 15) for _ in range(length)]
        raise ValueError('Unsupported Compact Thrift header type')

    def fields(self):
        fields = {}
        key = 0
        while marker := self.byte():
            delta = marker >> 4
            key = key+delta if delta else self.integer()
            if key <= 0 or key in fields:
                raise ValueError('Invalid page-header field')
            fields[key] = self.value(marker & 15)
        return fields


def unsigned(n):
    out = bytearray()
    while n > 127:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def integer(n):
    return unsigned(2*n if n>=0 else -2*n-1)


def binary(value):
    encoded = value.encode('ascii')
    return unsigned(len(encoded))+encoded


def seq(kind, items):
    count = len(items)
    marker = bytes((kind+(min(count,15)<<4),))
    return marker+(unsigned(count) if count>=15 else b'')+b''.join(items)


def fields(entries):
    last = 0
    out = []
    for key,kind,value in entries:
        delta = key-last
        out.append((bytes(((delta<<4)+kind,)) if 0<delta<=15 else bytes((kind,))+integer(key))+value)
        last = key
    return b''.join(out)+b'\x00'


@dataclass(frozen=True)
class Page:
    group: int
    name: str
    start: int
    header_bytes: int
    body_bytes: int
    expanded_bytes: int
    page_type: int
    encoding: int
    first_row: int
    values: int
    header_sha256: str

    @property
    def stop(self):
        return self.start+self.header_bytes+self.body_bytes

    @property
    def length(self):
        return self.stop-self.start

    @property
    def stop_row(self):
        return self.first_row+self.values

    @property
    def uses_dictionary(self):
        return self.encoding in (PLAIN_DICTIONARY,RLE_DICTIONARY)


def index_column(read, group, name, start, stop, rows, deadline):
    offset = start
    row = 0
    pages = []
    while offset < stop:
        if len(pages) >= 1000 or time.monotonic() >= deadline:
            raise TimeoutError('Column page-index limit')
        header = read(offset,min(256,stop-offset))
        decoder = CompactReader(header)
        values = decoder.fields()
        page_type = values[1]
        if page_type == DATA_PAGE:
            count, encoding = (values[5][i] for i in (1,2))
        elif page_type == DATA_PAGE_V2:
            detail = values[8]
            count, encoding = detail[3], detail[4]
            if count != detail[1]:
                raise ValueError('Unexpected nested DataPageV2')
        elif page_type == DICTIONARY_PAGE and not pages:
            count, encoding = 0, values[7][2]
        else:
            raise ValueError('Unexpected data page type or order')
        entry = Page(group,name,offset,decoder.offset,values[3],values[2],page_type,encoding,row,count,
                     sha256(header[:decoder.offset]).hexdigest())
        if not 0<entry.body_bytes<=4*1024**2 or not 0<entry.expanded_bytes<=8*1024**2 or entry.stop>stop:
            raise ValueError('Page extent leaves authenticated column chunk')
        if page_type!=DICTIONARY_PAGE and (count<=0 or row+count>rows):
            raise ValueError('Page row count exceeds authenticated row group')
        pages.append(entry)
        row += count
        offset = entry.stop
    if row!=rows or offset!=stop:
        raise ValueError('Page rows or bytes do not tile the column chunk')
    return pages


def decode_page(page, raw, physical_type, dictionaries):
    if sha256(raw[:page.header_bytes]).hexdigest()!=page.header_sha256 or len(raw)!=page.length:
        raise ValueError('Downloaded page bytes disagree with authenticated index')
    if page.uses_dictionary:
        dictionary, packed_dict = dictionaries[page.group,page.name]
        if sha256(packed_dict[:dictionary.header_bytes]).hexdigest()!=dictionary.header_sha256 or len(packed_dict)!=dictionary.length:
            raise ValueError('Dictionary bytes disagree with authenticated index')
    else:
        dictionary, packed_dict = None, b''
    type_code = PHYSICAL_TYPES[physical_type]
    payload = packed_dict + raw
    total_expanded = page.header_bytes + page.expanded_bytes
    if dictionary:
        total_expanded += dictionary.header_bytes+dictionary.expanded_bytes
    schemata = [fields([(4,BINARY,binary('schema')),(5,I32,integer(1))]),
                fields([(1,I32,integer(type_code)),(3,I32,integer(1)),(4,BINARY,binary(page.name))])]
    encoding_list = sorted({PLAIN,RLE,page.encoding})
    entry = [(1,I32,integer(type_code)),(2,LIST,seq(I32,[integer(x) for x in encoding_list])),
             (3,LIST,seq(BINARY,[binary(page.name)])),(4,I32,integer(SNAPPY)),(5,I64,integer(page.values)),
             (6,I64,integer(total_expanded)),(7,I64,integer(len(payload))),
             (9,I64,integer(4+len(packed_dict)))]
    if dictionary:
        entry.append((11,I64,integer(4)))
    chunk = fields([(2,I64,integer(4)),(3,STRUCT,fields(entry))])
    group = fields([(1,LIST,seq(STRUCT,[chunk])),(2,I64,integer(total_expanded)),(3,I64,integer(page.values))])
    footer = fields([(1,I32,integer(2)),(2,LIST,seq(STRUCT,schemata)),(3,I64,integer(page.values)),
                     (4,LIST,seq(STRUCT,[group]))])
    wrapped = b'PAR1'+payload+footer+pack('<I',len(footer))+b'PAR1'
    result = pq.ParquetFile(BytesIO(wrapped),page_checksum_verification=True).read(use_threads=False).column(0)
    if len(result)!=page.values:
        raise ValueError('PyArrow decoded a different row count than the authenticated page')
    return result.combine_chunks()
