"""Test range retry accounting and targeted direct/near row bins without source records."""
import io
from unittest import TestCase,mock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Point, box

import read_missing_groups as reader
from targeted_score import COLUMNS,select


class TargetsFixture(TestCase):
    def test_resume_only_fetches_unaccepted_suffix(self):
        calls=[]
        def exact(url,p,_):
            calls.append((p.start,p.stop))
            data=bytes(range(p.start,p.stop))
            if p.start in (100,104):
                data=data[:2]
            return p,data,1,{}
        chunks=[reader.sparse.Part(8,"geometry",100,108)]
        receipt={}
        with mock.patch.object(reader.sparse,"SPAN",4),mock.patch.object(reader,"TARGET_BYTES",8), \
             mock.patch.object(reader.sparse,"get_exact",side_effect=exact):
            complete,bits=reader.fetch("test",chunks,receipt)
        self.assertEqual(set(calls),{(100,104),(104,108),(102,104),(106,108)})
        self.assertEqual(receipt["accepted_bytes"],8)
        self.assertEqual(receipt["bytes_recovered_from_second_pass"],4)
        self.assertEqual(len(complete),1)
        self.assertEqual(b"".join(b for _,b in bits),bytes(range(100,108)))

    def test_targeted_time_bins_take_geometry_without_sog(self):
        mid=pd.Timestamp("2024-08-26T18:20:47.589391630Z")
        first=mid-pd.Timedelta(seconds=1)
        last=mid+pd.Timedelta(seconds=1)
        nearby=mid+pd.Timedelta(seconds=14)
        older=mid-pd.Timedelta(minutes=5)
        times=[older]*8+[mid,nearby]
        t=pa.table({"base_date_time":pa.array([a.tz_localize(None).floor("ms") for a in times],
                                               type=pa.timestamp("ms")),
                    "geometry":[Point(-79.9,32.8).wkb]*10,
                    "mmsi":[234000001]*10,"vessel_type":[31]*10})
        out=io.BytesIO()
        pq.write_table(t,out,row_group_size=1)
        verified=[reader.sparse.Part(g,col,0,1) for g in (8,9) for col in COLUMNS]
        values,_=select(pq.ParquetFile(io.BytesIO(out.getvalue())),verified,
                        box(-80,32.7,-79.8,32.9),(first,mid,last))
        self.assertEqual(values["8"]["direct_interval_rows"],1)
        self.assertEqual(values["9"]["direct_interval_rows"],0)
        self.assertEqual(values["8"]["nearest_30s_rows"]+values["9"]["nearest_30s_rows"],2)
