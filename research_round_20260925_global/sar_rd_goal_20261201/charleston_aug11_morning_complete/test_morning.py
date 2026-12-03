"""Check release of authenticated suffix fragments and position-identity alignment."""
import io
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Point,box

from morning_projection import geometry_rows,read_identity_column,stream_columns,sparse
from read_morning import CENTER


class MorningProjectionFixture(unittest.TestCase):
    def test_completed_column_releases_only_after_suffix_recovery(self):
        calls=[]
        def exact(url,p,deadline):
            calls.append((p.start,p.stop))
            raw=bytes(range(p.start,p.stop))
            return p,raw[:2] if p.start in (100,104) else raw,1,{}
        completed={}
        snapshots=[]
        key=sparse.Part(4,"geometry",100,108)
        with patch.object(sparse,"SPAN",4),patch.object(sparse,"get_exact",side_effect=exact):
            receipt=stream_columns("fixture",[key],time.monotonic()+5,
                                   lambda p,s:completed.update({p:b"".join(x for _,x in s)}),
                                   snapshots.append)
        self.assertEqual(set(calls),{(100,104),(102,104),(104,108),(106,108)})
        self.assertEqual(completed[key],bytes(range(100,108)))
        self.assertEqual(receipt["accepted_bytes"],8)
        self.assertEqual(receipt["bytes_recovered_from_second_pass"],4)
        self.assertTrue(snapshots[-1]["complete"])

    def test_sparse_selected_positions_keep_original_identity_order(self):
        time_center=pd.Timestamp(CENTER)
        shape=box(-80,32.7,-79.8,32.9)
        corpus=pa.table({
            "geometry":[Point(-79.9,32.8).wkb]*3+[Point(-79.5,33.0).wkb,Point(-79.9,32.8).wkb],
            "mmsi":[234000001,234000002,234000003,234000004,234000005],
        })
        out=io.BytesIO()
        pq.write_table(corpus,out,row_group_size=5,write_page_checksum=True)
        file=pq.ParquetFile(io.BytesIO(out.getvalue()),page_checksum_verification=True)
        clock=(time_center-pd.Timedelta(seconds=1),time_center,time_center+pd.Timedelta(seconds=1))
        times=np.array([(time_center+pd.Timedelta(seconds=t)).tz_localize(None).to_datetime64() for t in (0,15,35)])
        stats,points=geometry_rows(file,0,np.array([2,3,4]),times,shape,clock)
        self.assertEqual(stats["time_window_rows"],3)
        self.assertEqual(stats["expanded_scope_rows"],2)
        self.assertEqual(stats["footprint_rows"],2)
        self.assertEqual(stats["direct_interval_rows"],1)
        self.assertEqual(stats["nearest_30s_rows"],1)
        self.assertEqual(points.offsets.tolist(),[2,4])
        self.assertEqual(read_identity_column(file,0,"mmsi",points.offsets),[234000003,234000005])


if __name__=="__main__":
    unittest.main()
