"""In-memory checks for full time projection and cross-group bracket interpolation."""
from collections import defaultdict
import io
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import box

from bracket_score import audit_brackets,original
from read_brackets import CENTER,time_gate


class BracketFixture(unittest.TestCase):
    def test_time_zero_requires_complete_column(self):
        center=pd.Timestamp(CENTER)
        at=center.tz_localize(None).floor("ms")
        outside=(center-pd.Timedelta(minutes=10)).tz_localize(None).floor("ms")
        data=pa.table({"base_date_time":pa.array([outside,at,None],type=pa.timestamp("ms"))})
        output=io.BytesIO()
        pq.write_table(data,output,row_group_size=1)
        meta=pq.ParquetFile(io.BytesIO(output.getvalue()))
        proof=time_gate(meta,[0,1,2])
        self.assertEqual(proof["0"],{"rows_decoded":1,"time_window_rows":0,"missing_timestamps":0})
        self.assertEqual(proof["1"]["time_window_rows"],1)
        self.assertEqual(proof["2"]["missing_timestamps"],1)

    def test_two_sided_identity_crossing_is_counted_across_groups(self):
        center=pd.Timestamp(CENTER)

        def ping(seconds,lon,code=31):
            return (center+pd.Timedelta(seconds=seconds),lon,32.8,code,None)

        left={
          "vessel_cross":[ping(-30,-79.901)],
          "same_group_outside":[ping(-10,-79.903),ping(15,-79.903)],
          "broad_cross":[ping(-75,-79.901)],
          "too_fast_cross":[ping(-20,-79.917)],
          "conflicting":[ping(-10,-79.901)],
        }
        right={
          "vessel_cross":[ping(30,-79.899)],
          "broad_cross":[ping(75,-79.899)],
          "too_fast_cross":[ping(20,-79.883)],
          "conflicting":[ping(-10,-79.899),ping(10,-79.899)],
        }
        area=box(-79.9005,32.79,-79.8995,32.81)
        clock=(center-pd.Timedelta(milliseconds=4),center,center+pd.Timedelta(milliseconds=4))
        points={6:left,9:right}
        audit,conflicts=audit_brackets(points,area,clock)
        self.assertEqual(conflicts,1)
        self.assertEqual(audit["60"]["within_time_limit"],3)
        self.assertEqual(audit["60"]["within_time_and_speed_limit"],2)
        self.assertEqual(audit["60"]["inside_requiring_cross_group_pair"],1)
        self.assertEqual(audit["120"]["inside_requiring_cross_group_pair"],2)
        groups=defaultdict(list)
        for pings in points.values():
            for identity,items in pings.items():
                groups[identity].extend(items)
        view=original.all_ais.evaluate(groups,area,None,None,clock)
        for l in (60,120):
            self.assertEqual(audit[str(l)]["interpolated_inside_footprint"],
                             view["by_role"][f"bracket_{l}s"]["in_footprint"])


if __name__=="__main__":
    unittest.main()
