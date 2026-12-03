"""Check that the eligibility ceiling respects all four projected NOAA row groups."""
import io
import unittest
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Point, box

from aug26_score import score
from read_aug26 import CENTER, GROUPS, sparse


class Aug26Fixture(unittest.TestCase):
    def tiny(self):
        center=pd.Timestamp(CENTER)
        outside=(center-pd.Timedelta(minutes=5)).tz_localize(None).floor("ms")
        inside=center.tz_localize(None).floor("ms")
        outlines=box(-80,32.7,-79.8,32.9)
        good=Point(-79.9,32.8).wkb
        not_local=Point(-79.4,33.2).wkb
        table=pa.table({
          "base_date_time":pa.array([outside]*6+[inside]*4,type=pa.timestamp("ms")),
          "geometry":pa.array([not_local]*6+[good]*4),
          "mmsi":pa.array([234000000]*6+[234000000+n for n in range(4)]),
          "vessel_type":pa.array([70]*10),
          "sog":pa.array([2.0]*10),
        })
        sink=io.BytesIO()
        pq.write_table(table,sink,row_group_size=1)
        file=pq.ParquetFile(io.BytesIO(sink.getvalue()))
        parts=[sparse.Part(g,c,0,1) for g in GROUPS for c in sparse.COLUMNS]
        clocks=(center-pd.Timedelta(seconds=1),center,center+pd.Timedelta(seconds=1))
        metadata=dict(pvp_utc=[v.isoformat() for v in clocks],modeled_water_area_km2=8.0)
        return file,parts,(metadata,outlines,clocks,[])

    def test_four_groups_can_meet_only_footprint_ceiling(self):
        source,parts,acq=self.tiny()
        with patch("aug26_score.acquisition",return_value=acq):
            r=score(source,parts)
        self.assertTrue(r["complete_footprint_reference_scope"])
        self.assertEqual(r["modeled_water_reference_ceiling_from_footprint"],4)
        self.assertTrue(r["requires_modeled_water_confirmation"])
        self.assertFalse(r["qualification_logged_as_formal"])
        self.assertFalse(r["modeled_water_scope_tested"])

    def test_missing_group_blocks_reference_claim(self):
        source,parts,acq=self.tiny()
        with patch("aug26_score.acquisition",return_value=acq):
            r=score(source,[p for p in parts if p.group!=9])
        self.assertFalse(r["complete_footprint_reference_scope"])
        self.assertNotIn("modeled_water_reference_ceiling_from_footprint",r)


if __name__=="__main__":
    unittest.main()
