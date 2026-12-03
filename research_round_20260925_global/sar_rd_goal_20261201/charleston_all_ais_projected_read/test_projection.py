"""In-memory fixture for exact sparse clipping and anonymous point grouping."""
import io
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Point, box

from projected_read import COLUMNS, GROUPS, Part, SparseFile
from score_projection import all_ais, select


class ProjectionFixture(unittest.TestCase):
    def fixture(self):
        center = pd.Timestamp("2024-08-11T23:19:51.224404675Z")
        older = (center-pd.Timedelta(minutes=5)).tz_localize(None).floor("ms")
        inside = center.tz_localize(None).floor("ms")
        location = Point(-79.9,32.8).wkb
        outside = Point(-79.4,33.2).wkb
        source = pa.table({
            "base_date_time":pa.array([older]*16+[inside]*4, type=pa.timestamp("ms")),
            "geometry":pa.array([outside]*16+[location,location,location,outside]),
            "mmsi":pa.array([234000001]*16+[234000001,990000001,234000002,234000003]),
            "vessel_type":pa.array([70]*16+[70,0,None,36]),
            "sog":pa.array([3.0]*20),
            "out_of_scope_column":pa.array(["unread"]*20),
        })
        target=io.BytesIO()
        pq.write_table(source,target,row_group_size=2,compression="snappy",write_page_checksum=True)
        raw=target.getvalue()
        md=pq.ParquetFile(io.BytesIO(raw)).metadata
        selected=[]
        for group in GROUPS:
            info=md.row_group(group)
            for name in COLUMNS:
                col=info.column(md.schema.names.index(name))
                offsets=[col.data_page_offset]
                if col.has_dictionary_page:
                    offsets.append(col.dictionary_page_offset)
                a=min(offsets)
                selected.append(Part(group,name,a,a+col.total_compressed_size))
        spans=[(0,raw[:4]),*((p.start,raw[p.start:p.stop]) for p in selected)]
        return center,pq.ParquetFile(SparseFile(spans,len(raw)),metadata=md,pre_buffer=False,
                                    page_checksum_verification=True),selected

    def test_decodes_only_the_supplied_projection(self):
        _,file,_=self.fixture()
        with self.assertRaises(OSError):
            file.read_row_group(8,columns=["out_of_scope_column"],use_threads=False)

    def test_matches_anonymous_outline_roles(self):
        center,file,parts=self.fixture()
        bounds=box(-80,32.7,-79.8,32.9)
        clock=(center-pd.Timedelta(seconds=1),center,center+pd.Timedelta(seconds=1))
        counters,tables=select(file,parts,bounds,clock)
        self.assertEqual(counters["8"]["expanded_scope_rows"],2)
        self.assertEqual(counters["8"]["excluded_non_ship_station_rows"],1)
        self.assertEqual(counters["9"]["expanded_scope_rows"],1)
        computed=all_ais.evaluate(tables,bounds,None,None,clock)
        self.assertEqual(computed["distinct_tight_footprint"],2)
        self.assertEqual(computed["by_role"]["direct_interval"]["in_footprint"],2)
        self.assertEqual(computed["distinct_tight_footprint_vessel_type_groups"],
                         {"cargo_or_tanker":1,"unknown_or_untyped":1})

    def test_missing_columns_retain_narrower_anonymous_geometry(self):
        center,file,parts=self.fixture()
        bounds=box(-80,32.7,-79.8,32.9)
        clock=(center-pd.Timedelta(seconds=1),center,center+pd.Timedelta(seconds=1))
        clipped=[p for p in parts if p.col in {"base_date_time","geometry"}]
        counters,tables=select(file,clipped,bounds,clock)
        self.assertEqual(counters["9"]["expanded_scope_rows"],1)
        self.assertFalse(counters["9"]["full_payload_columns"])
        self.assertFalse(tables)


if __name__=="__main__":
    unittest.main()
