"""Keep the default aperture and bound explicitly requested sub-apertures."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_history_rd"))
from sample import read_window


XML = ET.fromstring("""<CPHD><Channel><RefChId>v</RefChId>
<Parameters><Identifier>v</Identifier><RefVectorIndex>128</RefVectorIndex></Parameters>
</Channel><Data><Channel><Identifier>v</Identifier><NumVectors>256</NumVectors>
<NumSamples>30</NumSamples><SignalArrayByteOffset>0</SignalArrayByteOffset>
</Channel></Data></CPHD>""")


class SampleCap(unittest.TestCase):
    def test_requested_and_default_window_read_distinct_exact_byte_counts(self):
        class Signal:
            def __init__(self):
                self.calls = []

            def part(self, start, length):
                self.calls.append((start, length))
                return np.ones(length//4, dtype=">f4").tobytes()

        def fixture(_, __, start, count):
            i = np.arange(start, start+count, dtype=float)
            return None, dict(TxTime=i, FX1=np.zeros_like(i), FX2=np.ones_like(i), SCSS=np.ones_like(i))

        meta = ("CPHD/1.1.0", XML, {"SIGNAL": (4096,256*30*8)}, -1, "CF8")
        source = Signal()
        with patch("sample.pvp_array", side_effect=fixture):
            narrow,p,start = read_window(source,meta,pulse_count=48)
            normal,default,_ = read_window(source,meta)
        self.assertEqual(narrow.shape,(48,30))
        self.assertEqual(normal.shape,(64,30))
        self.assertEqual(start,104)
        self.assertEqual(float(p["TxTime"].mean()),127.5)
        self.assertEqual(float(default["TxTime"].mean()),127.5)
        self.assertEqual([b for _,b in source.calls],[48*30*8,64*30*8])


if __name__ == "__main__":
    unittest.main()