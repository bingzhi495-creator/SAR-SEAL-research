import unittest
from suppress import History,xyz


def scene(date,orbit):
    return f'S1A_IW_SLC__1SDV_{date}T000000_{date}T000030_{orbit:06d}_ABCDE0_0123'


class Counting(unittest.TestCase):
    def test_history_counts_passes_not_rows_or_future_products(self):
        a,b,c=scene('20200101',1),scene('20200112',2),scene('20200801',3)
        history=History({a:[('one',1,1),('two',1,1)],b:[('three',1,1)],c:[('future',2,2)]},scene('20200725',8))
        self.assertEqual(history.counts([xyz(1,1),xyz(2,2)]),[2,0])


if __name__=='__main__': unittest.main()
