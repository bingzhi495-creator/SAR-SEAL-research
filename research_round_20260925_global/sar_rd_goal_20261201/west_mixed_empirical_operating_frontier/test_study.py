import unittest

from study import envelope, front, overlap_range


class MarginalEvidence(unittest.TestCase):
    def test_known_nonships_can_keep_an_otherwise_dominated_point(self):
        def row(name, tp, billed, nonships):
            return dict(id=name, tp=tp, billed=billed, explicit_nonship=nonships)

        rows = [row('a', 132, 195, 28), row('b', 132, 197, 27), row('c', 131, 196, 28)]
        self.assertEqual(front(rows, ('billed',)), ['a'])
        self.assertEqual(front(rows, ('billed', 'explicit_nonship')), ['a', 'b'])
        self.assertEqual(envelope(rows, 'billed', [195])[0]['max_tp'], 132)
        self.assertEqual(overlap_range(3, 7, 8), [2, 3])
