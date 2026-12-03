"""Synthetic Level-0 companions exercise byte bounds including variable sizes."""
from datetime import datetime, timedelta, timezone
import unittest

from packet_span import ANNOTATION, INDEX, plan_span


DAY = datetime(2024, 12, 31, 6, 1, 50, tzinfo=timezone.utc)
REL_2000 = datetime(2000, 1, 1, tzinfo=timezone.utc)
REL_1950 = datetime(1950, 1, 1, tzinfo=timezone.utc)
SIZES = [72, 80, 88, 96]
TIMES = [DAY + timedelta(milliseconds=10 * i) for i in range(len(SIZES))]


def tag(utc):
    delta = utc - REL_2000
    return delta.days, delta.seconds * 1000 + delta.microseconds // 1000, delta.microseconds % 1000


def ancillary(*, mark_missing=None, bad_anchor=0, number_base=0):
    annotation = b"".join(
        ANNOTATION.pack(*tag(dt), *tag(dt), size - 7, 1, int(i == mark_missing))
        for i, (dt, size) in enumerate(zip(TIMES, SIZES, strict=True))
    )
    index = b"".join(
        INDEX.pack((TIMES[i] - REL_1950).total_seconds() / 86400., 10., SIZES[i], i + number_base,
                   sum(SIZES[:i]) + (bad_anchor if i == 2 else 0), 1)
        for i in (0, 2, 3)
    )
    return index, annotation


class PacketRangeTest(unittest.TestCase):
    def test_half_open_time_range_maps_to_variable_packet_lengths(self):
        first, last = TIMES[1], TIMES[3]
        result = plan_span(*ancillary(), total=sum(SIZES), start=first, stop=last)
        self.assertEqual(result["packet_count"], 2)
        self.assertEqual(result["byte_range_inclusive"], [72, 239])
        self.assertEqual(result["span_bytes"], 168)

    def test_index_anchor_and_total_are_cross_checked(self):
        with self.assertRaisesRegex(ValueError, "index byte"):
            plan_span(*ancillary(bad_anchor=1), total=sum(SIZES), start=DAY, stop=TIMES[1])
        with self.assertRaisesRegex(ValueError, "object size"):
            plan_span(*ancillary(), total=sum(SIZES) + 1, start=DAY, stop=TIMES[1])

    def test_one_based_archive_index_is_validated_against_its_byte_anchors(self):
        result = plan_span(*ancillary(number_base=1), total=sum(SIZES), start=TIMES[1], stop=TIMES[3])
        self.assertEqual(result["byte_range_inclusive"], [72, 239])
        self.assertEqual(result["index_packet_number_base"], 1)

    def test_missing_frame_and_empty_window_are_explicit(self):
        v = plan_span(*ancillary(mark_missing=2), total=sum(SIZES), start=TIMES[2], stop=TIMES[3])
        self.assertEqual(v["packets_with_missing_transfer_frames"], 1)
        self.assertEqual(v["echo_integrity"], "incomplete_transfer_frames")
        with self.assertRaisesRegex(ValueError, "no annotated packets"):
            plan_span(*ancillary(), total=sum(SIZES), start=TIMES[3] + timedelta(seconds=1),
                      stop=TIMES[3] + timedelta(seconds=2))


if __name__ == "__main__":
    unittest.main()
