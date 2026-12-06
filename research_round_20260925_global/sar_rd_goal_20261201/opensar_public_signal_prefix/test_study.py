from io import BytesIO
import tarfile
import unittest

from study import prefix_members


class ArchivePrefixTests(unittest.TestCase):
    def test_incomplete_member_after_complete_member(self):
        tape = BytesIO()
        with tarfile.open(fileobj=tape, mode="w") as archive:
            for name, body in (("first", b"abc"), ("second", b"x" * 1100)):
                member = tarfile.TarInfo(name)
                member.size = len(body)
                archive.addfile(member, BytesIO(body))
        data = tape.getvalue()
        ended = []
        yielded = list(prefix_members(BytesIO(data[:1700]), ended))
        self.assertEqual([(m.name, b) for m, b in yielded], [("first", b"abc")])
        self.assertEqual(ended, ["second"])


if __name__ == "__main__":
    unittest.main()
