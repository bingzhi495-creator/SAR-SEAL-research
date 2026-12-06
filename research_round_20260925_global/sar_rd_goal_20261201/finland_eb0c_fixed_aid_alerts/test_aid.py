import unittest
from study import dates


class DateScreen(unittest.TestCase):
    def test_build_year_and_early_evidence_are_both_needed(self):
        previous = {"alityyppi":"KIINTEÄ","toimintatilakoodi":1,"rakennusvuodet":"1985",
                    "mittauspaivamaara":"2008-05-03T00:00:00Z","vahvistuspvm":"2010-03-11T00:00:00Z"}
        self.assertEqual(dates(previous), "strict")
        self.assertEqual(dates(previous | {"rakennusvuodet":"2021"}), "dated")
        self.assertEqual(dates(previous | {"alityyppi":"KELLUVA"}), "other")
        self.assertEqual(dates(previous | {"toimintatilakoodi":9}), "other")
        self.assertEqual(dates(previous | {"mittauspaivamaara":None,"vahvistuspvm":None}), "undated")


if __name__ == "__main__":
    unittest.main()
