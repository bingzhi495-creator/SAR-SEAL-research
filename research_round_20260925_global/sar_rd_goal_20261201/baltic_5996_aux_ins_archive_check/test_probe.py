from unittest import TestCase, main
from xml.etree import ElementTree as ET

from probe import leaf_values, read_manifest_bindings


class TestInstrumentAudit(TestCase):
    def test_leaves_preserve_repeated_parameters_and_normalize_xml_format(self):
        first = ET.fromstring('<r xmlns="a"><x unit="ms"> 27 </x><x unit="Hz">4</x></r>')
        second = ET.fromstring('<r><x unit="ms">27</x><x unit="Hz">5</x></r>')
        a, b = leaf_values(first), leaf_values(second)
        self.assertEqual(len(a), 2)
        self.assertEqual([key for key in a if a[key] != b[key]], ["r/x[1]"])

    def test_manifest_parses_only_the_linked_auxiliary_input(self):
        xml = b'<r><processing><resource role="AUX_INS" name="a/b.SAFE"/><resource role="AUX_CAL" name="c.SAFE"/><resource role="Level-0 Product" name="d.SAFE"/></processing></r>'
        self.assertEqual(read_manifest_bindings(xml)["AUX_INS"], "b")


if __name__ == "__main__":
    main()
