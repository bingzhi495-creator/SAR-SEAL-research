"""Check the bounded and complete portions of the published VDS2RAW admission."""
from pathlib import Path
import json


def verify(folder):
    data = json.loads((folder / 'receipt.json').read_bytes())
    assert data['official_raw_catalogue_products'] == 145
    assert data['year_envelope_radar_products'] == 5
    metadata = data['label_lists']
    assert {s: (m['images'], m['boxes']) for s, m in metadata.items()} == {
        'train': (105, 483), 'val': (27, 119), 'test': (34, 93)}
    assert sum(m['images'] for m in metadata.values()) == data['author_labelled_optical_images'] == 166
    assert data['indexed_members'] == 396 and data['available_tiff_members'] == 389
    assert sorted(data['capture_sequence_counts'].values()) == [1] * 8
    assert data['geographically_sampled_labelled_images'] == 8
    assert data['year_envelope_possible_pairs'] == 8 * 5
    assert all(x['confirmed_axis_bbox_overlap'] == x['swapped_axis_control_overlap'] == 0
               for x in data['year_envelope_and_nominal_bbox_overlap'].values())
    assert data['optical_tiff_headers_with_datetime'] == data['optical_tiff_headers_with_exif_or_gps_ifd'] == 0
    assert data['optical_images_with_acquisition_clock_in_author_manifest'] == 0
    io = data['official_zip']
    accounted = sum(io[k]['bytes'] for k in ('metadata', 'end', 'directory'))
    accounted += sum(x['bytes'] for m in metadata.values() for x in m['reads'])
    accounted += data['header_prefix_bytes']
    assert accounted == data['accepted_public_network_bytes'] == 283665
    assert data['new_echo_bytes'] == data['added_formally_scored_km2'] == 0
    assert not data['whole_water_adjudication_obtained']


if __name__ == '__main__':
    verify(Path(__file__).resolve().parent)
    print('VDS2RAW archive extent, label counts, bounded byte reads and 40 representative comparisons verified')
