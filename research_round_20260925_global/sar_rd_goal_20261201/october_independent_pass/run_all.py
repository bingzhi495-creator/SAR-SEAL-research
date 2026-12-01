"""Rebuild each admitted burst from verified official XML and check any earlier ordinary grid."""
import hashlib
import numpy as np

from map_pass import CACHE,DATA,HERE,annotations,publish,read,roster,run
from blind import GROUPS,build
from geocheck import run as check_geometry
from verify_domain import run as check_domain


def grid_signatures(folder):
    signatures={}
    for file in sorted(folder.glob('sea_*.npz')):
        with np.load(file,allow_pickle=False) as z:
            signatures[file.name]={k:hashlib.sha256(np.ascontiguousarray(z[k]).view(np.uint8)).hexdigest() for k in z.files}
    return signatures


def main():
    annotations()
    eligible,_=roster();assert list(eligible)==GROUPS
    source=DATA/'october_echo_intake/private'
    unchanged=0;existing=0
    for g in GROUPS:
        raw=source if g==1 else source/'groups'/str(g)
        before=grid_signatures(CACHE/str(g))
        run(g,raw/f'power_{g}.npy',raw/'timing.json')
        after=grid_signatures(CACHE/str(g))
        for k,hashes in before.items():
            assert k in after and after[k]==hashes,'Previously computed grid differs from the official XML replay'
            unchanged+=1
        existing+=len(before)
        print('verified burst',g,flush=True)
    check_geometry();build();check_domain()
    publish('replay.json',dict(groups=GROUPS,checked_previous_grids=existing,unchanged=unchanged,
         verified_xml_members=len(read(HERE/'product_xml.json')['sources']),
         computed_without_vessel_positions=True))


if __name__=='__main__':main()
