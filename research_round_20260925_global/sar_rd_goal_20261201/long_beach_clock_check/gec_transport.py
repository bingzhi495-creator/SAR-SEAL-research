"""Relay the same public GEC to the existing overview reader by bounded ranges."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json

import numpy as np

from measure import DATA, HERE, PUBLIC, SPACING, plane, sample, save


def legacy():
    path = PUBLIC / "newark_jan28_search" / "blind.py"
    spec = spec_from_file_location("newark_gec_reader", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DATA = DATA / "bounded_gec"
    return module


@contextmanager
def local_gec(url):
    with legacy().local_ranged_gec(url) as local:
        yield local


def probe():
    source = json.loads((HERE / "source.json").read_bytes())
    with local_gec(source["GEC"]) as url:
        reader = sample.PublicFile(source["CPHD"])
        try:
            meta = sample.metadata(reader)
            xyz, active, _ = plane.coordinates(meta[1], SPACING)
        finally:
            reader.close()
        focused, info = plane.focused_overview(url, xyz)
    support = active & np.isfinite(focused) & (focused > 0)
    cache = DATA / "bounded_gec" / "gec_ranges"
    source_info = json.loads((cache / "object.json").read_bytes())
    summary = dict(overview=info, exact_object_bytes=source_info["size"], object_etag=source_info["etag"],
                   unique_range_bytes=sum(p.stat().st_size for p in cache.glob("*.bin")),
                   finite_active_pixels=int((active & np.isfinite(focused)).sum()),
                   positive_active_pixels=int(support.sum()), plane_cells=int(active.sum()),
                   field_sha256=sha256(np.asarray(focused, dtype="<f8").tobytes()).hexdigest(),
                   official_overview_and_interpolation_kept=True, formal_confirmation_scored=False)
    assert summary["exact_object_bytes"] == 485032046
    assert source_info["etag"].strip('"') == "1b2d44ffbf9e8d74ab8033e515930e5a-10"
    assert support.sum() > 1000
    save("gec_probe.json", summary)
    print("Bounded official GEC overview verified", flush=True)


if __name__ == "__main__":
    probe()
