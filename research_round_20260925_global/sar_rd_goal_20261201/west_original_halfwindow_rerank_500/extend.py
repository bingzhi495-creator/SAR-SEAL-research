"""Rerun the matched West whole-pool experiment at 500 exposure-equivalent epochs."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_original_halfwindow_rerank" / "study.py"


def main():
    spec = spec_from_file_location("matched_300_main", SOURCE)
    core = module_from_spec(spec)
    spec.loader.exec_module(core)
    load = core.load_script

    def load_with_longer_training(relative, name):
        module = load(relative, name)
        if relative == "west_rd_signed_union/study.py":
            module.EXPOSURE = 500
        return module

    with patch.multiple(core, HERE=HERE, load_script=load_with_longer_training):
        core.main()


if __name__ == "__main__":
    main()
