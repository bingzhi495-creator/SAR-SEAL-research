"""Public entry point for the bounded historical GRD provider."""
from pathlib import Path
import runpy


_PROVIDER = runpy.run_path(str(Path(__file__).with_name("provider.py")))
apply_history = _PROVIDER["apply_history"]
measure = _PROVIDER["measure"]
