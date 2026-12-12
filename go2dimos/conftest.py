

import os as _os
from pathlib import Path as _P
# Plan only / Drive memory: never the real ~/.go2hub_dimos_mode from tests (hubs started here inherit this)
_os.environ.setdefault("GO2HUB_MODE_FILE", str(_P(__file__).with_name(".pytest_cache") / "dimos_mode"))
