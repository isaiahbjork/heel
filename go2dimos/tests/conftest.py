import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
# hubs started by these tests never write go2hub/memory/ or load the CLIP model (same as go2hub/conftest.py)
os.environ.setdefault("GO2HUB_MEMORY", str(Path(__file__).with_name(".pytest_cache") / "go2mem"))
os.environ.setdefault("GO2HUB_EMBED", "off")
