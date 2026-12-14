import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root so `import go2hub` works

# camera memory (go2hub/memory.py): tests never write into go2hub/memory/ and never load the CLIP model unless a
# test turns it on (tests/test_memory.py)
os.environ.setdefault("GO2HUB_MEMORY", str(Path(__file__).with_name(".pytest_cache") / "go2mem"))
os.environ.setdefault("GO2HUB_EMBED", "off")
# live person cues (go2hub/personcues.py): never the real Watch detector from tests (tests inject a fake one)
os.environ.setdefault("GO2HUB_CUES", "off")

# Plan only / Drive memory: never the real ~/.go2hub_dimos_mode from tests
os.environ.setdefault("GO2HUB_MODE_FILE", str(Path(__file__).with_name(".pytest_cache") / "dimos_mode"))
