import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root so `import go2hub`, `import go2agent` work
# hub memory in tests: a throwaway store, no CLIP model load (same as go2hub/conftest.py)
os.environ.setdefault("GO2HUB_MEMORY", str(Path(__file__).with_name(".pytest_cache") / "go2mem"))
os.environ.setdefault("GO2HUB_EMBED", "off")
# live person cues (go2hub/personcues.py): never the real Watch detector from tests (tests inject a fake one)
os.environ.setdefault("GO2HUB_CUES", "off")
# the scripted tests were written for the blocking go_to: same drive code, held until it ends. The non-blocking
# path (production default 4 s) is tested in tests/test_async_drive.py with a short hold.
os.environ.setdefault("GO2AGENT_GO_TO_HOLD_S", "inf")
os.environ.setdefault("GO2AGENT_JUDGE_MODEL", "")  # no photo judge calls in tests (fake clients)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_chats(tmp_path, monkeypatch):
    """Each test gets its own agent chat store (task ids repeat across tests: no accidental follow-ups)."""
    monkeypatch.setenv("GO2AGENT_CHATS", str(tmp_path / "chats"))

import os as _os
from pathlib import Path as _P
# Plan only / Drive memory: never the real ~/.go2hub_dimos_mode from tests (hubs started here inherit this)
_os.environ.setdefault("GO2HUB_MODE_FILE", str(_P(__file__).with_name(".pytest_cache") / "dimos_mode"))
