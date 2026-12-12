import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root so `import go2hub`, `import go2agent` work
# hub memory in tests: a throwaway store, no CLIP model load (same as go2hub/conftest.py)
os.environ.setdefault("GO2HUB_MEMORY", str(Path(__file__).with_name(".pytest_cache") / "go2mem"))
os.environ.setdefault("GO2HUB_EMBED", "off")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_chats(tmp_path, monkeypatch):
    """Each test gets its own agent chat store (task ids repeat across tests: no accidental follow-ups)."""
    monkeypatch.setenv("GO2AGENT_CHATS", str(tmp_path / "chats"))
