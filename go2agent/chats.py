"""Chat persistence (PROTOCOL.md "Chats contract"): one Claude conversation per app chat id, kept across tasks and restarts.

Disk (`<GO2HUB_MEMORY or go2hub/memory>/chats/`, gitignored with the memory store):
- `index.json`: {chat: {chat, title, updated (unix s), n (events)}}
- `<chat>.json`: {chat, title, updated, messages (Claude history, JSON blocks), frames (frame registry, no JPEGs)}
- `<chat>.events.json`: [agent_event ...] in order (no thumbs), user turns as {kind:"user", text, id, chat, ts}
The agent writes; the hub only reads (agent_chats / agent_chat_get), so history works with the agent off.
Writes are atomic (tmp + replace). Cap CAP chats, oldest `updated` dropped.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

log = logging.getLogger("go2agent.chats")

CAP = int(os.environ.get("GO2AGENT_CHATS_CAP", "50"))
KEEP_IMAGES, PRUNE_ABOVE = 8, 16
_OK = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def chats_dir() -> Path:
    env = os.environ.get("GO2AGENT_CHATS")
    if env:
        return Path(env)
    mem = os.environ.get("GO2HUB_MEMORY")
    return (Path(mem) if mem else Path(__file__).resolve().parents[1] / "go2hub" / "memory") / "chats"


def safe_id(chat) -> str | None:
    if chat is None:
        return None
    c = str(chat).strip()
    if not c:
        return None
    return c if _OK.match(c) and c not in (".", "..", "index") else "h" + hashlib.sha1(c.encode()).hexdigest()[:20]


def _write(p: Path, data) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, default=str))
    tmp.replace(p)


def _read(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def block_dict(b) -> dict:
    """An SDK content block (or the fake's SimpleNamespace) -> a plain dict the API accepts back."""
    if isinstance(b, dict):
        return b
    if hasattr(b, "model_dump"):
        return b.model_dump(mode="json", exclude_none=True)
    d = {k: v for k, v in vars(b).items() if v is not None}
    return d


def prune_images(messages: list, keep: int = KEEP_IMAGES, above: int = PRUNE_ABOVE) -> int:
    """More than `above` image blocks: replace all but the last `keep` with a short text. Only call between tasks
    (it changes earlier content: one cache rewrite per prune, not per call). -> images dropped."""
    spots = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for i, b in enumerate(c):
            if isinstance(b, dict) and b.get("type") == "image":
                spots.append((c, i))
            elif isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                for j, x in enumerate(b["content"]):
                    if isinstance(x, dict) and x.get("type") == "image":
                        spots.append((b["content"], j))
    if len(spots) <= above:
        return 0
    drop = spots[:-keep]
    for lst, i in drop:
        lst[i] = {"type": "text", "text": "[older image dropped to keep the chat short; its frame id is in the text "
                                          "next to it, load-free: ask for a new look if needed]"}
    return len(drop)


def close_dangling(messages: list, why: str) -> None:
    """The last assistant turn asked for tools that never got results (cancel, report, crash): answer them so the
    conversation stays valid for the next task."""
    if not messages or messages[-1].get("role") != "assistant":
        return
    uses = [b for b in messages[-1].get("content") or [] if isinstance(b, dict) and b.get("type") == "tool_use"]
    if not uses:
        return
    messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": b["id"],
         "content": "reported: task finished" if b.get("name") == "report" else f"not run: {why}",
         "is_error": b.get("name") != "report"} for b in uses]})


class Chats:
    def __init__(self, root: Path | None = None, cap: int = CAP):
        self.root = Path(root) if root else chats_dir()
        self.cap = cap
        self.cache: dict[str, dict] = {}

    def _p(self, chat: str, suffix: str = ".json") -> Path:
        return self.root / f"{chat}{suffix}"

    def load(self, chat: str) -> dict:
        if chat in self.cache:
            return self.cache[chat]
        d = _read(self._p(chat), None) or {}
        frames = {}
        for k, v in (d.get("frames") or {}).items():
            try:
                frames[int(k)] = v
            except ValueError:
                pass
        c = {"chat": chat, "title": d.get("title") or "", "updated": d.get("updated") or time.time(),
             "messages": d.get("messages") or [], "frames": frames,
             "events": _read(self._p(chat, ".events.json"), [])}
        self.cache[chat] = c
        return c

    def add_event(self, chat: str, ev: dict) -> None:
        c = self.load(chat)
        e = {k: v for k, v in ev.items() if k not in ("thumb", "t")}
        e.setdefault("ts", time.time())
        c["events"].append(e)
        c["updated"] = e["ts"]

    def save(self, chat: str) -> None:
        c = self.load(chat)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            frames = {str(k): {kk: vv for kk, vv in v.items() if kk not in ("jpeg", "full")} for k, v in c["frames"].items()}
            _write(self._p(chat), {"chat": chat, "title": c["title"], "updated": c["updated"],
                                   "messages": c["messages"], "frames": frames})
            _write(self._p(chat, ".events.json"), c["events"])
            idx = _read(self.root / "index.json", {})
            idx[chat] = {"chat": chat, "title": c["title"], "updated": c["updated"], "n": len(c["events"])}
            for old in sorted(idx.values(), key=lambda r: r.get("updated") or 0)[:max(0, len(idx) - self.cap)]:
                cid = old["chat"]
                idx.pop(cid, None)
                self.cache.pop(cid, None)
                for suf in (".json", ".events.json"):
                    try:
                        self._p(cid, suf).unlink()
                    except OSError:
                        pass
            _write(self.root / "index.json", idx)
        except OSError:
            log.warning("chat %s not saved", chat, exc_info=True)


# hub side (read only) -----------------------------------------------------------------------------------
def list_chats(root: Path) -> list[dict]:
    idx = _read(Path(root) / "index.json", {})
    rows = [r for r in idx.values() if isinstance(r, dict) and r.get("chat")]
    return sorted(rows, key=lambda r: -(r.get("updated") or 0))


def chat_events(root: Path, chat) -> list[dict]:
    c = safe_id(chat)
    if c is None:
        return []
    ev = _read(Path(root) / f"{c}.events.json", [])
    return ev if isinstance(ev, list) else []
