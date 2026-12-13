"""go2agent: Claude drives the Go2 through go2hub (docs/PROTOCOL.md "Memory + agent").

  .venv-cam/bin/python -m go2agent --hub http://127.0.0.1:8765          # the hub starts this itself with --agent on
  .venv-cam/bin/python -m go2agent --hub http://127.0.0.1:8790 --fake   # scripted, no key, no cost (app work)

Key: ~/.anthropic_api_key (chmod 600). Missing -> state.agent.status "no_key"; the file is re-read every second, so
adding it needs no restart. Pairing code (hubs with pairing on): env GO2AGENT_CODE (the hub's supervisor sets it).
"""
import argparse
import asyncio
import logging
import os

from .agent import MAX_CALLS, MAX_VIEWPOINTS, Agent
from .hubclient import HubClient


class FakeFactory:
    """--fake: a fresh ScriptedSearch per task (the first user message starts a task)."""

    def __init__(self):
        from .fakeclaude import FakeClaude
        self.policy = None
        self.fc = FakeClaude(self._script, delay=0.6)
        self.beta = self.fc.beta

    def _script(self, i, messages, kw):
        from .fakeclaude import ScriptedSearch
        if len(messages) == 1:
            first = messages[0]["content"][0]["text"].splitlines()[0]
            from .detector import target_from_text
            task = first.removeprefix("Task from the user: ")
            tg = target_from_text(task)
            self.policy = ScriptedSearch(tg.label() if tg else task[:60])
        return self.policy(1 if len(messages) > 1 else 0, messages, kw)


async def amain(a) -> None:
    hub = HubClient(a.hub, name=a.name)
    agent = Agent(hub, client=FakeFactory() if a.fake else None, max_viewpoints=a.max_viewpoints or MAX_VIEWPOINTS,
                  max_calls=a.max_calls or MAX_CALLS)
    stop = asyncio.Event()
    await asyncio.gather(hub.run(stop), agent.run(stop))


def main():
    p = argparse.ArgumentParser(prog="go2agent")
    p.add_argument("--hub", default=os.environ.get("GO2AGENT_HUB", "http://127.0.0.1:8765"))
    p.add_argument("--name", default="agent")  # the controller name while look_around turns (the app knows "agent")
    p.add_argument("--max-viewpoints", type=int, default=None, help="default: unlimited (env GO2AGENT_MAX_VIEWPOINTS)")
    p.add_argument("--max-calls", type=int, default=None, help="default: unlimited (env GO2AGENT_MAX_CALLS)")
    p.add_argument("--fake", action="store_true", help="scripted stand-in for Claude: no key, no API calls")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
