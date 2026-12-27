"""The dashboard on invented data: ``research-agent demo``.

It lives in its own temporary folder, which is removed when it stops. The configuration is built
here and not read from a file or the environment, the login is made up and kept in memory, BRAIN and
Gemini are the fakes of world.py, and guard.py refuses everything else.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from research_agent.brain import BrainClient, CredentialStore, load_limits, session_path
from research_agent.config import AppConfig
from research_agent.demo.guard import lock_down
from research_agent.demo.history import write_knowledge, write_log
from research_agent.demo.world import DemoBrain, DemoGemini
from research_agent.profit import ProfitCache
from research_agent.store import Store

MODEL = "demo-model"
SHORTEST_WAIT = 0.6  # seconds; the demo does not wait as long as the real thing


class MemoryKeyring:
    """A login that exists only in this program."""

    def __init__(self) -> None:
        self.saved = {}

    def get_password(self, service: str, name: str) -> str | None:
        return self.saved.get((service, name))

    def set_password(self, service: str, name: str, value: str) -> None:
        self.saved[service, name] = value

    def delete_password(self, service: str, name: str) -> None:
        del self.saved[service, name]


def demo_config(home: Path) -> AppConfig:
    """Nothing here comes from the environment or a credentials file."""
    private = home / "private"
    return AppConfig(
        root=home,
        llm_model=MODEL,
        llm_model_strong=MODEL,
        knowledge_dir=private / "knowledge",
        data_dir=private / "results",
    )


def demo_app(home: Path, *, sleep: Callable[[float], None] | None = None, autostart: bool = True):
    """The ordinary dashboard with everything real swapped out."""
    from research_agent.ui.server import create_app

    sleep = sleep or (lambda seconds: time.sleep(min(seconds, SHORTEST_WAIT)))
    cfg, brain = demo_config(home), DemoBrain()
    brain.polls = 2
    store = Store.in_dir(cfg.data_dir)
    write_log(store, ProfitCache(cfg.data_dir), write_knowledge(home), brain, waiting=True)
    creds = CredentialStore(backend=MemoryKeyring())
    creds.save("demo@example.com", "not-a-password")

    def seen() -> set[str]:
        old = {d.expression for d in store.dropped(limit=1000)}
        return old | {a.code_original for a in store.alphas()}

    gemini = DemoGemini(seen, lambda: sleep(4))

    def client(c: AppConfig) -> BrainClient:
        return BrainClient(
            creds,
            load_limits(c.root),
            session_path=session_path(c),
            transport=brain.transport(),
            sleep=sleep,
        )

    app = create_app(
        config=cfg,
        client_factory=lambda _c: gemini,
        credentials=creds,
        brain_factory=client,
        autostart=autostart,
        demo=True,
    )
    app.state.demo_brain, app.state.demo_store = brain, store
    return app


def _remove(home: Path) -> None:
    """Delete the demo's folder by full paths. shutil.rmtree works with relative ones on Linux,
    and the guard cannot tell those from the real project's folders."""
    for folder, folders, files in os.walk(home, topdown=False):
        for remove, names in ((os.remove, files), (os.rmdir, folders)):
            for name in names:
                with contextlib.suppress(OSError):  # still open somewhere: leave it
                    remove(os.path.join(folder, name))
    with contextlib.suppress(OSError):
        os.rmdir(home)


def run(serve: Callable[[object], None]) -> None:
    """Build the demo in a new temporary folder, lock it in there and serve it."""
    home = Path(tempfile.mkdtemp(prefix="research-agent-demo-")).resolve()
    lock_down(home)
    try:
        app = demo_app(home)
        try:
            serve(app)
        finally:
            app.state.demo_store.engine.dispose()
    finally:
        _remove(home)
