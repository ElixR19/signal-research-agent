from pathlib import Path

import pytest

from research_agent.knowledge import KnowledgeBase

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_KNOWLEDGE = PROJECT_ROOT / "private" / "knowledge"


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    """KB built only from the synthetic fixture folder."""
    return KnowledgeBase(FIXTURES).load()


class MemoryKeyring:
    """In-memory stand-in for the OS credential store: tests never touch the real one."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}

    def get_password(self, service, username):
        return self.items.get((service, username))

    def set_password(self, service, username, password):
        self.items[(service, username)] = password

    def delete_password(self, service, username):
        if (service, username) not in self.items:
            raise KeyError(username)
        del self.items[(service, username)]


@pytest.fixture(autouse=True)
def memory_keyring(monkeypatch) -> MemoryKeyring:
    """Every test gets an empty in-memory keyring in place of Windows Credential Manager."""
    import keyring

    backend = MemoryKeyring()
    for name in ("get_password", "set_password", "delete_password"):
        monkeypatch.setattr(keyring, name, getattr(backend, name))
    return backend
