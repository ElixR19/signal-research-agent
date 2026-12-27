"""BRAIN email and password in the operating system's credential store (Windows Credential
Manager), through ``keyring``. Nothing is written to the project folder.

Only ``research-agent brain login`` (it asks with getpass) and the dashboard's sign-in form
write them; only the BRAIN client reads them, at the moment it authenticates.
"""

from __future__ import annotations

from dataclasses import dataclass

SERVICE = "brain-alpha-agent/worldquantbrain"
EMAIL_SLOT = "__email__"  # the keyring "username" under which the email itself is kept


@dataclass(frozen=True)
class Credentials:
    email: str
    password: str

    def __repr__(self) -> str:  # never show the password
        return f"Credentials(email={self.email!r}, password='***')"


class TypedCredentials:
    """A login that was just typed in and is not saved yet: tried once, kept in memory only."""

    def __init__(self, email: str, password: str) -> None:
        self._creds = Credentials(email.strip(), password)

    def load(self) -> Credentials:
        return self._creds


class CredentialStore:
    """Thin wrapper over a keyring module/backend (tests pass an in-memory one)."""

    def __init__(self, backend=None, service: str = SERVICE) -> None:
        if backend is None:
            import keyring

            backend = keyring
        self.backend = backend
        self.service = service

    def save(self, email: str, password: str) -> None:
        email = email.strip()
        if not email or not password:
            raise ValueError("email and password must not be empty")
        old = self.email()
        self.backend.set_password(self.service, EMAIL_SLOT, email)
        self.backend.set_password(self.service, email, password)
        if old and old != email:
            self._delete(old)

    def email(self) -> str | None:
        try:
            return self.backend.get_password(self.service, EMAIL_SLOT)
        except Exception:  # noqa: BLE001  a missing/locked backend counts as "not saved"
            return None

    def load(self) -> Credentials | None:
        email = self.email()
        if not email:
            return None
        try:
            password = self.backend.get_password(self.service, email)
        except Exception:  # noqa: BLE001  same: ask for the login again
            return None
        return Credentials(email, password) if password else None

    def has_credentials(self) -> bool:
        return self.load() is not None

    def delete(self) -> bool:
        """Remove both entries; returns True when something was removed."""
        email = self.email()
        removed = False
        if email:
            removed |= self._delete(email)
        removed |= self._delete(EMAIL_SLOT)
        return removed

    def _delete(self, username: str) -> bool:
        try:
            self.backend.delete_password(self.service, username)
            return True
        except Exception:  # noqa: BLE001  nothing stored under that name
            return False
