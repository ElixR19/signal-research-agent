"""A deliberately small, polite client for the WorldQuant BRAIN API.

What it can do, and nothing more (every request is checked against ``ALLOWED``):

* sign in (``POST /authentication``, HTTP Basic), including the biometric ("persona") step;
* start ONE simulation (``POST /simulations``) and poll its progress URL;
* read back the resulting alpha, its yearly stats and its self-correlation;
* read the daily profit of an alpha from the user's own log, when the user asks for it.

It cannot submit alphas: no submit endpoint is implemented or allowed. Submission stays
manual on the website. It does not list or download datasets or data fields, and it never
reads other users' data.

Politeness: polling honours ``Retry-After`` and is never faster than
``limits.poll_seconds`` (>= 5 s); 429 and 5xx answers back off exponentially (also
honouring ``Retry-After``) and give up after ``limits.max_retries`` retries.

The endpoint shapes come from community clients, not from official documentation (which
BRAIN gives to consultants only), so responses are read defensively.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Self
from urllib.parse import urljoin, urlsplit

import httpx

from research_agent import __version__
from research_agent.brain.credentials import CredentialStore
from research_agent.brain.limits import MAX_BACKOFF_SECONDS, BrainLimits
from research_agent.brain_text import clean_brain_text

API_URL = "https://api.worldquantbrain.com"
# A plain, honest client name: no browser user agent.
USER_AGENT = f"signal-research-agent/{__version__} (personal research client; python-httpx)"
DEFAULT_SESSION_SECONDS = 3 * 3600  # when BRAIN does not say how long the token lasts
SESSION_MARGIN = 120.0  # re-authenticate this long before the token expires

_ID = r"[A-Za-z0-9_\-]+"
ALLOWED: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("POST", re.compile(r"^/authentication$")),
    ("GET", re.compile(r"^/authentication$")),
    ("POST", re.compile(rf"^/authentication/{_ID}$")),  # biometric (persona) confirmation
    ("POST", re.compile(r"^/simulations$")),
    ("GET", re.compile(rf"^/simulations/{_ID}$")),
    ("GET", re.compile(rf"^/alphas/{_ID}$")),
    ("GET", re.compile(rf"^/alphas/{_ID}/recordsets/yearly-stats$")),
    ("GET", re.compile(rf"^/alphas/{_ID}/recordsets/pnl$")),
    ("GET", re.compile(rf"^/alphas/{_ID}/correlations/self$")),
)


# ---- errors --------------------------------------------------------------------------------
class BrainError(RuntimeError):
    """Something went wrong talking to BRAIN."""


class EndpointRefused(BrainError):
    """The request is outside what this client is allowed to do."""


class NotLoggedIn(BrainError):
    pass


class AuthError(BrainError):
    pass


class BiometricsRequired(AuthError):
    def __init__(self, url: str) -> None:
        super().__init__(
            "BRAIN asks for biometric verification. Sign in on the dashboard's BRAIN page (or"
            " run 'research-agent brain login') and finish the check at this link: "
            f"{url}"
        )
        self.url = url


class TooManyErrors(BrainError):
    """BRAIN kept answering 429 / 5xx (or the network failed) after every retry."""

    rate_limited = False  # the last answer was a 429


class SimulationFailed(BrainError):
    """BRAIN refused or failed the simulation; ``message`` is what BRAIN said."""

    def __init__(self, message: str, status: str | None = None) -> None:
        message = clean_brain_text(message)
        super().__init__(message)
        self.message = message
        self.status = status


class SimulationTimeout(BrainError):
    pass


# ---- helpers -------------------------------------------------------------------------------
def retry_after(resp: httpx.Response, now: float | None = None) -> float:
    """Seconds from a Retry-After header (number or HTTP date); 0 when absent or bad."""
    value = resp.headers.get("Retry-After")
    if not value:
        return 0.0
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return 0.0
    return max(when.timestamp() - (time.time() if now is None else now), 0.0)


def json_or_empty(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except (json.JSONDecodeError, ValueError):
        return {}


def error_text(resp: httpx.Response) -> str:
    """BRAIN's own words for an error response, short."""
    data = json_or_empty(resp)
    if isinstance(data, dict) and data:
        for key in ("message", "detail", "error"):
            if isinstance(data.get(key), str) and data[key].strip():
                return clean_brain_text(data[key])
        parts = []
        for key, value in data.items():
            if isinstance(value, list):
                value = "; ".join(str(v) for v in value)
            parts.append(f"{key}: {value}")
        return "; ".join(parts)[:500]
    text = resp.text.strip()
    return (text[:500] if text else f"HTTP {resp.status_code}") or f"HTTP {resp.status_code}"


def read_session_expiry(path: Path | None) -> float | None:
    """When the saved session ends (epoch seconds), without any network call."""
    if path is None or not path.is_file():
        return None
    try:
        return float(json.loads(path.read_text())["expires_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _prompt_in_terminal(url: str) -> None:
    print(
        "\nBRAIN wants biometric verification. Open this link in your browser, finish the"
        f" check there, then come back:\n\n  {url}\n"
    )
    input("Press Enter when you have finished it... ")


class Pace:
    """Keeps new simulations and profit downloads apart from the request before them. One of
    these is shared by all clients of the dashboard."""

    def __init__(self) -> None:
        self.last: float | None = None

    def wait(self, clock: Callable[[], float], sleep: Callable[[float], None], gap: float) -> None:
        left = 0.0 if self.last is None else self.last + gap - clock()
        if 0 < left <= gap:
            sleep(left)


# ---- client --------------------------------------------------------------------------------
class BrainClient:
    def __init__(
        self,
        credentials: CredentialStore,
        limits: BrainLimits,
        *,
        session_path: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        prompt: Callable[[str], None] | None = None,
        log: Callable[[str], None] | None = None,
        base_url: str = API_URL,
    ) -> None:
        self.credentials = credentials
        self.limits = limits.clamped()
        self.session_path = session_path
        self.clock = clock
        self.sleep = sleep
        self.prompt = prompt  # None = non-interactive: biometrics raise BiometricsRequired
        self.log = log or (lambda _msg: None)
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(
            base_url=self.base_url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=httpx.Timeout(60.0, connect=20.0),
            follow_redirects=False,
            transport=transport,
        )
        self.pace = Pace()
        self.rate_limited = False  # a 429 that did not go away was met since this was reset
        self._expires_at: float | None = None
        self._load_session()

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- the allowlist ---------------------------------------------------------------
    def _checked_url(self, method: str, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme or parts.netloc:
            base = urlsplit(self.base_url)
            if (parts.scheme, parts.netloc) != (base.scheme, base.netloc):
                raise EndpointRefused(f"refusing to contact {parts.netloc or url}")
        path = parts.path or "/"
        if not any(m == method.upper() and rx.match(path) for m, rx in ALLOWED):
            raise EndpointRefused(f"{method.upper()} {path} is not something this client does")
        return url

    # ---- one request with retries ------------------------------------------------------
    def _send(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        auth: tuple[str, str] | None = None,
        reauth: bool = True,
    ) -> httpx.Response:
        url = self._checked_url(method, url)
        attempt = 0
        while True:
            problem: str
            wait_hint = 0.0
            try:
                try:
                    resp = self.http.request(method, url, json=json_body, auth=auth)
                finally:
                    if auth is None:
                        self.pace.last = self.clock()
            except httpx.TransportError as exc:
                problem = f"network error ({type(exc).__name__})"
            else:
                if resp.status_code == 401 and reauth:
                    self.log("BRAIN session expired; signing in again")
                    self.authenticate()
                    reauth = False
                    continue
                if resp.status_code != 429 and resp.status_code < 500:
                    return resp
                problem = f"HTTP {resp.status_code}"
                wait_hint = retry_after(resp, self.clock())
            if attempt >= self.limits.max_retries:
                error = TooManyErrors(
                    f"{method.upper()} {urlsplit(url).path}: {problem} after {attempt + 1}"
                    " tries; stopping so BRAIN is not overloaded"
                )
                error.rate_limited = problem == "HTTP 429"
                self.rate_limited = self.rate_limited or error.rate_limited
                raise error
            backoff = min(self.limits.backoff_seconds * 2**attempt, MAX_BACKOFF_SECONDS)
            wait = max(wait_hint, backoff)
            self.log(f"BRAIN answered {problem}; waiting {wait:.0f} s before retrying")
            self.sleep(wait)
            attempt += 1

    # ---- session -------------------------------------------------------------------
    def session_valid(self) -> bool:
        return self._expires_at is not None and self.clock() < self._expires_at - SESSION_MARGIN

    def session_expires_at(self) -> float | None:
        return self._expires_at

    def ensure_session(self) -> None:
        if not self.session_valid():
            self.authenticate()

    def authenticate(self) -> None:
        creds = self.credentials.load()
        if creds is None:
            raise NotLoggedIn(
                "no BRAIN login saved: sign in on the dashboard, or run 'research-agent brain login'"
            )
        self.http.cookies.clear()
        self._expires_at = None
        basic = (creds.email, creds.password)
        resp = self._send("POST", "/authentication", auth=basic, reauth=False)
        if resp.status_code == 401:
            challenge = resp.headers.get("WWW-Authenticate", "").strip().lower()
            location = resp.headers.get("Location")
            if challenge != "persona" or not location:
                raise AuthError(
                    "BRAIN rejected the email or password: sign in again on the dashboard, or"
                    " run 'research-agent brain login'"
                )
            persona_url = self._checked_url("POST", urljoin(str(resp.url), location))
            if self.prompt is None:
                raise BiometricsRequired(persona_url)
            for _ in range(3):
                self.prompt(persona_url)
                resp = self._send("POST", persona_url, auth=basic, reauth=False)
                if resp.status_code in (200, 201):
                    break
            else:
                raise AuthError("biometric verification was not completed; try again later")
        elif resp.status_code not in (200, 201):
            raise AuthError(f"sign-in failed: {error_text(resp)}")
        self._signed_in(resp)

    def confirm_biometrics(self, url: str) -> bool:
        """Ask once whether the check at ``url`` (from BiometricsRequired) is finished; signs
        in and returns True when it is. Same client as the one that raised it."""
        creds = self.credentials.load()
        if creds is None:
            raise NotLoggedIn("no BRAIN login saved: sign in first")
        resp = self._send("POST", url, auth=(creds.email, creds.password), reauth=False)
        if resp.status_code not in (200, 201):
            return False
        self._signed_in(resp)
        return True

    def _signed_in(self, resp: httpx.Response) -> None:
        self._expires_at = self.clock() + self._token_seconds(resp)
        self._save_session()
        self.log("signed in to BRAIN")

    @staticmethod
    def _token_seconds(resp: httpx.Response) -> float:
        data = json_or_empty(resp)
        token = data.get("token") if isinstance(data, dict) else None
        expiry = token.get("expiry") if isinstance(token, dict) else None
        try:
            seconds = float(expiry)
        except (TypeError, ValueError):
            return DEFAULT_SESSION_SECONDS
        return seconds if seconds > 0 else DEFAULT_SESSION_SECONDS

    def _save_session(self) -> None:
        if self.session_path is None:
            return
        cookies = [
            {"name": c.name, "value": c.value, "domain": c.domain, "path": c.path}
            for c in self.http.cookies.jar
        ]
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.session_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"expires_at": self._expires_at, "cookies": cookies}))
        try:
            os.chmod(tmp, 0o600)  # owner-only where the OS supports it
        except OSError:
            pass
        os.replace(tmp, self.session_path)

    def _load_session(self) -> None:
        path = self.session_path
        if path is None or not path.is_file():
            return
        try:
            data = json.loads(path.read_text())
            expires = float(data["expires_at"])
            cookies = data["cookies"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        if self.clock() >= expires - SESSION_MARGIN:
            return
        for c in cookies:
            self.http.cookies.set(
                c["name"], c["value"], domain=c.get("domain") or "", path=c.get("path") or "/"
            )
        self._expires_at = expires

    def forget_session(self) -> None:
        self.http.cookies.clear()
        self._expires_at = None
        if self.session_path is not None:
            try:
                self.session_path.unlink()
            except FileNotFoundError:
                pass

    # ---- simulations ---------------------------------------------------------------
    def start_simulation(self, payload: dict) -> str:
        """POST one simulation; returns its absolute progress URL."""
        self.ensure_session()
        self.pace.wait(self.clock, self.sleep, self.limits.poll_seconds)
        resp = self._send("POST", "/simulations", json_body=payload)
        if resp.status_code not in (200, 201, 202):
            raise SimulationFailed(error_text(resp), f"HTTP {resp.status_code}")
        location = resp.headers.get("Location")
        if not location:
            raise BrainError("BRAIN accepted the simulation but gave no progress URL")
        url = urljoin(str(resp.url), location)
        self._checked_url("GET", url)
        return url

    def poll(
        self,
        url: str,
        *,
        timeout: float,
        on_progress: Callable[[float | None, float], None] | None = None,
    ) -> tuple[int, Any]:
        """GET ``url`` until it stops sending Retry-After; returns (status, JSON)."""
        start = self.clock()
        while True:
            resp = self._send("GET", url)
            wait = retry_after(resp, self.clock())
            data = json_or_empty(resp)
            if resp.status_code >= 400 or wait <= 0:
                return resp.status_code, data
            elapsed = self.clock() - start
            if elapsed > timeout:
                raise SimulationTimeout(f"still not finished after {elapsed / 60:.0f} minutes")
            if on_progress is not None:
                progress = data.get("progress") if isinstance(data, dict) else None
                on_progress(progress if isinstance(progress, int | float) else None, elapsed)
            self.sleep(max(wait, self.limits.poll_seconds))

    def wait_for_simulation(
        self, url: str, on_progress: Callable[[float | None, float], None] | None = None
    ) -> str:
        """Poll a simulation to the end; returns the BRAIN alpha id or raises SimulationFailed."""
        status, data = self.poll(
            url, timeout=self.limits.simulation_timeout_minutes * 60, on_progress=on_progress
        )
        if not isinstance(data, dict):
            data = {}
        if status >= 400:
            raise SimulationFailed(
                str(data.get("message") or data.get("detail") or f"HTTP {status}"), f"HTTP {status}"
            )
        alpha = data.get("alpha")
        if alpha:
            return str(alpha)
        state = str(data.get("status") or "").upper() or None
        message = data.get("message") or data.get("detail")
        if not message:
            message = json.dumps(data)[:500] if data else "simulation ended without an alpha"
        raise SimulationFailed(str(message), state)

    # ---- reading results -----------------------------------------------------------
    def get_alpha(self, alpha_id: str) -> dict:
        resp = self._send("GET", f"/alphas/{alpha_id}")
        if resp.status_code != 200:
            raise BrainError(f"could not read alpha {alpha_id}: {error_text(resp)}")
        data = json_or_empty(resp)
        if not isinstance(data, dict):
            raise BrainError(f"alpha {alpha_id}: unexpected response shape")
        return data

    def _optional(self, path: str, timeout: float = 300) -> dict | None:
        try:
            status, data = self.poll(path, timeout=timeout)
        except (SimulationTimeout, TooManyErrors) as exc:
            self.log(f"skipped {path}: {exc}")
            return None
        if status != 200 or not isinstance(data, dict):
            self.log(f"skipped {path}: HTTP {status}")
            return None
        return data

    def yearly_stats(self, alpha_id: str) -> dict | None:
        return self._optional(f"/alphas/{alpha_id}/recordsets/yearly-stats")

    def pnl(self, alpha_id: str) -> Any:
        """The daily profit table of one of the user's own alphas (see research_agent.profit)."""
        self.ensure_session()
        self.pace.wait(self.clock, self.sleep, self.limits.poll_seconds)
        status, data = self.poll(f"/alphas/{alpha_id}/recordsets/pnl", timeout=300)
        if status != 200:
            detail = data.get("detail") if isinstance(data, dict) else None
            raise BrainError(f"BRAIN answered HTTP {status}" + (f" ({detail})" if detail else ""))
        return data

    def self_correlation(self, alpha_id: str) -> dict | None:
        return self._optional(f"/alphas/{alpha_id}/correlations/self")
