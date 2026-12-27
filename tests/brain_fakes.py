"""A fake BRAIN API for tests (httpx.MockTransport): no test ever contacts the real one."""

from __future__ import annotations

import json

import httpx

from research_agent.brain import BrainClient, BrainLimits, CredentialStore

API = "https://api.worldquantbrain.com"

# Shaped like GET /alphas/{id} in community clients, with made-up numbers.
ALPHA = {
    "id": "AbC123",
    "type": "REGULAR",
    "status": "UNSUBMITTED",
    "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
    "regular": {"code": "group_neutralize(rank(ts_delta(close, 5)), sector)"},
    "is": {
        "pnl": 1234567,
        "bookSize": 20000000,
        "longCount": 2500,
        "shortCount": 0,
        "turnover": 0.284,
        "returns": 0.352,
        "drawdown": 0.41,
        "margin": 0.0025,
        "sharpe": 0.92,
        "fitness": 1.04,
        "startDate": "2019-01-01",
        "checks": [
            {"name": "LOW_SHARPE", "result": "FAIL", "limit": 1.25, "value": 0.92},
            {"name": "LOW_FITNESS", "result": "PASS", "limit": 1.0, "value": 1.04},
            {"name": "LOW_TURNOVER", "result": "PASS", "limit": 0.01, "value": 0.284},
            {"name": "HIGH_TURNOVER", "result": "PASS", "limit": 0.7, "value": 0.284},
            {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "FAIL", "limit": 0.4, "value": -0.3},
            {"name": "SELF_CORRELATION", "result": "PENDING"},
            {"name": "MATCHES_COMPETITION", "result": "PASS"},
        ],
    },
}

YEARLY = {
    "schema": {
        "properties": [
            {"name": "year"},
            {"name": "pnl"},
            {"name": "turnover"},
            {"name": "sharpe"},
            {"name": "returns"},
            {"name": "fitness"},
        ]
    },
    "records": [
        ["2019", 1, 0.31, 1.6, 0.45, 1.9],
        ["2020", 1, 0.25, 1.7, 0.8, 3.0],
        ["2021", 1, 0.27, 1.2, 0.4, 1.4],
        ["2022", 1, 0.26, -0.5, -0.25, -0.5],
        ["2023", 1, 0.24, 0.9, 0.3, 1.0],
    ],
}

CORRELATIONS = {
    "schema": {"properties": [{"name": "id"}, {"name": "correlation"}, {"name": "sharpe"}]},
    "records": [["Old1", 0.41, 1.5], ["Old2", 0.62, 1.31]],
    "max": 0.62,
    "min": -0.1,
}


class FakeBrain:
    """Routes requests like the BRAIN API; every request is recorded in ``self.requests``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.auth = "ok"  # ok / bad / persona
        self.persona_done = True
        self.poll_retry_after = ["2.5", "12"]  # one entry per in-progress poll
        self.final: dict = {"id": "sim1", "status": "COMPLETE", "alpha": "AbC123"}
        self.sim_responses: list[httpx.Response] = []  # queued answers for POST /simulations
        self.alpha = ALPHA
        self.yearly = YEARLY
        self.correlations = CORRELATIONS
        self.corr_retry = ["3"]
        self.pnl: dict = {}  # BRAIN id -> answer (a table, or an httpx.Response)
        self.expire_once = False  # answer the next simulations POST with 401

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def paths(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        method, path = request.method, request.url.path
        if path == "/authentication" and method == "POST":
            if self.auth == "bad":
                return httpx.Response(401, json={"detail": "Incorrect credentials"})
            if self.auth == "persona":
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": "persona",
                        "Location": "/authentication/persona?inquiry=inq_123",
                    },
                )
            return self._signed_in()
        if path == "/authentication/persona" and method == "POST":
            return self._signed_in() if self.persona_done else httpx.Response(401)
        if path == "/simulations" and method == "POST":
            if self.expire_once:
                self.expire_once = False
                return httpx.Response(401, json={"detail": "expired"})
            if self.sim_responses:
                return self.sim_responses.pop(0)
            return httpx.Response(201, headers={"Location": f"{API}/simulations/sim1"})
        if path == "/simulations/sim1" and method == "GET":
            if self.poll_retry_after:
                ra = self.poll_retry_after.pop(0)
                return httpx.Response(200, headers={"Retry-After": ra}, json={"progress": 0.5})
            return httpx.Response(200, json=self.final)
        if path == "/alphas/AbC123" and method == "GET":
            return httpx.Response(200, json=self.alpha)
        if path == "/alphas/AbC123/recordsets/yearly-stats":
            return httpx.Response(200, json=self.yearly)
        if path.endswith("/recordsets/pnl") and path.split("/")[2] in self.pnl:
            answer = self.pnl[path.split("/")[2]]
            answer = answer.pop(0) if isinstance(answer, list) else answer
            return (
                answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)
            )
        if path == "/alphas/AbC123/correlations/self":
            if self.corr_retry:
                return httpx.Response(200, headers={"Retry-After": self.corr_retry.pop(0)})
            return httpx.Response(200, json=self.correlations)
        return httpx.Response(404, json={"detail": f"no route {method} {path}"})

    @staticmethod
    def _signed_in() -> httpx.Response:
        return httpx.Response(
            201,
            headers={"Set-Cookie": "t=jwt-token-value; Domain=api.worldquantbrain.com; Path=/"},
            content=json.dumps({"user": {"id": "U1"}, "token": {"expiry": 14400.0}}),
        )


class Clock:
    def __init__(self, start: float = 1_766_300_000.0) -> None:  # 2025-12-21 06:13 UTC
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def saved_credentials() -> CredentialStore:
    """Credentials in the (test-patched, in-memory) keyring."""
    store = CredentialStore()
    store.save("me@example.com", "pw-123")
    return store


def make_client(
    fake: FakeBrain,
    clock: Clock,
    *,
    credentials: CredentialStore | None = None,
    limits: BrainLimits | None = None,
    session_path=None,
    prompt=None,
) -> BrainClient:
    return BrainClient(
        credentials or saved_credentials(),
        limits or BrainLimits(),
        session_path=session_path,
        transport=fake.transport(),
        clock=clock,
        sleep=clock.sleep,
        prompt=prompt,
    )
