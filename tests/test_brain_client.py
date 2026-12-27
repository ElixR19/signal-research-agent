"""BRAIN client against a mocked API: auth, polling, backoff, errors, the endpoint allowlist."""

import inspect
import json
from email.utils import formatdate

import httpx
import pytest

import research_agent.brain.client as client_mod
from research_agent.brain import (
    AuthError,
    BiometricsRequired,
    BrainClient,
    BrainLimits,
    EndpointRefused,
    NotLoggedIn,
    SimulationFailed,
    TooManyErrors,
)
from research_agent.brain.client import read_session_expiry, retry_after
from research_agent.brain.credentials import CredentialStore
from research_agent.settings import SimulationSettings
from tests.brain_fakes import API, Clock, FakeBrain, make_client

PAYLOAD = SimulationSettings().to_payload("group_neutralize(rank(ts_delta(close, 5)), sector)")


@pytest.fixture
def fake() -> FakeBrain:
    return FakeBrain()


@pytest.fixture
def clock() -> Clock:
    return Clock()


def test_sign_in_saves_session_and_a_new_client_reuses_it(fake, clock, tmp_path):
    path = tmp_path / "private" / "brain_session.json"
    c1 = make_client(fake, clock, session_path=path)
    c1.authenticate()
    assert c1.session_valid()
    auth = fake.requests[0]
    assert auth.headers["authorization"].startswith("Basic ")
    saved = json.loads(path.read_text())
    assert saved["cookies"][0]["name"] == "t"
    assert read_session_expiry(path) == pytest.approx(clock.now + 14400)

    fake.requests.clear()
    c2 = make_client(fake, clock, session_path=path)
    url = c2.start_simulation(PAYLOAD)
    assert url == f"{API}/simulations/sim1"
    assert fake.paths() == ["POST /simulations"]  # no second sign-in
    sent = fake.requests[0]
    assert "t=jwt-token-value" in sent.headers["cookie"]
    assert "authorization" not in sent.headers  # password only goes to /authentication
    body = json.loads(sent.content)
    assert body["type"] == "REGULAR" and body["regular"].startswith("group_neutralize")
    assert body["settings"]["decay"] == 0 and body["settings"]["neutralization"] == "NONE"


def test_expired_session_is_not_reused(fake, clock, tmp_path):
    path = tmp_path / "s.json"
    make_client(fake, clock, session_path=path).authenticate()
    clock.now += 14400
    fake.requests.clear()
    c2 = make_client(fake, clock, session_path=path)
    assert not c2.session_valid()
    c2.start_simulation(PAYLOAD)
    assert fake.paths() == ["POST /authentication", "POST /simulations"]


def test_wrong_password(fake, clock):
    fake.auth = "bad"
    with pytest.raises(AuthError, match="email or password"):
        make_client(fake, clock).authenticate()


def test_no_saved_login(fake, clock):
    client = make_client(fake, clock, credentials=CredentialStore())
    with pytest.raises(NotLoggedIn):
        client.start_simulation(PAYLOAD)
    assert fake.requests == []


def test_biometrics_without_a_terminal_gives_the_link(fake, clock):
    fake.auth = "persona"
    with pytest.raises(BiometricsRequired) as err:
        make_client(fake, clock).authenticate()
    assert err.value.url == f"{API}/authentication/persona?inquiry=inq_123"
    assert "research-agent brain login" in str(err.value)


def test_biometrics_in_the_terminal(fake, clock):
    fake.auth = "persona"
    shown = []
    client = make_client(fake, clock, prompt=shown.append)
    client.authenticate()
    assert shown == [f"{API}/authentication/persona?inquiry=inq_123"]
    assert fake.paths() == ["POST /authentication", "POST /authentication/persona"]
    assert client.session_valid()


def test_biometrics_never_completed(fake, clock):
    fake.auth, fake.persona_done = "persona", False
    shown = []
    with pytest.raises(AuthError, match="not completed"):
        make_client(fake, clock, prompt=shown.append).authenticate()
    assert len(shown) == 3


def test_poll_honours_retry_after_but_never_faster_than_5s(fake, clock):
    client = make_client(fake, clock)
    url = client.start_simulation(PAYLOAD)
    progress = []
    alpha_id = client.wait_for_simulation(url, lambda p, e: progress.append(p))
    assert alpha_id == "AbC123"
    assert clock.sleeps == [5.0, 12.0]  # Retry-After 2.5 -> floor 5 s; 12 s honoured
    assert progress == [0.5, 0.5]


def test_slower_poll_floor_from_private_limits(fake, clock):
    client = make_client(fake, clock, limits=BrainLimits(poll_seconds=20))
    client.wait_for_simulation(client.start_simulation(PAYLOAD))
    assert clock.sleeps == [20.0, 20.0]


def test_429_backs_off_honouring_retry_after(fake, clock):
    fake.sim_responses = [httpx.Response(429, headers={"Retry-After": "30"})]
    client = make_client(fake, clock)
    client.start_simulation(PAYLOAD)
    assert clock.sleeps == [30.0]
    assert fake.paths().count("POST /simulations") == 2


def test_repeated_server_errors_stop_with_exponential_backoff(fake, clock):
    fake.sim_responses = [httpx.Response(503) for _ in range(10)]
    client = make_client(fake, clock)
    with pytest.raises(TooManyErrors, match="503 after 4 tries"):
        client.start_simulation(PAYLOAD)
    assert clock.sleeps == [10.0, 20.0, 40.0]
    assert fake.paths().count("POST /simulations") == 4


def test_network_errors_also_back_off():
    calls = []

    def boom(request):
        calls.append(request)
        raise httpx.ConnectError("offline", request=request)

    clock = Clock()
    client = BrainClient(
        CredentialStore(),
        BrainLimits(max_retries=1),
        transport=httpx.MockTransport(boom),
        clock=clock,
        sleep=clock.sleep,
    )
    with pytest.raises(TooManyErrors, match="network error"):
        client._send("GET", "/alphas/X1")
    assert len(calls) == 2 and clock.sleeps == [10.0]


def test_expired_token_mid_session_signs_in_once(fake, clock):
    client = make_client(fake, clock)
    client.authenticate()
    fake.requests.clear()
    fake.expire_once = True
    client.start_simulation(PAYLOAD)
    assert fake.paths() == ["POST /simulations", "POST /authentication", "POST /simulations"]


def test_simulation_error_message_is_surfaced(fake, clock):
    fake.poll_retry_after = []
    fake.final = {
        "id": "sim1",
        "status": "ERROR",
        "message": "Invalid data field example_missing_field",
    }
    client = make_client(fake, clock)
    with pytest.raises(SimulationFailed) as err:
        client.wait_for_simulation(client.start_simulation(PAYLOAD))
    assert err.value.message == "Invalid data field example_missing_field"
    assert err.value.status == "ERROR"


def test_rejected_post_is_surfaced(fake, clock):
    fake.sim_responses = [httpx.Response(400, json={"regular": ["Unexpected character '?'"]})]
    with pytest.raises(SimulationFailed, match="Unexpected character"):
        make_client(fake, clock).start_simulation(PAYLOAD)


def test_reads_alpha_yearly_and_polled_self_correlation(fake, clock):
    client = make_client(fake, clock)
    assert client.get_alpha("AbC123")["is"]["sharpe"] == 0.92
    assert client.yearly_stats("AbC123")["records"][0][0] == "2019"
    assert client.self_correlation("AbC123")["max"] == 0.62
    assert clock.sleeps == [5.0]  # correlation sent Retry-After 3 -> 5 s floor


# ---- what the client must never do ------------------------------------------------------
def test_there_is_no_submit_endpoint():
    names = [n for n, _ in inspect.getmembers(BrainClient)]
    assert not [n for n in names if "submit" in n.lower()]
    source = inspect.getsource(client_mod)
    assert "/submit" not in source


@pytest.mark.parametrize(
    ("method", "url"),
    [
        ("POST", "/alphas/AbC123/submit"),
        ("GET", "/alphas/AbC123/submit"),
        ("PATCH", "/alphas/AbC123"),
        ("GET", "/data-fields"),
        ("GET", "/data-sets"),
        ("GET", "/users/self/alphas"),
        ("GET", "/users/SOMEONE/alphas"),
        ("GET", "/operators"),
        ("DELETE", "/simulations/sim1"),
        ("GET", "https://platform.worldquantbrain.com/simulate"),
        ("GET", "https://evil.example.com/alphas/AbC123"),
        ("GET", "http://api.worldquantbrain.com/alphas/AbC123"),
    ],
)
def test_requests_outside_the_allowlist_are_refused(fake, clock, method, url):
    client = make_client(fake, clock)
    with pytest.raises(EndpointRefused):
        client._send(method, url)
    assert fake.requests == []  # nothing left the machine


def test_progress_url_on_another_host_is_refused(fake, clock):
    fake.sim_responses = [
        httpx.Response(201, headers={"Location": "https://elsewhere.example.com/simulations/x"})
    ]
    with pytest.raises(EndpointRefused):
        make_client(fake, clock).start_simulation(PAYLOAD)


def test_identifies_as_a_plain_client(fake, clock):
    make_client(fake, clock).authenticate()
    ua = fake.requests[0].headers["user-agent"]
    assert ua.startswith("signal-research-agent/") and "Mozilla" not in ua


def test_password_never_in_repr_or_session_file(fake, clock, tmp_path):
    store = CredentialStore()
    store.save("me@example.com", "pw-123")
    assert "pw-123" not in repr(store.load())
    path = tmp_path / "s.json"
    make_client(fake, clock, credentials=store, session_path=path).authenticate()
    assert "pw-123" not in path.read_text()


def test_retry_after_parsing():
    assert retry_after(httpx.Response(200, headers={"Retry-After": "2.5"})) == 2.5
    assert retry_after(httpx.Response(200)) == 0.0
    assert retry_after(httpx.Response(200, headers={"Retry-After": "soon"})) == 0.0
    when = 2_555_000_000.0
    date = httpx.Response(200, headers={"Retry-After": formatdate(when, usegmt=True)})
    assert retry_after(date, now=when - 60) == pytest.approx(60, abs=1)
