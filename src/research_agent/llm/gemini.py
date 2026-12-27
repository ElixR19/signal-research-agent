"""Minimal Gemini REST client (generativelanguage.googleapis.com) with quota tracking.

* JSON output is requested with ``responseMimeType: application/json``. Gemma models do not
  support JSON mode or system instructions, so for them the system text is folded into the
  prompt and the JSON is pulled out of the reply text.
* The models are asked in turn: the chosen one, the second strong one, the everyday one, the
  fallback. The strong ones are tried again after a pause, as the ``Pace`` allows; the others
  once more, and only when Google is overloaded. Every attempt counts towards the model's budget.
* The answer is streamed, so a model that is thinking or writing can be told apart from one that
  does not answer. An answer that breaks off is used when enough of it is complete.
* A model that Google does not offer, or that has no free requests left, is left out until the
  daily reset (quota.py).
* The API key goes in the ``x-goog-api-key`` header, never in the URL, so it cannot leak into
  logs or exception messages.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import SecretStr

from research_agent.llm.quota import NONE_LEFT, NOT_OFFERED, QuotaExceeded, QuotaTracker

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
BUSY_WAIT = 15.0  # seconds before the first new try
CONNECT = 30.0  # seconds to reach Google at all
KEEP_CUT = 6  # complete ideas from which an answer that broke off is still used


@dataclass(frozen=True)
class Pace:
    """How long a strong model gets, in seconds."""

    quiet: float = 140.0  # without a sign of life
    longest: float = 300.0  # for one answer
    patience: float = 300.0  # for all tries: none starts that could stay quiet past this
    waits: tuple[float, ...] = (BUSY_WAIT,)  # the pauses between the tries
    think_longer: bool = False  # Google's own thinking level instead of the setting


ROUND = Pace(waits=(15.0, 30.0, 60.0, 120.0))
# nobody waits for this one
PREPARE = Pace(300.0, 600.0, 720.0, (15.0, 30.0, 60.0, 120.0), think_longer=True)

SLOW = "gave no answer in time"
OVERLOADED = "is overloaded at Google"
CUT = "broke off"
UNUSABLE = "gave no usable answer"
TOO_FAST = "wants a pause between requests"
SPENT = "has used up its calls for today"
UNREACHED = "could not be reached"
REFUSED = "refused the request"
WORTH_A_WAIT = (SLOW, OVERLOADED, CUT, UNUSABLE)
UNCHANGED = "Nothing was lost: your saved alphas are unchanged."
OFFLINE = "Could not reach Google. Nothing was lost. Check your internet connection and try again."
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class LLMError(RuntimeError):
    """No model answered. ``plain`` says it in everyday words; the message has the details."""

    def __init__(self, message: str, plain: str | None = None) -> None:
        super().__init__(message)
        self.plain = plain


@dataclass
class LLMResponse:
    data: Any  # parsed JSON
    text: str
    model: str
    tokens_in: int | None = None
    tokens_out: int | None = None
    attempts: list[str] = field(default_factory=list)  # "model: outcome" per try


def parse_json_text(text: str) -> Any:
    """JSON from a model reply: plain, fenced in ```json, or the outermost [...] / {...}."""
    text = text.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    m = _FENCE_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except ValueError:
            pass
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except ValueError:
                continue
    raise ValueError("reply is not valid JSON")


def _is_gemma(model: str) -> bool:
    return model.lower().startswith("gemma")


def complete_items(text: str) -> list:
    """The complete items at the start of a JSON list that broke off, also of ``{"ideas": [``."""
    out, decoder = [], json.JSONDecoder()
    rest = text.partition("[")[2]
    while rest := rest.lstrip(" \t\r\n,"):
        try:
            item, end = decoder.raw_decode(rest)
        except ValueError:
            break
        out.append(item)
        rest = rest[end:]
    return out


def _read(reply: _Reply) -> tuple[Any, bool]:
    """(the parsed answer or None, whether only its complete part could be used)"""
    whole = not reply.problem
    try:
        if reply.text:
            return (parse_json_text if whole else json.loads)(reply.text), False
    except ValueError:
        if len(items := complete_items(reply.text)) >= KEEP_CUT:
            return items, True
    if whole:
        reply.problem = UNUSABLE
        reply.error = "reply was not valid JSON" if reply.text else "empty reply"
    return None, False


@dataclass
class _Reply:
    """What came back from one request."""

    status: int | None = None
    text: str = ""
    error: str = ""
    problem: str = ""  # one of the phrases above; empty when the answer came to its end
    usage: dict = field(default_factory=dict)

    def refuse(self, status: int, body: str) -> None:
        self.status = status
        try:
            found = json.loads(body)
            found = found[0] if isinstance(found, list) else found
            err = found.get("error", {})
            self.error = f"{err.get('status', '')} {err.get('message', '')}".strip()
        except (ValueError, LookupError, AttributeError):
            self.error = body
        if status == 429:
            # Google names the limit in the details; without a name it may be the one per minute
            daily = re.search(r"per_?day|daily quota|limit: 0\b", body, re.IGNORECASE)
            self.problem = NONE_LEFT if daily else TOO_FAST
        else:
            self.problem = (
                NOT_OFFERED if status == 404 else OVERLOADED if status >= 500 else REFUSED
            )


class GeminiClient:
    def __init__(
        self,
        api_key: SecretStr,
        quota: QuotaTracker,
        *,
        model: str,
        second: str | None = None,
        fallback: str | None = None,
        thinking: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self._key = api_key
        self.quota = quota
        self.model = model
        self.second = second  # strong too: asked when the chosen strong model does not answer
        self.fallback = fallback
        self.thinking = thinking  # level for the strong models; None leaves it to Google
        self.http = http or httpx.Client()
        self.pace = Pace()
        self.strong_only = False
        self.on_wait: Callable[[str], None] | None = None  # told what it is waiting for
        self._no_thinking: set[str] = set()  # models that refused the thinking settings

    def _strong(self, model: str) -> bool:
        return model not in (self.model, self.fallback)

    def body(self, model: str, prompt: str, system: str | None) -> dict:
        gen: dict[str, Any] = {}
        if _is_gemma(model):
            text = f"{system}\n\n{prompt}" if system else prompt
            text += "\n\nReply with JSON only, no prose and no code fences."
            body: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": text}]}]}
        else:
            gen["responseMimeType"] = "application/json"
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            if self._strong(model) and model not in self._no_thinking:
                # its thoughts are streamed as well: the sign that it is still working
                gen["thinkingConfig"] = {"includeThoughts": True}
                if self.thinking and not self.pace.think_longer:
                    gen["thinkingConfig"]["thinkingLevel"] = self.thinking
        if gen:
            body["generationConfig"] = gen
        return body

    def chain(self, first: str) -> list[str]:
        """Models to try, in order. The fallback is the last resort, so nothing follows it."""
        if first == self.fallback:
            return [first]
        rest = [self.model, self.fallback]
        if self._strong(first):
            rest = [self.second] if self.strong_only else [self.second, *rest]
        return [m for m in dict.fromkeys([first, *rest]) if m]

    def _say(self, text: str) -> None:
        if self.on_wait:
            self.on_wait(text)

    def _send(self, name: str, body: dict) -> _Reply:
        """One request. Problems come back in the reply; nothing is raised."""
        reply, began, doing = _Reply(), self.quota.clock(), ""
        self._say(f"Waiting for {name}. This can take a few minutes.")
        try:
            with self.http.stream(
                "POST",
                f"{BASE_URL}/models/{name}:streamGenerateContent",
                params={"alt": "sse"},
                headers={"x-goog-api-key": self._key.get_secret_value()},
                json=body,
                timeout=httpx.Timeout(self.pace.quiet, connect=CONNECT),
            ) as resp:
                reply.status = resp.status_code
                if resp.status_code != 200:
                    resp.read()
                    reply.refuse(resp.status_code, resp.text)
                    return reply
                finished = ""
                for line in resp.iter_lines():
                    # other lines only keep the connection open; the time below counts for them too
                    is_data = line.startswith("data:")
                    chunk = json.loads(line.removeprefix("data:")) if is_data else {}
                    if "error" in chunk:
                        reply.refuse(int(chunk["error"].get("code") or 500), json.dumps(chunk))
                        break
                    reply.usage |= chunk.get("usageMetadata", {})
                    for cand in chunk.get("candidates", [])[:1]:
                        finished = cand.get("finishReason") or finished
                        for part in cand.get("content", {}).get("parts", []):
                            now = "thinking" if part.get("thought") else "writing"
                            if now == "writing":
                                reply.text += part.get("text", "")
                            if now != doing:
                                doing = now
                                self._say(f"{name} is {now}.")
                    if not finished and self.quota.clock() - began > self.pace.longest:
                        reply.problem = CUT if reply.text else SLOW
                        reply.error = f"stopped after {self.pace.longest:.0f} seconds"
                        break
                if finished != "STOP" and not reply.problem:
                    reply.problem, reply.error = CUT, finished or "the answer has no end"
        except httpx.HTTPError as exc:
            reply.error = type(exc).__name__
            if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
                reply.problem = UNREACHED
            else:
                quiet = isinstance(exc, httpx.TimeoutException) and not reply.text
                reply.problem = SLOW if quiet else CUT
        except (ValueError, TypeError, AttributeError) as exc:
            reply.problem, reply.error = CUT, f"unreadable answer ({type(exc).__name__})"
        return reply

    def generate_json(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        purpose: str | None = None,
    ) -> LLMResponse:
        chosen = model or self.model
        queue = self.chain(chosen)
        attempts: list[str] = []
        why: dict[str, str] = {}  # per model, what the last try came to
        since: dict[str, float] = {}
        tries: Counter[str] = Counter()

        def pause(name: str, reply: _Reply) -> float | None:
            """Seconds to wait before this model is asked again; None: go on to the next one."""
            done = tries[name]
            if name == chosen or self._strong(name):
                waits, spent = self.pace.waits, self.quota.clock() - since[name]
                if reply.problem not in WORTH_A_WAIT or done > len(waits):
                    return None
                wait = waits[done - 1]
                return wait if spent + wait + self.pace.quiet <= self.pace.patience else None
            return BUSY_WAIT if reply.status == 503 and done == 1 else None

        while queue:
            name = queue.pop(0)
            if gone := self.quota.skipped(name):
                attempts.append(f"{name}: left out until the daily reset, it {gone}")
                why[name] = gone
                continue
            since.setdefault(name, self.quota.clock())
            try:
                self.quota.check_budget(name)
                self.quota.wait_for_slot(name)
                call = self.quota.claim(name, purpose)
            except QuotaExceeded as exc:
                attempts.append(f"{name}: {exc}")
                why.setdefault(name, SPENT)
                continue
            tries[name] += 1
            body = self.body(name, prompt, system)
            reply = self._send(name, body)
            data, cut = _read(reply)
            t_in, t_out = (reply.usage.get(k) for k in ("promptTokenCount", "candidatesTokenCount"))
            error = f"{reply.problem}: {reply.error}" if reply.problem else ""
            error = " ".join(error.replace(self._key.get_secret_value(), "***").split())[:300]
            self.quota.finish(
                call,
                status=reply.status,
                ok=data is not None,
                tokens_in=t_in,
                tokens_out=t_out,
                tokens_thought=reply.usage.get("thoughtsTokenCount"),
                error=error or None,
            )
            if data is not None:
                note = f", {len(data)} complete ideas of an answer that {error}" if cut else ""
                attempts.append(f"{name}: ok{note}")
                return LLMResponse(data, reply.text, name, t_in, t_out, attempts)
            http = f"HTTP {reply.status} " if reply.status not in (None, 200) else ""
            attempts.append(f"{name}: {http}{error}")
            why[name] = reply.problem
            config = body.get("generationConfig", {})
            if reply.status == 400 and "thinkingConfig" in config and "think" in error.lower():
                self._no_thinking.add(name)  # the same request without these settings
                queue.insert(0, name)
                continue
            if reply.problem == REFUSED and name == chosen:
                raise LLMError("; ".join(attempts))
            if (wait := pause(name, reply)) is not None:
                queue.insert(0, name)
                self._say(f"{name} {reply.problem}. Trying again in {wait:.0f} seconds.")
                self.quota.sleep(wait)
        if set(why.values()) == {SPENT}:
            raise QuotaExceeded("; ".join(attempts))
        raise LLMError("; ".join(attempts), _plain(why))


def _plain(why: dict[str, str]) -> str:
    """What happened to every model, in everyday words."""
    if set(why.values()) == {UNREACHED}:
        return OFFLINE
    text = "; ".join(f"{name} {what}" for name, what in why.items()) + f". {UNCHANGED}"
    if any(what in WORTH_A_WAIT for what in why.values()):
        text += " Try again in a few minutes."
    return text
