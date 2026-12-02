#!/usr/bin/env python3
"""
providers.py — one interface over the model APIs, and an honest account of what
they do not have in common.

Two implementations:

  GeminiNative       the native Gemini request, whose serialisation is held
                     byte-stable so corpora stay reproducible. base_url and auth
                     mode are configurable, so a secured or regional deployment
                     is a config change rather than a rewrite.
  OpenAICompatible   /v1/chat/completions, which OpenRouter, Ollama, vLLM,
                     LM Studio and others all speak.

What this abstraction deliberately does NOT hide
------------------------------------------------
An abstraction that smooths over these would make the benchmark meaningless.

1. THE DETERMINISM BASIS. This pipeline's reproducibility claim rests on a
   measured, Gemini-specific result: an explicit `thinkingBudget` produced
   byte-identical output across runs where dynamic thinking did not. There is no
   OpenAI-compatible equivalent. `reasoning` is therefore provider-specific and
   its ABSENCE is recorded rather than defaulted away, so a run can never claim
   a reproducibility basis it does not have.

2. TOKEN ACCOUNTING. Gemini reports promptTokenCount / candidatesTokenCount /
   thoughtsTokenCount; OpenAI-compatible reports prompt_tokens /
   completion_tokens and sometimes reasoning_tokens; Ollama, vLLM and LM Studio
   often report nothing. Every Usage field is genuinely Optional. Reading a
   missing count as 0 is how a run that cost real money prints "≈ $0.00".

3. PRICING. Never guessed. A model with no price entry reports cost as unknown.

4. THE STRUCTURED-OUTPUT TIER. `schema` (enforced), `json_object` (JSON but
   unenforced) and `prompted` (asked for in words) are three different things.
   Which one was used is recorded, because it is a benchmark variable.

5. PROMPT PLACEMENT. Stage 1 sends no system instruction; stage 4 does. That
   difference is preserved rather than normalised, because moving a 291-line
   prompt between the system and user roles changes behaviour on some models.

6. AUTH PRESENCE. A local model needs no key. An empty key is legal, and only
   providers that require one say so.
"""

import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

RETRY_STATUS = (429, 500, 502, 503, 504)
MAX_ATTEMPTS = 5
BACKOFF_BASE = 15


# --------------------------------------------------------------------------- #
# The wire types
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Msg:
    role: str          # "user" | "assistant"
    content: str


@dataclass
class Reasoning:
    """A provider-specific reasoning control.

    On the native Gemini path `budget` is thinkingBudget and `effort` is
    thinkingLevel. Google rejects the two together, and from the models after
    the 3.x line rejects thinkingBudget outright, so at most one is sent.
    """
    budget: Optional[int] = None
    effort: Optional[str] = None


@dataclass
class GenRequest:
    messages: List[Msg]
    system: Optional[str] = None
    max_output_tokens: Optional[int] = None
    # Integer literals, not 0.0/1.0: json.dumps renders a float as "0.0" and an
    # int as "0", and the gate for this module is that the Gemini body serialises
    # byte-stably (fixtures_test.py asserts the exact generationConfig).
    #
    # Optional for the same reason top_p is: a model may take no temperature at
    # all. Sending one anyway is not harmless — an aggregator drops the key, and
    # the run manifest then records "temperature: 0" for a run whose sampling the
    # pipeline did not in fact control. None omits the key and lets the manifest
    # say so.
    temperature: Optional[float] = 0
    # Optional, because an Anthropic model served through an OpenAI-compatible
    # endpoint rejects temperature and top_p together. None omits the key; the
    # default of 1 keeps the Gemini body byte-stable.
    top_p: Optional[float] = 1
    seed: Optional[int] = None
    json_schema: Optional[Dict[str, Any]] = None
    reasoning: Optional[Reasoning] = None


@dataclass
class Usage:
    """Every field Optional. None means 'the provider did not say', never zero."""
    prompt: Optional[int] = None
    output: Optional[int] = None
    reasoning: Optional[int] = None
    # The two API families disagree about what `output` counts, and the difference
    # is not cosmetic: Gemini's candidatesTokenCount EXCLUDES thoughtsTokenCount,
    # while OpenAI's completion_tokens_details.reasoning_tokens is a BREAKDOWN of
    # completion_tokens. Adding them on the OpenAI side bills reasoning twice, and
    # on a model like R1 that is most of the bill.
    reasoning_in_output: bool = False

    @property
    def billable_output(self) -> Optional[int]:
        """Everything charged at the output rate, or None if nothing was reported."""
        if self.output is None and self.reasoning is None:
            return None
        if self.reasoning_in_output:
            return self.output
        return (self.output or 0) + (self.reasoning or 0)


@dataclass
class GenResponse:
    text: str
    finish: str                 # normalised: stop | length | filtered | error | other
    provider_finish: str
    usage: Usage
    raw: Dict[str, Any] = field(default_factory=dict)
    structured_tier: str = "none"
    # An aggregator routes one model id to several upstream hosts, which differ
    # in quantisation and in which sampling parameters they honour. Two runs of
    # 'the same model' are not the same run if this changed between them, so it
    # is recorded rather than discarded.
    served_by: Optional[str] = None
    # What the endpoint says it ran: the model id in its answer (Gemini's
    # modelVersion) and, when it sends one, the system_fingerprint that names a
    # backend build. A host that changes the build behind one model id changes
    # the measurement — one configuration coded five points less of the same
    # corpus eight days apart on one host — and these are the only fields that
    # can show it. Recorded as given; absent is None, never a guess.
    served_model: Optional[str] = None
    fingerprint: Optional[str] = None


@dataclass(frozen=True)
class Capabilities:
    structured_output: str      # "schema" | "json_object" | "prompted"
    supports_system: bool
    supports_seed: bool
    supports_reasoning_budget: bool
    reports_reasoning_tokens: bool
    determinism_basis: str      # "budgeted_reasoning" | "seeded" | "temperature_only"


class ProviderError(RuntimeError):
    pass


def _post(url: str, headers: Dict[str, str], body: dict, timeout: int,
          on_retry=None) -> dict:
    """POST with bounded backoff, honouring Retry-After when the server sends one."""
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(MAX_ATTEMPTS):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        payload = b""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = r.read()
            return json.loads(payload.decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            last = ProviderError(f"HTTP {e.code}: {detail}")
            if e.code not in RETRY_STATUS or attempt == MAX_ATTEMPTS - 1:
                raise last
            hinted = e.headers.get("Retry-After") if e.headers else None
            try:
                wait = int(hinted) if hinted else 2 ** attempt * BACKOFF_BASE
            except ValueError:
                wait = 2 ** attempt * BACKOFF_BASE
            if on_retry:
                on_retry(e.code, wait)
            time.sleep(wait)
        except urllib.error.URLError as e:
            last = ProviderError(f"network error: {e}")
            if attempt == MAX_ATTEMPTS - 1:
                raise last
            time.sleep(2 ** attempt * BACKOFF_BASE)
        # A read timeout is NOT a URLError: CPython wraps only the request half of
        # the exchange, so waiting too long for a non-streamed completion raises a
        # bare TimeoutError. Uncaught, it ends the run in a traceback and takes
        # every record from the continuation rounds already completed with it.
        except (TimeoutError, OSError) as e:
            last = ProviderError(f"network error ({type(e).__name__}): {e}")
            if attempt == MAX_ATTEMPTS - 1:
                raise last
            time.sleep(2 ** attempt * BACKOFF_BASE)
        # A chunked body that stops early raises http.client.IncompleteRead, and
        # HTTPException descends from Exception, NOT from OSError — so the handler
        # above never saw it. A long completion is exactly when a proxy drops the
        # connection mid-stream, and one dropped read ended the whole batch in a
        # traceback: nineteen interviews abandoned at the first flaky response.
        except http.client.HTTPException as e:
            got = len(e.partial) if isinstance(e, http.client.IncompleteRead) else 0
            last = ProviderError(
                f"the connection dropped mid-response ({type(e).__name__}"
                + (f", {got:,} bytes read" if got else "") + ")")
            if attempt == MAX_ATTEMPTS - 1:
                raise last
            if on_retry:
                on_retry(type(e).__name__, 2 ** attempt * BACKOFF_BASE)
            time.sleep(2 ** attempt * BACKOFF_BASE)
        # An HTML error page or a truncated body from a proxy. Retryable, and on
        # the last attempt it names what actually arrived instead of raising
        # JSONDecodeError from somewhere deep in the stack.
        except (json.JSONDecodeError, UnicodeDecodeError):
            last = ProviderError(
                f"the endpoint returned a body that is not JSON: "
                f"{payload[:300]!r}{'...' if len(payload) > 300 else ''}")
            if attempt == MAX_ATTEMPTS - 1:
                raise last
            time.sleep(2 ** attempt * BACKOFF_BASE)
    raise last or ProviderError("gave up")


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #

GEMINI_FINISH = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "filtered",
                 "RECITATION": "filtered", "PROHIBITED_CONTENT": "filtered"}


# Vertex AI needs an OAuth access token rather than an API key, and those expire
# in about an hour — shorter than a 19-interview run. Acquisition and refresh are
# two module-level functions so the whole path can be exercised against a fake
# credential: a test for "does it refresh in time" must not require a GCP project.
ADC_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
ADC_REFRESH_MARGIN = 300        # seconds before expiry at which a token is renewed


def google_adc_credentials(scopes=(ADC_SCOPE,)):
    """Application Default Credentials. Imported lazily — google-auth is optional."""
    try:
        import google.auth
    except ImportError:
        raise ProviderError(
            "auth_mode 'google_adc' needs the google-auth package:\n\n"
            "    pip install -r requirements-vertex.txt\n\n"
            "and one-time credentials on this machine:\n\n"
            "    gcloud auth application-default login")
    try:
        cred, _project = google.auth.default(scopes=list(scopes))
    except Exception as e:                      # DefaultCredentialsError and kin
        raise ProviderError(
            f"no Google Application Default Credentials on this machine ({e}).\n\n"
            f"    gcloud auth application-default login")
    return cred


def google_adc_refresh(cred) -> None:
    """Renew the token, and translate every way that can fail.

    google-auth raises RefreshError (a revoked or expired ADC refresh token,
    `invalid_grant`) and TransportError (any network trouble reaching
    oauth2.googleapis.com), both of which descend from Exception rather than
    from ProviderError. Stage 1 catches ProviderError around every call, so an
    untranslated refresh failure walked straight out of the interview loop and
    ended the whole run with a traceback — at the point, an hour in, where the
    first token expires.
    """
    try:
        from google.auth.transport.requests import Request
    except ImportError:
        raise ProviderError(
            "auth_mode 'google_adc' needs google-auth's requests transport:\n\n"
            "    pip install -r requirements-vertex.txt")
    try:
        cred.refresh(Request())
    except ProviderError:
        raise
    except Exception as e:
        raise ProviderError(
            f"could not renew the Google access token ({type(e).__name__}: {e}).\n\n"
            f"If the credentials were revoked or have expired:\n"
            f"    gcloud auth application-default login\n"
            f"Coded interviews already written are kept; re-run the same command "
            f"to continue from where this stopped.")


def _expires_within(cred, seconds: int) -> bool:
    """True if `cred` has no usable token, or one that runs out inside `seconds`.

    google-auth stores `expiry` as a NAIVE datetime in UTC. Comparing it against
    a local-time `datetime.now()` is right only in UTC+0 and silently wrong
    everywhere else — by hours, in the direction that keeps using a dead token.
    """
    from datetime import datetime, timedelta, timezone
    if not getattr(cred, "token", None):
        return True
    exp = getattr(cred, "expiry", None)
    if exp is None:
        return False                            # a credential that never expires
    now = datetime.now(timezone.utc)
    if exp.tzinfo is None:
        now = now.replace(tzinfo=None)
    return exp - now <= timedelta(seconds=seconds)


class GeminiNative:
    name = "gemini"

    def __init__(self, model: str, api_key: str = "",
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 auth_mode: str = "api_key", timeout: int = 600):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        # "api_key" header, "bearer" for a token you supply, "google_adc" for
        # Vertex AI, where the token is fetched and refreshed here.
        self.auth_mode = auth_mode
        self.timeout = timeout
        self.resolved_reasoning: Optional[int] = None
        self._cred = None

    def capabilities(self) -> Capabilities:
        return Capabilities("schema", True, False, True, True, "budgeted_reasoning")

    def _token(self) -> str:
        """The bearer token for this request, refreshed if it is about to expire.

        Called per request rather than once at construction because a corpus run
        outlives an hour-long token, and the failure it prevents is a batch that
        codes the first twelve interviews and then 401s on the thirteenth.
        """
        if self.auth_mode != "google_adc":
            return self.api_key
        if self._cred is None:
            self._cred = google_adc_credentials()
        if _expires_within(self._cred, ADC_REFRESH_MARGIN):
            google_adc_refresh(self._cred)
        return self._cred.token

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.auth_mode in ("bearer", "google_adc"):
            h["Authorization"] = f"Bearer {self._token()}"
        elif self.api_key:
            h["x-goog-api-key"] = self.api_key
        return h

    def build_body(self, req: GenRequest) -> dict:
        """The request body, in a fixed shape.

        Key ordering and the omission of unset keys are both load-bearing: the
        body must serialise byte-identically from run to run, so that stages 1
        and 4 send the same request for the same input.
        """
        gen: Dict[str, Any] = {}
        if req.temperature is not None:
            gen["temperature"] = req.temperature
        if req.top_p is not None:
            gen["topP"] = req.top_p
        if req.max_output_tokens is not None:
            gen["maxOutputTokens"] = req.max_output_tokens
        if req.json_schema is not None:
            gen["responseMimeType"] = "application/json"
            gen["responseSchema"] = req.json_schema
        if req.reasoning is not None and req.reasoning.budget is not None:
            gen["thinkingConfig"] = {"thinkingBudget": req.reasoning.budget}
        elif req.reasoning is not None and req.reasoning.effort is not None:
            gen["thinkingConfig"] = {"thinkingLevel": req.reasoning.effort}

        body: Dict[str, Any] = {}
        if req.system is not None:
            body["systemInstruction"] = {"parts": [{"text": req.system}]}
        body["contents"] = [
            {"role": ("model" if m.role == "assistant" else m.role),
             "parts": [{"text": m.content}]} for m in req.messages]
        body["generationConfig"] = gen
        return body

    def generate(self, req: GenRequest, on_retry=None) -> GenResponse:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        resp = _post(url, self._headers(), self.build_body(req), self.timeout, on_retry)
        cands = resp.get("candidates") or []
        if not cands:
            fb = resp.get("promptFeedback", {})
            return GenResponse("", "error",
                               f"NO_CANDIDATE {fb.get('blockReason','')}".strip(),
                               Usage(), resp)
        cand = cands[0]
        text = "".join(p.get("text", "")
                       for p in cand.get("content", {}).get("parts", []))
        u = resp.get("usageMetadata", {})
        usage = Usage(prompt=u.get("promptTokenCount"),
                      output=u.get("candidatesTokenCount"),
                      reasoning=u.get("thoughtsTokenCount"))
        pf = cand.get("finishReason", "")
        # As above: absent is not complete.
        return GenResponse(text, GEMINI_FINISH.get(pf, "other" if pf else "unknown"),
                           pf, usage, resp,
                           "schema" if req.json_schema else "none",
                           served_model=resp.get("modelVersion"))


# --------------------------------------------------------------------------- #
# OpenAI-compatible
# --------------------------------------------------------------------------- #

OPENAI_FINISH = {"stop": "stop", "length": "length", "content_filter": "filtered"}


class OpenAICompatible:
    def __init__(self, model: str, api_key: str = "",
                 base_url: str = "https://openrouter.ai/api/v1",
                 structured: str = "schema", timeout: int = 600,
                 name: str = "openai",
                 extra_headers: Optional[Dict[str, str]] = None,
                 extra_body: Optional[Dict[str, Any]] = None):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.structured = structured        # schema | json_object | prompted
        self.timeout = timeout
        self.name = name                    # openai | openrouter | ollama | vllm
        self.extra_headers = dict(extra_headers or {})
        # Endpoint-specific body keys the OpenAI schema has no place for —
        # OpenRouter's routing block above all. Kept as opaque config rather
        # than modelled, because pinning a route is a study decision.
        self.extra_body = dict(extra_body or {})

    def capabilities(self) -> Capabilities:
        # "seeded" is what this provider CAN offer, not what a given run used.
        # Whether a seed was actually sent — and whether the endpoint honoured
        # it — is a property of the request, and the caller records that.
        return Capabilities(self.structured, True, True, False, False, "seeded")

    def build_body(self, req: GenRequest) -> dict:
        msgs = ([{"role": "system", "content": req.system}] if req.system else [])
        msgs += [{"role": m.role, "content": m.content} for m in req.messages]
        body: Dict[str, Any] = {"model": self.model, "messages": msgs}
        if req.temperature is not None:
            body["temperature"] = req.temperature
        if req.top_p is not None:
            body["top_p"] = req.top_p
        if req.max_output_tokens is not None:
            body["max_tokens"] = req.max_output_tokens
        if req.seed is not None:
            body["seed"] = req.seed
        if req.json_schema is not None:
            if self.structured == "schema":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "result", "strict": True,
                                    "schema": req.json_schema}}
            elif self.structured == "json_object":
                body["response_format"] = {"type": "json_object"}
            # "prompted": the schema is asked for in words by the caller. Nothing
            # is added here, and the tier is reported so the run is comparable.
        body.update(self.extra_body)
        return body

    def generate(self, req: GenRequest, on_retry=None) -> GenResponse:
        h = {"Content-Type": "application/json"}
        if self.api_key:                      # a local model legitimately has none
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(self.extra_headers)
        resp = _post(f"{self.base_url}/chat/completions", h,
                     self.build_body(req), self.timeout, on_retry)
        # An aggregator reports a downstream failure — insufficient credits, an
        # upstream rate limit, a moderation block — as HTTP 200 with an `error`
        # object and no choices. Read as an empty completion it becomes
        # "0 records, finish=OK": a clean-looking run that coded nothing, and a
        # benchmark result that blames the model for the account's balance.
        err = resp.get("error")
        if err or not resp.get("choices"):
            detail = err if isinstance(err, dict) else {}
            code = detail.get("code", "")
            msg = detail.get("message") or ("no choices in response" if not err else str(err))
            return GenResponse("", "error", f"NO_CHOICE {code} {msg}".strip(),
                               Usage(), resp)
        ch = resp["choices"][0]
        message = ch.get("message") or {}
        text = message.get("content") or ""
        u = resp.get("usage") or {}
        det = u.get("completion_tokens_details") or {}
        usage = Usage(prompt=u.get("prompt_tokens"),
                      output=u.get("completion_tokens"),
                      reasoning=det.get("reasoning_tokens"),
                      reasoning_in_output=True)
        # Some endpoints report truncation only in a vendor-specific field.
        pf = ch.get("finish_reason") or ch.get("native_finish_reason") or ""
        tier = self.structured if req.json_schema is not None else "none"
        # Content empty while the reasoning field is full: the model put the whole
        # answer in its chain of thought. Said plainly here, because the symptom
        # downstream is an interview that coded nothing for no visible reason.
        if not text.strip() and (message.get("reasoning") or "").strip():
            # OVERRIDES the host's finish_reason, rather than filling in for a
            # missing one. DeepInfra returns finish_reason "stop" alongside an
            # empty content field and a full reasoning field, so `pf or ...`
            # leaves it as "stop" and the caller takes its clean-completion branch:
            # a complete coding sitting in the wrong channel is recorded as a
            # finished answer that happened to contain nothing. Measured on one
            # 19-interview run, that was 6 interviews and ~118 records, all of
            # them well-formed, discarded without an error anywhere.
            #
            # A stop with no content and a full reasoning field is not a
            # completed answer whatever the host calls it.
            pf = "REASONING_ONLY"
        # An ABSENT finish_reason is not "stop". Some endpoints omit the field
        # entirely, and reading that as a completed answer is the one failure
        # this pipeline cannot see afterwards: continuation never fires, the
        # coding is written as complete, and the interview's whole tail is simply
        # missing with nothing in the log to say so. "unknown" is reported, and
        # the caller decides — it has the output-token count and the cap, which
        # together are better evidence than a field that was not sent.
        return GenResponse(text, OPENAI_FINISH.get(pf, "other" if pf else "unknown"),
                           pf, usage, resp, tier, resp.get("provider"),
                           served_model=resp.get("model"),
                           fingerprint=resp.get("system_fingerprint"))


OPENROUTER = "https://openrouter.ai/api/v1"
OPENAI_KINDS = ("openai", "openai-compatible", "openrouter", "ollama", "vllm")
DEFAULT_BASE_URL = {
    "openrouter": OPENROUTER,
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
}


# Run profiles live beside the code, not in the study config: a study definition
# must stay portable and free of endpoints and key names. Every stage that calls
# a model resolves them through here, so "--profile openrouter-gpt-6-astra" means
# the same thing in stage 1 as it does in stage 4.
# --------------------------------------------------------------------------- #
# Merging a run profile with the flags that override it
#
# Three stages call a model — 1 (coding), 4 (synthesis) and -1 (the guide
# normaliser) — and they share this one merge. Separate copies would drift: a
# profile written for a model that REJECTS top_p would be honoured when coding
# and ignored when writing the results up. Three shipped configs say
# `"top_p": null` for exactly that reason.
# --------------------------------------------------------------------------- #

# The values the pipeline sends when a profile says nothing. Integers, not
# floats: json.dumps renders 0.0 as "0.0" and 0 as "0", and the Gemini body is
# gated on byte-stability.
SAMPLING_DEFAULTS: Dict[str, Any] = {"temperature": 0, "top_p": 1}


def sampling_from(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The sampling knobs a spec asks for. Three-valued, and the middle value matters.

      given        "top_p": 0.9   -> 0.9
      suppressed   "top_p": null  -> None, and the key is omitted from the body
      unset        (absent)       -> the pipeline's default

    Suppressed is not the same as zero. It means the pipeline did not set the
    sampling — an Anthropic model behind an OpenAI-compatible endpoint rejects
    temperature and top_p together — and the manifest then records that rather
    than claiming a determinism the run never had.
    """
    return {k: spec.get(k, d) for k, d in SAMPLING_DEFAULTS.items()}


def sampling_of(prov) -> Dict[str, Any]:
    """The knobs `prov` was built with, for a caller assembling a GenRequest.

    `getattr` with a fallback, not an attribute access, so a hand-built provider
    or a test double keeps working and gets the documented defaults.
    """
    return dict(getattr(prov, "sampling", None) or SAMPLING_DEFAULTS)


def resolve_spec(spec: Optional[Dict[str, Any]] = None, *,
                 overrides: Optional[Dict[str, Any]] = None,
                 defaults: Optional[Dict[str, Any]] = None,
                 suppress: Iterable[str] = ()) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run profile, then explicit flags, then defaults. A flag always wins.

    `overrides` is the flags as parsed: None means 'not given'. `suppress` names
    the sampling knobs a flag turned OFF (--no-top-p, --no-temperature), which is
    a different statement from not passing --top-p at all and cannot be spelled
    with a value.

    Returns the merged spec and the resolved sampling. The sampling is also
    written back into the spec, so `build()` and the caller cannot disagree about
    it — which is precisely how they came to disagree in the first place.
    """
    spec = dict(spec or {})
    given = {k: v for k, v in (overrides or {}).items() if v is not None}

    # An explicit --provider replaces the endpoint, so the profile's api_key_env
    # goes with it. Keeping it would send one vendor's key to another's endpoint.
    if "provider" in given and given["provider"] != spec.get("provider"):
        spec.pop("api_key_env", None)
    spec.update(given)
    for k, v in (defaults or {}).items():
        spec.setdefault(k, v)

    for name in suppress:
        spec[name] = None
    sampling = sampling_from(spec)
    spec.update(sampling)
    return spec, sampling


# Where the shipped model configurations live.
PROFILE_DIR = Path(__file__).resolve().parent / "model_configs"

# Every key a model config may carry. This tuple is the one statement of the
# schema, so that adding a key means editing one place.
#
# Documented, key by key, in model_configs/README.md. Keys beginning "_" are
# documentation and are dropped on load, so a config can carry its own notes.
PROFILE_KEYS = (
    "provider",           # gemini, openrouter, openai, openai-compatible, ollama, vllm
    "model",              # the model id the endpoint serves
    "base_url",           # the endpoint; $VARS are expanded
    "api_key_env",        # the NAME of the environment variable holding the key
    "auth_mode",          # gemini only: api_key | bearer | google_adc
    "structured",         # what the endpoint can be asked to return
    "max_tokens",         # output cap per request
    "thinking_budget",    # reasoning tokens; gemini only, deprecated by Google
    "thinking_level",     # minimal | low | medium | high; gemini only, replaces the budget
    "max_continuations",  # how many times a truncated reply may be continued
    "sleep",              # seconds between interviews, for a per-minute quota
    "seed",               # where the endpoint honours one
    "top_p",              # null suppresses the key entirely — see SAMPLING_DEFAULTS
    "temperature",        # null suppresses the key entirely
    "timeout",            # seconds per request
    "context",            # declared input window, when the endpoint publishes none
    "extra_body",         # provider-specific body keys, e.g. OpenRouter routing
    "extra_headers",      # provider-specific headers
)


def load_profile(name) -> Tuple[Dict[str, Any], Path]:
    """Find a run profile by bare name, by stem, or by path, and read it.

    Do NOT decide "has an extension" with Path.suffix: a version number contains
    a dot, so Path("openrouter-llama-3.3-70b").suffix is ".3-70b" and a resolver
    that trusts it looks for an extensionless file that does not exist. Most of
    the shipped profiles are named that way. Try the candidates instead.

    Keys beginning "_" are documentation and are dropped.
    """
    path = Path(name)
    shipped = next((c for c in (PROFILE_DIR / path.name,
                                PROFILE_DIR / f"{path.name}.json") if c.exists()), None)
    if path.exists():
        # A file in the working directory wins, which is what makes
        # `--profile ./my-config.json` work at all. But it also means a stray
        # copy beside a shipped config of the same name silently becomes the
        # thing that ran, and the manifest records only the name. Say which one.
        if shipped and path.resolve() != shipped.resolve():
            print(f"note: using {path} from the working directory, not the shipped "
                  f"{shipped}", file=sys.stderr)
    elif shipped is not None:
        path = shipped
    if not path.exists():
        avail = "\n".join(f"    {q.stem}" for q in sorted(PROFILE_DIR.glob("*.json")))
        raise ProviderError(f"no such run profile: {name}\n\navailable in "
                            f"{PROFILE_DIR}:\n{avail or '    (none)'}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise ProviderError(f"{path}: unreadable run profile — {e}")
    spec = {k: v for k, v in raw.items() if not k.startswith("_")}

    # Only base_url, and only here. A Vertex endpoint embeds a GCP project id and
    # a region; expanding them from the environment is what lets the shipped
    # config name the variables instead of one researcher's project, and stay
    # committable. Nothing else is expanded: api_key_env is deliberately a NAME,
    # and expanding it would turn the one key-free field into a key.
    if isinstance(spec.get("base_url"), str):
        raw_url = spec["base_url"]
        # An EMPTY variable expands to nothing, so `export VERTEX_PROJECT=` (a
        # typo, or a shell that exports empty defaults) produced
        # `https://-aiplatform.googleapis.com/v1/projects//locations/` — a URL
        # with no $ left in it, which passed the check below and passed
        # --check-profiles as ok, and failed only on the first paid call.
        # SET and empty, not merely unset: an unset variable still leaves a '$'
        # behind and is caught, with its own message, by the check below.
        empty = sorted({n for n in re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", raw_url)
                        if n in os.environ and not os.environ[n].strip()})
        if empty:
            raise ProviderError(
                f"{path}: base_url names environment variable(s) that are set to "
                f"an empty value: {', '.join(empty)}\n\nSet them to a real value, "
                f"for example:\n" + "\n".join(f"    export {m}=..." for m in empty))
        expanded = os.path.expandvars(raw_url)
        if "$" in expanded:
            missing = sorted(set(re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", expanded)))
            raise ProviderError(
                f"{path}: base_url names environment variable(s) that are not set: "
                f"{', '.join(missing)}\n\nSet them, for example:\n"
                + "\n".join(f"    export {m}=..." for m in missing))
        spec["base_url"] = expanded
    return spec, path


def build(spec: Dict[str, Any]):
    """Construct a provider from a run profile.

    The provider lives in a RUN PROFILE, never in the study config: a study
    definition must stay portable and free of endpoints and keys.
    """
    kind = spec.get("provider", "gemini")
    common = {k: spec[k] for k in ("model", "api_key", "base_url", "timeout")
              if k in spec}

    def _made(prov):
        # Carried on the provider rather than passed at every call site: which
        # sampling an endpoint will accept is a property of the endpoint, and a
        # caller three functions deep should not have to know it. Callers read it
        # with sampling_of(); stage 1 passes its own resolved values explicitly
        # and is unaffected.
        prov.sampling = sampling_from(spec)
        return prov

    if kind == "gemini":
        if "auth_mode" in spec:
            common["auth_mode"] = spec["auth_mode"]
        return _made(GeminiNative(**common))
    if kind in OPENAI_KINDS:
        for k in ("structured", "extra_headers", "extra_body"):
            if k in spec:
                common[k] = spec[k]
        # The name is the profile's own word for the endpoint, and it is what
        # prices and the manifest are keyed by: "openrouter" and "vllm" are not
        # interchangeable just because they speak the same wire format.
        common["name"] = "openai" if kind == "openai-compatible" else kind
        common.setdefault("base_url", DEFAULT_BASE_URL.get(kind, OPENROUTER))
        return _made(OpenAICompatible(**common))
    raise ProviderError(
        f"unknown provider {kind!r} — expected 'gemini' or one of "
        f"{', '.join(sorted(OPENAI_KINDS))}")


# --------------------------------------------------------------------------- #
# Cost — reported, or explicitly unknown. Never estimated.
# --------------------------------------------------------------------------- #

# USD per million tokens, keyed by (provider, model prefix). Longest prefix wins.
PRICE_BOOK: Dict[str, Dict[str, tuple]] = {
    "gemini": {
        "gemini-3.1-pro":        (2.00, 12.00),
        "gemini-3-pro":          (2.00, 12.00),
        # 3.6-3.8 Flash: introductory $0.75 / $3.75 until 2026-12-31, then the
        # $1.50 / $7.50 listed for 3.6 (ai.google.dev pricing, read 2026-10-07).
        # Update both on 2027-01-01.
        "gemini-3.8-flash":      (0.75,  3.75),
        "gemini-3.7-flash":      (0.75,  3.75),
        "gemini-3.6-flash":      (1.50,  7.50),
        "gemini-3.5-flash-lite": (0.30,  2.50),
        "gemini-3.5-flash":      (1.50,  9.00),
        "gemini-3.1-flash-lite": (0.25,  1.50),
        "gemini-3-flash":        (0.50,  3.00),
        "gemini-2.5-pro":        (1.25, 10.00),
        "gemini-2.5-flash-lite": (0.10,  0.40),
        "gemini-2.5-flash":      (0.30,  2.50),
    },
    # Claude on Anthropic's own API (model_configs/anthropic-*). Its /models
    # publishes no prices, so without these the run's cost reads "unknown". Keyed
    # under "openai" because that is the name an openai-compatible profile runs
    # as; the ids cannot collide with OpenAI's own.
    "openai": {
        "claude-opus-5-5":   (4.00, 20.00),
        "claude-opus-5":     (5.00, 25.00),
        "claude-sonnet-5-5": (2.00, 10.00),
    },
}


def is_anthropic(base_url: str) -> bool:
    return "api.anthropic.com" in (base_url or "")


def gemini_model_info(prov, timeout: int = 60) -> Dict[str, Any]:
    """Context and output limits for one Gemini model, from the endpoint itself.

    The same GET `--list-models` reads, asked about a single model. Stage 1's
    preflight short-circuited for Gemini and returned {}, which made check_fits
    a no-op on the pipeline's PRIMARY model — and check_fits exists because a
    silently truncated transcript is indistinguishable from a fabricating model.

    Returns {} when the endpoint answers without limits, which Vertex AI does:
    its publisher endpoint serves the model, not a metadata document. The caller
    then falls back to a declared `context` and, failing that, warns.
    """
    url = f"{prov.base_url}/models/{prov.model}"
    req = urllib.request.Request(url, headers=prov._headers(), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    ctx, out = data.get("inputTokenLimit"), data.get("outputTokenLimit")
    if ctx is None and out is None:
        return {}
    return {"context": ctx, "max_output": out,
            "name": data.get("displayName") or "",
            "prompt": None, "completion": None}


def catalogue(base_url: str, api_key: str = "", timeout: int = 60) -> Dict[str, dict]:
    """The model list an OpenAI-compatible endpoint publishes, normalised.

    Three things this is used for, each of which beats guessing: checking a model
    id exists BEFORE the first paid call, clamping max_tokens to what the model
    can actually return, and pricing the run from the endpoint's own numbers
    rather than from a table in this file that goes stale in silence.

    Missing or unparseable numbers stay None. A catalogue that could not be
    fetched is an empty dict, and the caller reports cost as unknown.
    """
    url = f"{base_url.rstrip('/')}/models"
    if is_anthropic(base_url):
        # Anthropic's compatibility layer takes a Bearer key for chat
        # completions, but /models is its native endpoint: Bearer is a 401
        # there, and the run went ahead with all three guards off. It also
        # pages at 20 models by default.
        h = {"x-api-key": api_key, "anthropic-version": "2023-06-01"} if api_key else {}
        url += "?limit=1000"
    else:
        h = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))

    def per_million(v):
        try:
            return float(v) * 1e6
        except (TypeError, ValueError):
            return None

    out: Dict[str, dict] = {}
    for m in data.get("data") or []:
        mid = m.get("id")
        if not mid:
            continue
        pricing = m.get("pricing") or {}
        top = m.get("top_provider") or {}
        out[mid] = {
            # max_input_tokens / max_tokens are Anthropic's names for the same two
            # limits; without them the context guard is off for every Claude run.
            "context": (m.get("context_length") or top.get("context_length")
                        or m.get("max_input_tokens")),
            "max_output": top.get("max_completion_tokens") or m.get("max_tokens"),
            "prompt": per_million(pricing.get("prompt")),
            "completion": per_million(pricing.get("completion")),
            "name": m.get("name") or "",
            # Which sampling controls the model actually takes. An aggregator
            # silently DROPS one it does not support, so a profile can send
            # temperature to a model that has none and the run manifest will
            # still record 'temperature: 0' — a control the request did not
            # carry. Carried here so a profile can be checked against it.
            "parameters": tuple(m.get("supported_parameters") or ()),
        }
    return out


def register_prices(provider: str, cat: Dict[str, dict]) -> int:
    """Fold an endpoint's published prices into the book for this process only.

    Nothing is written to disk and nothing is inferred: a model the endpoint
    prices gets that price, and a model it does not price stays unpriced, so
    the cost line still says so rather than borrowing a neighbour's rate.
    """
    book = PRICE_BOOK.setdefault(provider, {})
    n = 0
    for mid, info in cat.items():
        if info.get("prompt") is not None and info.get("completion") is not None:
            book[mid] = (info["prompt"], info["completion"])
            n += 1
    return n


# A release-channel suffix names the same model at the same price:
# 'gemini-3.1-pro-preview' and 'gemini-2.5-pro-preview-05-06' are both the pro
# tier. A CAPABILITY suffix does not, and must never be stripped — which is why
# this is an explicit list and not a general prefix test.
_ALIAS_SUFFIX = re.compile(r"(?:-preview|-latest|-exp|-\d{2,8}(?:-\d{2})*)$")


def price_of(provider: str, model: str) -> Optional[tuple]:
    """The published rate for this model, or None.

    Matched exactly, then again with release-channel suffixes stripped. NOT by
    prefix: prefix matching is how an unpriced model gets billed at a neighbour's
    rate — 'gemini-3.1-pro-flash-lite' starts with 'gemini-3.1-pro', and the run
    would report a cost six times the real one without a word. A model with no
    entry reports its cost as unknown, which is a fact the reader can act on;
    a wrong number is not.

    The book here is only a fallback for endpoints that publish no catalogue.
    Where one exists, register_prices has already put the endpoint's own exact
    ids in front of it.
    """
    book = PRICE_BOOK.get(provider) or {}
    if model in book:
        return book[model]
    stem = model
    for _ in range(3):
        trimmed = _ALIAS_SUFFIX.sub("", stem)
        if trimmed == stem:
            break
        stem = trimmed
        if stem in book:
            return book[stem]
    return None


def cost_line(provider: str, model: str, total: Usage) -> str:
    """A cost sentence, or an honest statement that cost cannot be computed.

    Two ways a cost line can lie, both avoided. Reading an absent token count as
    zero would print '≈ $0.00' for a run that cost real money; and matching an
    unknown model against a price table by prefix would quietly bill it at some
    other model's rate. Both say so instead.
    """
    p_in = total.prompt
    p_out = total.billable_output
    if p_in is None and p_out is None:
        return f"tokens: not reported by {provider}; cost cannot be computed"
    shown = (f"{p_in:,} input" if p_in is not None else "input not reported") + " + " + \
            (f"{p_out:,} output" if p_out is not None else "output not reported")
    price = price_of(provider, model)
    if price is None:
        return f"total: {shown} tokens — no price on file for {provider}:{model}, cost unknown"
    if p_in is None or p_out is None:
        return f"total: {shown} tokens — incomplete counts, cost not computed"
    cost = p_in / 1e6 * price[0] + p_out / 1e6 * price[1]
    # Two decimals turn a real 0.2-cent run into "$0.00", which is the same
    # sentence this function exists to stop printing. Show enough digits that a
    # non-zero cost never renders as zero.
    if cost >= 0.01:
        figures = f"{cost:.2f}"
    elif cost >= 0.0001:
        figures = f"{cost:.4f}".rstrip("0")
    else:
        # Stripping zeros off "0.0000" leaves "0." — the same "this run was free"
        # reading the whole function exists to avoid.
        figures = "0.0001 or less"
    return f"total: {shown} tokens  ≈ ${figures} at listed {model} rates"
