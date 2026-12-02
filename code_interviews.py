#!/usr/bin/env python3
"""
code_interviews.py — batch-code interviews through a model API.

Reads a folder of transcripts, sends each one with the coding prompt at
temperature 0, and writes one <interview_id>.jsonl per interview. Resumes
truncated responses automatically. No dependencies outside the standard
library (python-docx only if you feed it .docx files).

    export GEMINI_API_KEY=...
    python3 code_interviews.py --transcripts ./transcripts --out ./coded --dry-run
    python3 code_interviews.py --transcripts ./transcripts --out ./coded
    python3 validate.py ./coded/*.jsonl --merge ./coded/all.csv

WHICH MODEL runs the coding is a RUN PROFILE, never the study config: a study
definition has to stay portable, and a file carrying an endpoint and the name of
an API key variable is not something to publish beside an interview guide.

    export OPENROUTER_API_KEY=...
    python3 code_interviews.py --profile openrouter-qwen-2.5-72b \
        --transcripts ./prepared --out ./coded_qwen --only PL_1

One model per --out directory. The output file is named for the interview, not
for the model, so two models writing to one directory would overwrite each
other's coding — and the second would be skipped as 'already coded'.

A register CSV supplies the per-interview overrides. Columns: file,interview_id,country

    file,interview_id,country
    pl_lawyer_march.docx,PL_1,PL
    cz_ministry_01.txt,CZ_1,CZ

Without a register, interview_id falls back to the filename stem and country to
--country. Files already coded are skipped unless --force is given.

A gap round, off by default, lists back to the model the respondent speech its
finished coding left out, and asks it to code or dismiss each stretch. Run it
with the coding, or afterwards over a coded folder into a new one, so the
codings with and without it can be compared:

    python3 code_interviews.py --transcripts ./prepared --out ./coded --fill-gaps
    python3 code_interviews.py --transcripts ./prepared --out ./coded_gaps \
        --fill-gaps-only ./coded
"""

import argparse, copy, csv, json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import core as vc
import prompt as prompt_mod
import providers as pv

# Defined in providers.py, beside load_profile, so every stage that calls a
# model resolves a profile the same way. Kept as a name here for the argument
# help text.
PROFILE_DIR = pv.PROFILE_DIR

DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_MAX_TOKENS = 65536
DEFAULT_THINKING_BUDGET = 0
DEFAULT_MAX_CONTINUATIONS = 6
DEFAULT_SLEEP = 2.0
# Consecutive interviews no request reached before the run stops. Two, not one:
# a single interview lost to a passing outage is re-run later; two in a row is
# a host that is down, and every further interview would fail the same way.
FAIL_FAST_INTERVIEWS = 2

# Which environment variable holds the key, when the profile does not say.
KEY_ENV = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
           "openai": "OPENAI_API_KEY"}

# Resolved on the first successful call and reused for the rest of the batch.
# Pro-tier models generally refuse to have thinking switched off, so the script
# falls back from the requested budget to dynamic (-1), then to omitting it.
_THINKING = {"resolved": False, "value": None}

# Gemini's thinkingLevel values. Which ones a given model accepts varies (a Pro
# model takes no "minimal"); a refused level falls back to the model default.
THINKING_LEVELS = ("minimal", "low", "medium", "high")


def thinking_requested(args):
    """The thinking setting this run asked for: a level if one was set, else the budget."""
    level = getattr(args, "thinking_level", None)
    return level if level is not None else args.thinking_budget


# ---------------------------------------------------------------- transcripts

# The shared reader walks an encoding ladder and also pulls .docx table cells.
# Stage 1 must read with the same one stages 2 and 3 verify quotations against:
# with two readers it could send the model a materially DIFFERENT text — a
# mojibake byte or a sentence trapped in a table would be present on one side of
# the check and absent on the other, and the finding would be reported as
# evidence-free.
read_transcript = vc.read_transcript


def is_numbered(text: str) -> bool:
    """Does this transcript carry `[001] Speaker:` turn markers?"""
    return sum(1 for line in text.splitlines() if vc.TURN_RE.match(line)) >= 3


def load_register(path: Path | None):
    if not path:
        return {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {row["file"]: row for row in csv.DictReader(fh)}


def fill_overrides(prompt: str, interview_id: str, country: str) -> str:
    """Write the overrides into the prompt's OPTIONAL OVERRIDES block.

    Only used for a pinned --prompt FILE. On the assembled path the overrides are
    rendered from a dict, so this regex contract on prose in a Markdown file — which
    exits the whole run if the two lines are ever reworded — does not apply.
    """
    out = re.sub(r"(?m)^interview_id:.*$", f"interview_id: {interview_id}", prompt, count=1)
    out = re.sub(r"(?m)^country:.*$", f"country: {country}", out, count=1)
    if f"interview_id: {interview_id}" not in out:
        sys.exit("could not find the OPTIONAL OVERRIDES block in the prompt file")
    return out


# ---------------------------------------------------------------------- API

def build_body(contents, max_tokens, thinking_budget):
    gen = {"temperature": 0, "topP": 1, "maxOutputTokens": max_tokens}
    if thinking_budget is not None:
        gen["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    return {"contents": contents, "generationConfig": gen}


def _bad_model(prov, msg):
    """Turn a 400/404 into the command that lists what this key can actually call."""
    if prov.name == "gemini":
        return (f"{msg}\n\nThat model id is not available to this key. Run:\n"
                f"    python3 code_interviews.py --list-models\n"
                f"and pass one of the listed ids to --model.")
    return (f"{msg}\n\nIf that is a model-id error, list what this endpoint serves:\n"
            f"    python3 code_interviews.py --provider {prov.name} --list-models")


def call(prov, contents, max_tokens, thinking_budget, seed=None, top_p=1,
         temperature=0, thinking_level=None):
    """One request, degrading the thinking setting if the model refuses it.

    The ladder is Gemini-specific and stays here rather than in the provider:
    requested budget -> dynamic (-1) -> omitted, cached for the batch. The
    RESOLVED value is what goes in the run manifest, because a batch that
    silently fell back from an explicit budget to dynamic has lost the
    reproducibility guarantee, and that must be visible in the output.

    A provider with no reasoning budget is NOT given a fabricated one. It is
    asked once, and the manifest records the absence rather than a number — a
    run must never be able to claim a determinism basis it does not have.

    A thinking LEVEL replaces the budget — Google deprecated thinkingBudget, and
    the models after the 3.x line return 400 for it. Its ladder is shorter:
    requested level -> omitted (the model's default). The two are never sent
    together; resolve_profile refuses a run that sets both.
    """
    msgs = [pv.Msg("assistant" if c["role"] == "model" else c["role"],
                   c["parts"][0]["text"]) for c in contents]
    def retry(code, wait):
        # `code` is an HTTP status for a refused request and an exception name
        # for a dropped connection; "HTTP IncompleteRead" would be nonsense.
        what = f"HTTP {code}" if isinstance(code, int) else f"{code}"
        print(f"    {what}, retrying in {wait}s")

    if not prov.capabilities().supports_reasoning_budget:
        req = pv.GenRequest(messages=msgs, max_output_tokens=max_tokens,
                            seed=seed, top_p=top_p, temperature=temperature)
        return prov.generate(req, on_retry=retry)

    requested = thinking_level if thinking_level is not None else thinking_budget
    if _THINKING["resolved"]:
        budgets = [_THINKING["value"]]
    else:
        budgets, seen = [], set()
        ladder = ((thinking_level, None) if thinking_level is not None
                  else (thinking_budget, -1, None))
        for b in ladder:
            if b not in seen:
                seen.add(b)
                budgets.append(b)

    for budget in budgets:
        req = pv.GenRequest(messages=msgs, max_output_tokens=max_tokens,
                            seed=seed, top_p=top_p, temperature=temperature,
                            reasoning=(None if budget is None
                                       else pv.Reasoning(effort=budget) if isinstance(budget, str)
                                       else pv.Reasoning(budget=budget)))
        try:
            resp = prov.generate(req, on_retry=retry)
        except pv.ProviderError as e:
            msg = str(e)
            if "HTTP 400" in msg and "think" in msg.lower() and budget is not budgets[-1]:
                continue
            # Only a 400 or 404 can mean the model id is wrong. Attached to a 429
            # it would tell a user whose prepaid credits had run out to go and pick
            # a different model — the one diagnosis that could not be right.
            if re.search(r"HTTP 40[04]\b", msg):
                raise pv.ProviderError(_bad_model(prov, msg))
            raise
        if not _THINKING["resolved"]:
            _THINKING.update(resolved=True, value=budget)
            if budget != requested:
                shown = "omitted" if budget is None else budget
                what = "level" if thinking_level is not None else "budget"
                print(f"    note: thinking {what} {requested} refused, "
                      f"using {shown} for the rest of the batch")
        return resp
    raise pv.ProviderError("gave up after repeated API errors")


def is_vertex(base_url: str) -> bool:
    # Regional (europe-west4-aiplatform.googleapis.com), global
    # (aiplatform.googleapis.com) and multi-region (aiplatform.eu.rep.googleapis.com).
    return bool(re.search(r"aiplatform\.(?:[a-z]+\.rep\.)?googleapis\.com", base_url or ""))


def check_gemini_config(path) -> Tuple[List[str], List[str]]:
    """Everything that can be checked about a Gemini config without spending anything.

    --check-profiles reads an OpenAI-compatible catalogue, which does not cover
    Gemini; without this check the pipeline's PRIMARY path would be the only one
    nothing verified.

    Returns (problems, notes). A config that is STRUCTURALLY wrong is a problem
    and fails the check. A config that is merely not configured on THIS machine —
    no key exported, no Vertex project set — is a note: `--check-profiles`
    iterates every file in the folder whatever provider the caller asked about,
    and failing the whole check because somebody has no Gemini key would abort
    `run_bologna_models.sh`, which codes with OpenRouter, before it sent a single
    interview.
    """
    problems: List[str] = []
    notes: List[str] = []
    try:
        spec, _ = pv.load_profile(path)          # expands base_url, raises if unset
    except pv.ProviderError as e:
        msg = str(e)
        if "environment variable(s) that are not set" in msg:
            notes.append(msg.splitlines()[0].split(": ", 1)[-1])
            return problems, notes
        return [msg.splitlines()[0]], notes

    mode = spec.get("auth_mode", "api_key")
    base = spec.get("base_url", "")
    if mode == "google_adc":
        try:
            prov = pv.build({**spec, "api_key": ""})
            if not prov._token():
                notes.append("google_adc resolved an empty token")
        except pv.ProviderError as e:
            notes.append(str(e).splitlines()[0])
        except Exception as e:
            notes.append(f"google_adc credentials did not resolve: {e}")
    else:
        env = spec.get("api_key_env") or KEY_ENV["gemini"]
        if not os.environ.get(env):
            notes.append(f"{env} is not set in this environment")

    if spec.get("thinking_level") is not None:
        if spec["thinking_level"] not in THINKING_LEVELS:
            problems.append(f"thinking_level {spec['thinking_level']!r} is not one of "
                            f"{', '.join(THINKING_LEVELS)}")
        if spec.get("thinking_budget") is not None:
            problems.append("sets both thinking_level and thinking_budget — Gemini "
                            "rejects a request carrying the two")

    if is_vertex(base) and not spec.get("context"):
        # This one IS a defect in the file rather than in the environment: Vertex
        # answers the generate call but publishes no inputTokenLimit, so without
        # a declared context the transcript-length guard cannot run at all.
        problems.append('Vertex endpoint with no "context" declared — the '
                        'over-long-transcript check will be off for this config')
    return problems, notes


def check_profiles(base_url: str, key: str = "") -> int:
    """Hold every shipped run profile up against the endpoint's live catalogue.

    A benchmark repository accumulates profiles faster than anyone re-reads them,
    and all three ways one goes stale are silent:

      the model id is retired      — a 400 on the first paid call, or worse, an
                                     alias that now points somewhere else;
      max_tokens exceeds the cap   — clamped by one host, rejected by another,
                                     so two runs of 'the same' profile differ;
      a sampling key is unsupported — the aggregator DROPS it and returns 200.
                                     The run manifest then records temperature 0,
                                     or a seed, for a request that carried
                                     neither, and the determinism basis written
                                     beside every finding is false.

    None of the three shows up in the output. This is the only place they can be
    caught, and it costs nothing: /models is free and unauthenticated.

    Returns the number of profiles with a problem.
    """
    try:
        cat = pv.catalogue(base_url, key)
    except Exception as e:
        sys.exit(f"could not read {base_url}/models: {e}")
    if not cat:
        sys.exit(f"{base_url} listed no models")

    files = sorted(pv.PROFILE_DIR.glob("*.json"))
    if not files:
        sys.exit(f"no run profiles in {pv.PROFILE_DIR}")
    bad = 0
    other_cats: Dict[str, Any] = {}   # base_url -> catalogue, or why it is unread
    for path in files:
        try:
            spec = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()
                    if not k.startswith("_")}
        except (json.JSONDecodeError, OSError) as e:
            print(f"  {path.name}: unreadable — {e}")
            bad += 1
            continue
        if spec.get("provider") == "gemini":
            # Not "skipped". The primary model of this pipeline is a Gemini
            # config, and it has its own ways of going stale. But only a defect
            # in the FILE counts as a failure; "no key exported here" is a note.
            problems, notes = check_gemini_config(path)
            for pr in problems:
                print(f"  {path.stem}: {pr}")
            for note in notes:
                print(f"  {path.stem}: not configured here — {note}")
            if problems:
                bad += 1
            elif not notes:
                print(f"  {path.stem}: ok — {spec.get('model')}, "
                      f"auth {spec.get('auth_mode', 'api_key')}")
            continue
        if spec.get("provider") not in pv.OPENAI_KINDS:
            print(f"  {path.stem}: skipped — {spec.get('provider')} is not served by "
                  f"this endpoint")
            continue
        # Each profile against ITS endpoint. Read against the one being checked,
        # a profile on Anthropic's own API would be reported as "MODEL GONE": its
        # id is simply not in OpenRouter's catalogue.
        own = (os.path.expandvars(spec.get("base_url") or "")
               or pv.DEFAULT_BASE_URL.get(spec.get("provider"), base_url)).rstrip("/")
        if own != base_url.rstrip("/"):
            if own not in other_cats:
                env = spec.get("api_key_env") or ""
                try:
                    other_cats[own] = pv.catalogue(own, os.environ.get(env, ""))
                except Exception as e:
                    other_cats[own] = (f"{env} is not set in this environment"
                                       if env and not os.environ.get(env)
                                       else f"could not read {own}/models: {e}")
            if isinstance(other_cats[own], str):
                print(f"  {path.stem}: not configured here — {other_cats[own]}")
                continue
            prof_cat = other_cats[own]
        else:
            prof_cat = cat
        mid = spec.get("model", "")
        info = prof_cat.get(mid)
        if info is None:
            print(f"  {path.stem}: MODEL GONE — {mid!r} is not in the catalogue")
            bad += 1
            continue

        problems = []
        cap = info.get("max_output")
        if cap and (spec.get("max_tokens") or 0) > cap:
            problems.append(f"max_tokens {spec['max_tokens']} exceeds the model's "
                            f"output cap of {cap}")
        params = set(info.get("parameters") or ())
        if params:
            # Absent from the profile means the pipeline's own default is sent.
            for key_name, default in (("temperature", 0), ("top_p", 1), ("seed", None)):
                sent = spec.get(key_name, default)
                if sent is not None and key_name not in params:
                    problems.append(f"sends {key_name} but the model accepts none — it is "
                                    f"dropped upstream and the manifest still claims it")
        for pr in problems:
            print(f"  {path.stem}: {pr}")
        if problems:
            bad += 1
        else:
            price = ("price unknown" if info["prompt"] is None
                     else f"${info['prompt']:.2f}/${info['completion']:.2f} per Mtok")
            print(f"  {path.stem}: ok — {mid}, {price}, out cap {cap or '?'}")
            note = headroom_note(spec.get("max_tokens"), cap)
            if note:
                print(f"      note: {note}")
    print(f"\n{len(files) - bad} profile(s) ok, {bad} with a problem")
    return bad


def list_openai_models(prov):
    """Print what an OpenAI-compatible endpoint serves, with prices and output caps.

    The output cap is the column that matters here. This pipeline emits one JSONL
    record per finding and leans on continuation to finish a long interview, so a
    model that can return 8k tokens per call is not unusable — but --max-tokens
    has to fit it, and asking for more is a 400 on some endpoints and a silent
    clamp on others.
    """
    try:
        cat = pv.catalogue(prov.base_url, prov.api_key)
    except Exception as e:
        sys.exit(f"could not read {prov.base_url}/models: {e}")
    if not cat:
        sys.exit(f"{prov.base_url} listed no models")
    width = max(len(k) for k in cat)
    print(f"{'model id (use with --model)':<{width}}   context   max out   $/Mtok in/out")
    for mid in sorted(cat):
        i = cat[mid]
        price = ("  —" if i["prompt"] is None
                 else f"  {i['prompt']:.2f} / {i['completion']:.2f}")
        print(f"{mid:<{width}}  {i['context'] or 0:>8}  {i['max_output'] or 0:>8}{price}")


def list_models(key):
    """Print the models this API key can actually call."""
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
        headers={"x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    rows = []
    for m in data.get("models", []):
        if "generateContent" not in (m.get("supportedGenerationMethods") or []):
            continue
        rows.append((m["name"].removeprefix("models/"),
                     m.get("outputTokenLimit", 0), m.get("displayName", "")))
    if not rows:
        sys.exit("this key can call no generateContent models — check billing is enabled")
    width = max(len(r[0]) for r in rows)
    print(f"{'model id (use with --model)':<{width}}  max out  name")
    for name, out_limit, display in sorted(rows):
        print(f"{name:<{width}}  {out_limit:>7}  {display}")
    print("\nPro-tier models need a Cloud billing account linked to the key.")


# The model builds that answered for the interview being coded, for its
# manifest row. Cleared as each interview starts; every response adds to it.
SERVED_BUILDS: set = set()


def served_build(resp) -> Optional[str]:
    """What one response says served it: the model id it answered with, and the
    backend fingerprint when the endpoint sends one. None when it says neither.

    The host name (served_by) is not enough to see a change of build: the same
    configuration on the same host coded five points less of one corpus eight
    days apart, and nothing in the record could show whether anything had
    changed behind the model id. What an endpoint returns here is all there is
    to go on; many return the requested id and no fingerprint, and that is
    recorded as it came.
    """
    model = getattr(resp, "served_model", None)
    fp = getattr(resp, "fingerprint", None)
    if not model and not fp:
        return None
    return f"{model or '(model not named)'}" + (f" [{fp}]" if fp else "")


def extract(resp):
    """(text, finish, provider_finish, prompt_tokens, output_tokens).

    `finish` is the NORMALISED reason, and the continuation logic keys off it.
    Testing the provider's own token instead is how a truncated OpenAI-compatible
    response ('length', where Gemini says 'MAX_TOKENS') stops looking like a
    completed one: the run would end the interview half-coded, write the file,
    and report nothing wrong. The raw token is carried alongside for display,
    because that is the string worth seeing in a log.

    Counts may be None — a local model often reports none — and that is carried
    through rather than turned into zero.
    """
    return (resp.text, resp.finish, resp.provider_finish or "",
            resp.usage.prompt, resp.usage.billable_output)


# ------------------------------------------------------------------- JSONL

FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*$")


def _whole_json(s):
    """Is this buffer already a complete JSON value, or still mid-record?"""
    try:
        json.loads(s)
        return True
    except json.JSONDecodeError:
        return False


def response_shape(text: str, resp) -> str:
    """What a response that parsed to nothing looked like — its shape, not its words.

    "0 records, finish=stop" says the model answered and the answer was not
    JSONL, which covers everything from a refusal to a perfectly good coding in a
    format the parser does not read. Those need opposite fixes, and nothing in the
    log could tell them apart.
    """
    lines = [l for l in text.splitlines() if l.strip()]
    starts_obj = sum(1 for l in lines if l.lstrip().startswith("{"))
    parses = sum(1 for l in lines if l.lstrip().startswith("{") and _whole_json(l.strip()))
    fenced = any(FENCE.match(l) for l in text.splitlines())
    raw = getattr(resp, "raw", {}) or {}
    msg = ((raw.get("choices") or [{}])[0].get("message") or {}) if isinstance(raw, dict) else {}
    reasoning_chars = len(str(msg.get("reasoning") or msg.get("reasoning_content") or ""))
    u = getattr(resp, "usage", None)
    first = next((l.lstrip()[:1] for l in lines), "")
    parts = [f"content {len(text):,} chars in {len(lines)} non-blank line(s)",
             f"{starts_obj} line(s) open with '{{', {parses} of them a whole JSON object",
             f"first character {first!r}" if first else "no visible content",
             "inside a code fence" if fenced else "no code fence",
             f"reasoning field {reasoning_chars:,} chars" if reasoning_chars else "reasoning field empty"]
    if u is not None and getattr(u, "reasoning", None):
        parts.append(f"{u.reasoning:,} reasoning tokens")
    return "; ".join(parts)


def describe_unusable(rounds, raw_path, args) -> None:
    """Print the shape of every round that parsed to nothing, and keep the text.

    The text goes to <id>.raw.txt beside the coding — for the researcher to open,
    never parsed and never counted: its .txt extension keeps it out of every
    *.jsonl glob downstream. It holds interview material, so it lives in the coded
    folder the .gitignore already excludes.
    """
    for n, text, resp in rounds:
        print(f"    ! round {n} shape: {response_shape(text, resp)}")
    if getattr(args, "dry_run", False) or raw_path is None:
        return
    with open(raw_path, "w", encoding="utf-8") as fh:
        for n, text, resp in rounds:
            raw = getattr(resp, "raw", {}) or {}
            msg = ((raw.get("choices") or [{}])[0].get("message") or {}) \
                if isinstance(raw, dict) else {}
            fh.write(f"===== round {n}: content =====\n{text}\n")
            r = msg.get("reasoning") or msg.get("reasoning_content")
            if r:
                fh.write(f"===== round {n}: reasoning field =====\n{r}\n")
    print(f"    ! the unparsed response is kept in {raw_path.name} — open it to see what "
          f"the model sent; nothing reads it")


def clean_lines(text, tally=None):
    """Keep only complete JSON objects, one per line. Drops fences, prose, partials.

    The continuation rule is 'a line joins the buffer above it only while that
    buffer is not yet valid JSON'. Gluing on the weaker test — that the buffer
    does not end in '}' — is how a single closing sentence destroys the record
    before it, and then, because the corrupted buffer never ends in '}' either,
    every record after it as well. Most instruction-tuned chat models end their
    output with a sentence; Gemini happened not to, which is why the corpora
    coded so far never met this.
    """
    joined, done, parts, run_on, tail_chars = [], [], [], 0, 0
    for raw in text.splitlines():
        if FENCE.match(raw):
            continue
        line = raw.strip()
        if not line:
            continue
        if line.startswith("{") and (not joined or done[-1]):
            # One line can carry several records with nothing between them —
            # `}{`, no newline. Every object is well formed and every field is
            # there; only the line breaks the format asks for are missing, and
            # the whole coding would be discarded for it.
            sp = {}
            split = _split_concatenated(line, sp)
            if split:
                run_on += len(split)
                tail_chars += sp.get("truncated_tail", 0)
                joined.extend(split)
                done.extend([True] * len(split))
                parts.extend([s] for s in split)
                continue
            joined.append(line)
            done.append(_whole_json(line))
            parts.append([line])
        elif joined and not done[-1]:
            joined[-1] = joined[-1] + " " + line
            done[-1] = _whole_json(joined[-1])
            parts[-1].append(line)
        # else: prose after a complete record. Dropped, exactly as a preamble is.
    salvaged = 0
    # A response that is one JSON document (an array) is read whole by the
    # fallback below; salvaging its last element first would keep that one
    # record and lose the rest.
    if any(done) or not from_json_document(text):
        joined, done, salvaged = _salvage_broken(joined, done, parts)
    if salvaged:
        print(f"    note: {salvaged} complete record(s) had been glued onto a malformed "
              f"line above them; read on their own, contents untouched")
        if tally is not None:
            tally["salvaged"] = tally.get("salvaged", 0) + salvaged
    kept = [l for l, ok in zip(joined, done) if ok]
    if run_on:
        # Counted and reported, like every other difference between what the
        # model sent and what the pipeline read.
        print(f"    note: {run_on} record(s) arrived on a line with no break "
              f"between them; split on the object boundaries, contents untouched")
        if tally is not None:
            tally["run_on"] = tally.get("run_on", 0) + run_on
    if tail_chars:
        print(f"    note: the last {tail_chars:,} character(s) of a run-on line were an "
              f"incomplete record and were dropped; the {run_on} complete record(s) "
              f"before them were kept")
        if tally is not None:
            tally["truncated_tail"] = tally.get("truncated_tail", 0) + tail_chars
    if tally is not None:
        tally["dropped"] = tally.get("dropped", 0) + (len(joined) - len(kept))
    if len(kept) < len(joined):
        # A benchmark that loses records must say so rather than charge the loss
        # to the model. This is the only place that difference is knowable.
        print(f"    ! {len(joined) - len(kept)} unparseable line(s) dropped")
    return kept or from_json_document(text)


def _salvage_broken(joined, done, parts):
    """Split a buffer that never became valid JSON back into the lines it was
    glued from, and keep each of those that is a whole record on its own.

    The continuation rule glues every line onto an incomplete buffer, which is
    right for a record pretty-printed over several lines and wrong when the
    incomplete buffer is a malformed record: then every well-formed record
    after it is glued on too, and the whole response is dropped as one
    unparseable line. For example, with eleven lines of which the first is
    malformed, the ten after it, each a complete record, would be lost with it.

    Only buffers that failed anyway are touched, so a response that parsed
    before parses exactly as before. A line is kept only if it is a JSON object
    with a record_type, so an inner object of a broken pretty-printed record
    is not promoted to a record. The malformed line itself is still dropped,
    and still counted as dropped.
    """
    def is_record(p):
        if not (p.startswith("{") and _whole_json(p)):
            return False
        obj = json.loads(p)
        return isinstance(obj, dict) and "record_type" in obj

    out_j, out_d, salvaged = [], [], 0
    for line, ok, ps in zip(joined, done, parts):
        whole = [] if ok or len(ps) < 2 else [p for p in ps if is_record(p)]
        if not whole:
            out_j.append(line)
            out_d.append(ok)
            continue
        out_j.append(" ".join(p for p in ps if p not in whole))
        out_d.append(False)
        out_j.extend(whole)
        out_d.extend([True] * len(whole))
        salvaged += len(whole)
    return out_j, out_d, salvaged


def _split_concatenated(line, tally=None):
    """`{...}{...}{...}` on one line -> one string per object, or None.

    Nothing is decoded and re-encoded loosely — each object is separated at the
    boundary its own syntax defines, so no value is reinterpreted.

    A trailing fragment does not discard the objects before it. Returning None
    on the first decode error would be all-or-nothing: when a response is cut
    off mid-object — say 32,227 characters of concatenated records on one line —
    the incomplete tail would throw away every complete record ahead of it, and
    the run would be reported as 'nothing usable returned'. That is a claim
    about the parser presented as a claim about the model, which is the one
    thing a benchmark must not do.

    Two objects are still the floor. One object followed by anything is an
    ordinary JSONL line with prose after it, and the normal path already handles
    that case exactly as it handles a preamble.
    """
    dec = json.JSONDecoder()
    out, i = [], 0
    while i < len(line):
        try:
            _, end = dec.raw_decode(line, i)
        except json.JSONDecodeError:
            break
        out.append(line[i:end])
        i = end
        while i < len(line) and line[i].isspace():
            i += 1
    # One object is an ordinary JSONL line; let the normal path have it.
    if len(out) <= 1:
        return None
    if i < len(line) and tally is not None:
        tally["truncated_tail"] = len(line) - i
    return out


def from_json_document(text):
    """Last resort: the model returned ONE JSON document instead of JSONL.

    Reached only when line-by-line parsing found nothing at all, so it cannot
    touch a well-formed JSONL response and cannot change the Gemini path.

    It exists because a JSON array is the most likely way a model that is not
    Gemini disobeys 'one object per line', and the line parser fails it
    completely rather than partially: every record ends in a comma, so nothing
    parses, and a perfectly good coding is reported as 'nothing usable
    returned'. Recovering it here is the difference between a benchmark result
    about a model and a benchmark result about this parser.
    """
    body = "\n".join(l for l in text.splitlines() if not FENCE.match(l)).strip()
    try:
        doc = json.loads(body)
    except json.JSONDecodeError:
        return []
    records = None
    if isinstance(doc, list):
        records = doc
    elif isinstance(doc, dict):
        # {"records": [...]} and friends — one list, unambiguously the payload.
        lists = [v for v in doc.values() if isinstance(v, list)]
        records = lists[0] if len(lists) == 1 else None
    if not records or not all(isinstance(r, dict) for r in records):
        return []
    print(f"    note: the model returned one JSON document rather than JSONL; "
          f"{len(records)} records recovered from it")
    return [json.dumps(r, ensure_ascii=False) for r in records]


def last_finding_id(lines):
    for line in reversed(lines):
        rec = json.loads(line)
        if rec.get("record_type") == "finding":
            return rec.get("finding_id")
    return None


# -------------------------------------------------------------------- main

# Interviews whose pinned prompt could take only its OPTIONAL OVERRIDES lines —
# the file was not assembled from this study config — for the run manifest.
PINNED_IDS_NOT_PLACED: set = set()


def build_prompt(prompt, args, interview_id, country, scope=None, window=None):
    """The prompt sent for one interview: assembled, or the pinned file retargeted.

    A pinned file carries its interview id in the four places assemble() fills
    (prompt.retarget_saved), so pinning a run's _prompt_used.md sends the bytes
    that run sent. Filling the OVERRIDES lines alone, as this did, left the
    worked example and the rule for an unnamed interview on the placeholder.
    A file this study config did not write has nowhere certain to put them:
    only its overrides lines are filled, the interview is listed in
    PINNED_IDS_NOT_PLACED, and the run says so at its start and in its manifest.

    `window` reaches only the assembled prompt. A pinned file has no place to
    say it is an excerpt, which is why resolve_window refuses the combination
    rather than letting it through here.
    """
    overrides = {"interview_id": interview_id, "country": country}
    if args.prompt:
        try:
            return prompt_mod.retarget_saved(prompt, vc.STUDY, overrides)
        except prompt_mod.NotRetargetable:
            PINNED_IDS_NOT_PLACED.add(interview_id)
            return fill_overrides(prompt, interview_id, country)
    return prompt_mod.assemble(vc.STUDY, overrides, scope=scope, window=window)


def pinned_ids_placed(prompt) -> Optional[str]:
    """None when a pinned file takes each interview's id as assembly would, else why not."""
    try:
        prompt_mod.retarget_saved(prompt, vc.STUDY, {"interview_id": "probe-01", "country": ""})
    except prompt_mod.NotRetargetable as e:
        return str(e)
    return None


# Characters per token, for the pre-send context check — the study's, because it
# is a property of the language the transcripts are in. See text.chars_per_token.
CHARS_PER_TOKEN = vc.STUDY.text.chars_per_token


def check_fits(info, sent, args, prov, path, round_no=1):
    """Refuse an interview that cannot fit the model's context, before sending it.

    Truncation of the INPUT is the worst failure available to this pipeline, and
    the only one it cannot see afterwards. The model codes what it was given, the
    findings look ordinary, and every quotation from the missing tail then fails
    verification exactly as a fabrication would — so the run reports a bad model
    when what actually happened is that half the transcript never arrived.
    """
    ctx = info.get("context")
    if not ctx:
        return
    est = int(len(sent) // CHARS_PER_TOKEN)
    room = ctx - args.max_tokens          # the output reservation shares the window
    if est <= room:
        if est > room * 0.85:
            print(f"    ! ~{est:,} input tokens against {room:,} of room — close to the limit")
        return
    where = (f"{path.name} does not fit {prov.model}."
             if round_no == 1 else
             f"{path.name} no longer fits {prov.model} at continuation round {round_no}: "
             f"every round re-sends the prompt, the transcript AND all output so far.")
    sys.exit(
        f"{where}\n\n"
        f"  prompt + transcript   ~{est:,} tokens (estimated at {CHARS_PER_TOKEN:g} chars each)\n"
        f"  context window         {ctx:,}\n"
        f"  reserved for output    {args.max_tokens:,} (--max-tokens)\n"
        f"  left for input         {room:,}\n\n"
        f"Sending it anyway would let the endpoint drop the tail of the transcript. The "
        f"model would code what it received, and every quotation from the missing part "
        f"would come back NOT IN TRANSCRIPT — indistinguishable from fabrication, and "
        f"charged to this model in the comparison.\n\n"
        f"Either lower --max-tokens (which costs continuation rounds, not evidence) or "
        f"use a model with more context:\n"
        f"    python3 code_interviews.py --provider {prov.name} --list-models")


# An output cap at or below this is worth a second look on any model that reasons
# before it writes. Both measured failures on Bologna interview03 were at 16,384
# (claude-opus-5, deepseek-v4-pro); every config that has actually coded this
# corpus runs at 65,536 or more. 32,768 sits between them as a floor for "look at
# this", not a guarantee — no number here can be, since how much a model reasons
# is a property of the model.
MIN_SAFE_OUTPUT = 32_768


def headroom_note(max_tokens, cap) -> Optional[str]:
    """Flag a config whose output cap is small AND could be raised.

    A cap ABOVE the host's is already reported as a problem. The opposite went
    unreported and is the more expensive mistake: on a model that reasons before
    it writes, reasoning counts against this cap, so a low one is spent thinking
    and the interview returns nothing at all.

    The test is absolute, not a share of the host cap: 131,072 of a host's
    generous 943,718 is 14% and entirely adequate, and a share would flag it. A
    note that fires on healthy configs is a note people learn to skip, so the
    test asks: is the cap itself small, and is there room above it to raise? A config already at its host's ceiling is not
    reported, because naming a problem with no available remedy is noise too.
    """
    if not cap or not max_tokens:
        return None
    if max_tokens >= MIN_SAFE_OUTPUT or max_tokens >= cap:
        return None
    return (f"asks for only {max_tokens:,} output tokens; this host allows {cap:,}. "
            f"Harmless on a model that answers directly; on one that reasons first, "
            f"reasoning counts against this cap, it is reached mid-thought and the "
            f"interview returns nothing. Raise it before the pilot, not after.")


def describe_capped_reasoning(r_tok, o_tok, max_tokens, provider) -> List[str]:
    """Explain a round that spent its output cap reasoning and wrote no record.

    On an OpenAI-compatible endpoint `completion_tokens` INCLUDES
    `reasoning_tokens`, so reasoning can never exceed output. A host reporting
    more reasoning than output has clamped completion_tokens to the cap while
    still counting what it really generated. Saying "N of this round's M output
    tokens were reasoning" unconditionally would, on such a host, print a
    sentence its own numbers contradict — 17,538 of 16,384 — exactly where the
    reader most needs to trust the diagnosis.

    Two things follow from the disagreement and both are said plainly: the cap
    was reached while the model was still reasoning, and the reported output is
    the ceiling rather than a count, so the round's cost is a floor.
    """
    if not r_tok:
        return []
    if not o_tok:
        lines = [f"{r_tok:,} reasoning tokens and no record written"]
    elif r_tok <= o_tok:
        lines = [f"{r_tok:,} of this round's {o_tok:,} output tokens were the model's "
                 f"hidden reasoning, and the cap was reached before any record was "
                 f"written"]
    else:
        lines = [f"the model generated {r_tok:,} reasoning tokens against a "
                 f"{max_tokens:,} output cap and wrote no record — the cap was reached "
                 f"while it was still reasoning",
                 f"{provider} reports {o_tok:,} output tokens for this round, which is "
                 f"the cap rather than a count; the two disagree, so treat this round's "
                 f"cost as a floor"]
    # Reaching the ceiling and running past it are the same situation for the
    # reader's next decision, and the first version of this only warned about the
    # second. claude-opus-5 stopped at exactly 16,384 of 16,384 and got no warning,
    # which is the case where the advice is most needed.
    if max_tokens and r_tok >= max_tokens * 0.98:
        lines.append(
            "reasoning ran to the ceiling rather than stopping below it. If an "
            "earlier run at a smaller cap also filled it, this model expands to "
            "whatever budget it is given and raising the cap again will cost more "
            "without changing the outcome — compare the reasoning counts before "
            "paying for a third attempt")
    return lines


def resolve_scope(args):
    """--scope -> a list of unit groups, one per call, or None for a single call.

    `each` is one call per unit; an explicit list is ONE call covering exactly
    those units, which is what the prompt's RUN SCOPE block already describes.
    The units come from prompt._split_units, so a sectioned guide splits by
    section and a flat one by code — the division each shape actually has, not
    one imposed on it.
    """
    if not args.scope:
        return None
    if args.prompt:
        sys.exit("--scope cannot be combined with --prompt.\n\n"
                 "A pinned prompt file carries its RUN SCOPE line already, and "
                 "nothing here rewrites it — so every scoped call would send "
                 "`units: all` and code the whole guide again, N times, at N "
                 "times the cost. Pin the prompt or split the run, not both.")
    units, noun = prompt_mod._split_units(vc.STUDY)
    names = [str(u) for u in units]
    if args.scope == "each":
        return [[n] for n in names]
    wanted = [s.strip() for s in args.scope.split(",") if s.strip()]
    unknown = [w for w in wanted if w not in names]
    if unknown:
        sys.exit(f"--scope: this guide has no {noun} "
                 f"{', '.join(unknown)}.\n\nIts {noun}s are: {', '.join(names)}")
    return [wanted]


def scope_unit_of(study=None):
    """code -> the --scope unit it belongs to, for this guide's shape.

    A scope group names UNITS, because resolve_scope builds it from
    prompt._split_units: section ids on a sectioned guide, code ids on a flat
    one. A record names a CODE, always — its subq is "1a", never "1". The first
    version of scope_filter compared the two directly, which only works where
    they are the same thing, so on every sectioned guide (example, bologna-ah, both
    ai-impactsk frames) each scoped call dropped every finding and note it
    returned as out of scope, and a --scope run wrote a coding holding nothing but
    the profile and the first call's `general` notes. No flat guide could show it,
    and the tests fed the filter unit ids as subqs, which no model does.

    The mapping is decided by asking _split_units which division it chose, not by
    repeating its rule here: if the rule for what a long interview is split by
    ever changes, the prompt's RUN SCOPE, resolve_scope and this filter must all
    move together, and a second copy of the rule is the one that would be missed.
    The section is looked up with section_of, never read off the code's spelling.

    A code the guide does not define maps to no unit, so no call claims it and it
    is dropped as out of scope — which is what a flat guide always did with it.
    Passing it through instead would let every call contribute it, and ids made
    from it would collide across calls exactly as the filter exists to prevent.
    """
    study = study or vc.STUDY
    guide = study.guide
    units, _ = prompt_mod._split_units(study)
    if [str(u) for u in units] == [str(s) for s in guide.sections]:
        return {str(c): str(guide.section_of(c)) for c in guide.codes}
    return {str(c): str(c) for c in guide.codes}


def scope_filter(records, group, first, have_profile, study=None):
    """What one scoped call is entitled to contribute to the merged coding.

    RUN SCOPE tells the model to emit records only for the units listed, and a
    model may simply not: deepseek-v4-flash coded most of the guide in most
    calls, so ten calls each restarted their numbering at -01 and a blind merge
    produced 233 findings under 54 ids — several of them six times over, carrying
    DIFFERENT quotes. A coding whose id does not identify a finding is not a
    coding, and nothing downstream could repair it.

    The contract is therefore enforced here instead of hoped for. A record
    belongs to the call that asked for its unit, so ids cannot collide: each unit
    is contributed by exactly one call. A record's unit is the one its code
    belongs to (scope_unit_of) — its section on a sectioned guide, the code itself
    on a flat one — because `group` holds units and subq holds a code. `general`
    is the reserved subq for a note tied to no unit, kept from the first call
    only, for the same reason. Anything unparseable is passed through untouched,
    for the normal parser to report.

    `study` defaults to the loaded study; the tests pass an invented one so both
    guide shapes are exercised whichever study the suite runs under.

    Returns (keep, dropped_out_of_scope, dropped_duplicate_profiles,
    profile_now_seen).
    """
    unit_of = scope_unit_of(study)
    wanted = {str(u) for u in group}
    keep, out_of_scope, dup_profiles = [], 0, 0
    seen_profile = have_profile
    for line in records:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            keep.append(line)
            continue
        rt = rec.get("record_type")
        if rt == "profile":
            if seen_profile:
                dup_profiles += 1
                continue
            seen_profile = True
        elif rt in ("finding", "note"):
            subq = str(rec.get("subq") or "")
            if subq == "general":
                if not first:
                    out_of_scope += 1
                    continue
            elif unit_of.get(subq) not in wanted:
                out_of_scope += 1
                continue
        keep.append(line)
    return keep, out_of_scope, dup_profiles, seen_profile


def code_one_scoped(path, interview_id, country, prompt, args, prov, info, groups,
                    trace=None):
    """Code one interview in several scoped calls and merge the records.

    One call holding the whole guide has to divide its attention across every
    code at once, and the observed result is output that barely moves with how
    much material an interview holds. A scoped call sees the same transcript
    with fewer codes in front of it.

    Costs N times the input tokens — the transcript is re-sent every call — which
    is why this is opt-in. Output tokens and findings are not multiplied; they are
    whatever the model returns.

    Finding ids cannot collide across groups because the code is part of the id.
    The profile record can: the prompt asks for it only in the run covering the
    first unit, and a model that emits it every time would write duplicates into
    a file that must contain exactly one. Extras are dropped here and counted.

    Each call goes through code_with_retry, so --retry-empty re-asks only the
    scope that came back empty, never the ones that already returned.

    Under --retry-empty each scope also keeps its unusable responses under a
    name of its own (<id>.raw.s2.txt, <id>.raw.s2.2.txt ...). Every scope has
    always written <id>.raw.txt, so an empty scope 2 overwrote the response of
    an empty scope 1 — and a retry exists to be asked BECAUSE a response came
    back unusable, so losing the one that prompted it defeats the record the
    retry promises. Without the flag the name is left as it always was.
    """
    lines, t_in, t_out, served, outcomes = [], None, None, set(), []
    seen_profile, extra_profiles = False, 0
    started = time.time()
    interrupted = False
    retrying = int(getattr(args, "retry_empty", 0) or 0) > 0
    for n, group in enumerate(groups, 1):
        label = ", ".join(group)
        print(f"    scope {n}/{len(groups)}: {label}")
        call_started = time.time()
        try:
            ls, ti, to, sv, oc = code_with_retry(path, interview_id, country, prompt,
                                                 args, prov, info, scope=group,
                                                 raw_tag=(f"s{n}" if retrying and len(groups) > 1
                                                          else ""),
                                                 label=f"scope {n}/{len(groups)} ({label})",
                                                 trace=trace)
        except KeyboardInterrupt:
            # Every completed call is paid for. Accumulating all ten and
            # returning only at the end meant Ctrl-C at scope 8 of 10 discarded
            # seven finished codings and wrote nothing — and a split run is
            # exactly the shape someone interrupts, because it is ten calls long
            # and silent between them. The caller writes a non-complete outcome
            # to <id>.jsonl.incomplete, which stays out of every *.jsonl glob and
            # does not count as done on a re-run.
            print(f"\n    ! interrupted during scope {n}/{len(groups)} ({label}). "
                  f"Keeping the {len(lines)} record(s) from the {n - 1} call(s) "
                  f"already finished.")
            interrupted = True
            outcomes.append((label, f"interrupted at scope {n} of {len(groups)}"))
            break
        if ti is not None:
            t_in = (t_in or 0) + ti
        if to is not None:
            t_out = (t_out or 0) + to
        served |= set(sv or ())
        outcomes.append((label, oc))
        keep, out_of_scope, dup_profiles, seen_profile = scope_filter(
            ls, group, first=(n == 1), have_profile=seen_profile)
        extra_profiles += dup_profiles
        lines.extend(keep)
        kept = len(keep)
        if out_of_scope:
            print(f"    ! {out_of_scope} record(s) outside this call's scope dropped "
                  f"— the model emitted findings for units it was not asked for")
        # Said after every call, because the only other output during a split run
        # is the round lines, and a caller with nine calls to go needs to know
        # whether to wait or stop.
        took = time.time() - call_started
        left = len(groups) - n
        eta = (f", ~{(time.time() - started) / n * left / 60:.0f} min left at this rate"
               if left else "")
        print(f"    scope {n}/{len(groups)} done in {took / 60:.1f} min"
              f" — kept {kept}, {len(lines)} record(s) so far{eta}")
    if extra_profiles:
        print(f"    ! {extra_profiles} repeated profile record(s) dropped — the prompt "
              f"asks for one, in the run covering the first unit")
    bad = [f"{u} ({o})" for u, o in outcomes if o != "complete"]
    outcome = "complete" if not bad else "scoped: " + "; ".join(bad)
    done = len([o for _, o in outcomes if not o.startswith("interrupted")])
    print(f"    {done} of {len(groups)} scoped call(s) returned, "
          f"{len(lines)} record(s) merged, {(time.time() - started) / 60:.1f} min total")
    if interrupted:
        print(f"    ! this coding is PARTIAL: {len(groups) - done} unit(s) were never "
              f"asked. It is written with an .incomplete extension, so stage 2 will "
              f"not pick it up and a re-run will not treat the interview as done.")
    return lines, t_in, t_out, served, outcome


# ------------------------------------------------------------------ windows

# The smallest --window accepted. Every call re-sends the whole coding prompt,
# which is itself tens of thousands of characters, so a window below this is a
# call that is almost all instructions — and a model asked to place a passage
# under a sub-question with an exchange or two of context around it. The floor
# is a guard against a typo (--window 800 for 8000), not a recommendation: the
# help text says how to choose a size.
MIN_WINDOW_CHARS = 2000
# The default: the configuration the Bologna screen chose and every benchmark
# corpus has been run with. --whole sends one call per transcript instead.
DEFAULT_WINDOW_CHARS = 8000


def resolve_window(args) -> Optional[int]:
    """--window / --whole -> characters per window, or None for one call per transcript.

    Windows of DEFAULT_WINDOW_CHARS unless --whole is given. A run with --scope
    or a pinned --prompt keeps one call per transcript, as before, because
    windows cannot be combined with either; only an EXPLICIT --window beside
    them is refused, before anything is written or sent, because each
    combination would run and produce a coding that looks normal.
    """
    chars = getattr(args, "window", None)
    if getattr(args, "whole", False):
        if chars is not None:
            sys.exit(f"--whole and --window {chars} contradict each other: --whole sends "
                     f"each transcript in one call, --window cuts it into several. "
                     f"Give one of them.")
        return None
    if chars is None:
        if getattr(args, "prompt", None) or getattr(args, "scope", None):
            return None
        return DEFAULT_WINDOW_CHARS
    if args.prompt:
        sys.exit("--window cannot be combined with --prompt.\n\n"
                 "A pinned prompt file is sent as it stands, and nothing here "
                 "rewrites it to say the transcript is an excerpt. Every window "
                 "would be coded as if it were the whole interview: the "
                 "completeness sweep would look for every question in a fraction "
                 "of the transcript, and every call would write its own profile "
                 "record. Pin the prompt or window the transcript, not both.")
    if getattr(args, "scope", None):
        sys.exit("--window cannot be combined with --scope.\n\n"
                 "Both split an interview into several calls — --scope by the "
                 "guide's units, --window by the transcript's turns — and together "
                 "they would send every unit group against every window, at "
                 "groups x windows calls, with neither split's merge rules written "
                 "for the other. Split by units or by turns, not both.")
    if chars < MIN_WINDOW_CHARS:
        sys.exit(f"--window {chars} is below the minimum of {MIN_WINDOW_CHARS:,} "
                 f"characters.\n\n"
                 f"Every call re-sends the whole coding prompt, so a window that "
                 f"small is a call made almost entirely of instructions, around an "
                 f"exchange or two of transcript. See --help for how to choose a "
                 f"size.")
    return chars


def split_windows(text: str, chars: int) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Cut a numbered transcript into excerpts of whole turns, about `chars` each.

    Why: a model writes roughly the same amount per call whatever it is given,
    so its coverage of the human-coded text falls as the transcript grows — on
    the Bologna benchmark from 88% on the shortest interviews to 45% on the
    longest third (Gemini; gemma and DeepSeek show the same gradient), with no
    sign that position in the transcript matters. Short interviews already
    behave like windows. Cutting a long one into windows makes the number of
    calls grow with its length instead of staying at one.

    The rules, each for a reason:

      * Whole turns only, carried verbatim with their continuation lines. A quote
        never crosses a turn boundary, so a turn is the smallest unit that can
        be cut without cutting a possible quote in two.
      * Everything before the first turn — the `# respondent:` header among it —
        goes into EVERY window. parse_turns takes the respondent's label from
        that header, and only from before the first turn; a window without it
        would fall back to guessing roles from the speaker labels, which is the
        guess stage 0 exists to settle once.
      * A window never ENDS on an interviewer turn: a trailing question moves to
        the next window, with the answer it introduces. Ending on it would show
        one call a question with no answer and the next an answer with no
        question. The transcript's own last turn is the exception, since nothing
        follows it to join — and interviewer turns at the very end join the
        window before them rather than make a window with nothing to code.
      * A turn longer than `chars` is never cut. It is a window of its own,
        joined only by the interviewer turn(s) leading into it.
      * Windows do not overlap and every turn is in exactly one of them, in
        order, so no passage is coded by two calls.

    Size is the window's whole text, header included. Roles come from
    vc.parse_turns(text), which honours the header, so this cuts where every
    later stage will read the roles to be.

    Returns [(window_text, first_turn_no, last_turn_no)]. A transcript that fits
    in one window — or has no turn markers to cut at — is ONE window whose text
    is the input byte for byte, and the caller then sends exactly the call it
    would have sent without --window.
    """
    head, chunks = [], []
    for line in text.splitlines(keepends=True):
        # Matched without its line ending, exactly as parse_turns sees the line,
        # so the n-th chunk here is the n-th Turn there.
        if vc.TURN_RE.match(line.splitlines()[0]):
            chunks.append(line)
        elif chunks:
            chunks[-1] += line
        else:
            head.append(line)
    turns = vc.parse_turns(text)
    if not chunks or len(turns) != len(chunks):
        return [(text, turns[0].number if turns else None,
                 turns[-1].number if turns else None)]
    header = "".join(head)

    groups, cur, size = [], [], len(header)
    for i, chunk in enumerate(chunks):
        if cur and size + len(chunk) > chars:
            keep = len(cur)
            while keep and turns[cur[keep - 1]].role == "researcher":
                keep -= 1
            # Nothing but interviewer turns so far: there is no respondent turn
            # to end on, so this window runs on until there is one.
            if keep:
                groups.append(cur[:keep])
                cur = cur[keep:]
                size = len(header) + sum(len(chunks[j]) for j in cur)
        cur.append(i)
        size += len(chunk)
    if cur:
        # The trailing turns of an interview are often the interviewer's alone —
        # thanks, a goodbye. As a window of their own they would be a paid call
        # holding nothing that may be quoted, since only respondent turns are
        # data. They join the window before them instead, which then ends on the
        # transcript's last turn: the one place a window may end on the
        # interviewer. Only the last window can lack a respondent turn, because
        # every other one was closed on one.
        if groups and not any(turns[j].role == "respondent" for j in cur):
            groups[-1] += cur
        else:
            groups.append(cur)
    return [(header + "".join(chunks[j] for j in g), turns[g[0]].number, turns[g[-1]].number)
            for g in groups]


def frame_windows(text: str, windows) -> List["prompt_mod.Window"]:
    """What the prompt says about each window, its turns as the transcript prints them."""
    printed = {}
    for line in text.splitlines():
        m = vc.TURN_RE.match(line)
        if m:
            printed.setdefault(int(m.group(1)), m.group(1))
    show = lambda n: printed.get(n, f"{n:03d}")
    first, last = windows[0][1], windows[-1][2]
    return [prompt_mod.Window(show(a), show(b), show(first), show(last), i, len(windows))
            for i, (_, a, b) in enumerate(windows, 1)]


# The value of `"finding_id"` in one record line — a JSON string, or the bare
# null or number a model may have written instead.
_FINDING_ID_VALUE = re.compile(r'("finding_id"\s*:\s*)("(?:[^"\\]|\\.)*"|null|-?\d+(?:\.\d+)?)')


def _with_finding_id(line: str, rec: dict, new_id: str) -> str:
    """`line` with its finding_id replaced and every other byte left as it was.

    Edited in place rather than re-serialised, so the quote reaches stage 2 as
    the model wrote it — the text that is verified against the transcript is
    never passed through a JSON round trip on the way. The result is checked by
    parsing it back; anything unexpected falls back to re-serialising the record.
    """
    want = {**rec, "finding_id": new_id}
    out, n = _FINDING_ID_VALUE.subn(
        lambda m: m.group(1) + json.dumps(new_id, ensure_ascii=False), line, count=1)
    if n:
        try:
            if json.loads(out) == want:
                return out
        except json.JSONDecodeError:
            pass
    return json.dumps(want, ensure_ascii=False)


def finding_code(rec: dict, interview_id: str) -> str:
    """The sub-question a finding is numbered and compared under; "" for none.

    Its `subq` when the field is there, whatever it says. Only when the field
    is ABSENT, the code the finding's own id names (vc.subq_named_by_id) — the
    reading stage 2 restores the field by, so the id stage 1 gives a finding
    and the code stage 2 puts back cannot disagree.
    """
    subq = (rec.get("subq") if "subq" in rec
            else vc.subq_named_by_id(rec.get("finding_id"), interview_id))
    return "" if subq in (None, "") else str(subq)


def merge_windows(batches: List[List[str]], interview_id: str) -> Tuple[List[str], int, int]:
    """One coding from the records of several windowed calls, in window order.

    `batches` holds each window's records, first window first. Every record type
    stays in window order — which, windows being consecutive, is transcript
    order — and the types are laid out as the prompt prescribes: profile, then
    findings, then notes. Concatenating the windows whole would put the first
    window's notes ahead of the second window's findings, and validate reports
    that order as a defect of the coding.

    The profile is kept only from the first window, the one the prompt asks for
    it: it is the call that saw the opening, where an interview says who is
    speaking. A profile from any other window was derived from an excerpt and
    is dropped and counted. Notes are all kept; each window's notes are about
    turns no other window saw.

    Every window numbers its findings from 01, so the merged file would repeat
    ids, and validate treats a repeated finding_id as an error. They are
    renumbered here, per sub-question in merged order, to
    <interview_id>-<subq>-NN. Only finding_id changes. The quotes pass through
    untouched and stage 2 verifies them against the WHOLE transcript, exactly
    as for an unwindowed coding.

    A finding that left its `subq` field out is numbered under the code its own
    finding_id names (finding_code): kept as it came, its window-local id
    repeats one from another window. The field itself stays absent — this is
    the model's file, and stage 2 restores the field from that id and reports
    it. A finding with no code at all keeps the id it came with: there is no
    correct id to give it, and validate reports it either way. The ids such
    findings keep are reserved, so no renumbered finding is given one of them.

    Returns (lines, dropped_profiles, renumbered).
    """
    profile, findings, notes, other = [], [], [], []
    dropped = 0
    for n, batch in enumerate(batches):
        for line in batch:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                other.append(line)            # for the normal parser to report
                continue
            rt = rec.get("record_type") if isinstance(rec, dict) else None
            if rt == "profile":
                if n == 0 and not profile:
                    profile.append(line)
                else:
                    dropped += 1
            elif rt == "finding":
                findings.append((line, rec))
            elif rt == "note":
                notes.append(line)
            else:
                other.append(line)
    kept = {str(rec.get("finding_id")) for _, rec in findings
            if not finding_code(rec, interview_id)}
    seq, renumbered, merged = {}, 0, []
    for line, rec in findings:
        subq = finding_code(rec, interview_id)
        if not subq:
            merged.append(line)
            continue
        n = seq.get(subq, 0) + 1
        while f"{interview_id}-{subq}-{n:02d}" in kept:
            n += 1
        seq[subq] = n
        new_id = f"{interview_id}-{subq}-{n:02d}"
        if rec.get("finding_id") != new_id:
            line = _with_finding_id(line, rec, new_id)
            renumbered += 1
        merged.append(line)
    return profile + merged + notes + other, dropped, renumbered


def code_one_windowed(path, interview_id, country, prompt, args, prov, info, chars,
                      trace=None):
    """Code one interview in windows of whole turns, one call per window, and merge.

    The windows come from split_windows; each call sees the prompt, with a note
    saying which turns it holds, and those turns only. Costs about one prompt's
    worth of input per extra window — the transcript itself is sent once in
    total, not once per call as under --scope.

    A transcript that fits in one window is sent as the ordinary single call:
    the same prompt, no note, the same user turn, byte for byte. Short
    interviews therefore code identically with and without --window, which is
    what lets one folder be compared against an unwindowed one at all.

    Interrupting keeps the windows already finished and returns a non-complete
    outcome, exactly as the scoped path does, so the caller parks the partial
    coding under .jsonl.incomplete. The outcome is "complete" only if every
    window's call completed.
    """
    transcript = read_transcript(path)
    windows = split_windows(transcript, chars)
    if trace is not None:
        trace["windows"] = len(windows)
    if len(windows) == 1:
        return code_with_retry(path, interview_id, country, prompt, args, prov, info,
                               trace=trace)
    frames = frame_windows(transcript, windows)
    k = len(windows)
    batches, t_in, t_out, served, outcomes, so_far = [], None, None, set(), [], 0
    started = time.time()
    interrupted = False
    for n, ((wtext, _, _), win) in enumerate(zip(windows, frames), 1):
        label = f"window {n}/{k}"
        span = f"turns [{win.first}]-[{win.last}]"
        print(f"    {label}: {span}, {len(wtext):,} chars")
        call_started = time.time()
        try:
            ls, ti, to, sv, oc = code_with_retry(path, interview_id, country, prompt,
                                                 args, prov, info, text=wtext,
                                                 window=win, raw_tag=f"w{n}",
                                                 label=label, trace=trace)
        except KeyboardInterrupt:
            # Same reasoning as code_one_scoped: every finished window is paid
            # for, and a windowed run is long and quiet between calls — exactly
            # the shape someone interrupts.
            print(f"\n    ! interrupted during {label} ({span}). Keeping the "
                  f"{so_far} record(s) from the {n - 1} window(s) already finished.")
            interrupted = True
            outcomes.append((label, f"interrupted at window {n} of {k}"))
            break
        if ti is not None:
            t_in = (t_in or 0) + ti
        if to is not None:
            t_out = (t_out or 0) + to
        served |= set(sv or ())
        outcomes.append((label, oc))
        batches.append(ls)
        so_far += len(ls)
        if not ls:
            # Not turned into a failure: an excerpt can genuinely hold nothing to
            # code — the closing pleasantries of an interview often make up the
            # last window. But a window's turns are seen by no other call, so an
            # empty one is said, never passed over.
            print(f"    ! {label} returned no records: {span} are coded by no call "
                  f"in this interview")
        took = time.time() - call_started
        left = k - n
        eta = (f", ~{(time.time() - started) / n * left / 60:.0f} min left at this rate"
               if left else "")
        print(f"    {label} done in {took / 60:.1f} min — {len(ls)} record(s), "
              f"{so_far} so far{eta}")
    lines, extra_profiles, renumbered = merge_windows(batches, interview_id)
    if extra_profiles:
        print(f"    ! {extra_profiles} profile record(s) from later windows dropped — the "
              f"prompt asks for one, in the window that begins at the first turn")
    if renumbered:
        print(f"    note: {renumbered} finding id(s) renumbered per sub-question across "
              f"the windows, each of which numbered from 01; quotes untouched")
    no_code = [r for r in _findings(lines) if "subq" not in r]
    if no_code:
        named = sum(1 for r in no_code if finding_code(r, interview_id))
        print(f"    note: {len(no_code)} finding(s) came back without a `subq` field."
              + (f" {named} carry the code in their finding_id and were numbered under "
                 f"it; stage 2 restores the field where the finding's unit agrees."
                 if named else "")
              + (f" {len(no_code) - named} carry no code and keep the ids they came "
                 f"with, for stage 2 to report." if len(no_code) - named else ""))
    bad = [f"{u} ({o})" for u, o in outcomes if o != "complete"]
    outcome = "complete" if not bad else "windowed: " + "; ".join(bad)
    done = len([o for _, o in outcomes if not o.startswith("interrupted")])
    print(f"    {done} of {k} windowed call(s) returned, "
          f"{len(lines)} record(s) merged, {(time.time() - started) / 60:.1f} min total")
    if interrupted:
        print(f"    ! this coding is PARTIAL: {k - done} window(s) were never coded. "
              f"It is written with an .incomplete extension, so stage 2 will not "
              f"pick it up and a re-run will not treat the interview as done.")
    return lines, t_in, t_out, served, outcome


# ------------------------------------------------------------------ retries

# A call that fails at the endpoint is asked once more, whatever --retry-empty
# says. A 504 from the host ("The operation was aborted", after five minutes)
# can take out the first window of the longest interview; if nothing re-asked
# it, the interview would be parked as incomplete and every later stage would
# report a corpus one interview short. The failure is the host's, not the
# model's answer, so the same request is sent again unchanged.
API_FAILURE_RETRIES = 1
API_RETRY_WAIT_S = 20
# A rate limit (HTTP 429) is the one 4xx that waiting mends. A shared pool on an
# aggregator can turn one window away five times over four minutes, then serve
# the next. The
# provider's own retries have already spent about that long, so this waits
# longer, and twice.
RATE_LIMIT_RETRIES = 2
RATE_LIMIT_WAIT_S = 300


def api_failure(outcome: str) -> bool:
    """Did this call fail at the endpoint, in a way asking again can mend?

    Two shapes: the provider raised after its own HTTP retries ("aborted after
    round N: ..."), or an aggregator answered 200 with an error body and no
    choices ("incomplete: finish=NO_CHOICE ..."). A 4xx in either — a wrong
    model id, credits run out, a request the endpoint refuses — fails the same
    way every time, so it is not retried; except a rate limit (429), which
    waiting mends (rate_limited).
    """
    detail = _failure_detail(outcome)
    if detail is None:
        return False
    return rate_limited(outcome) or not re.search(r"(HTTP\s*4\d\d\b|^\s*4\d\d\b)", detail)


def _failure_detail(outcome: str):
    if outcome.startswith("aborted after round"):
        return outcome.split(":", 1)[-1]
    if outcome.startswith("incomplete: finish=NO_CHOICE"):
        return outcome[len("incomplete: finish=NO_CHOICE"):]
    return None


def rate_limited(outcome: str) -> bool:
    """Did the endpoint turn the call away for its rate limit (HTTP 429)?"""
    detail = _failure_detail(outcome)
    return bool(detail) and bool(re.search(r"(HTTP\s*429\b|^\s*429\b)", detail))


def empty_call(lines, outcome, answers=("finding",)) -> bool:
    """Did one call come back with nothing worth keeping?

    EMPTY is no records at all, or no finding while the call did not complete.
    A complete call with a profile and no finding is an interview with nothing
    to code, which is an answer; an incomplete one is a call that failed before
    it reached the coding.

    `answers` are the record types that make a call worth keeping. A gap call
    passes ("finding", "gap_decision"): a dismissal is one of its two ordinary
    answers — code_one counts it so for the same reason — and a gap call cut
    off after five dismissals has answered five stretches. Retrying it as
    empty would throw those answers away for a fresh sample of the same
    question.
    """
    if not lines:
        return True
    if outcome == "complete":
        return False
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("record_type") in answers:
            return False
    return True


def raw_file_name(interview_id: str, attempt: int = 1, tag: str = "") -> str:
    """Where one call's unparsed response is kept: <id>.raw.txt, or a name of its own.

    The first attempt of an ordinary call keeps the name it always had. Every
    other attempt and every window gets a distinct one — <id>.raw.2.txt,
    <id>.raw.w3.txt, <id>.raw.w3.2.txt — because a retry that overwrote the
    response it replaced would destroy the only evidence of why it was needed.
    None of these match *.raw.txt, so recover_reasoning.py, which reads each
    <id>.raw.txt as a whole interview's answer, never mistakes a retry or one
    window for one.
    """
    extra = "".join(f".{p}" for p in (tag, str(attempt) if attempt > 1 else "") if p)
    return f"{interview_id}.raw{extra}.txt"


def code_with_retry(path, interview_id, country, prompt, args, prov, info=None,
                    scope=None, text=None, window=None, raw_tag="", label=None,
                    trace=None, followup=None):
    """ONE call — one conversation with its continuation rounds — re-asked while empty.

    Why: deepseek-v4-flash is the model closest to the human coder on the
    Bologna benchmark, and lost 6-7 of 19 interviews per run to calls that
    returned nothing usable: reasoning that ran to the output cap, the whole
    answer placed in the reasoning field (REASONING_ONLY), or finish=stop with
    no content. None of those is a coding result. Each is a sample that failed,
    and the next sample usually does not.

    With --retry-empty N an EMPTY call (see empty_call) is asked again as a
    fresh conversation, up to N more times. Where a seed is being sent, attempt
    k is sent seed + k - 1, so a retry is a genuinely new sample rather than the
    same request again. This sits at the level of one call, and the single-call,
    scoped and windowed paths all go through it, so a split run retries only the
    call that came back empty.

    Every attempt was paid for, so tokens and hosts are summed over all of
    them. Every unusable response is kept under its own name (raw_file_name).
    When more than one attempt was made they are all appended to
    trace["retries"], for the manifest row. Nothing is ever recovered from
    reasoning text: that is recover_reasoning.py's decision, and a
    researcher's, never this loop's.

    Separately from N, a call that came back empty because it failed at the
    endpoint (api_failure) is sent again once, unchanged — same request, same
    seed — after API_RETRY_WAIT_S seconds. That retry is not counted against N,
    and a call that returned answers before failing is never re-asked: its
    answers are kept and the coding is marked incomplete, as before.

    With N = 0 — the default — and no API failure, this is exactly one call to
    code_one, as before. `followup` is passed through unchanged, so a gap-round
    call (fill_gaps) is retried by the same rules as a coding call. Returns
    code_one's tuple, from the last attempt made.
    """
    retries = max(0, int(getattr(args, "retry_empty", 0) or 0))
    seed = getattr(args, "seed", None)
    answers = ("finding", "gap_decision") if followup else ("finding",)
    attempts, t_in, t_out, served = [], None, None, set()
    empty_used, api_used, attempt = 0, 0, 0
    while True:
        attempt += 1
        run_args = args
        if empty_used and seed is not None:
            run_args = copy.copy(args)
            run_args.seed = seed + empty_used
        ls, ti, to, sv, oc = code_one(path, interview_id, country, prompt, run_args,
                                      prov, info, scope=scope, text=text, window=window,
                                      raw_name=raw_file_name(interview_id, attempt, raw_tag),
                                      followup=followup, keep_raw_if_empty=retries > 0)
        if ti is not None:
            t_in = (t_in or 0) + ti
        if to is not None:
            t_out = (t_out or 0) + to
        served |= set(sv or ())
        entry = {"attempt": attempt, "outcome": oc, "records": len(ls),
                 "tokens": {"prompt": ti, "output": to}}
        if seed is not None:
            entry["seed"] = run_args.seed
        if label:
            entry["call"] = label
        attempts.append(entry)
        if not empty_call(ls, oc, answers):
            break
        who = f"{label}: " if label else ""
        limited = rate_limited(oc)
        allowed = RATE_LIMIT_RETRIES if limited else API_FAILURE_RETRIES
        if api_failure(oc) and api_used < allowed:
            api_used += 1
            wait = RATE_LIMIT_WAIT_S if limited else API_RETRY_WAIT_S
            entry["retried_because"] = "rate_limit" if limited else "api_failure"
            print(f"    ! {who}the call failed at the endpoint ({oc[:120]}) — "
                  f"this is the host, not the model's answer. Sending the same "
                  f"request again in {wait}s"
                  + (f" (rate limit: try {api_used} of {allowed})." if limited else "."))
            time.sleep(wait)
            continue
        if empty_used >= retries:
            if api_failure(oc):
                print(f"    ! {who}the endpoint failed again. This part of the interview "
                      f"is not coded; re-run this interview later with --only.")
            break
        empty_used += 1
        entry["retried_because"] = "empty"
        print(f"    ! {who}attempt {attempt} came back empty "
              f"({oc}; {len(ls)} record(s)) — asking again as a fresh call, retry "
              f"{empty_used} of {retries}"
              + (f", seed {seed + empty_used}" if seed is not None else ""))
    if trace is not None and len(attempts) > 1:
        trace.setdefault("retries", []).extend(attempts)
    return ls, t_in, t_out, served, oc


def first_turn(filled: str, transcript: str) -> str:
    """The first user turn of a coding call: the filled prompt, then the transcript."""
    return f"{filled}\n\n--- TRANSCRIPT ---\n\n{transcript}"


def last_answer_id(lines) -> Optional[str]:
    """The id of the last finding or gap decision, for a gap call's continuation.

    A gap call answers in two kinds of record, and resuming "after the last
    finding" when the last thing written was a decision would invite the model
    to answer every stretch after that finding a second time.
    """
    for line in reversed(lines):
        rec = json.loads(line)
        if rec.get("record_type") == "finding" and rec.get("finding_id"):
            return rec["finding_id"]
        if rec.get("record_type") == "gap_decision" and rec.get("gap_id"):
            return f"the gap_decision for {rec['gap_id']}"
    return None


def code_one(path, interview_id, country, prompt, args, prov, info=None,
             scope=None, text=None, window=None, raw_name=None, followup=None,
             keep_raw_if_empty=False):
    """Code one interview in one conversation, continued until it finishes.

    `text` is sent in place of the transcript file, and `window` tells the
    prompt that text is an excerpt; both come from code_one_windowed, and with
    neither this is the ordinary whole-transcript call. `raw_name` is where an
    unusable response is kept (default <id>.raw.txt). Callers go through
    code_with_retry. Returns (lines, tok_in, tok_out, served_by, outcome).

    `followup` is for the gap round only: (role, text) messages that follow the
    first user turn — the model's own coding, then the gap message. The first
    turn is built exactly as for the call that did the coding, so the model is
    asked about its gaps in the conversation it coded in. Two messages of one
    role in a row are joined by a blank line, because not every endpoint
    accepts them apart; that happens only when there is no coding to show. The
    lines returned are the new records only. With no `followup` — the default
    — nothing here differs from an ordinary call.

    `keep_raw_if_empty` is set by code_with_retry under --retry-empty. An
    ordinary call keeps its raw response only when it parsed to no record at
    all, because otherwise the records are written and are the evidence. A call
    that is about to be DISCARDED as empty (see empty_call) — a profile, then
    reasoning that ran to the cap — is written nowhere, so with this set every
    round of such a call is kept under raw_name, like one that returned nothing.
    """
    transcript = read_transcript(path) if text is None else text
    filled = build_prompt(prompt, args, interview_id, country, scope, window)
    user_turn = first_turn(filled, transcript)
    check_fits(info or {}, user_turn, args, prov, path)

    contents = [{"role": "user", "parts": [{"text": user_turn}]}]
    for role, said in followup or ():
        if contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n\n" + said
        else:
            contents.append({"role": role, "parts": [{"text": said}]})
    # None, not 0: a provider that reports no counts must not produce a run that
    # looks free. The totals stay None until something is actually reported.
    lines, tok_in, tok_out, served = [], None, None, set()
    unusable = []          # (round, text, response) for rounds that parsed to nothing
    every = []             # (round, text, response) for every round, for keep_raw_if_empty
    tally = {"dropped": 0}  # lines that looked like records and did not parse

    outcome = "complete"
    for round_no in range(args.max_continuations):
        # Every round re-sends the whole conversation: prompt, transcript, and all
        # output so far. Round 1 fitting says nothing about round 5, so the fit is
        # re-checked each time rather than once at the start. A gap call's first
        # round already carries a coding and a gap message, so it is checked whole.
        if round_no or followup:
            check_fits(info or {}, "".join(c["parts"][0]["text"] for c in contents),
                       args, prov, path, round_no + 1)
        try:
            resp = call(prov, contents, args.max_tokens, args.thinking_budget,
                        args.seed, args.top_p, args.temperature,
                        getattr(args, "thinking_level", None))
        except pv.ProviderError as e:
            # Not sys.exit: unwinding here would throw away every record the
            # earlier rounds already paid for and returned.
            print(f"    ! {e}")
            print(f"    ! keeping the {len(lines)} record(s) already returned")
            outcome = f"aborted after round {round_no}: {str(e).splitlines()[0][:140]}"
            break
        text, finish, shown, p_tok, o_tok = extract(resp)
        if p_tok is not None:
            tok_in = (tok_in or 0) + p_tok
        if o_tok is not None:
            tok_out = (tok_out or 0) + o_tok
        if resp.served_by:
            served.add(resp.served_by)
        build = served_build(resp)
        if build:
            SERVED_BUILDS.add(build)

        # Some endpoints send no finish_reason at all. The provider reports that
        # as "unknown" rather than inventing "stop", because reading an absent
        # field as a completed answer is the one failure nothing downstream can
        # see: continuation never fires, the file is written as complete, and the
        # interview's tail is simply gone. Decided here, where the output cap is
        # known — the token count is better evidence than a field nobody sent.
        if finish == "unknown":
            if o_tok is not None and o_tok >= args.max_tokens * 0.98:
                finish = "length"
                shown = shown or f"no finish_reason, output hit the {args.max_tokens} cap"
            elif o_tok is not None:
                print(f"    ! no finish reason reported; output was {o_tok:,} of "
                      f"{args.max_tokens:,} tokens, so this round is taken as complete")
                finish = "stop"
            else:
                print(f"    ! no finish reason AND no token count reported by "
                      f"{prov.name}. Whether this answer is complete cannot be "
                      f"established; treating it as complete. Check the record count "
                      f"against the guide before using this coding.")
                finish = "stop"

        new = clean_lines(text, tally)
        every.append((round_no + 1, text, resp))
        if not new:
            unusable.append((round_no + 1, text, resp))
        lines += new
        print(f"    round {round_no + 1}: {len(new)} records, finish={shown or 'OK'}"
              + (f", served by {resp.served_by}" if resp.served_by else ""))

        if finish == "stop":
            break
        if finish != "length":
            print(f"    ! stopped with finishReason={shown} — keeping what arrived")
            if finish == "error":
                print("    ! this is an API failure, not a coding result. The "
                      "endpoint returned 200 with an error body.")
            elif shown == "REASONING_ONLY":
                print("    ! the model put its whole answer in the reasoning field "
                      "and returned no content")
            outcome = f"incomplete: finish={shown or finish}"
            break
        if not new:
            r_tok = getattr(getattr(resp, "usage", None), "reasoning", None)
            for line in describe_capped_reasoning(r_tok, o_tok, args.max_tokens,
                                                  prov.name):
                print(f"    ! {line}")
            if prov.name == "gemini":
                print("    ! truncated with nothing usable — raise --max-tokens, lower "
                      "--thinking-level, or split by unit")
            else:
                print("    ! truncated with nothing usable — raise max_tokens in the "
                      "profile (up to the host's limit), or lower the model's reasoning "
                      "with \"extra_body\": {\"reasoning\": {\"effort\": \"low\"}} — "
                      "which changes the model under test, so record it")
            outcome = "incomplete: truncated with nothing usable"
            break
        resume_from = last_answer_id(lines) if followup else last_finding_id(lines)
        where = (f"the record after {resume_from}" if resume_from
                 else "the record after the last one you emitted")
        contents += [
            {"role": "model", "parts": [{"text": "\n".join(new)}]},
            {"role": "user", "parts": [{"text":
                f"continue: resume at {where}, emit nothing else, "
                f"no preamble, no repetition of records already produced"}]},
        ]
    else:
        print(f"    ! hit the continuation limit ({args.max_continuations}) — output may "
              f"still be incomplete; raise --max-continuations")
        outcome = f"incomplete: hit the continuation limit ({args.max_continuations})"

    # A finished answer whose findings were all lost to unparseable lines is not a
    # coding with nothing to report. Written as complete, it would be skipped by
    # every later run and enter the comparison as an interview the model had coded.
    # A gap call may answer with dismissals alone, and those count as answers.
    answers = ("finding", "gap_decision") if followup else ("finding",)
    n_find = sum(1 for l in lines if json.loads(l).get("record_type") in answers)
    if outcome == "complete" and lines and n_find == 0 and tally["dropped"]:
        outcome = (f"incomplete: {tally['dropped']} unparseable line(s) dropped and "
                   f"no finding survived")
        print(f"    ! {outcome}")
    keep = (unusable if not lines and unusable else
            every if keep_raw_if_empty and every and empty_call(lines, outcome, answers)
            else None)
    if keep:
        out_dir = getattr(args, "out", None)
        describe_unusable(keep, Path(out_dir) / (raw_name or f"{interview_id}.raw.txt")
                          if out_dir else None, args)
    return lines, tok_in, tok_out, served, outcome


# ---------------------------------------------------------------- gap round
#
# Why a second look at all: nothing in a coding run ever asks the model to look
# again — 37 of 38 Gemini codings of the Bologna benchmark finished in a single
# round — and the respondent speech a model leaves uncoded is mostly speech the
# human coder did code (81.5% of it on that benchmark). So after a coding
# completes, the stretches of respondent speech no quote lies in are listed back
# to the model, in the conversation it coded in, and it answers each one.
#
# Why dismissal is half the design: a model handed a passage tends to code it,
# and coding everything drives chance-corrected agreement below zero, because a
# human coder leaves text uncoded on purpose. So "not substantive" is an
# ordinary, one-line answer, and the round is judged on whether its dismissals
# are SELECTIVE — measured later against a reference — never on the coverage it
# adds. Everything here records the two answers side by side for that reason.
#
# Model proposes, code verifies, as everywhere else: a new finding's quote is
# located read-only with vc.locate_quote to see which stretch it answers, and
# stage 2 verifies it against the whole transcript exactly like a first-round
# one. Nothing here rewrites a quote.

# The shortest stretch listed, in tokens like every other size the operator
# gives, converted with the study's own chars_per_token (CHARS_PER_TOKEN).
# Below it a stretch is a clause between two quotes, not a passage anyone would
# code on its own.
DEFAULT_GAP_MIN_TOKENS = 40

# How a stretch is shown: its first and last few words, or the whole of it when
# it is short. Words are runs of non-space characters, so the anchors are the
# transcript's own words in whatever script it is written in; a script written
# without spaces between words has its anchors cut by length instead.
GAP_ANCHOR_WORDS = 8
GAP_VERBATIM_WORDS = 16
GAP_ANCHOR_MAX_CHARS = 80

# A new finding is taken for an existing one — the same claim, emitted again —
# when both carry one sub-question and their spans overlap by at least this
# share of the shorter. The prompt's own overlap rule forbids exactly that pair.
GAP_DUPLICATE_SHARE = 0.5


class Gap(NamedTuple):
    """One stretch of respondent speech no quote lies in. Offsets, never text.

    `start`/`end` are half-open offsets into the turn's own text as
    vc.parse_turns reads it — the frame QuoteHit and uncovered_stretches use —
    so the stretch can be recovered from the transcript and from nothing else.
    """
    gap_id: str
    turn: int
    start: int
    end: int

    @property
    def chars(self) -> int:
        return self.end - self.start


class GapCall(NamedTuple):
    """One gap-round call: which excerpt it re-sends, and what it asks about.

    `text`/`window` are None for a call over the whole transcript, exactly as
    for code_one. `prior` is the coding of that excerpt, shown as the model's
    own answer; `suffix` names the window in raw-file names ("" or ".w2").
    """
    label: str
    text: Optional[str]
    window: Optional["prompt_mod.Window"]
    suffix: str
    gaps: List[Gap]
    prior: List[str]


def gap_min_chars(min_tokens: int) -> int:
    """--gap-min-tokens in characters, at the study's chars_per_token."""
    return max(1, int(round(min_tokens * CHARS_PER_TOKEN)))


def _parsed(lines) -> List[Tuple[str, Optional[dict]]]:
    """(line, record) per line; the record is None for a line that is no JSON object."""
    out = []
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            rec = None
        out.append((line, rec if isinstance(rec, dict) else None))
    return out


def _findings(lines) -> List[dict]:
    return [r for _, r in _parsed(lines) if r and r.get("record_type") == "finding"]


def find_gaps(turns, findings, min_chars) -> Tuple[List[Gap], dict]:
    """The stretches to list, numbered G01, G02... in transcript order, and the coverage.

    Both come from the shared helpers — respondent_coverage for the union of
    every quote's span, uncovered_stretches for what lies outside it — so the
    gap round, validate's coverage line and compare's figure all read one
    definition of "uncovered".
    """
    cov = vc.respondent_coverage(findings, turns)
    stretches = vc.uncovered_stretches(turns, cov["spans"], min_chars)
    return ([Gap(f"G{i:02d}", t, a, b) for i, (t, a, b) in enumerate(stretches, 1)], cov)


def printed_turns(text: str) -> Dict[int, str]:
    """Each turn's number as the transcript prints it: 17 -> "017"."""
    printed: Dict[int, str] = {}
    for line in text.splitlines():
        m = vc.TURN_RE.match(line)
        if m:
            printed.setdefault(int(m.group(1)), m.group(1))
    return printed


def _flat(s: str) -> str:
    """Whitespace runs as single spaces, so a stretch spanning a line break
    stays on its one line of the listing."""
    return " ".join(s.split())


def _clip(s: str, from_end: bool = False) -> str:
    """At most GAP_ANCHOR_MAX_CHARS, cut at a word boundary where there is one."""
    if len(s) <= GAP_ANCHOR_MAX_CHARS:
        return s
    if from_end:
        cut = s[-GAP_ANCHOR_MAX_CHARS:]
        m = re.search(r"\s", cut)
        return cut[m.end():] if m and m.end() < len(cut) // 2 else cut
    cut = s[:GAP_ANCHOR_MAX_CHARS]
    spaces = [m.start() for m in re.finditer(r"\s", cut)]
    return cut[:spaces[-1]] if spaces and spaces[-1] > len(cut) // 2 else cut


def gap_line(gap: Gap, turn_text: str, printed: Optional[Dict[int, str]] = None) -> str:
    """One stretch as the gap message lists it.

    'G03 — turn [017], from «first words» to «last words» (about N characters)',
    or 'G03 — turn [017], «the whole stretch»' when it is sixteen words or
    fewer. The words are cut from the turn at the gap's own offsets, so they
    are the transcript's, in its own script. The turn number is the one printed
    in front of the turn, which is the one the model writes into quote_loc.
    """
    stretch = turn_text[gap.start:gap.end]
    words = list(re.finditer(r"\S+", stretch))
    shown = (printed or {}).get(gap.turn, f"{gap.turn:03d}")
    where = f"{gap.gap_id} — turn [{shown}]"
    if len(words) <= GAP_VERBATIM_WORDS and len(stretch) <= 2 * GAP_ANCHOR_MAX_CHARS:
        return f"{where}, «{_flat(stretch)}»"
    if len(words) > GAP_VERBATIM_WORDS:
        head = stretch[:words[GAP_ANCHOR_WORDS - 1].end()]
        tail = stretch[words[-GAP_ANCHOR_WORDS].start():]
    else:
        # Few "words" but many characters: a script written without spaces.
        head, tail = stretch, stretch
    return (f"{where}, from «{_flat(_clip(head))}» to «{_flat(_clip(tail, True))}» "
            f"(about {gap.chars:,} characters)")


def _turn_of(rec: dict, turns) -> Optional[int]:
    """The turn a record's quote lies in, else the one its quote_loc names."""
    quote = str(rec.get("quote") or "")
    if quote.strip():
        hit = vc.locate_quote(quote, turns)
        if hit is not None:
            return hit.turn
    m = re.search(r"\d+", str(rec.get("quote_loc") or ""))
    return int(m.group()) if m else None


def place_records(lines, turns, windows) -> List[List[str]]:
    """Which window's call each record of a merged, windowed coding belongs to.

    A windowed coding is stored merged, and the gap call for one window shows
    the model that window's records as its own answer. The profile belongs to
    the first window, the only one asked for it. A finding or note goes to the
    window holding the turn its quote lies in, or failing that the turn its
    quote_loc names. A record that can be placed nowhere is shown to no gap
    call: it stays in the coding untouched, and a gap call needs only the
    records that bear on its own turns.
    """
    placed: List[List[str]] = [[] for _ in windows]
    for line, rec in _parsed(lines):
        if rec is None:
            continue
        if rec.get("record_type") == "profile":
            placed[0].append(line)
            continue
        turn = _turn_of(rec, turns)
        for i, (_, a, b) in enumerate(windows):
            if turn is not None and a is not None and a <= turn <= b:
                placed[i].append(line)
                break
    return placed


def plan_gap_calls(transcript: str, turns, lines, gaps, window_chars=None) -> List[GapCall]:
    """One gap call per excerpt that holds a gap, shaped like the call that coded it.

    Unwindowed — or windowed, but short enough to be one window — it is one
    call over the whole transcript, and the model's answer shown is the whole
    coding. Windowed, the gaps are grouped by the window whose turns contain
    them, and each group's call re-sends that window's prompt and excerpt.

    Built from the merged coding in both cases, never from what each call
    returned on the wire, so a gap round run straight after coding and one run
    later with --fill-gaps-only over the same folder send the same messages.
    It also means the finding ids the model sees are the ids in the file.
    """
    windows = split_windows(transcript, window_chars) if window_chars else []
    if len(windows) <= 1:
        return [GapCall("gap round", None, None, "", list(gaps), list(lines))] if gaps else []
    frames = frame_windows(transcript, windows)
    placed = place_records(lines, turns, windows)
    k, calls = len(windows), []
    for i, ((wtext, a, b), win) in enumerate(zip(windows, frames)):
        mine = [g for g in gaps if a <= g.turn <= b]
        if mine:
            calls.append(GapCall(f"gap round, window {i + 1}/{k}", wtext, win,
                                 f".w{i + 1}", mine, placed[i]))
    return calls


def gap_followup(prior: List[str], message: str) -> List[Tuple[str, str]]:
    """What follows the first turn in a gap call: the model's coding, then the gaps.

    With no coding to show, the model turn is left out rather than sent empty,
    and code_one joins the gap message onto the first turn instead.
    """
    return ([("model", "\n".join(prior))] if prior else []) + [("user", message)]


def _span(rec: dict, turns) -> Optional[Tuple[int, int, int]]:
    """(turn, start, end) where a finding's quote lies, read-only, or None."""
    quote = str(rec.get("quote") or "")
    hit = vc.locate_quote(quote, turns) if quote.strip() and turns else None
    if hit is None or hit.start is None or hit.end is None:
        return None
    return (hit.turn, hit.start, hit.end)


def _quote_key(rec: dict) -> str:
    """A finding's quote with its whitespace runs made single: what "the same
    words" means when a quote cannot be located, and there is no span to
    compare it by."""
    return " ".join(str(rec.get("quote") or "").split())


def _same_claim(a, b) -> bool:
    """Do two spans overlap by at least GAP_DUPLICATE_SHARE of the shorter?"""
    if a is None or b is None or a[0] != b[0]:
        return False
    common = min(a[2], b[2]) - max(a[1], b[1])
    shorter = max(1, min(a[2] - a[1], b[2] - b[1]))
    return common > 0 and common >= GAP_DUPLICATE_SHARE * shorter


def classify_gap_response(lines, gaps, turns, existing, interview_id=None) -> dict:
    """Sort a gap call's records into what joins the coding and what is counted.

    `gaps` are the stretches this call was asked about; `existing` is
    [(subq, span, quote key)] for every finding already in the coding — the
    first round's, and those an earlier gap answer added. A finding's subq is its
    finding_code, so one that left the field out is compared under the code its
    id names, given `interview_id`. Pure: nothing is written or sent.

      gap_decision  taken out, never written to the coding. A dismissal only if
                    it names a listed stretch and says "not_substantive";
                    anything else is counted as stray and ignored.
      profile       dropped and counted: the coding already has its profile.
      note          kept.
      finding       its quote is located read-only. If the same sub-question
                    already has a finding whose span overlaps it by half the
                    shorter span or more, it is the same claim again: dropped and
                    counted. So is one whose quote is word for word an existing
                    one's under the same sub-question — the only test left for a
                    quote located nowhere, which has no span to overlap, and was
                    otherwise added a second time whenever the model repeated it.
                    Otherwise it is kept, and attributed to every listed
                    stretch it overlaps in the same turn — or, overlapping none,
                    or not found at all, counted as outside_gap. Stage 2 verifies
                    it either way.
      other         passed through, for the normal parser to report.

    A stretch with a kept finding is CODED even if a decision also names it:
    the finding is evidence and the decision is not.
    """
    listed = {g.gap_id for g in gaps}
    seen = list(existing)
    out = {"findings": [], "notes": [], "other": [], "decisions": {}, "coded": {},
           "profiles_dropped": 0, "duplicates_dropped": 0, "outside_gap": 0,
           "stray_decisions": 0}
    for line, rec in _parsed(lines):
        rt = rec.get("record_type") if rec else None
        if rt == "gap_decision":
            gid = str(rec.get("gap_id") or "")
            if gid in listed and rec.get("decision") == "not_substantive":
                out["decisions"][gid] = "not_substantive"
            else:
                out["stray_decisions"] += 1
            continue
        if rt == "profile":
            out["profiles_dropped"] += 1
        elif rt == "note":
            out["notes"].append(line)
        elif rt == "finding":
            subq = finding_code(rec, interview_id)
            span = _span(rec, turns)
            words = _quote_key(rec)
            if subq and any(sq == subq and (_same_claim(span, s) or (words and words == w))
                            for sq, s, w in seen):
                out["duplicates_dropped"] += 1
                continue
            seen.append((subq, span, words))
            hit = [g.gap_id for g in gaps if span is not None and g.turn == span[0]
                   and min(g.end, span[2]) > max(g.start, span[1])]
            for gid in hit:
                out["coded"][gid] = out["coded"].get(gid, 0) + 1
            if not hit:
                out["outside_gap"] += 1
            out["findings"].append((line, rec, span))
        else:
            out["other"].append(line)
    return out


def continue_ids(new, existing: List[dict], interview_id: str) -> List[str]:
    """New findings' lines, numbered on from each sub-question's highest existing id.

    <interview_id>-<subq>-NN with NN one above the largest number any existing
    finding of that sub-question ends in, so no first-round id ever changes and
    no new one repeats one. Only finding_id is edited, in place, exactly as
    merge_windows does it — including its rule for a finding that left `subq`
    out, which counts under the code its own id names (finding_code). A finding
    with no code at all keeps the id it came with: there is no correct id to
    give it, and validate reports it either way; the id it keeps is reserved.
    """
    taken = {str(r.get("finding_id")) for r in existing}
    taken |= {str(rec.get("finding_id")) for _, rec in new
              if not finding_code(rec, interview_id)}
    top: Dict[str, int] = {}
    for r in existing:
        subq = finding_code(r, interview_id)
        m = re.search(r"(\d+)\s*$", str(r.get("finding_id") or ""))
        if subq and m:
            top[subq] = max(top.get(subq, 0), int(m.group(1)))
    out = []
    for line, rec in new:
        subq = finding_code(rec, interview_id)
        if not subq:
            out.append(line)
            continue
        n = top.get(str(subq), 0) + 1
        while f"{interview_id}-{subq}-{n:02d}" in taken:
            n += 1
        new_id = f"{interview_id}-{subq}-{n:02d}"
        top[str(subq)] = n
        taken.add(new_id)
        out.append(line if rec.get("finding_id") == new_id
                   else _with_finding_id(line, rec, new_id))
    return out


def merge_gap_records(lines, findings, notes, other=()) -> List[str]:
    """The first round's lines, untouched and in place, with the gap round's added.

    New findings go after the last existing finding and new notes after the
    last existing note, so a coding laid out as profile, findings, notes stays
    laid out that way.
    """
    def last(out, kind):
        kinds = [r.get("record_type") if r else None for _, r in _parsed(out)]
        return max((i for i, k in enumerate(kinds) if k == kind), default=None)

    out = list(lines)
    at = last(out, "finding")
    if at is None:
        at = last(out, "profile")
    at = -1 if at is None else at
    out[at + 1:at + 1] = list(findings)
    at = last(out, "note")
    at = len(out) - 1 if at is None else at
    out[at + 1:at + 1] = list(notes)
    return out + list(other)


def _share(d: Optional[float]) -> Optional[float]:
    return None if d is None else round(d, 4)


def _pct(d: Optional[float]) -> str:
    return "n/a" if d is None else f"{d:.0%}"


def run_gap_round(path, interview_id, country, prompt, args, prov, info, lines,
                  window_chars, min_chars, trace=None):
    """Ask the model about the respondent speech its finished coding left out.

    Each gap call is [the same first turn the coding call was sent] [that call's
    records, as the model's answer] [the gap message], continued like any call
    and retried by code_with_retry under --retry-empty. A stretch that comes
    back with neither a finding in it nor a decision is asked about ONCE more,
    in the same conversation, listing only those; what is still unanswered
    after that is counted and left.

    Returns (lines, tok_in, tok_out, served, report). `lines` is the coding with
    the new records merged in; `report` is {"gaps": rows, "summary": {...},
    "interrupted": bool}, and holds offsets and counts only — never transcript
    text, so it can sit in the manifest and the sidecar.

    Interrupting keeps the first round and the gap calls already answered, and
    reports the round as interrupted, so the caller parks the coding under
    .jsonl.incomplete exactly as for an interrupted windowed coding. A gap call
    too long for the model's context is not sent, and its stretches count as
    unanswered: the finished coding is worth more than the round.
    """
    transcript = read_transcript(path)
    turns = vc.parse_turns(transcript)
    first = _findings(lines)
    gaps, cov = find_gaps(turns, first, min_chars)
    summary = {"listed": len(gaps), "coded": 0, "dismissed": 0, "unanswered": 0,
               "findings_added": 0, "outside_gap": 0, "duplicates_dropped": 0,
               "profiles_dropped": 0, "density_before": _share(cov["density"]),
               "density_after": _share(cov["density"]), "min_chars": min_chars,
               "outcome": "complete"}
    report = {"gaps": [], "summary": summary, "interrupted": False}
    if not gaps:
        print(f"    gap round: no stretch of {min_chars:,}+ characters of respondent "
              f"speech lies outside every quote — nothing to ask; coverage "
              f"{_pct(cov['density'])}")
        return lines, None, None, set(), report

    calls = plan_gap_calls(transcript, turns, lines, gaps, window_chars)
    printed = printed_turns(transcript)
    text_of = {t.number: t.text for t in turns}
    listing = lambda gs: [gap_line(g, text_of[g.turn], printed) for g in gs]
    existing = [(finding_code(r, interview_id), _span(r, turns), _quote_key(r))
                for r in first]
    coded, decided, stray = {}, {}, 0
    added, notes, other = [], [], []
    t_in = t_out = None
    served, outcomes = set(), []

    def take(resp, call_gaps):
        nonlocal stray
        c = classify_gap_response(resp, call_gaps, turns, existing, interview_id)
        for gid, n in c["coded"].items():
            coded[gid] = coded.get(gid, 0) + n
        for gid, d in c["decisions"].items():
            decided.setdefault(gid, d)
        existing.extend((finding_code(r, interview_id), sp, _quote_key(r))
                        for _, r, sp in c["findings"])
        added.extend(c["findings"])
        notes.extend(c["notes"])
        other.extend(c["other"])
        stray += c["stray_decisions"]
        for k in ("profiles_dropped", "duplicates_dropped", "outside_gap"):
            summary[k] += c[k]

    def ask(gc, followup, again=False):
        nonlocal t_in, t_out
        tag = ("gaps-again" if again else "gaps") + gc.suffix
        label = gc.label + (", asked again" if again else "")
        ls, ti, to, sv, oc = code_with_retry(path, interview_id, country, prompt, args,
                                             prov, info, text=gc.text, window=gc.window,
                                             raw_tag=tag, label=label, trace=trace,
                                             followup=followup)
        if ti is not None:
            t_in = (t_in or 0) + ti
        if to is not None:
            t_out = (t_out or 0) + to
        served.update(sv or ())
        outcomes.append((label, oc))
        take(ls, gc.gaps)
        return ls

    for n, gc in enumerate(calls, 1):
        print(f"    {gc.label}: {len(gc.gaps)} stretch(es) listed "
              f"({gc.gaps[0].gap_id}–{gc.gaps[-1].gap_id})")
        try:
            followup = gap_followup(gc.prior, prompt_mod.gaps_message(listing(gc.gaps)))
            answer = ask(gc, followup)
            left = [g for g in gc.gaps if not coded.get(g.gap_id) and g.gap_id not in decided]
            if left:
                print(f"    ! {len(left)} of {len(gc.gaps)} stretch(es) came back with "
                      f"neither a finding nor a decision — asking once more, listing "
                      f"only those")
                if answer:
                    again = followup + [("model", "\n".join(answer)),
                                        ("user", prompt_mod.gaps_message(listing(left),
                                                                         reask=True))]
                else:
                    # Nothing came back to follow up on, so the question is put
                    # again as it was first asked, about what is still open.
                    again = gap_followup(gc.prior, prompt_mod.gaps_message(listing(left)))
                ask(gc, again, again=True)
        except KeyboardInterrupt:
            # Same reasoning as the windowed and scoped paths: every call that
            # finished is paid for, and the first round is a finished coding.
            print(f"\n    ! interrupted during {gc.label}. Keeping the first round and "
                  f"the {len(added)} finding(s) the gap round had already added.")
            report["interrupted"] = True
            summary["outcome"] = f"interrupted at gap call {n} of {len(calls)}"
            break
        except SystemExit as e:
            # check_fits exits, which is right before a coding starts and wrong
            # here: exiting would throw away the finished coding with the round.
            print(f"    ! {gc.label} was not sent: {(str(e).splitlines() or [''])[0]} Its "
                  f"{len(gc.gaps)} stretch(es) stay unanswered; the coding is kept "
                  f"as it was.")
            outcomes.append((gc.label, "not sent: does not fit the model's context"))

    merged = merge_gap_records(lines, continue_ids([(l, r) for l, r, _ in added],
                                                   first, interview_id), notes, other)
    after = vc.respondent_coverage(_findings(merged), turns)
    for g in gaps:
        answer = ("coded" if coded.get(g.gap_id) else
                  "dismissed" if g.gap_id in decided else "unanswered")
        summary[answer] += 1
        report["gaps"].append({"gap_id": g.gap_id, "turn": g.turn, "start": g.start,
                               "end": g.end, "chars": g.chars, "answer": answer,
                               "findings_added": coded.get(g.gap_id, 0)})
    summary["findings_added"] = len(added)
    summary["density_after"] = _share(after["density"])
    if not report["interrupted"]:
        bad = [f"{u} ({o})" for u, o in outcomes if o != "complete"]
        summary["outcome"] = "complete" if not bad else "not complete: " + "; ".join(bad)

    print(f"    gap round: {summary['listed']} listed — {summary['coded']} coded, "
          f"{summary['dismissed']} dismissed, {summary['unanswered']} unanswered; "
          f"{len(added)} finding(s) added; coverage {_pct(cov['density'])} -> "
          f"{_pct(after['density'])}")
    if summary["outside_gap"]:
        print(f"    note: {summary['outside_gap']} new finding(s) quote no listed stretch "
              f"— kept for stage 2 to verify, and counted as outside_gap")
    if summary["duplicates_dropped"]:
        print(f"    ! {summary['duplicates_dropped']} new finding(s) repeated an existing "
              f"finding of the same sub-question — on the same span, or in the same "
              f"words — and were dropped")
    if summary["profiles_dropped"]:
        print(f"    ! {summary['profiles_dropped']} profile record(s) in the gap answer "
              f"dropped — the coding already has its profile")
    if stray:
        print(f"    note: {stray} gap_decision line(s) named no listed stretch or no known "
              f"decision, and were ignored")
    return merged, t_in, t_out, served, report


def gap_round_estimate(path, interview_id, country, prompt, args, lines, window_chars,
                       min_chars) -> Tuple[List[Gap], List[str]]:
    """What --fill-gaps-only would send for one coding, without sending it.

    Returns the gaps and, per gap call, the text of its whole first round —
    first turn, coding, gap message — as run_gap_round would build it. For
    --dry-run, which can estimate this run exactly because the first round is
    already on disk; a re-ask depends on the answers and is not included.
    """
    transcript = read_transcript(path)
    turns = vc.parse_turns(transcript)
    gaps, _ = find_gaps(turns, _findings(lines), min_chars)
    printed = printed_turns(transcript)
    text_of = {t.number: t.text for t in turns}
    sent = []
    for gc in plan_gap_calls(transcript, turns, lines, gaps, window_chars):
        filled = build_prompt(prompt, args, interview_id, country, window=gc.window)
        message = prompt_mod.gaps_message([gap_line(g, text_of[g.turn], printed)
                                           for g in gc.gaps])
        sent.append(first_turn(filled, transcript if gc.text is None else gc.text)
                    + "".join(said for _, said in gap_followup(gc.prior, message)))
    return gaps, sent


def gap_sidecar(interview_id: str, report: dict) -> dict:
    """<id>.gaps.json: every stretch listed and what became of it. Offsets only."""
    return {"interview_id": interview_id,
            "_what": ("Stretches of respondent speech that no quote of the first round "
                      "lay in, as offsets into the turn's own text (the frame "
                      "parse_turns reads), and the answer the gap round got for each. "
                      "No transcript text is kept here; the stretches can be recovered "
                      "only from the transcript."),
            "gaps": report["gaps"], "summary": report["summary"]}


def resolve_gaps(args) -> Optional[int]:
    """The gap round -> the shortest stretch listed, in tokens, or None for no round.

    On by default; --no-gaps turns it off. A run with --scope
    has none unless it was asked for by name, because the two cannot be
    combined (below). Refused before anything is written or sent, like
    --window's combinations.
    """
    asked = bool(getattr(args, "fill_gaps", False) or getattr(args, "fill_gaps_only", None))
    tokens = getattr(args, "gap_min_tokens", None)
    if getattr(args, "no_gaps", False):
        if asked:
            sys.exit("--no-gaps contradicts "
                     + ("--fill-gaps-only" if getattr(args, "fill_gaps_only", None)
                        else "--fill-gaps") + ". Give one of them.")
        if tokens is not None:
            sys.exit("--gap-min-tokens sets the shortest stretch a gap round lists, and "
                     "--no-gaps turns the round off.\n\nLeave one of them out.")
        return None
    if not asked and getattr(args, "scope", None):
        if tokens is not None:
            sys.exit("--gap-min-tokens sets the shortest stretch a gap round lists, and "
                     "a run with --scope has no gap round.\n\nLeave it out.")
        return None
    if getattr(args, "scope", None):
        sys.exit("--fill-gaps cannot be combined with --scope.\n\n"
                 "Each scoped call saw only its own units, so a stretch that no call "
                 "coded is left over by all of them together, and no single scoped "
                 "conversation is the one to ask about it. Code without --scope, or "
                 "with --window, to fill the gaps.")
    tokens = DEFAULT_GAP_MIN_TOKENS if tokens is None else tokens
    if tokens < 1:
        sys.exit(f"--gap-min-tokens {tokens}: give the shortest stretch to list, in "
                 f"tokens, 1 or more (default {DEFAULT_GAP_MIN_TOKENS})")
    return tokens


def check_gap_source(from_dir: Path, out_dir: Path) -> Path:
    """--fill-gaps-only FROM_DIR must be an existing folder, and not --out.

    The before/after pair is the whole point of running the gap round on its
    own: FROM_DIR is the coding without it and --out the coding with it, and
    what the round did is read off the difference. Writing the merged codings
    back into FROM_DIR would overwrite the "before" with no way back.
    """
    if not from_dir.is_dir():
        sys.exit(f"--fill-gaps-only {from_dir}: no such folder.\n\n"
                 f"Name the --out folder of an earlier coding run.")
    if from_dir.resolve() == out_dir.resolve():
        sys.exit(f"--fill-gaps-only {from_dir} and --out {out_dir} are the same folder.\n\n"
                 f"The gap round would overwrite the codings it reads, and the coding "
                 f"without the round — the half of the comparison that says what the "
                 f"round did — would be gone. Write to a new folder:\n"
                 f"    --fill-gaps-only {from_dir} --out {from_dir}_gaps")
    return from_dir


def gap_source_provenance(from_dir: Path, prov, prompt_sha: str,
                          window_chars: Optional[int]) -> dict:
    """What FROM_DIR's manifest says made its codings, warning where this run differs.

    The gap call re-sends the first turn and shows the model the coding as its
    own answer. With a different model that answer was never its own; with a
    different prompt it answered a question it is not being shown; with a
    different window it was never sent the excerpt it is now asked about. None
    of these stops the run — each is a legitimate experiment — but every one is
    said.
    """
    doc: dict = {}
    try:
        doc = json.loads((from_dir / "_run_manifest.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        print(f"  ! {from_dir} has no readable _run_manifest.json. Which model and prompt "
              f"made its codings cannot be checked against this run, and the derived "
              f"manifest records them as unknown.")
    was = {"folder": str(from_dir), "model": doc.get("model"),
           "prompt_sha256": doc.get("prompt_sha256"),
           "study_config_sha256": doc.get("study_config_sha256")}
    if doc and was["model"] and was["model"] != prov.model:
        print(f"  ! {from_dir} was coded by {was['model']}; this run asks {prov.model} to "
              f"fill its gaps. The gap call shows that coding as the model's own earlier "
              f"answer, so the result belongs to neither model alone.")
    for label, then, now in (("prompt", was["prompt_sha256"], prompt_sha),
                             ("study", was["study_config_sha256"], vc.STUDY.sha256)):
        if doc and then and then != now:
            print(f"  ! {from_dir} was coded with a different {label} ({then[:12]} vs "
                  f"{now[:12]}). The gap call re-sends the first turn as THIS run builds "
                  f"it, so the model is asked about a coding it made in answer to "
                  f"something else. Pin the original with --prompt "
                  f"{from_dir / '_prompt_used.md'} to reproduce it.")
    if doc and doc.get("window_chars") != window_chars:
        size = lambda w: (f"windows of ~{w:,} characters" if isinstance(w, int)
                          else f"windows of {w}" if w else "whole transcripts")
        print(f"  ! {from_dir} was coded in {size(doc.get('window_chars'))}, and this run's "
              f"gap calls send {size(window_chars)}. A gap call should repeat the call that "
              f"did the coding; pass the same --window as that run, or none.")
    if doc.get("fill_gaps"):
        print(f"  note: {from_dir} is itself the output of a gap round; this is a second one")
    return was


def resolve_profile(args) -> dict:
    """Run profile file, then explicit flags, then defaults. A flag always wins.

    A profile is one benchmark cell in one file: which endpoint, which model,
    what it can return, and how the route is pinned. That makes a run citable —
    'openrouter-qwen-2.5-72b.json, sha ...' says more than a shell history line.
    """
    spec: dict = {}
    if args.profile:
        try:
            spec, path = pv.load_profile(args.profile)
        except pv.ProviderError as e:
            sys.exit(str(e))
        args.profile = path

    # The merge itself, and the three-valued sampling rule, live in providers.py:
    # one copy serves stages 1, 4 and -1, so a profile saying `"top_p": null` is
    # honoured when coding and when writing the results up alike.
    spec, sampling = pv.resolve_spec(
        spec,
        overrides={f: getattr(args, f) for f in
                   ("provider", "model", "base_url", "structured", "top_p", "temperature")},
        defaults={"provider": "gemini", "model": DEFAULT_MODEL, "timeout": 600},
        suppress=[n for n, off in (("top_p", args.no_top_p),
                                   ("temperature", args.no_temperature)) if off])
    args.top_p, args.temperature = sampling["top_p"], sampling["temperature"]

    # Run knobs live beside the provider, because they are not free choices: a
    # model that can return 8k tokens needs a different --max-tokens and more
    # continuations than one that can return 64k, and forgetting that is a
    # truncated interview rather than an error.
    cli_budget = args.thinking_budget
    for name, default in (("max_tokens", DEFAULT_MAX_TOKENS),
                          ("thinking_budget", DEFAULT_THINKING_BUDGET),
                          ("max_continuations", DEFAULT_MAX_CONTINUATIONS),
                          ("sleep", DEFAULT_SLEEP),
                          ("seed", None)):
        if getattr(args, name) is None:
            setattr(args, name, spec.get(name, default))

    # A thinking level replaces the budget rather than adding to it: Google
    # rejects the two together. A flag beats the config, as everywhere else, so
    # --thinking-level on a budget config drops the config's budget and vice
    # versa; only the same layer setting both is an error.
    cli_level = getattr(args, "thinking_level", None)
    if cli_level is not None and cli_budget is not None:
        sys.exit("pass --thinking-level OR --thinking-budget, not both — Gemini "
                 "rejects a request carrying the two")
    if cli_level is None and cli_budget is None:
        if (spec.get("thinking_level") is not None
                and spec.get("thinking_budget") is not None):
            sys.exit(f"{args.profile}: sets both thinking_level and thinking_budget — "
                     "Gemini rejects a request carrying the two")
        cli_level = spec.get("thinking_level")
    elif cli_budget is not None:
        cli_level = None
    args.thinking_level = cli_level
    if args.thinking_level is not None:
        if args.thinking_level not in THINKING_LEVELS:
            sys.exit(f"thinking_level {args.thinking_level!r} is not one of "
                     f"{', '.join(THINKING_LEVELS)}")
        args.thinking_budget = None

    return spec


def resolve_key(spec, dry_run) -> str:
    """The API key, from the variable this provider names. A local model needs none."""
    # auth_mode "google_adc" carries no key: the token is fetched from Google
    # Application Default Credentials at request time and refreshed mid-run.
    # Demanding GEMINI_API_KEY here made the shipped Vertex config — the
    # documented PRIMARY path — impossible to run on a machine set up exactly
    # as its own instructions say.
    if spec.get("auth_mode") == "google_adc":
        return ""
    env = spec.get("api_key_env") or KEY_ENV.get(spec["provider"])
    if not env:
        return ""
    key = os.environ.get(env, "")
    if not key and not dry_run:
        sys.exit(f"set {env} in the environment "
                 f"(the key for provider {spec['provider']!r})")
    return key


GUARDS_OFF = ("    THREE guards are off for this run: the model id is not checked, "
              "cost cannot be computed, and — the one that matters — the context "
              "check cannot run, so an over-long transcript would be silently "
              "truncated by the endpoint instead of refused here.")


def preflight(prov, args, spec: Optional[dict] = None) -> dict:
    """Check the model id and the output cap against what the endpoint publishes.

    Worth a round trip before the first paid call. A mistyped slug is otherwise a
    404 after the prompt has been assembled, and a --max-tokens above the model's
    ceiling is a 400 on some endpoints and a silent clamp on others — which shows
    up much later as an interview that stopped coding halfway through.
    """
    spec = spec or {}
    if prov.name == "gemini":
        # check_fits must not be a no-op on the pipeline's PRIMARY model — the
        # one guard whose absence cannot be detected after the fact. Gemini publishes inputTokenLimit per model at
        # the same endpoint --list-models reads; Vertex AI does not, so a Vertex
        # config declares `context` itself and that is used instead.
        info = {}
        try:
            info = pv.gemini_model_info(prov)
        except Exception as e:
            print(f"  ! could not read {prov.base_url}/models/{prov.model} ({e}).",
                  file=sys.stderr)
        if not info.get("context") and spec.get("context"):
            info = {**info, "context": spec["context"]}
        if not info.get("context"):
            print(f"  ! {prov.base_url} publishes no input limit for {prov.model} "
                  f"and the model config declares no `context`.\n"
                  f"    The context check cannot run, so an over-long transcript "
                  f"would be silently truncated by the endpoint instead of refused "
                  f"here. Add \"context\": <input tokens> to the model config.",
                  file=sys.stderr)
        cap = info.get("max_output")
        if cap and args.max_tokens > cap:
            print(f"  note: {prov.model} returns at most {cap:,} tokens per call; "
                  f"--max-tokens {args.max_tokens:,} lowered to that. Continuation "
                  f"covers the rest (--max-continuations {args.max_continuations}).")
            args.max_tokens = cap
        return info
    try:
        cat = pv.catalogue(prov.base_url, prov.api_key)
    except Exception as e:
        print(f"  ! could not read {prov.base_url}/models ({e}).\n{GUARDS_OFF}",
              file=sys.stderr)
        return {}
    if prov.model not in cat:
        near = [m for m in sorted(cat) if prov.model.split("/")[-1][:12] in m][:8]
        hint = ("\n\nclosest ids served here:\n" + "\n".join(f"    {m}" for m in near)) if near else ""
        sys.exit(f"{prov.base_url} does not serve {prov.model!r}.{hint}\n\n"
                 f"Full list:\n    python3 code_interviews.py --provider {prov.name} --list-models")
    pv.register_prices(prov.name, cat)
    info = cat[prov.model]
    cap = info.get("max_output")
    if cap and args.max_tokens > cap:
        print(f"  note: {prov.model} returns at most {cap:,} tokens per call; "
              f"--max-tokens {args.max_tokens:,} lowered to that. Continuation "
              f"covers the rest (--max-continuations {args.max_continuations}).")
        args.max_tokens = cap
    return info


NO_CALL_BASIS = "not established: no call completed"


def run_state(caps, args) -> dict:
    """The manifest fields that change while a run is in flight.

    What basis this run actually has for being reproducible — never the best one
    the provider could offer. A Gemini run that fell back from an explicit
    budget to dynamic, and any run without a seed, both say so here.

    The reasoning budget is resolved lazily, on the first call that succeeds. A
    run whose every call failed has therefore never asked, and comparing
    `_THINKING["value"]` with the request would read that as a budget the
    provider had refused — a claim about a request that was never made.
    """
    if caps.supports_reasoning_budget:
        requested = thinking_requested(args)
        if not _THINKING["resolved"]:
            basis = NO_CALL_BASIS
        elif _THINKING["value"] != requested:
            basis = ("degraded: requested level was refused" if isinstance(requested, str)
                     else "degraded: requested budget was refused")
        elif isinstance(requested, str):
            # The byte-identity result this pipeline measured was for an explicit
            # budget. Nobody has measured it for a level, so it is not claimed.
            basis = "thinking_level — byte-identical re-runs not measured"
        elif requested is None:
            basis = "model default thinking — nothing requested"
        else:
            basis = caps.determinism_basis
    elif args.seed is not None:
        basis = "seeded — advisory only: an OpenAI-compatible endpoint may ignore it"
    elif args.temperature is not None:
        basis = "temperature_only"
    else:
        # No seed, no reasoning budget, and no temperature either. Nothing about
        # this run is pinned, and saying "temperature_only" would name a control
        # the pipeline did not exercise.
        basis = "none — no seed, no reasoning budget, and no temperature was set"
    return {"determinism_basis": basis,
            "thinking_budget_resolved": (_THINKING["value"]
                                         if caps.supports_reasoning_budget else None)}


def _write_json_atomic(path: Path, doc: dict) -> None:
    """Replace `path` with `doc`, or leave it exactly as it was.

    The manifest is written after every interview, so an interrupt often lands
    during a write. A truncating write caught
    mid-flight leaves unparseable JSON, which costs the provenance of the whole
    folder — the thing this file writes the manifest to protect.
    """
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        # Including KeyboardInterrupt: this runs 19 times a batch, so an interrupt
        # lands here often enough to leave a folder of half-written temporaries.
        tmp.unlink(missing_ok=True)
        raise


def coded_ids_on_disk(out_dir: Path) -> List[str]:
    """The interview ids this folder holds a finished coding for.

    `<id>.repaired.jsonl` is stage 2's output for `<id>.jsonl`, not a second
    interview, and `<id>.jsonl.incomplete` is not a coding at all — it is the
    extension a partial result is parked under so nothing mistakes it for one.
    """
    if not out_dir.is_dir():
        return []
    return sorted({vc.base_id(f.stem) for f in out_dir.glob("*.jsonl")
                   if vc.is_coding_file(f)}, key=vc.natural_key)


def unattested_codings(out_dir: Path, rows: List[dict]) -> List[str]:
    """Codings on disk that no manifest row accounts for.

    A run killed part-way — a rate limit, a Ctrl-C — leaves codings on disk. If
    the manifest were written only when a run reached its end, nothing would
    record the model, prompt or upstream host behind them, and the next run
    would skip them as 'already coded' and write a manifest describing only
    itself. The folder would read as complete while some of its interviews had
    no provenance at all. The codings are still usable; what is gone is the record
    of how they were made, and that has to be visible rather than assumed.
    """
    named = {r.get("interview_id") for r in rows if r.get("interview_id")}
    return [i for i in coded_ids_on_disk(out_dir) if i not in named]


def manifest_doc(base: dict, run_state: dict, previous: dict,
                 coded: List[dict], out_dir: Path) -> dict:
    """Build the whole manifest from a frozen snapshot of the previous one.

    Called after every interview, so it must be idempotent: calling it twice with
    the same arguments has to give the same document. That is why `previous` is
    read once, before the first interview, and never re-read — accumulating this
    run's tokens onto a `previous` re-read from the file this run just wrote
    would add the running total to itself, once per interview.
    """
    rows = previous.get("interviews")
    merged = {c["interview_id"]: c for c in (rows if isinstance(rows, list) else [])
              if c.get("interview_id")}
    for c in coded:
        was = merged.get(c["interview_id"])
        # --force does not delete the coding it is replacing, and a re-code that
        # fails is parked under .jsonl.incomplete — so the good <id>.jsonl stays
        # exactly where it was. Letting the failed attempt's row take its place
        # would leave the file on disk described by a run that did not produce it: the
        # wrong host, the wrong prompt, and an 'incomplete' claim about a coding
        # that is complete. The row has to describe the file stage 2 will read.
        if (was and was.get("outcome") == "complete" and c.get("outcome") != "complete"
                and was.get("written") and (out_dir / was["written"]).exists()):
            continue
        merged[c["interview_id"]] = c
    interviews = sorted(merged.values(), key=lambda c: str(c.get("interview_id")))

    def _add(a, b):
        return None if a is None and b is None else (a or 0) + (b or 0)

    # The snapshot's total, plus what THIS run has spent so far. Not a sum over
    # the merged rows: rows written before per-interview tokens existed carry
    # none, and summing would silently report those interviews as free.
    #
    # So this is cumulative SPEND on the folder, not the cost of the codings in
    # it: re-coding an interview with --force leaves one row, and the total keeps
    # both attempts. That is the right number for a bill and the wrong one for
    # 'what did this coding cost' — which is why the rows carry their own.
    prev_tok = previous.get("tokens") or {}
    run_tok = {k: None for k in ("prompt", "output")}
    for c in coded:
        t = c.get("tokens") or {}
        for k in run_tok:
            run_tok[k] = _add(run_tok[k], t.get(k)) if t.get(k) is not None else run_tok[k]

    hosts = set(previous.get("served_by") or [])
    for c in interviews:
        hosts |= set(c.get("served_by") or [])

    # A run that completed no call has no basis of its own, and it changed none
    # of the codings the earlier basis describes. A --force --only re-run of one
    # gap round that finds nothing left to ask makes no call, and its 'not
    # established' must not replace the basis of the interviews it never touched.
    if (run_state.get("determinism_basis") == NO_CALL_BASIS
            and previous.get("determinism_basis")
            and previous["determinism_basis"] != NO_CALL_BASIS):
        run_state = {**run_state,
                     "determinism_basis": previous["determinism_basis"],
                     "thinking_budget_resolved": previous.get("thinking_budget_resolved")}

    unattested = unattested_codings(out_dir, interviews)
    return {**base, **run_state,
            "served_by": sorted(hosts) or None,
            "tokens": {"prompt": _add(prev_tok.get("prompt"), run_tok["prompt"]),
                       "output": _add(prev_tok.get("output"), run_tok["output"])},
            "prompt_versions": sorted({c.get("prompt_sha256") or "unrecorded"
                                       for c in interviews}),
            "interviews": interviews,
            # Rows whose coding did not finish. `.get`, because a row from a
            # future or hand-edited manifest without the key must not crash a
            # write that happens after the batch has been paid for.
            "incomplete": [c["interview_id"] for c in interviews
                           if c.get("outcome") != "complete"],
            # Superseded by a re-code that did not finish. The coding on disk is
            # the earlier one, and its row above still describes it.
            "failed_recodes": sorted(
                {c["interview_id"] for c in coded
                 if c.get("outcome") != "complete"
                 and merged.get(c["interview_id"]) is not c}) or None,
            # Codings this manifest cannot account for. Not an error and not
            # necessarily anyone's mistake — but never silence, because silence
            # here reads as 'all of these were made the way the header says'.
            "unattested": unattested or None}


# Appended to _prompt_used.md, never sent. --prompt strips it again, so pinning a
# previous run's file reproduces that run's bytes rather than its bytes plus this.
PROMPT_FILE_NOTE = ("\n\n<!-- The OPTIONAL OVERRIDES block above is empty in this copy. "
                    "It is filled per interview, from the register, in the prompt actually "
                    "sent — as are the interview ids inside the worked example. -->\n")


def strip_prompt_note(text: str) -> str:
    """Remove the provenance note this script appends to _prompt_used.md."""
    return text[:-len(PROMPT_FILE_NOTE)] if text.endswith(PROMPT_FILE_NOTE) else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--prompt", type=Path, default=None,
                    help="pin a literal prompt FILE instead of assembling it from the study "
                         "config. Use it to re-run against a previous run's _prompt_used.md: "
                         "each interview's id is put where assembly puts it, so the run "
                         "sends the bytes that run sent, as long as the file was written "
                         "under the same STUDY_CONFIG (the run says at its start whether it "
                         "was). The assembled prompt is otherwise written beside the output")
    ap.add_argument("--register", type=Path, help="CSV: file,interview_id,country")
    ap.add_argument("--country", default=None,
                    help="fallback when no register row names one. Defaults to the "
                         "study's country vocabulary when that names exactly one site")
    ap.add_argument("--profile", type=Path, default=None,
                    help=f"run profile: a name in {PROFILE_DIR.name}/ or a path to a JSON file "
                         f"carrying provider, model, endpoint and output limits")
    ap.add_argument("--provider", default=None,
                    help="gemini | openrouter | openai | ollama | vllm. Overrides the profile")
    ap.add_argument("--base-url", default=None, help="override the endpoint")
    ap.add_argument("--structured", default=None,
                    choices=["schema", "json_object", "prompted"],
                    help="structured-output tier to request where a schema is sent. Stage 1 "
                         "emits JSONL and sends no schema, so this only affects stage 4")
    ap.add_argument("--model", default=None,
                    help=f"use an exact id from --list-models; avoid floating aliases "
                         f"like gemini-pro-latest, which can change mid-project "
                         f"(default {DEFAULT_MODEL})")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help=f"output tokens per call (default {DEFAULT_MAX_TOKENS}); lowered "
                         f"automatically to what the model can actually return")
    ap.add_argument("--max-continuations", type=int, default=None,
                    help=f"rounds allowed to finish one interview (default "
                         f"{DEFAULT_MAX_CONTINUATIONS}). A model with a small output cap "
                         f"needs more of them")
    ap.add_argument("--seed", type=int, default=None,
                    help="sent to providers that accept one. Gemini has none; on an "
                         "OpenAI-compatible endpoint it is advisory, not a guarantee")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--no-top-p", action="store_true",
                    help="omit top_p entirely — Anthropic models served through an "
                         "OpenAI-compatible endpoint reject temperature and top_p together")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default 0. A profile may set it, or suppress it entirely")
    ap.add_argument("--no-temperature", action="store_true",
                    help="omit temperature entirely — some models accept no sampling "
                         "parameters, and sending one anyway has it dropped upstream "
                         "while the manifest still claims it was set")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="0 asks for no thinking, -1 lets the model decide. Pro models usually "
                         "refuse 0; the script falls back to -1, then to omitting the setting, "
                         "and reuses whatever works for the rest of the batch. Gemini only: no "
                         "budget is invented for a provider that has none. Deprecated by "
                         "Google: newer models return 400 for it — use --thinking-level")
    ap.add_argument("--thinking-level", choices=THINKING_LEVELS, default=None,
                    help="Gemini's replacement for the budget. Omit it (and set "
                         "\"thinking_budget\": null in the config) for the model's default. "
                         "A refused level falls back to the default. Cannot be combined "
                         "with --thinking-budget")
    ap.add_argument("--only", action="append", default=None,
                    help="code only this file name, stem or interview id; repeatable. "
                         "This is how you run one interview across several models")
    ap.add_argument("--scope", default=None, metavar="each|UNIT[,UNIT...]",
                    help="split each interview across several calls instead of one. "
                         "'each' sends one call per unit; a comma-separated list sends "
                         "ONE call covering those units. Units are the guide's sections, "
                         "or its codes when the guide is a flat list of questions. Costs "
                         "N times the input tokens, since the transcript is re-sent every "
                         "call; output is whatever the model returns. Cannot be combined "
                         "with --prompt")
    ap.add_argument("--window", type=int, default=None, metavar="CHARS",
                    help="code each transcript in windows of whole turns, about CHARS "
                         "characters each, one call per window, and merge them into one "
                         "coding. A model writes about the same amount per call whatever "
                         "it is given, so its coverage of a long interview thins out; "
                         "windows make the number of calls grow with the length. A "
                         "transcript that fits in one window is sent exactly as without "
                         "this flag. To choose CHARS without a human reference: code the "
                         "LONGEST interview at several sizes (halving each time works), "
                         "each into its own --out, run validate.py on each, and take "
                         "the largest size below which the coverage it prints stops "
                         "rising. Smaller windows re-send the prompt more often and cost "
                         "more. Default 8000 (the configuration every benchmark corpus is "
                         "run with); a run with --scope or --prompt is not windowed. At "
                         "least 2000; cannot be combined with --scope or --prompt")
    ap.add_argument("--whole", action="store_true",
                    help="send each transcript in ONE call instead of windows of 8000 "
                         "characters")
    ap.add_argument("--retry-empty", type=int, default=0, metavar="N",
                    help="ask a call again, as a fresh conversation, when it comes back "
                         "EMPTY — no records at all, or no finding while it did not "
                         "complete — up to N more times (default 0: never). For models "
                         "that sometimes reason to the output cap or put their whole "
                         "answer in the reasoning field. With --seed, attempt k is sent "
                         "seed+k-1, so a retry is a new sample. Every attempt's tokens are "
                         "counted, every unusable response is kept (<id>.raw.txt, "
                         "<id>.raw.2.txt, ...), and the attempts are listed on the "
                         "manifest row. Under --scope or --window only the call that came "
                         "back empty is retried. Nothing is recovered from reasoning text")
    ap.add_argument("--fill-gaps", action="store_true",
                    help="after an interview's coding completes, list the stretches of "
                         "respondent speech that no quote lies in and ask the model — in "
                         "the conversation it coded in — to code each one as new findings "
                         "or dismiss it as not substantive. On by default; --no-gaps skips "
                         "it. Dismissing is "
                         "an ordinary answer: the round is judged on whether its "
                         "dismissals are selective, not on the coverage it adds. A "
                         "stretch left with neither answer is asked about once more. "
                         "Writes <id>.gaps.json beside each coding (offsets and counts, "
                         "no transcript text) and a 'gap_round' summary on the manifest "
                         "row; gap-call tokens count in the interview's total. Cannot be "
                         "combined with --scope, so a scoped run has no gap round unless "
                         "this flag asks for it (and is then refused)")
    ap.add_argument("--no-gaps", action="store_true",
                    help="no gap round: the coding is written as the coding calls left it")
    ap.add_argument("--gap-min-tokens", type=int, default=None, metavar="N",
                    help=f"the shortest uncovered stretch the gap round lists, in tokens "
                         f"(default {DEFAULT_GAP_MIN_TOKENS}), converted to characters at "
                         f"the study's text.chars_per_token. Not with --no-gaps")
    ap.add_argument("--fill-gaps-only", type=Path, default=None, metavar="FROM_DIR",
                    help="code nothing: take each interview's coding in FROM_DIR as the "
                         "first round, run only the gap round, and write the merged coding "
                         "to --out, which must be a different folder so the before/after "
                         "pair survives. The gap call repeats the shape of the coding call: "
                         "--window if given, else one whole-transcript call. Interviews "
                         "FROM_DIR holds no coding of are skipped")
    ap.add_argument("--limit", type=int, default=None, help="stop after N interviews")
    ap.add_argument("--sleep", type=float, default=None,
                    help=f"seconds between interviews (default {DEFAULT_SLEEP})")
    ap.add_argument("--force", action="store_true", help="recode files already present in --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be sent and check that it fits, without calling "
                         "the model. Reads the endpoint's model catalogue, which is free")
    ap.add_argument("--allow-unnumbered", action="store_true",
                    help="code transcripts that carry no [001] turn markers. Their quotes "
                         "can never be verified against the source — see prepare.py")
    ap.add_argument("--list-models", action="store_true",
                    help="list the models this endpoint serves, then exit")
    ap.add_argument("--check-profiles", action="store_true",
                    help="check every shipped run profile against the endpoint's live "
                         "catalogue — retired model ids, max_tokens over the output cap, "
                         "and sampling keys the model does not accept. Free, no key needed")
    args = ap.parse_args()
    # After parsing, so --help still works with no study selected.
    vc.refuse_scaffold("code interviews")

    # Before resolve_profile, which is about ONE profile. This checks them all,
    # so it must not need a profile to have been named.
    if args.check_profiles:
        kind = args.provider or "openrouter"
        base = pv.DEFAULT_BASE_URL.get(kind)
        if base is None:
            sys.exit(f"--check-profiles needs an OpenAI-compatible provider with a "
                     f"published catalogue; {kind!r} has no default endpoint. "
                     f"Try --provider openrouter.")
        sys.exit(1 if check_profiles(base, os.environ.get(KEY_ENV.get(kind, ""), "")) else 0)

    spec = resolve_profile(args)
    key = resolve_key(spec, args.dry_run or args.list_models)
    spec["api_key"] = key
    try:
        prov = pv.build(spec)
    except pv.ProviderError as e:
        sys.exit(str(e))

    if args.list_models:
        if prov.name == "gemini":
            if is_vertex(prov.base_url):
                # Vertex serves models under a publisher path and publishes no
                # per-key catalogue to list. Inventing one from the AI Studio
                # endpoint would print ids this project cannot call.
                sys.exit(
                    "Vertex AI publishes no per-key model list.\n\n"
                    "The ids are in Google's Model Garden:\n"
                    "    https://console.cloud.google.com/vertex-ai/model-garden\n"
                    "or:\n"
                    "    gcloud ai models list --region=$VERTEX_LOCATION\n\n"
                    "For the AI Studio catalogue instead:\n"
                    "    python3 code_interviews.py --profile gemini-3.1-pro --list-models")
            if not key:
                sys.exit("set GEMINI_API_KEY in the environment")
            list_models(key)
        else:
            list_openai_models(prov)
        return

    if not args.transcripts or not args.out:
        sys.exit("--transcripts and --out are required (except with --list-models)")
    # Before the prompt file is written and before the catalogue is read: a
    # combination that cannot be run should cost nothing and change nothing.
    if args.retry_empty < 0:
        sys.exit(f"--retry-empty {args.retry_empty}: give the number of extra attempts "
                 f"allowed per call, 0 or more")
    window_chars = resolve_window(args)
    gap_tokens = resolve_gaps(args)
    gap_chars = gap_min_chars(gap_tokens) if gap_tokens is not None else None
    gap_source = (check_gap_source(args.fill_gaps_only, args.out)
                  if args.fill_gaps_only else None)
    # The prompt is generated from the study, so the coding frame exists once.
    # Whichever path is taken, the exact text sent is written beside the output: a
    # prompt that can be edited between interviews is a hole in a citable method.
    if args.prompt:
        raw_prompt = args.prompt.read_text(encoding="utf-8")
        prompt = strip_prompt_note(raw_prompt)
        prompt_src = str(args.prompt)
        if prompt != raw_prompt:
            # The file is a _prompt_used.md this script wrote: it is the text that
            # was sent plus a note about it. Sending the note back would make the
            # pinned run differ from the run being reproduced by exactly that
            # note, and differ again on every further round trip.
            prompt_src += " (provenance note stripped)"
    else:
        prompt = prompt_mod.assemble(vc.STUDY)
        prompt_src = f"assembled from {vc.STUDY.source} (sha {vc.STUDY.sha256[:12]})"
    register = load_register(args.register)
    import hashlib
    caps = prov.capabilities()
    # Written only on a real run. A dry run that creates the output directory and
    # overwrites _prompt_used.md destroys the provenance of coding already sitting
    # there — and provenance is the whole point of writing that file.
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "_prompt_used.md").write_text(prompt + PROMPT_FILE_NOTE,
                                                   encoding="utf-8")
    where = args.out / "_prompt_used.md" if not args.dry_run else "(not written: dry run)"
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    print(f"prompt: {prompt_src}\n        sha256 {prompt_sha[:16]}"
          f" -> {where}")
    pin_problem = pinned_ids_placed(prompt) if args.prompt else None
    if args.prompt and pin_problem is None:
        print("        each interview's id goes where assembly puts it: the overrides "
              "block, the worked example, the example finding_id and the unnamed-"
              "interview rule")
    elif args.prompt:
        print(f"        ! only the OPTIONAL OVERRIDES lines can be filled — {pin_problem}. "
              f"The worked example and the rule for an unnamed interview keep the "
              f"placeholder id, so this prompt differs from what an assembled run "
              f"sends. Pin a _prompt_used.md written under this STUDY_CONFIG to "
              f"reproduce a run byte for byte.")
    print(f"model:  {prov.name}:{prov.model} at {prov.base_url}"
          + (f"  (profile {args.profile.name})" if args.profile else ""))
    # The dry run does this too. Reading a catalogue is not a generation call, it
    # costs nothing, and a wrong model id or a transcript that cannot fit is
    # exactly what a dry run is for — finding it after the money is spent is the
    # failure this flag exists to prevent.
    model_info = preflight(prov, args, spec)
    if model_info.get("context"):
        print(f"        context {model_info['context']:,} tokens; asking for at most "
              f"{args.max_tokens:,} out per call, up to {args.max_continuations} rounds")
    derived_from = (gap_source_provenance(gap_source, prov, prompt_sha, window_chars)
                    if gap_source is not None else None)

    # Natural order, so PL_2 is coded before PL_10 rather than after PL_15.
    def natural_key(name):
        return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]

    files = sorted((p for p in args.transcripts.iterdir()
                    # vc.TRANSCRIPT_EXTS, not a second copy of it with .doc
                    # added: nothing can read .doc, so listing it here only sent
                    # the file on to a reader that raises. Stage 0 names it and
                    # says how to convert it.
                    if p.suffix.lower() in vc.TRANSCRIPT_EXTS),
                   key=lambda p: natural_key(p.name))
    if not files:
        sys.exit(f"no transcripts found in {args.transcripts}")

    # Running ONE interview across several models is the normal benchmark move,
    # so it is a flag rather than a temporary folder of one file.
    if args.only:
        want = set(args.only)
        files = [q for q in files if want & {q.name, q.stem,
                                             register.get(q.name, {}).get("interview_id")}]
        if not files:
            sys.exit(f"--only {', '.join(sorted(want))} matched nothing in {args.transcripts}")
    if args.limit is not None:
        files = files[:args.limit]

    # Coding an un-numbered transcript is money spent on output that can never be
    # verified: quote_loc is "unspecified" on every record, and no later stage can
    # check a quote against the source or tell a respondent turn from an
    # interviewer one. Caught here, before the first API call, rather than three
    # stages later when the credits are gone.
    if not args.allow_unnumbered:
        unnumbered = [p.name for p in files if not is_numbered(read_transcript(p))]
        if unnumbered:
            listing = "\n".join(f"    {n}" for n in unnumbered[:12])
            more = f"\n    ... and {len(unnumbered) - 12} more" if len(unnumbered) > 12 else ""
            sys.exit(
                f"{len(unnumbered)} of {len(files)} file(s) in {args.transcripts} carry no "
                f"[001] Speaker: turn markers:\n{listing}{more}\n\n"
                f"These look like RAW transcripts. Point --transcripts at the folder "
                f"prepare.py wrote its output to, not at the raw interviews:\n"
                f"    python prepare.py --in {args.transcripts} --out ./prepared "
                f"--register register.csv\n"
                f"    python code_interviews.py --transcripts ./prepared --out {args.out} "
                f"--register register.csv\n\n"
                f"Coding these as they stand would produce findings whose quotes can never "
                f"be verified. Pass --allow-unnumbered if that is genuinely what you want.")

    # Read ONCE, before the first interview, and never re-read. The manifest is
    # rewritten after every interview, so re-reading it would fold this run's
    # running token total back into itself once per interview.
    manifest_path = args.out / "_run_manifest.json"
    previous: dict = {}
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            # Silence here would drop every row the folder holds from the merge,
            # and the run would go on to write a manifest describing only itself.
            print(f"  ! {manifest_path} is unreadable ({e}). The provenance of the "
                  f"interviews already in this folder cannot be carried forward; "
                  f"they will be listed as unattested. Move the folder aside if you "
                  f"want a clean batch.")

    # These three compare the folder against this run, and all three are knowable
    # before a token is spent, so they fire before the batch is paid for.
    #
    # Guarded on the folder actually HOLDING a coding, not merely on a manifest
    # being there: a run that failed every interview leaves rows and no files, and
    # warning that the folder's earlier interviews are not comparable with these —
    # advising a separate --out — is false when there are no earlier interviews.
    held = bool(coded_ids_on_disk(args.out)) and previous
    if held and (previous.get("model") != prov.model
                     or previous.get("provider") != prov.name):
        print(f"  ! this folder already holds coding from "
              f"{previous.get('provider')}:{previous.get('model')}. Two models in one "
              f"folder cannot be compared against each other — the verifiability figure "
              f"would mix them. Use a separate --out per model.")
    for label, was, now in (("study", previous.get("study_config_sha256"), vc.STUDY.sha256),
                            ("prompt", previous.get("prompt_sha256"), prompt_sha)):
        if held and was and was != now:
            print(f"  ! this folder's earlier interviews were coded with a different "
                  f"{label} ({was[:12]} vs {now[:12]}). They are not comparable with "
                  f"these. Use a separate --out.")
    routing = (spec.get("extra_body") or {}).get("provider")
    if held and (previous.get("routing_pinned") or None) != (routing or None):
        # Which host served an interview decides its numerical precision, so a
        # folder half-coded under a pin and half without it holds two
        # measurements. Nothing said so: the manifest kept one routing block for
        # the whole folder, whichever run wrote last.
        print(f"  ! this folder's earlier interviews were coded under different "
              f"routing ({previous.get('routing_pinned') or 'unpinned'} vs "
              f"{routing or 'unpinned'}). A host serves one model id at one "
              f"quantisation, so those interviews may not be the same measurement "
              f"as these. Use a separate --out.")

    scope_groups = resolve_scope(args)
    # Splitting changes what the model was asked in each call, so a folder half
    # coded whole and half coded per unit holds two measurements — exactly the
    # hazard the model, prompt and routing checks above already guard. It could
    # pass silently: the resume skip fires per interview, so a --scope run over
    # an already-coded folder would report the OLD numbers with nothing to say
    # they were not the scoped ones.
    now_scope = [list(g) for g in scope_groups] if scope_groups else None
    prev_scope = previous.get("scope")
    scope_changed = bool(held) and prev_scope != now_scope
    if scope_changed:
        shown = lambda s: (f"{len(s)} call(s) per interview" if s
                           else "one call per interview")
        print(f"  ! this folder's earlier interviews were coded with a different "
              f"split ({shown(prev_scope)} vs {shown(now_scope)}). They are not "
              f"comparable with these. Use a separate --out.")
    if scope_groups:
        print(f"scope:  {len(scope_groups)} call(s) per interview "
              f"({'; '.join(', '.join(g) for g in scope_groups)})")
    # The same hazard for windows: a long interview coded in one call and in
    # five is two measurements — windowing exists precisely because it changes
    # how much of a long transcript gets coded — and the resume skip would
    # otherwise report the old whole-transcript coding under a windowed run.
    prev_window = previous.get("window_chars")
    window_changed = bool(held) and prev_window != window_chars
    if window_changed:
        size = lambda w: (f"windows of ~{w:,} characters" if isinstance(w, int)
                          else f"windows of {w}" if w else "whole transcripts")
        print(f"  ! this folder's earlier interviews were coded with a different "
              f"window size ({size(prev_window)} vs {size(window_chars)}). They are not "
              f"comparable with these. Use a separate --out.")
    if window_chars:
        print(f"window: whole turns in windows of ~{window_chars:,} characters, one call "
              f"each; a transcript that fits in one is sent unchanged")
    # And for the gap round: a gap-filled coding covers more of the transcript by
    # construction, so beside one that was not filled it is a second measurement,
    # and the resume skip would otherwise pass the unfilled one off as filled.
    now_gaps = {"min_tokens": gap_tokens} if gap_tokens is not None else None
    prev_gaps = previous.get("fill_gaps")
    gaps_changed = bool(held) and prev_gaps != now_gaps
    if gaps_changed:
        rounds = lambda g: (f"a gap round listing stretches of {g.get('min_tokens')}+ tokens"
                            if isinstance(g, dict) else "no gap round")
        print(f"  ! this folder's earlier interviews were coded with a different gap "
              f"round ({rounds(prev_gaps)} vs {rounds(now_gaps)}). They are not "
              f"comparable with these. Use a separate --out.")
    if gap_tokens is not None:
        print(f"gaps:   after each complete coding, stretches of respondent speech of "
              f"{gap_chars:,}+ characters ({gap_tokens} tokens) that no quote lies in are "
              f"listed for the model to code or dismiss"
              + (f"; the first round is read from {gap_source}" if gap_source else ""))
        if args.dry_run and gap_source is None:
            print("        a dry run cannot estimate the gap round: what it sends depends "
                  "on what the first round leaves uncoded")

    # Everything in the manifest that cannot change once the run has started.
    manifest_base = {
        # A split run sends a different prompt per call and re-sends the
        # transcript each time. Two codings of one interview, one split and one
        # not, are not the same measurement, and the prompt sha alone does not
        # say which is which because it is recorded once per run.
        "scope": [list(g) for g in scope_groups] if scope_groups else None,
        # The same for windows: each call's prompt carries a note naming its
        # turns, which the run's single prompt sha cannot show. None is one
        # call per transcript; the rows say how many windows each interview had.
        "window_chars": window_chars,
        # How many times an empty call could be asked again. A folder coded with
        # retries has fewer empty interviews by construction, so its empty-call
        # rate is not the model's; the rows list every attempt that was made.
        "retry_empty": args.retry_empty,
        # Whether a gap round followed each coding, and the shortest stretch it
        # listed. None is no gap round; each row carries its own summary under
        # 'gap_round', and <id>.gaps.json lists the stretches by offset.
        "fill_gaps": now_gaps,
        # Set by --fill-gaps-only: the folder whose codings were the first round
        # here, and what ITS manifest says made them. The tokens in this
        # manifest are the gap round's alone; the first round's are there.
        "derived_from": derived_from,
        "provider": prov.name,
        "model": prov.model,
        "base_url": prov.base_url,
        "run_profile": str(args.profile) if args.profile else None,
        "routing_pinned": routing or None,
        # Stage 1 emits JSONL and sends no schema, whatever the provider is
        # capable of. Reporting the capability here would put "schema" in the
        # manifest of a run that constrained nothing.
        "structured_output_tier": "prompted",
        "temperature": args.temperature, "top_p": args.top_p,
        "max_output_tokens": args.max_tokens,
        "max_continuations": args.max_continuations,
        "seed": args.seed,
        "reasoning_budget_supported": caps.supports_reasoning_budget,
        "thinking_budget_requested": args.thinking_budget if caps.supports_reasoning_budget else None,
        "thinking_level_requested": (getattr(args, "thinking_level", None)
                                     if caps.supports_reasoning_budget else None),
        "reproducibility_verified": None,
        "study_id": vc.STUDY.id,
        "study_config_sha256": vc.STUDY.sha256,
        # Recorded so a later comparison can verify the same transcripts the model
        # read, without the operator having to remember which folder they came
        # from. A coding checked against the wrong transcripts reports every
        # quotation as fabricated.
        "transcripts": str(args.transcripts) if args.transcripts else None,
        # The line above is the folder as it was TYPED, which is what a reader
        # wants to see. It is also relative to whatever the working directory
        # was, so on its own it stops resolving the moment anything moves. The
        # absolute path is recorded beside it as the last resort a later
        # comparison can fall back to.
        "transcripts_resolved": (str(Path(args.transcripts).resolve())
                                 if args.transcripts else None),
        "prompt_sha256": prompt_sha,
        # A pinned file's hash is the file's, before each interview's id is put in.
        # Whether the id went everywhere assembly puts it decides whether the
        # prompts sent are the ones an assembled run sends; None when nothing was
        # pinned. Completed with the interviews that fell back, at the end.
        "prompt_pinned": ({"file": str(args.prompt),
                           "ids_placed": pin_problem is None,
                           "why_not": pin_problem} if args.prompt else None),
        # The rate the run was priced at, as published by the endpoint when it ran.
        # A later comparison has no catalogue to ask, and printed "cost unknown"
        # for runs whose cost this process had just computed.
        "price_per_mtok": (lambda pr: {"input": pr[0], "output": pr[1]} if pr else None)(
            pv.price_of(prov.name, prov.model)),
    }

    total_in = total_out = None
    est_total = est_files = 0
    coded: list = []
    dead_streak = 0
    for path in files:
        SERVED_BUILDS.clear()
        row = register.get(path.name, {})
        interview_id = row.get("interview_id") or path.stem
        country = row.get("country") or args.country or vc.default_country()
        if not country:
            sys.exit(
                f"{path.name}: no site code. The register row does not give one and "
                f"{vc.STUDY.id} covers more than one site, so it cannot be guessed — "
                f"filing an interview under the wrong site makes every cross-site count "
                f"wrong.\n\nPass --country with one of: "
                f"{', '.join(sorted(vc.VOCAB.get('country') or ()))}")
        allowed = vc.VOCAB.get("country") or {country}
        if country not in allowed:
            sys.exit(f"{path.name}: site {country!r} is not in {vc.STUDY.id}'s country "
                     f"vocabulary ({', '.join(sorted(allowed))})")
        target = args.out / f"{interview_id}.jsonl"

        if target.exists() and not args.force:
            note = ""
            differs = [(what, flag) for changed, what, flag in
                       ((scope_changed, "SPLIT", "--scope"),
                        (window_changed, "WINDOW SIZE", "--window"),
                        (gaps_changed, "GAP ROUND", "--fill-gaps")) if changed]
            if differs:
                note = (f" — and it was coded with a DIFFERENT "
                        f"{' and '.join(w for w, _ in differs)}, so "
                        f"{' and '.join(f for _, f in differs)} "
                        f"{'has' if len(differs) == 1 else 'have'} no effect on it. The "
                        f"existing coding is left in place and reported unchanged; pass "
                        f"--force to recode it")
            print(f"{path.name} -> {target.name}: already coded, skipping{note}")
            continue

        print(f"{path.name} -> {target.name}  (id={interview_id}, country={country})")

        # --fill-gaps-only: the first round is a coding already on disk, and an
        # interview FROM_DIR never finished has nothing to fill.
        source_coding = gap_source / f"{interview_id}.jsonl" if gap_source else None
        if source_coding is not None and not source_coding.is_file():
            print(f"    note: {gap_source} holds no finished coding of {interview_id}, so "
                  f"there is no first round to fill; skipped")
            continue

        if args.dry_run and source_coding is not None:
            first_round = [l for l in source_coding.read_text(encoding="utf-8").splitlines()
                           if l.strip()]
            gaps, sent = gap_round_estimate(path, interview_id, country, prompt, args,
                                            first_round, window_chars, gap_chars)
            per_file = int(sum(len(s) for s in sent) // CHARS_PER_TOKEN)
            print(f"    would list {len(gaps)} stretch(es) in {len(sent)} gap call(s), "
                  f"~{per_file:,} tokens to {prov.name}:{prov.model}, before any is "
                  f"asked about a second time")
            if sent:
                check_fits(model_info, max(sent, key=len), args, prov, path)
            est_total += per_file
            est_files += 1
            continue

        if args.dry_run:
            transcript = read_transcript(path)
            filled = build_prompt(prompt, args, interview_id, country)
            budget = ((f", thinking level {args.thinking_level}"
                       if getattr(args, "thinking_level", None) is not None
                       else f", thinking budget {args.thinking_budget}")
                      if caps.supports_reasoning_budget else ", no reasoning budget on this provider")
            one = int((len(filled) + len(transcript)) // CHARS_PER_TOKEN)
            # A scoped run re-sends the transcript once per call. Estimating one
            # call would understate `--scope each` by the number of units, which
            # is the whole reason anyone runs an estimate first.
            calls = len(scope_groups) if scope_groups else 1
            per_file = one * calls
            windows = split_windows(transcript, window_chars) if window_chars else []
            if len(windows) > 1:
                # A windowed run sends the prompt once per window and the
                # transcript once in total. Each call is estimated from what it
                # would actually carry — its own prompt, note included, and its
                # own excerpt — and it is each call, not the transcript, that
                # has to fit the model.
                sent = [build_prompt(prompt, args, interview_id, country, window=win) + wt
                        for (wt, _, _), win in zip(windows, frame_windows(transcript, windows))]
                per_file = int(sum(len(s) for s in sent) // CHARS_PER_TOKEN)
            print(f"    would send ~{per_file:,} "
                  f"tokens to {prov.name}:{prov.model}, "
                  f"{'temperature ' + str(args.temperature) if args.temperature is not None else 'no temperature set'}"
                  f"{budget}"
                  + (f" — {calls} scoped call(s) of ~{one:,} each" if calls > 1 else "")
                  + (f" — {len(windows)} windowed call(s)" if window_chars else ""))
            if len(windows) > 1:
                check_fits(model_info, max(sent, key=len), args, prov, path)
            else:
                check_fits(model_info, filled + transcript, args, prov, path)
            est_total += per_file
            est_files += 1
            continue

        # How the interview was called: windows used, and every attempt made by a
        # call that had to be asked again. Filled in by the calls themselves.
        trace = {"windows": None, "retries": []}
        if source_coding is not None:
            # No coding call. FROM_DIR's coding stands as the first round, and
            # only it: its tokens were spent by the run that made it, and are in
            # that folder's manifest, not this one.
            lines = [l for l in source_coding.read_text(encoding="utf-8").splitlines()
                     if l.strip()]
            t_in = t_out = None
            served, outcome = set(), "complete"
            if window_chars:
                trace["windows"] = len(split_windows(read_transcript(path), window_chars))
        elif scope_groups:
            lines, t_in, t_out, served, outcome = code_one_scoped(
                path, interview_id, country, prompt, args, prov, model_info,
                scope_groups, trace=trace)
        elif window_chars:
            lines, t_in, t_out, served, outcome = code_one_windowed(
                path, interview_id, country, prompt, args, prov, model_info,
                window_chars, trace=trace)
        else:
            lines, t_in, t_out, served, outcome = code_with_retry(
                path, interview_id, country, prompt, args, prov, model_info, trace=trace)
        gap_report = None
        if gap_tokens is not None:
            if lines and outcome == "complete":
                lines, g_in, g_out, g_served, gap_report = run_gap_round(
                    path, interview_id, country, prompt, args, prov, model_info, lines,
                    window_chars, gap_chars, trace=trace)
                # Gap calls are paid for like any other: they add to this
                # interview's total, never replace it.
                if g_in is not None:
                    t_in = (t_in or 0) + g_in
                if g_out is not None:
                    t_out = (t_out or 0) + g_out
                served = set(served) | g_served
                if gap_report["interrupted"]:
                    outcome = f"gap round {gap_report['summary']['outcome']}"
                    print("    ! this coding is PARTIAL: the gap round did not finish. It "
                          "is written with an .incomplete extension, so stage 2 will not "
                          "pick it up and a re-run will not treat the interview as done.")
            else:
                # A stretch no call reached is not a gap in a finished coding,
                # and asking about it would pass an unfinished coding off as one.
                why = (f"the coding did not complete ({outcome})" if lines
                       else "nothing was returned to fill")
                print(f"    note: no gap round — {why}")
                gap_report = {"summary": {"skipped": why}}
        # None means 'not reported', and must not silently become zero.
        if t_in is not None:
            total_in = (total_in or 0) + t_in
        if t_out is not None:
            total_out = (total_out or 0) + t_out
        # _findings, not json.loads per line: under --fill-gaps-only the lines
        # come from a file on disk, and one unparseable line must not crash the
        # run after the gap calls were paid for. Identical on the model's lines.
        n_find = len(_findings(lines))
        if lines and outcome == "complete":
            written = target
        elif lines:
            # A partial coding must not be able to pass as a finished one. The
            # extension keeps it out of every *.jsonl glob, so stage 2 cannot pick
            # it up by accident and a re-run does not skip the interview as done.
            written = args.out / f"{interview_id}.jsonl.incomplete"
        else:
            written = None
        if written:
            written.write_text("\n".join(lines) + "\n", encoding="utf-8")
            toks = (f"{t_in:,} in / {t_out:,} out tokens"
                    if t_in is not None and t_out is not None else "token counts not reported")
            print(f"    wrote {len(lines)} records ({n_find} findings), {toks} "
                  f"-> {written.name}")
            if outcome != "complete":
                print(f"    ! {outcome}. Saved as {written.name} so it cannot be mistaken "
                      f"for a finished coding; re-run to replace it.")
        else:
            print(f"    ! nothing usable returned ({outcome}), no file written")
        # Beside the finished coding only, so it always describes the <id>.jsonl
        # stage 2 will read. A coding written without a gap round has none, and a
        # sidecar left from a coding this one replaces would describe the wrong one.
        sidecar = args.out / f"{interview_id}.gaps.json"
        if written == target and gap_report and "gaps" in gap_report:
            _write_json_atomic(sidecar, gap_sidecar(interview_id, gap_report))
        elif written == target and sidecar.exists():
            sidecar.unlink()
            print(f"    note: removed {sidecar.name}, which described the gap round of the "
                  f"coding this one replaces")
        # The hashes travel on every row, not only at folder level. A folder is
        # coded one resumable batch at a time, and a batch resumed after the study
        # or prompt changed held interviews from two prompts under one top-level
        # hash — the provenance of all but the last batch was simply gone.
        coded.append({"interview_id": interview_id, "file": path.name,
                      "records": len(lines), "findings": n_find,
                      "outcome": outcome,
                      "written": written.name if written else None,
                      "study_config_sha256": vc.STUDY.sha256,
                      "prompt_sha256": prompt_sha,
                      # Pinned runs only: whether this interview's id went where
                      # assembly puts it (build_prompt). None when not pinned.
                      "prompt_ids_placed": ((interview_id not in PINNED_IDS_NOT_PLACED)
                                            if args.prompt else None),
                      # Which host served THIS interview. The folder-level list
                      # said a batch had been spread over several hosts but never
                      # which interview came from which, and hosts differ in
                      # quantisation — so two interviews in one folder could be
                      # different measurements with nothing to show it.
                      "served_by": sorted(served) or None,
                      # And which model build, as far as the endpoint says: the
                      # host alone cannot show a build changing behind one model
                      # id (served_build). None when the endpoint named neither.
                      "served_model": sorted(SERVED_BUILDS) or None,
                      # Per interview, so the folder total is not the only record
                      # of what was spent and a single expensive interview is
                      # visible rather than averaged away.
                      "tokens": {"prompt": t_in, "output": t_out},
                      # How many windows this interview was cut into; None when
                      # the run was not windowed.
                      "windows": trace["windows"],
                      # Every attempt of every call that had to be asked again,
                      # failed ones included — their tokens are in the total
                      # above, and a coding that took three samples is not the
                      # same evidence as one that took one. None when no call
                      # was retried.
                      "retries": trace["retries"] or None,
                      # What the gap round listed and what became of it, as
                      # counts; {"skipped": why} when the coding did not finish,
                      # None when no gap round was asked for.
                      "gap_round": gap_report["summary"] if gap_report else None})
        # After every interview, not at the end of the run. A run killed by a
        # rate limit or a Ctrl-C would otherwise leave its codings on disk with no
        # manifest at all, and the next run would skip them as 'already coded' — so
        # the interviews would stay, their provenance would not, and the folder
        # would still read as complete.
        _write_json_atomic(manifest_path,
                           manifest_doc(manifest_base, run_state(caps, args),
                                        previous, coded, args.out))
        # Nothing written and not one token reported: no request reached the
        # model. A model that answered and coded nothing does not count. A
        # degraded host that refuses every call with a 400 would otherwise let the
        # run go on through every interview, coding none of them.
        dead_streak = dead_streak + 1 if (written is None and t_in is None
                                          and t_out is None) else 0
        if dead_streak >= FAIL_FAST_INTERVIEWS:
            sys.exit(
                f"\nstopped: {dead_streak} interviews in a row got no answer from "
                f"{prov.name}:{prov.model} — every request failed before it reached "
                f"the model. The last one: {outcome[:240]}\n\n"
                f"That is the endpoint refusing requests, not the transcripts: a host "
                f"that is down, rate-limited, or reporting a wrong error. The "
                f"remaining interviews were not sent. Check the host (for OpenRouter, "
                f"the model's provider status page), then run the same command again; "
                f"interviews already coded are skipped.")
        time.sleep(args.sleep)

    if args.dry_run:
        # The per-interview estimates were printed above and then the function
        # returned, so `--dry-run` answered "does each one fit?" but never "what
        # would the whole thing cost?" — which is the question anyone runs it to
        # ask before spending.
        if est_files:
            print(f"\n{est_files} interview(s), ~{est_total:,} input tokens in total "
                  f"(~{est_total // max(est_files, 1):,} each, estimated at "
                  f"{CHARS_PER_TOKEN:g} chars per token)")
            price = pv.price_of(prov.name, prov.model)
            if price:
                floor = est_total / 1e6 * price[0]
                print(f"  input alone would be about ${floor:,.2f} at "
                      f"${price[0]:.2f}/Mtok.")
                print(f"  OUTPUT IS NOT IN THAT FIGURE and is usually the larger part: "
                      f"on the measured Gemini runs about 73% of the bill was "
                      f"reasoning tokens. Treat ${floor:,.2f} as a floor, not an "
                      f"estimate, and code ONE interview to get a real number.")
            else:
                print(f"  no published price for {prov.name}:{prov.model}, so no cost "
                      f"can be computed. Code one interview and read the cost line.")
        return

    if total_in is None and total_out is None:
        # No token count, because no call returned one — a run that coded nothing,
        # or whose every request was refused before it reached the model. Saying
        # "not reported by openrouter" blames a provider for withholding a figure
        # that was never produced.
        print("\nno tokens were reported: "
              + ("no interview was sent to the model"
                 if not coded else "no request reached it"))
    else:
        usage = pv.Usage(prompt=total_in, output=total_out)
        print("\n" + pv.cost_line(prov.name, prov.model, usage))

    if prov.name == "openrouter" and not routing:
        print("  note: routing is not pinned. One model id can be served by several "
              "upstream hosts at different quantisations, so a re-run may not be "
              "comparable. The hosts that served this run are in the manifest.")

    doc = manifest_doc(manifest_base, run_state(caps, args), previous, coded, args.out)

    # Read off the rows, so it holds even when the console warning was never seen,
    # and even for rows written before hashes were recorded per interview.
    mixed = doc["prompt_versions"]
    if len(mixed) > 1:
        print(f"  ! this folder mixes {len(mixed)} prompt versions across its interviews "
              f"({', '.join(m[:12] for m in mixed)}). Its manifest says so under "
              f"'prompt_versions'; recode with --force into a fresh --out for one batch.")

    # Before the not-coded return, so a run that codes nothing still says what the
    # folder is missing. That is the run this most often needs to be said on: the
    # interviews are all there, and 'already coded, skipping' is what hid the gap.
    orphans = doc["unattested"] or []
    if orphans:
        shown = ", ".join(orphans[:8]) + (", ..." if len(orphans) > 8 else "")
        print(f"\n  ! {len(orphans)} of {len(coded_ids_on_disk(args.out))} coded "
              f"interview(s) in {args.out} have no row in the manifest: {shown}")
        print("    The codings are on disk and usable. What is missing is the record of "
              "which model,\n    prompt and host produced them — usually a run that was "
              "interrupted before it\n    could write one. They are listed under "
              "'unattested' so no later stage reads this\n    folder as fully attested. "
              "Recode with --force if that provenance has to be citable.")
    stale = [c["interview_id"] for c in doc["interviews"]
             if c.get("written") and not (args.out / c["written"]).exists()]
    if stale:
        print(f"  note: {len(stale)} manifest row(s) name a coding that is no longer on "
              f"disk: {', '.join(stale[:8])}")

    if not coded:
        # This run coded nothing, so it has nothing to say about how the codings
        # in this folder were made — writing `doc` here would replace the folder's
        # provenance with the parameters of a run that produced no interview.
        # Only the one field this run CAN speak to is updated.
        if previous:
            if doc["unattested"] != (previous.get("unattested") or None):
                _write_json_atomic(manifest_path,
                                   {**previous, "unattested": doc["unattested"]})
                print(f"nothing new was coded; the existing manifest was left as it "
                      f"was, except to record what it cannot account for "
                      f"-> {manifest_path}")
            else:
                print("nothing was coded, so the manifest is unchanged "
                      "(it still describes the run that produced this folder)")
        elif orphans:
            # No manifest at all — which is exactly what an interrupted run used
            # to leave. Saying 'the manifest is unchanged' would name a file that
            # does not exist.
            print(f"this folder has no manifest, so nothing records how any of its "
                  f"{len(coded_ids_on_disk(args.out))} coding(s) were made. "
                  f"Re-code with --force if that provenance has to be citable.")
        else:
            print("nothing was coded and this folder has no manifest to update")
        return

    _write_json_atomic(manifest_path, doc)
    print(f"run manifest -> {manifest_path}")
    # The merged table goes beside the codings it merges. `--merge all.csv` wrote
    # it into whatever folder the command was typed in, where every run's table
    # overwrote the last one's.
    if not vc.under_wrapper():
        print("\nnext: " + vc.next_command("validate.py", args.out,
                                           "--transcripts", args.transcripts,
                                           "--merge", Path(args.out) / "all.csv"))


if __name__ == "__main__":
    main()