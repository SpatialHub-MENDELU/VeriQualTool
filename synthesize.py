#!/usr/bin/env python3
"""
synthesize.py — cross-case synthesis of one country's coded interviews.

Stage 4 (run AFTER report.py). Reads the cross-interview workbook written by
stage 3 and produces a journal-style Results document: for each of the 17
sub-questions, respondents are grouped by the substance of what they said, with
EXACT counts, qualitative quantifiers, and representative verbatim quotations
attributed by interview id and turn.

Integrity model — this is the point of the stage
------------------------------------------------
* The model proposes ONLY the grouping and the wording. It never supplies counts.
* Every count is computed in Python as the length of a validated respondent list.
* Every quotation the model uses is checked against that respondent's own verified
  quotes; a quote that does not match is replaced with a real one or dropped, and
  a misattributed quote is corrected.
* Every respondent who spoke to a sub-question is placed in exactly one group
  (leftovers go to "Other / mixed responses"), so group sizes always sum to the
  number who spoke to it.
* Only findings whose quote was verified against a respondent turn in stage 3
  are eligible. A finding whose quote was not in the transcript, or was found only
  in an interviewer turn, cannot enter the Results section at all — it is counted
  in the audit appendix instead, where it is visible rather than quietly dropped.

The distribution tables (stance, claim type, level referred) and the solutions
appendix involve no model call at all. They are counted from the coded data.

Requirements
------------
    pip install python-docx openpyxl pydantic

The model call goes through providers.py, as stage 1's does: one auth path, and
the retry behaviour is the one already proven on the coding stage. Pydantic is
kept only to validate what comes back.

Which model writes it
---------------------
The same run profiles stage 1 uses. Nothing about cross-case synthesis is
Gemini-specific, so a researcher holding one vendor's key can code a whole
corpus and also write it up.

    set GEMINI_API_KEY=your-key          # or GOOGLE_API_KEY, or --api-key
    set OPENROUTER_API_KEY=your-key      # for any model_configs/openrouter-*.json

Usage
-----
    python synthesize.py ./reports --out ./results
    python synthesize.py ./reports --out ./results --model gemini-2.5-pro
    python synthesize.py ./reports --out ./results --profile openrouter-gpt-6-astra
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Dict, List, Optional

from openpyxl import load_workbook
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from pydantic import BaseModel, Field

import core as vc
import providers as pv
from core import LOCALE as L, SUBQ, SUBQ_LABEL, UNIT_TITLE

# Matches code_interviews.py's default, so one model is reported for the whole pipeline.
# Stage 4 supplies only groupings and wording — every count is computed in Python —
# but a paper that names two different models for one corpus invites the question.
DEFAULT_MODEL = "gemini-3.1-pro-preview"
# The folder stage 3 prints in its `next:` line. The two must agree, or following
# the printed command and running the bare command would produce two different
# folders, and the second run would look like it had written nothing.
DEFAULT_OUTPUT_DIR = "results"
DEFAULT_TIMEOUT = 300
MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 15
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

GREY = RGBColor(0x66, 0x66, 0x66)
WARN_RED = RGBColor(0xC0, 0x00, 0x00)

# See the note in report.py: the timestamp is the only non-deterministic
# content in the document, and --now pins it for byte-for-byte comparison.
GENERATED_AT: Optional[str] = None


def _generated_at() -> str:
    return GENERATED_AT if GENERATED_AT is not None else f"{datetime.now():%Y-%m-%d %H:%M}"


# --------------------------------------------------------------------------- #
# Read stage-3 results back from the workbook
# --------------------------------------------------------------------------- #

def left_incomplete(xlsx_path: Path) -> List[str]:
    """The interviews stage 3 recorded as left out because their coding did not
    finish, from the manifest it writes beside the workbook. Empty when there is
    no manifest, or one written before stage 3 recorded this."""
    try:
        man = json.loads(xlsx_path.with_name("_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    left = man.get("left_incomplete") if isinstance(man, dict) else None
    return [str(x) for x in left] if isinstance(left, list) else []


def resolve_summary_path(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_dir():
        # Named for the study, so pointing stage 4 at a folder finds the workbook
        # that this study's stage 3 wrote, not one left over from another.
        import report as _rep
        cand = path / _rep.SUMMARY_FILENAME
        if cand.exists():
            return cand
        xlsx = sorted(path.glob("*.xlsx"))
        if xlsx:
            return xlsx[0]
        raise FileNotFoundError(f"No .xlsx summary found in {path}")
    if path.exists():
        return path
    raise FileNotFoundError(f"Summary file not found: {path}")


def load_findings(xlsx_path: Path, allow_unchecked: bool):
    """Return (findings, interviews, excluded_counter).

    `findings` holds only the rows eligible for the Results text. Everything the
    verification stage rejected is counted in `excluded` and reported in the audit
    appendix, never silently discarded.
    """
    wb = load_workbook(str(xlsx_path), read_only=True)
    if "Findings" not in wb.sheetnames:
        raise ValueError("Workbook has no 'Findings' sheet — is this the stage-3 summary?")
    ws = wb["Findings"]

    rows = ws.iter_rows(values_only=True)
    header = [str(h) if h is not None else "" for h in next(rows)]
    col = {name: i for i, name in enumerate(header)}
    need = ["interview_id", "subq", "finding", "quote", "quote_en", "quote_loc",
            "verification", "verification_code", "stance", "claim_type", "level_referred", "is_solution",
            "finding_id", "flags"]
    missing = [c for c in need if c not in col]
    if missing:
        raise ValueError(f"'Findings' sheet is missing column(s): {missing}")

    # Admissibility rides on the machine column `verification_code`, never on the
    # display text, which stage 3 localises.

    # The CORPUS ROSTER, from the Validation sheet — one row per interview stage 3
    # saw, whether or not it produced any finding. Built from the Findings sheet
    # alone, an interview that coded nothing has no rows at all, so it silently
    # leaves the roster and EVERY "n of TOTAL" in the Results section is computed
    # against a denominator that is quietly too small. A respondent who was asked
    # and said nothing usable is data — the whole point of the silent-count is to
    # say how many did not raise a theme, and a roster built from findings drops exactly those.
    roster: List[str] = []
    if "Validation" in wb.sheetnames:
        vrows = wb["Validation"].iter_rows(values_only=True)
        vhead = [str(h) if h is not None else "" for h in next(vrows, ())]
        if "Interview" in vhead:
            vi = vhead.index("Interview")
            for vr in vrows:
                if vr and vi < len(vr) and vr[vi]:
                    iid = str(vr[vi]).strip()
                    if iid and iid not in roster:
                        roster.append(iid)
    else:
        print("  ! this workbook has no 'Validation' sheet; the corpus roster is being "
              "taken from the findings themselves, so an interview that produced no "
              "finding is missing from every denominator. Re-run stage 3.",
              file=sys.stderr)

    accepted, interviews, excluded, taken = [], [], Counter(), Counter()
    seen = set()
    ok_states = {"verified", "verified_redacted"} | ({"no_transcript"} if allow_unchecked else set())

    for row in rows:
        if row is None or not row[col["interview_id"]]:
            continue
        rec = {k: (row[col[k]] if col[k] < len(row) else None) for k in need}
        iid = str(rec["interview_id"]).strip()
        if iid not in seen:
            seen.add(iid)
            interviews.append(iid)
        state = str(rec.get("verification_code")).strip()
        if state not in ok_states:
            excluded[state or "unknown"] += 1
            continue
        taken[state] += 1
        rec["interview_id"] = iid
        rec["subq"] = str(rec["subq"] or "").strip()
        accepted.append(rec)

    facts = _corpus_facts(wb)
    wb.close()

    # The roster wins where it exists. Anything the Findings sheet mentions that
    # the roster does not is still kept — a workbook should not be able to lose an
    # interview either way — but the disagreement is reported, because it means
    # the two sheets describe different corpora.
    if roster:
        silent = [i for i in roster if i not in seen]
        stray = [i for i in interviews if i not in roster]
        interviews = list(dict.fromkeys(roster + stray))
        if silent:
            print(f"  {len(silent)} interview(s) produced no admissible finding and are "
                  f"counted in every denominator: {', '.join(sorted(silent, key=vc.natural_key))}")
        if stray:
            print(f"  ! {len(stray)} interview(s) appear in Findings but not in "
                  f"Validation: {', '.join(stray)}. The workbook's two sheets disagree "
                  f"about which interviews exist.", file=sys.stderr)

    interviews.sort(key=vc.natural_key)
    return accepted, interviews, excluded, taken, facts


def _corpus_facts(wb) -> Dict[str, str]:
    """Where the interviews were done and what language they are in.

    Read out of the Profiles sheet rather than configured, because both are
    properties of THIS corpus, not of the study: the same guide covers four
    countries here, so no sentence may name one country as a literal in a module
    all four of them share.

    Codes stay codes in the data; only this display path turns PL into Poland.
    A workbook with no Profiles sheet yields nothing and the templates fall back,
    rather than this becoming a reason the Results cannot be written.
    """
    out: Dict[str, str] = {}
    if "Profiles" not in wb.sheetnames:
        return out
    ws = wb["Profiles"]
    rows = ws.iter_rows(values_only=True)
    try:
        header = [str(h) if h is not None else "" for h in next(rows)]
    except StopIteration:
        return out
    # Stage 3 titles the header for a human — report replaces each '_'
    # with a space — while this lookup uses the schema's field names, so
    # 'transcript lang' would never match 'transcript_lang'. 'country' matches
    # only because it has no underscore in it. Normalising on READ handles both
    # without touching a single byte of the workbook.
    col = {str(name).strip().replace(" ", "_"): i for i, name in enumerate(header)}
    seen = {"country": [], "transcript_lang": []}
    for row in rows:
        if row is None:
            continue
        for f in seen:
            i = col.get(f)
            if i is not None and i < len(row) and row[i]:
                v = str(row[i]).strip()
                if v and v not in seen[f]:
                    seen[f].append(v)
    if seen["country"]:
        out["site"] = _join(L.country(c) for c in seen["country"])
    if seen["transcript_lang"]:
        out["language"] = _join(L.language(c) for c in seen["transcript_lang"])
    return out


def _join(items) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return L.t("list.join", head=", ".join(items[:-1]), last=items[-1])


def gather_subq(findings: List[dict], subq: str) -> List[dict]:
    """One entry per respondent who spoke to this sub-question."""
    by_iid: Dict[str, dict] = {}
    for f in findings:
        if f["subq"] != subq:
            continue
        e = by_iid.setdefault(f["interview_id"],
                              {"id": f["interview_id"], "findings": [], "quotes": []})
        e["findings"].append(str(f["finding"] or ""))
        qen = str(f["quote_en"] or "").strip()
        if qen:
            e["quotes"].append({"en": qen,
                                "orig": str(f["quote"] or "").strip(),
                                "loc": str(f["quote_loc"] or "").strip()})
    return [by_iid[k] for k in sorted(by_iid, key=vc.natural_key)]


# --------------------------------------------------------------------------- #
# Model synthesis (grouping + wording only)
# --------------------------------------------------------------------------- #

class Group(BaseModel):
    label: str = Field(description="Short descriptive label for the group (a noun phrase).")
    interviews: List[str] = Field(description="Interview ids of the respondents in this group.")
    exemplar_interview: str = Field(description="Interview id of the respondent whose quote is used.")
    exemplar_quote: str = Field(description="One quote copied EXACTLY from that respondent's provided quotes.")


class SubqSynthesis(BaseModel):
    overview: str = Field(description="1-2 sentence qualitative overview of the main themes, with NO numbers.")
    groups: List[Group]
    divergence: str = Field(default="", description="Optional 1 sentence on outliers or contradictions, with NO numbers.")


SYNTHESIS_TEMPLATE = Path(__file__).resolve().parent / "prompt_tmpl" / "synthesis.md.tmpl"


def synthesis_instruction(site: Optional[str] = None) -> str:
    """The stage-4 model instruction, with the study's own identity in it.

    Nothing study-specific is written into the source, which several studies
    share: the project comes from the config, and the country comes from the
    corpus itself.

    The instruction stays in English whatever the report language: models follow
    English instructions more reliably, and the instruction is not a deliverable.
    What the model WRITES has to follow the report, so a non-English pack adds one
    line asking for its own language. For an English pack that line is empty and
    the text is the unchanged English instruction.
    """
    subject = vc.STUDY.synthesis_field + (f" in {site}" if site else "")
    lang = ""
    if L.id != "en" and L.has("synthesis.output_language"):
        lang = L.t("synthesis.output_language")
    return Template(SYNTHESIS_TEMPLATE.read_text(encoding="utf-8")).substitute(
        project=vc.STUDY.title, short_name=vc.STUDY.short_name,
        subject=subject, output_language_line=lang)


SYNTHESIS_INSTRUCTION = synthesis_instruction()


# Hand-written rather than derived from the pydantic model: Gemini's
# responseSchema takes an OpenAPI subset and rejects the $ref/$defs that
# model_json_schema() emits for a nested model.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "interviews": {"type": "array", "items": {"type": "string"}},
                    "exemplar_interview": {"type": "string"},
                    "exemplar_quote": {"type": "string"},
                },
                "required": ["label", "interviews", "exemplar_interview", "exemplar_quote"],
            },
        },
        "divergence": {"type": "string"},
    },
    "required": ["overview", "groups", "divergence"],
}


# The variable each provider's key is read from, when the run profile does not
# name one itself. Gemini accepts either of two names.
KEY_ENV = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
           "openrouter": ("OPENROUTER_API_KEY",),
           "openai": ("OPENAI_API_KEY",)}


def resolve_key(spec: dict, api_key: Optional[str]) -> str:
    """The API key, from the variable this provider names. A local model needs none."""
    if api_key:
        return api_key
    # auth_mode "google_adc" carries no key: the token is fetched from Google
    # Application Default Credentials at request time and refreshed mid-run.
    # Demanding GEMINI_API_KEY here made the shipped Vertex config — the
    # documented PRIMARY path — impossible to run on a machine set up exactly
    # as its own instructions say.
    if spec.get("auth_mode") == "google_adc":
        return ""
    named = spec.get("api_key_env")
    names = (named,) if named else KEY_ENV.get(spec.get("provider", "gemini"), ())
    if not names:
        return ""                       # ollama, vLLM: no key, legitimately
    for n in names:
        key = os.environ.get(n, "")
        if key:
            return key
    sys.exit(f"set {names[0]} in the environment, or pass --api-key "
             f"(the key for provider {spec.get('provider', 'gemini')!r})")


def resolve_provider(profile, provider, model, base_url, api_key, timeout, dry_run):
    """Build stage 4's provider from the same run profiles stage 1 uses.

    Nothing about cross-case synthesis is Gemini-specific, so a researcher
    holding only an OpenRouter key can code a corpus and also write it up.

    Returned alongside the provider is the spec, so the run can say what wrote it.
    """
    spec: dict = {}
    if profile:
        try:
            spec, _ = pv.load_profile(profile)
        except pv.ProviderError as e:
            sys.exit(str(e))
    # One merge, shared with stages 1 and -1. The profile's sampling must be
    # honoured: the three shipped configs that say `"top_p": null` — because the
    # model rejects it — would otherwise be sent topP anyway and this stage could
    # not run on them at all.
    # timeout goes in overrides, not defaults: as a default a config's own
    # timeout would win, so --timeout 1200 against a config saying 60 would
    # abandon the call after a minute with nothing printed to say the flag was
    # discarded.
    # None means the flag was not given, and then the config's value stands.
    spec, _sampling = pv.resolve_spec(
        spec,
        overrides={"provider": provider, "model": model, "base_url": base_url,
                   "timeout": timeout},
        defaults={"provider": "gemini", "model": DEFAULT_MODEL,
                  "timeout": DEFAULT_TIMEOUT})
    if dry_run:
        return None, spec
    spec["api_key"] = resolve_key(spec, api_key)
    try:
        return pv.build(spec), spec
    except pv.ProviderError as e:
        sys.exit(str(e))


def call_model(prov, system: str, user: str, max_tokens: Optional[int] = None) -> str:
    """One structured-output request at temperature 0. Returns the JSON text.

    The Gemini request shape is unchanged: system instruction plus responseSchema,
    and no maxOutputTokens — verified to serialise byte-identically to what this
    stage sent before. An endpoint that cannot take a schema is sent none, and the
    instruction asks for JSON in words; the model's reply is validated against the
    schema either way, so a weaker structured-output tier costs a retry, never a
    silently unvalidated Results section.
    """
    try:
        resp = prov.generate(
            pv.GenRequest(messages=[pv.Msg("user", user)], system=system,
                          json_schema=RESPONSE_SCHEMA, max_output_tokens=max_tokens,
                          **pv.sampling_of(prov)),
            on_retry=lambda code, wait: print(f"    HTTP {code}, retrying in {wait}s"))
    except pv.ProviderError as e:
        if "HTTP 404" in str(e):
            sys.exit(f"{e}\n\nThat model id is not available to this key. Run:\n"
                     f"    python code_interviews.py --provider {prov.name} --list-models\n"
                     f"and pass a listed id to --model.")
        raise RuntimeError(str(e))
    if resp.finish == "error" or not resp.text.strip():
        raise RuntimeError(f"no usable response (finish={resp.provider_finish!r})")
    return resp.text


# Each step of what a sub-question's request is cut to when the host says it
# is longer than the model's context: (findings, quotes, characters per quote,
# characters per finding) kept per respondent; None keeps all. A quote is cut
# from its end, so what is sent is still the start of the respondent's own
# verified quote, and an exemplar the model copies from it is still matched
# against the whole quote — what reaches the document is always that.
COMPACTION = [(None, None, None, None), (8, 3, 300, 300), (4, 1, 200, 200)]

_TOO_LONG = re.compile(r"(?i)context.length|context_length|maximum context|"
                       r"longer than the model|too many tokens|prompt is too long")


def _cut(s: str, n: Optional[int]) -> str:
    return s if n is None or len(s) <= n else s[:n].rstrip() + " ..."


def synthesis_request(subq: str, participants: List[dict], n_silent: int,
                      step=COMPACTION[0]) -> str:
    """The user turn for one sub-question, at one step of COMPACTION."""
    n_find, n_quote, q_chars, f_chars = step
    lines = []
    for p in participants:
        quotes = " | ".join(f"'{_cut(q['en'], q_chars)}'"
                            for q in p["quotes"][:n_quote]) or "(no quote available)"
        found = "; ".join(_cut(f, f_chars) for f in p["findings"][:n_find])
        lines.append(f"[{p['id']}] Findings: {found}  Quotes: {quotes}")
    return (
        f"SUB-QUESTION {subq}: {SUBQ_LABEL[subq]}\n"
        f"(Part of {UNIT_TITLE[vc.GUIDE.section_of(subq)]})\n\n"
        f"RESPONDENTS WHO SPOKE TO THIS ({len(participants)}). Each line is one respondent — "
        f"[interview id] their coded findings, then their verbatim quotes in English:\n"
        + "\n".join(lines)
        + f"\n\n({n_silent} other respondent(s) did not raise this sub-question at all.)\n\n"
        "Cluster the respondents into meaningful groups as instructed, and return JSON."
    )


def generate_synthesis(prov, subq: str, participants: List[dict],
                       n_silent: int, instruction: Optional[str] = None,
                       max_tokens: Optional[int] = None) -> SubqSynthesis:
    """One grouping call for one sub-question.

    A sub-question many respondents spoke to at length can make a request the
    host refuses as longer than the model's context — on the Bologna example two
    of ten did, and their analytical text was lost. Refused that way, the request
    is sent again cut to the next step of COMPACTION, and the log says what was
    cut. Any other error is raised as before.
    """
    for k, step in enumerate(COMPACTION):
        contents = synthesis_request(subq, participants, n_silent, step)
        try:
            text = call_model(prov, instruction or SYNTHESIS_INSTRUCTION, contents,
                              max_tokens)
        except RuntimeError as e:
            if not _TOO_LONG.search(str(e)) or k == len(COMPACTION) - 1:
                raise
            nxt = COMPACTION[k + 1]
            print(f"    ! the host refused this request as longer than the model's "
                  f"context ({len(contents):,} characters). Sending it again with at most "
                  f"{nxt[0]} finding(s) and {nxt[1]} quote(s) per respondent, cut to "
                  f"{nxt[2]} characters each.")
            continue
        if k:
            print("    note: this sub-question was grouped from a shortened request; "
                  "the counts and quotations in the document are unaffected.")
        return SubqSynthesis.model_validate_json(text)
    raise RuntimeError("unreachable")


# --------------------------------------------------------------------------- #
# Verification + deterministic rendering
# --------------------------------------------------------------------------- #

def _match_quote(candidate: str, pool: List[dict]) -> Optional[dict]:
    """Return the respondent's own quote that `candidate` corresponds to, or None.

    Matching is tolerant of whitespace, case and quotation-mark style — the same
    folding the transcript verification uses — so a faithful quote is not rejected
    on typography. It is not tolerant of changed words: what gets printed is
    always the respondent's verified quote, never the model's rendering of it.
    """
    cand = vc._norm_needle(candidate)
    if not cand:
        return None
    for q in pool:
        if cand in vc._norm_needle(q["en"]):
            return q
    return None


def verify_groups(synth: SubqSynthesis, participants: List[dict]) -> List[dict]:
    """Drop unknown respondents, enforce a clean partition, and validate each
    exemplar quote against the cited respondent's verified quotes."""
    by_id = {p["id"]: p for p in participants}
    used: set = set()
    groups: List[dict] = []

    for g in synth.groups:
        ids = [i for i in g.interviews if i in by_id and i not in used]
        used.update(ids)
        if not ids:
            continue

        quote, qid = None, None
        if g.exemplar_interview in ids:
            quote = _match_quote(g.exemplar_quote, by_id[g.exemplar_interview]["quotes"])
            if quote:
                qid = g.exemplar_interview
        if quote is None:                      # fall back to a real quote from the group
            for i in ids:
                if by_id[i]["quotes"]:
                    quote, qid = by_id[i]["quotes"][0], i
                    break

        groups.append({"label": (g.label or "").strip() or "Responses",
                       "ids": ids, "quote": quote, "quote_id": qid})

    leftovers = [p["id"] for p in participants if p["id"] not in used]
    if leftovers:
        quote, qid = None, None
        for i in leftovers:
            if by_id[i]["quotes"]:
                quote, qid = by_id[i]["quotes"][0], i
                break
        groups.append({"label": L.t("results.group.other"),
                       "ids": leftovers, "quote": quote, "quote_id": qid})
    return groups


# The quantifier scale. The CUTS
# are the method and stay here: a study that could move them could describe the
# same ratio as 'most' or as 'several', and no two corpora would compare. Only
# the words come from the locale pack.
QUANTIFIER_CUTS = ((0.85, "nearly_all"), (0.60, "most"), (0.40, "about_half"),
                   (0.20, "several"), (0.08, "a_few"))


def _quantifier(n: int, base: int) -> str:
    if n == 1:
        return L.quantifier("one")
    if n == 2:
        return L.quantifier("two")
    f = n / base
    for cut, name in QUANTIFIER_CUTS:
        if f >= cut:
            return L.quantifier(name)
    return L.quantifier("a_small_number")


def count_phrase(n: int, base: int) -> str:
    if base <= 0:
        return str(n)
    if n == base:
        return L.t("quantifier.all", n=n)
    return L.t("quantifier.phrase", word=_quantifier(n, base), n=n, base=base)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def synthesize_subq(prov, subq: str, findings: List[dict],
                    interviews: List[str], instruction: Optional[str] = None,
                    max_tokens: Optional[int] = None) -> dict:
    """`prov=None` renders the document structure without calling the model at all —
    used by the test path, and by a dry run to see coverage before spending credits."""
    participants = gather_subq(findings, subq)
    n_silent = len(interviews) - len(participants)
    if participants and prov is not None:
        synth = generate_synthesis(prov, subq, participants, n_silent, instruction,
                                   max_tokens)
        groups = verify_groups(synth, participants)
        overview = (synth.overview or "").strip()
        divergence = (synth.divergence or "").strip()
    else:
        groups, overview, divergence = [], "", ""
    return {"groups": groups, "overview": overview, "divergence": divergence,
            "participants": participants, "silent": n_silent, "total": len(interviews)}


# --------------------------------------------------------------------------- #
# Results document
# --------------------------------------------------------------------------- #

def make_document() -> Document:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    return doc


def _small(paragraph, text: str, colour=GREY, size=9):
    r = paragraph.add_run(text)
    r.italic = True
    r.font.size = Pt(size)
    r.font.color.rgb = colour
    return r


def _superscript(paragraph, text: str) -> None:
    r = paragraph.add_run(text)
    r.font.superscript = True


def _block_quote(doc, quote: dict, attribution: str):
    try:
        p = doc.add_paragraph(style="Quote")
    except KeyError:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.right_indent = Inches(0.5)
    p.add_run(quote["en"])
    loc = f", {quote['loc']}" if quote.get("loc") and quote["loc"] != "unspecified" else ""
    p.add_run(f" ({attribution}{loc})")
    if quote.get("orig") and quote["orig"] != quote["en"]:
        o = doc.add_paragraph()
        o.paragraph_format.left_indent = Inches(0.5)
        o.paragraph_format.right_indent = Inches(0.5)
        _small(o, quote["orig"], GREY, size=9)
    return p


def _distribution_table(doc, rows: List[tuple], headers: List[str]):
    table = doc.add_table(rows=1, cols=len(headers))
    try:
        table.style = "Light Grid Accent 1"
    except KeyError:
        pass
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
        for run in table.rows[0].cells[i].paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    return table


def build_results_doc(interviews: List[str], findings: List[dict],
                      synth_by_subq: Dict[str, dict], excluded: Counter,
                      model_name: str, source: Path, n_unchecked: int = 0,
                      facts: Optional[Dict[str, str]] = None,
                      left_incomplete: Optional[List[str]] = None) -> Document:
    facts = facts or {}
    doc = make_document()
    doc.add_heading(L.t("results.heading"), level=0)

    total = len(interviews)
    _small(doc.add_paragraph(),
           L.t("results.header", source=source.name, model=model_name,
               generated=_generated_at()))

    # Where the interviews were done and what language they are in are FACTS ABOUT
    # THE CORPUS, read back out of it, not settings. The paragraph they feed used
    # to name Poland outright, in the source, in a module shared by four countries.
    doc.add_paragraph(L.t(
        "results.intro" if vc.GUIDE.renders_sections else "results.intro_flat",
        interviews=L.n("results.interviews", total),
        site=facts.get("site") or L.t("results.site.unknown"),
        project=vc.STUDY.title,
        sections=L.word(len(vc.GUIDE.sections)),
        code_count=len(SUBQ),
        source_language=facts.get("language") or L.language("other")))
    if n_unchecked:
        p = doc.add_paragraph()
        r = p.add_run(L.n("results.unverified", n_unchecked))
        r.bold = True
        r.font.color.rgb = WARN_RED
    else:
        _small(doc.add_paragraph(), L.t("results.verified_note"))
    if left_incomplete:
        p = doc.add_paragraph()
        r = p.add_run(L.n("results.left_out", len(left_incomplete),
                          ids=", ".join(left_incomplete),
                          total=L.n("results.interviews", total)))
        r.bold = True
        r.font.color.rgb = WARN_RED

    notes: List[str] = []

    for unit in vc.GUIDE.sections:
        if vc.GUIDE.renders_sections:
            doc.add_heading(UNIT_TITLE[unit], level=1)
        for subq in vc.GUIDE.codes_in(unit):
            doc.add_heading(f"{subq} — {SUBQ_LABEL[subq]}", level=2)
            e = synth_by_subq[subq]
            n_spoke = len(e["participants"])

            if n_spoke == 0:
                doc.add_paragraph(L.t("results.none_addressed", total=total))
                continue

            if e["overview"]:
                doc.add_paragraph(e["overview"])

            for g in e["groups"]:
                n = len(g["ids"])
                para = doc.add_paragraph()
                para.add_run(f"{g['label'].rstrip('.')}. ").bold = True
                if n == 1:
                    para.add_run(L.t("results.group.single", id=g["ids"][0]))
                else:
                    para.add_run(L.t("results.group.several",
                                     phrase=_cap(count_phrase(n, total))))
                    notes.append(", ".join(g["ids"]))
                    _superscript(para, str(len(notes)))
                if g["quote"] and g["quote_id"]:
                    _block_quote(doc, g["quote"], g["quote_id"])

            if e["divergence"]:
                doc.add_paragraph(e["divergence"])

            cov = doc.add_paragraph()
            _small(cov, L.t("results.coverage", n=n_spoke, total=total,
                            silent=L.t("results.coverage.silent", n=e["silent"])
                            if e["silent"] else ""))

    # ------------------------------------------------------------------ Notes
    if notes:
        doc.add_page_break()
        doc.add_heading(L.t("results.notes.heading"), level=1)
        _small(doc.add_paragraph(), L.t("results.notes.lead"))
        for i, lst in enumerate(notes, 1):
            p = doc.add_paragraph()
            p.add_run(f"{i}. ").bold = True
            p.add_run(lst)

    # ------------------------------------------------- Appendix A: solutions
    doc.add_page_break()
    doc.add_heading(L.t("results.appendix_a.heading"), level=1)
    _small(doc.add_paragraph(), L.t("results.appendix_a.lead"))
    solutions = [f for f in findings if str(f.get("is_solution")).strip().lower() in ("true", "1")]
    if not solutions:
        doc.add_paragraph(L.t("results.appendix_a.none"))
    else:
        by_sq = defaultdict(list)
        for f in solutions:
            by_sq[f["subq"]].append(f)
        for subq in SUBQ:
            if subq not in by_sq:
                continue
            doc.add_heading(f"{subq} — {SUBQ_LABEL[subq]}", level=2)
            for f in by_sq[subq]:
                p = doc.add_paragraph(style="List Bullet")
                p.add_run(str(f["finding"] or ""))
                _small(p, f"  ({f['interview_id']}, {f.get('quote_loc') or 'unspecified'})",
                       GREY, size=9)

    # -------------------------------------- Appendix B: coverage and coding
    doc.add_page_break()
    doc.add_heading(L.t("results.appendix_b.heading"), level=1)
    # The rule is GENERATED from the same thresholds cov_for() uses. A hand-written
    # sentence would be free to disagree with the code it describes — in an
    # appendix whose whole purpose is to state how the numbers above it were
    # produced.
    _small(doc.add_paragraph(),
           L.t("results.appendix_b.lead", rule=vc.STUDY.describe_coverage_rule()))

    doc.add_heading(L.t("results.appendix_b.coverage_heading"), level=2)
    rows = []
    for subq in SUBQ:
        e = synth_by_subq[subq]
        n_f = sum(1 for f in findings if f["subq"] == subq)
        rows.append((subq, SUBQ_LABEL[subq], len(e["participants"]), e["silent"], n_f,
                     vc.cov_for(n_f)))
    _distribution_table(doc, rows,
                        [L.t("table.subquestion"), L.t("table.topic"),
                         L.t("table.respondents"), L.t("table.not_raised_with"),
                         L.t("table.findings"), L.t("table.corpus_coverage")])

    for field in ("stance", "claim_type", "level_referred"):
        doc.add_heading(L.t("results.appendix_b.by_unit",
                            field=L.t("field." + field)), level=2)
        values = sorted({str(f.get(field) or "unspecified") for f in findings})
        rows = []
        for unit in vc.GUIDE.sections:
            # Compare the whole section id: a [:1] prefix would silently return zeros for
            # any section id longer than one character — a table of zeros in a
            # Results appendix.
            sub = [f for f in findings if vc.GUIDE.section_of(f["subq"]) == unit]
            c = Counter(str(f.get(field) or "unspecified") for f in sub)
            rows.append((L.t("table.unit", id=unit), *[c.get(v, 0) for v in values], len(sub)))
        total_c = Counter(str(f.get(field) or "unspecified") for f in findings)
        rows.append((L.t("table.all_units"), *[total_c.get(v, 0) for v in values], len(findings)))
        _distribution_table(doc, rows, ["", *values, L.t("table.total")])

    # ---------------------------------------------- Appendix C: audit trail
    doc.add_page_break()
    doc.add_heading(L.t("results.appendix_c.heading"), level=1)
    doc.add_paragraph(L.t(
        "results.appendix_c.unchecked" if n_unchecked else "results.appendix_c.checked",
        findings=L.n("results.findings", len(findings)),
        interviews=L.n("results.plain_interviews", total)))
    if excluded:
        p = doc.add_paragraph()
        r = p.add_run(L.t("results.excluded.heading"))
        r.bold = True
        for state, n in excluded.most_common():
            b = doc.add_paragraph(style="List Bullet")
            b.add_run(L.t("results.excluded.item", n=n, state=state))
        _small(doc.add_paragraph(), L.t("results.excluded.note"))
    else:
        doc.add_paragraph(L.t("results.excluded.none"))

    doc.add_heading(L.t("results.respondents.heading"), level=2)
    doc.add_paragraph(", ".join(interviews))

    return doc


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def degraded_notice(failed: List[str], first_error: str) -> str:
    """The warning a Results document carries when synthesis calls failed.

    Written into the document rather than only printed, because the .docx is what
    gets mailed to a co-author, and a terminal that has scrolled away is not a
    provenance record.
    """
    whole = len(failed) == len(SUBQ)
    what = ("None of the analytical text in this document was generated: all "
            f"{len(failed)} grouping calls to the model failed."
            if whole else
            f"{len(failed)} of {len(SUBQ)} grouping calls to the model failed, so the "
            f"following sub-question(s) have no analytical text: {', '.join(failed)}.")
    return ("INCOMPLETE — READ BEFORE USING. " + what + " The counts, the quotations "
            "and the appendices below are real: they were computed from the coding "
            "and every quotation was verified against its transcript. What is missing "
            "is the interpretation that normally accompanies them, so any empty "
            "section is an absent answer rather than an absence of evidence. "
            f"First error: {first_error}")


def run(summary: str, out_dir: str, model: Optional[str], api_key: Optional[str],
        sleep: float, allow_unchecked: bool, dry_run: bool = False,
        expect: Optional[str] = None, profile: Optional[str] = None,
        provider: Optional[str] = None, base_url: Optional[str] = None,
        timeout: Optional[int] = None) -> None:
    xlsx_path = resolve_summary_path(summary)
    findings, interviews, excluded, taken, facts = load_findings(xlsx_path, allow_unchecked)
    # The country comes from the corpus, so the model is told which one it is
    # reading rather than being told it is always Poland.
    instruction = synthesis_instruction(facts.get("site"))
    if not interviews:
        raise SystemExit(f"No interviews parsed from {xlsx_path}.")
    if not findings:
        raise SystemExit(
            f"No verified findings in {xlsx_path}. Every finding failed quote verification, "
            f"or stage 3 was run without --transcripts. Re-run report.py with "
            f"--transcripts, or pass --allow-unchecked to synthesize unverified material "
            f"(the Results document will say on its face that nothing was checked).")

    n_unchecked = taken["no_transcript"]
    print(f"Loaded {len(findings)} findings from {len(interviews)} interview(s) "
          f"({xlsx_path.name}).")
    left = left_incomplete(xlsx_path)
    if left:
        print(vc.incomplete_warning(left, len(interviews)))
        print("  The Results document says so on its first page.")
    if n_unchecked:
        print(f"  ! {n_unchecked} of them were never checked against a transcript — "
              f"the Results document will say so on its first page")
    for state, n in excluded.most_common():
        print(f"  excluded {n} finding(s): {state}")

    complaints = vc.check_expected(interviews, expect)
    if complaints:
        for msg in complaints:
            print(f"  ! {msg}", file=sys.stderr)
        sys.exit(f"\nRefusing to synthesize: every figure in the Results section would be "
                 f"computed as 'n of {len(interviews)}'. Code the missing interview(s) and "
                 f"re-run stage 3, or drop --expect if the batch really is complete.")

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    prov, spec = resolve_provider(profile, provider, model, base_url, api_key,
                                  timeout, dry_run)
    if dry_run:
        print("dry run: no API call will be made; the document is built with the "
              "counts and appendices but no grouping text.")
    else:
        print(f"synthesis model: {spec['provider']}:{spec['model']}")

    # An explicit output cap, from the model config, on every endpoint but
    # Gemini's: sent no max_tokens, an OpenAI-compatible host may reserve its own
    # default — up to the model's whole output limit — and refuse a long request
    # as too long for the context. Gemini's request carries no such cap.
    out_cap = spec.get("max_tokens") if spec.get("provider") != "gemini" else None
    synth_by_subq: Dict[str, dict] = {}
    failed: List[str] = []
    first_error = ""
    for i, subq in enumerate(SUBQ, 1):
        n = len(gather_subq(findings, subq))
        print(f"[{i}/{len(SUBQ)}] {subq}: {n} respondent(s)"
              + ("" if n and not dry_run else " — no call"))
        try:
            synth_by_subq[subq] = synthesize_subq(prov, subq, findings, interviews,
                                                  instruction, out_cap)
        except Exception as ex:
            print(f"    ERROR on {subq}: {ex}", file=sys.stderr)
            failed.append(subq)
            first_error = first_error or " ".join(str(ex).split())[:300]
            participants = gather_subq(findings, subq)
            synth_by_subq[subq] = {"groups": [], "overview": "", "divergence": "",
                                   "participants": participants,
                                   "silent": len(interviews) - len(participants),
                                   "total": len(interviews)}
        # `prov is not None` is how this stage spells 'a call was actually made':
        # resolve_provider returns None for --dry-run. --sleep is exactly the flag
        # a dedicated Google account on a per-minute quota reaches for, so the
        # guard must not depend on anything bound only on the non-sleep path.
        if sleep and prov is not None and i < len(SUBQ):
            time.sleep(sleep)

    # spec["model"], not `model`: the flag is None unless --model was given, so
    # the Results document's provenance line would read "Grouping model: None" on
    # both the default path and the --profile path — every run anyone would
    # actually make. The one thing that line exists to record would be missing.
    doc = build_results_doc(interviews, findings, synth_by_subq, excluded,
                            spec.get("model") or model,
                            xlsx_path, n_unchecked, facts, left)
    # Named for the study, like stage 3's workbook. A fixed project prefix would
    # let two studies synthesized into one folder overwrite each other, and the
    # file a researcher opened would claim to belong to a project they had never run.
    # A failed grouping call substitutes an EMPTY synthesis and carries on, so a
    # run where every call failed produces a document with real counts, real
    # quotations and no analytical text — structurally identical to a --dry-run
    # document and listed by the wrapper as a deliverable. The file has to say on
    # its face what it is, because the file is what leaves the folder.
    if failed and not dry_run:
        doc.paragraphs[0].insert_paragraph_before(degraded_notice(failed, first_error))
    target = out / f"{vc.STUDY.id}_results_synthesis.docx"
    doc.save(str(target))
    print(f"\nSaved Results document -> {target}")
    if failed and not dry_run:
        whole = len(failed) == len(SUBQ)
        print(f"\n  ! {'EVERY' if whole else len(failed)} grouping call(s) failed"
              f"{' — ' + ', '.join(failed) if not whole else ''}.")
        print("  ! The counts, quotations and appendices in that document are real "
              "and come from the verified coding.")
        print(f"  ! {'No' if whole else 'Some'} analytical text was generated"
              f"{'' if whole else ' for those sub-questions'}, and the document says "
              f"so on its first page.")
        print(f"  ! first error: {first_error}")
        raise SystemExit(2)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cross-case synthesis of the coded interviews into a "
                    "journal-style Results .docx, with verified counts, quotes and attribution.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("summary", nargs="?", default="reports",
                   help="The stage-3 workbook, or the folder containing it.")
    p.add_argument("--out", default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    p.add_argument("--profile", default=None,
                   help="run profile: a name in model_configs/ or a path to a JSON file. "
                        "The same profiles stage 1 uses — synthesis is not tied to any "
                        "one vendor.")
    p.add_argument("--provider", default=None,
                   help="gemini, openrouter, openai, openai-compatible, ollama or vllm. "
                        "Overrides the profile.")
    p.add_argument("--model", default=None,
                   help=f"model id (default {DEFAULT_MODEL} on the gemini path).")
    p.add_argument("--base-url", default=None,
                   help="endpoint root for an OpenAI-compatible provider.")
    p.add_argument("--timeout", type=int, default=None,
                   help="seconds to wait for one synthesis call.")
    p.add_argument("--api-key", default=None,
                   help="the key itself (else the variable the profile or provider names: "
                        "GEMINI_API_KEY / GOOGLE_API_KEY, OPENROUTER_API_KEY, "
                        "OPENAI_API_KEY).")
    p.add_argument("--sleep", type=float, default=0.0,
                   help="Seconds to pause between sub-questions (rate-limit cushion).")
    p.add_argument("--allow-unchecked", action="store_true",
                   help="Also synthesize findings that were never checked against a "
                        "transcript. Only for a stage-3 run made without --transcripts.")
    p.add_argument("--dry-run", action="store_true",
                   help="Build the document and all counted appendices without calling "
                        "the model. Use it to see coverage before spending credits.")
    p.add_argument("--expect", metavar="SPEC",
                   help="The interviews this synthesis should cover: a count (15), a list "
                        "(PL_1,PL_2), or a range (PL_1..PL_15). Refuses to run if any is "
                        "missing, because the denominator of every count would be wrong.")
    p.add_argument("--now", metavar="TIMESTAMP", default=None,
                   help="Pin the 'Generated:' line to this literal text instead of the "
                        "clock, so two runs can be compared byte for byte.")
    return p.parse_args(argv)


def main() -> None:
    a = parse_args()
    # After parsing, so --help still works with no study selected.
    vc.refuse_scaffold("write a Results document")
    global GENERATED_AT
    GENERATED_AT = a.now
    run(a.summary, a.out, a.model, a.api_key, a.sleep, a.allow_unchecked, a.dry_run,
        vc.expand_id_range(a.expect) if a.expect else None,
        a.profile, a.provider, a.base_url, a.timeout)


if __name__ == "__main__":
    main()
