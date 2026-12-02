#!/usr/bin/env python3
"""
normalize_guide.py — stage -1: turn an interview guide document into a study config.

Everything after this reads `study.json`. Writing one by hand from a guide that
arrives as a Word document is the last piece of work that has no support, and it
is the piece a new study starts with.

    python normalize_guide.py --in guide.docx --study-id mystudy \\
        --country PL --lang pl --out studies/mystudy/study.draft.json
    python normalize_guide.py --check studies/mystudy/study.json

The idea this stage is built on
------------------------------
`as_asked` is to the guide what `quote` is to the transcript.

A model reading a guide will paraphrase a question as readily as a model reading
a transcript will paraphrase a respondent, and the consequence is worse: the
wording stored here is what the coding prompt shows the model for every interview
in the corpus. A drifted question wording silently re-scopes a whole code.

So every question wording the model produces is located in the source document by
the SAME machinery that locates a quotation in a transcript — `recover_verbatim`,
the same index map, the same folding — and what is stored is the exact substring
of the guide, not the model's reproduction of it. A wording that cannot be found
is kept, because it may still be a fair summary, but it is marked, counted, and
listed for review. `definition` is the model's own synthesis, the analogue of
`finding`, and is never claimed to be verified.

Discipline
----------
This stage writes a DRAFT and cannot write anything else.

  * the output is `study.draft.json`; `--out` must name a `.draft.json` file
  * an existing draft is not overwritten without `--force`
  * `review_status` is set to "draft — not reviewed", and `study.load_study()`
    REFUSES a config in that state. A generated guide cannot code a corpus until
    a person has read it and changed one line
  * ids are assigned HERE, by counting, never by the model. Model-invented ids
    would renumber a corpus between runs and no two batches would join
  * vocabulary proposals go in `_suggestions`, which every consumer ignores,
    because the vocabularies are the buckets every count in the paper falls into
  * with no source document, every `as_asked` is marked unverified and says so,
    rather than being presented as checked. An oral guide is a legitimate input
"""

import argparse
import contextlib
import json
import string
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import study as st
# MUST come before core, which loads a study at module scope. This is the
# only importer of bootstrap_study; selfcheck asserts that.
import bootstrap_study as _bootstrap          # noqa: F401  (imported for effect)
import core as vc
import providers as pv
import synthesize as syn

DRAFT_STATUS = "draft — not reviewed"
DEFAULT_MODEL = "gemini-3.1-pro-preview"

# What the model is asked for. Note what is NOT in it: no `id` anywhere. The
# model cannot propose an identifier, so it cannot renumber a corpus.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "shape": {"type": "string",
                  "enum": ["sections_with_questions", "questions_only", "sections_only"]},
        "title": {"type": "string"},
        "domain_statement": {"type": "string"},
        "topic": {"type": "string"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "questions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "definition": {"type": "string"},
                                "as_asked": {"type": "string"},
                            },
                            "required": ["label", "definition", "as_asked"],
                        },
                    },
                },
                "required": ["title", "questions"],
            },
        },
        "suggested_groups": {"type": "array", "items": {"type": "string"}},
        "suggested_time_frames": {"type": "array", "items": {"type": "string"}},
        "suggested_level_referred": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["shape", "title", "sections"],
}

INSTRUCTION = """You are reading an interview guide for a qualitative research study, and turning it into a coding frame.

Return, for each thematic section of the guide, its title and the questions under it. For each question return three things:

1. "label" — a short noun phrase naming what the question is about, 3 to 8 words. This is what a reader sees in a report table.
2. "definition" — one or two sentences saying what material belongs under this code and what does not. This is your own synthesis and will be reviewed by a person.
3. "as_asked" — the question EXACTLY as the guide words it, copied character for character from the document. Do not paraphrase, tidy, translate or complete it. If the guide gives several alternative phrasings, copy the first. This string is checked against the source document, and a wording that is not found there is flagged for a human to fix.

Rules:
- Do not invent sections or questions that are not in the document, and do not merge two questions into one.
- Do not assign any identifier or number. Order is what matters; numbering is done elsewhere.
- If the guide has no thematic sections and is simply a list of questions, use shape "questions_only" and return a single section with an empty title.
- If the guide gives only themes with no questions under them, use shape "sections_only" and return each theme as a section with one question whose label is the theme.
- Keep every string in the language of the guide. Do not translate anything.
- Do not use the double quote character inside any string value; use 'single quotes' if you must quote.

Also propose, from what the guide implies rather than from your own knowledge of the field: "suggested_groups" (populations the study distinguishes), "suggested_time_frames" (periods it asks about), "suggested_level_referred" (levels of governance or organisation it refers to). These are proposals for a researcher to review, not decisions.

Return ONLY JSON conforming to the schema."""


# --------------------------------------------------------------------------- #
# Identifiers, assigned by counting
# --------------------------------------------------------------------------- #

def section_ids(n: int) -> List[str]:
    """1..n, zero-padded to a constant width.

    The padding is not cosmetic. study._build_guide REFUSES a section id that is
    a prefix of another, because anything that grouped by string prefix would
    double-count — and with ten or more sections, plain '1' is a prefix of '10'.
    Padding to a constant width makes the prefix relation impossible by
    construction, and for a guide with fewer than ten sections it changes
    nothing: the ids are still 1, 2, 3, 4.
    """
    width = len(str(n))
    return [f"{i:0{width}d}" for i in range(1, n + 1)]


def question_suffixes(n: int) -> List[str]:
    """a, b, ... z, aa, ab, ... — enough for any guide, ordered, stable."""
    out, letters = [], string.ascii_lowercase
    for i in range(n):
        s, i = "", i
        while True:
            s = letters[i % 26] + s
            i = i // 26 - 1
            if i < 0:
                break
        out.append(s)
    return out


# --------------------------------------------------------------------------- #
# Verifying the wordings against the source document
# --------------------------------------------------------------------------- #

class GuideSource:
    """The guide document, indexed once, searched the way a transcript is."""

    def __init__(self, text: Optional[str]):
        self.text = text
        self.norm, self.idx_map = vc.norm_map(text) if text else ("", [])

    @property
    def present(self) -> bool:
        return bool(self.text)

    def locate(self, wording: str) -> Optional[str]:
        """The exact substring of the guide, or None if the wording is not in it."""
        if not self.present or not str(wording).strip():
            return None
        return vc.recover_verbatim(str(wording), self.text, self.norm, self.idx_map)


def normalize(proposal: dict, source: GuideSource) -> Tuple[dict, dict]:
    """Turn a model proposal into a guide block plus a provenance record.

    Pure: no network, no files. Everything that decides what the corpus will be
    coded against happens here, where it can be tested.
    """
    shape = proposal.get("shape") or "sections_with_questions"
    sections_in = proposal.get("sections") or []
    if not sections_in:
        raise SystemExit("the model returned no sections — nothing to normalise")

    verified, unverified = [], []
    out_sections = []
    sids = section_ids(len(sections_in))

    for sid, sec in zip(sids, sections_in):
        qs = sec.get("questions") or []
        suffixes = question_suffixes(len(qs))
        out_qs = []
        for suffix, q in zip(suffixes, qs):
            cid = f"{sid}{suffix}"
            asked = str(q.get("as_asked") or "").strip()
            exact = source.locate(asked)
            entry = {"id": cid, "label": str(q.get("label") or cid).strip()}
            definition = str(q.get("definition") or "").strip()
            if definition:
                entry["definition"] = definition
            # The boundary rules. study._build_guide reads them and prompt.py
            # renders them as INCLUDE / EXCLUDE lines, and they are what keeps a
            # finding off a neighbouring question — the very thing the drafted
            # definitions are asked for. They are carried into the draft, or the
            # model would be paid for them and the draft would never carry one.
            for field in ("include", "exclude"):
                value = str(q.get(field) or "").strip()
                if value:
                    entry[field] = value
            if asked:
                # The source's own wording where it was found; the model's only
                # where it was not, and then it is listed as unverified.
                entry["as_asked"] = exact if exact is not None else asked
                (verified if exact is not None else unverified).append(cid)
            out_qs.append(entry)
        out_sections.append({"id": sid, "title": str(sec.get("title") or sid).strip(),
                             "questions": out_qs})

    if shape == "questions_only":
        # One flat list. Codes keep a constant-width numeric id of their own, so
        # nothing downstream has to special-case a missing theme level.
        flat = [q for s in out_sections for q in s["questions"]]
        ids = section_ids(len(flat))
        remap = {}
        for new, q in zip(ids, flat):
            remap[q["id"]] = new
            q["id"] = new
        verified = [remap.get(c, c) for c in verified]
        unverified = [remap.get(c, c) for c in unverified]
        guide = {"shape": shape, "questions": flat}
    elif shape == "sections_only":
        # The theme IS the coding unit: study._build_guide gives each section one
        # code with the section's own id, so nothing is carried in `questions`.
        guide = {"shape": shape,
                 "sections": [{k: v for k, v in s.items() if k != "questions"}
                              | ({f: s["questions"][0][f]
                                  for f in ("definition", "as_asked", "include", "exclude")
                                  if s["questions"] and s["questions"][0].get(f)})
                              for s in out_sections]}
        verified = [c[:len(sids[0])] for c in verified]
        unverified = [c[:len(sids[0])] for c in unverified]
    else:
        guide = {"shape": "sections_with_questions", "sections": out_sections}

    n = len(verified) + len(unverified)
    provenance = {
        "as_asked_source": str(source.text is not None and "document" or "none"),
        "as_asked_verified": len(verified),
        "as_asked_unverified": len(unverified),
        "as_asked_unverified_codes": unverified,
        "definitions_verified": False,
        "note": (
            "as_asked wordings marked verified were located in the source document by "
            "the same index-map search that verifies a quotation against a transcript, "
            "and the string stored is the document's own, not the model's. The listed "
            "codes were NOT found: read each one against the guide before use. Every "
            "`definition` is the model's synthesis and is not verified by anything."
            if source.present else
            "No source document was supplied, so NO as_asked wording has been checked "
            "against anything. Every wording below is the model's reproduction.")}
    if n:
        provenance["as_asked_verified_share"] = round(len(verified) / n, 3)
    return guide, provenance



# --------------------------------------------------------------------------- #
# research/questions.txt — a flat list of research questions
#
# The path a researcher who never had an interview-guide document takes. The
# division of labour is the same one the rest of this file keeps: the FILE owns
# the wordings and the order, the CODE owns the identifiers, and the model is
# asked for one thing only — what each question means for coding — and never
# for anything that would renumber or reword a corpus.
# --------------------------------------------------------------------------- #

DEFINITION_SCHEMA = {
    "type": "object",
    "properties": {
        "definitions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "definition": {"type": "string"},
                    "include": {"type": "string"},
                    "exclude": {"type": "string"},
                },
                "required": ["label", "definition", "include", "exclude"],
            },
        },
    },
    "required": ["definitions"],
}

DEFINITION_INSTRUCTION = """\
You are helping a qualitative researcher turn a list of research questions into a
coding frame. You will be given the questions, numbered, one per line.

Return one entry per question, in the SAME ORDER, exactly as many as you were
given. For each:

  label       three to six words naming the question, for a spreadsheet column
              header. Not a sentence.
  definition  one sentence saying what a passage must be about to be coded here.
  include     what belongs under this question.
  exclude     what does not, naming the neighbouring question it belongs to
              instead where there is one.

Do not reword the questions. Do not merge, split, reorder or add to them. Do not
assign any identifier: the numbering is the researcher's file, not yours. Write
in English whatever language the questions are in.

These are proposals for a person to read and correct, not decisions.
"""


def read_question_lines(path: Path) -> List[str]:
    """One research question per line. Blank lines ignored, order preserved."""
    text = vc.read_transcript(path)
    lines = [l.strip() for l in text.splitlines()]
    out = [l for l in lines if l and not l.startswith("#")]
    if not out:
        raise SystemExit(
            f"{path} has no questions in it. Write one research question or topic "
            f"per line; blank lines and lines beginning '#' are ignored.")
    dupes = [l for l in set(out) if out.count(l) > 1]
    if dupes:
        raise SystemExit(
            f"{path}: {len(dupes)} question(s) appear more than once, so two codes "
            f"would mean the same thing and every count split between them:\n  "
            + "\n  ".join(sorted(dupes)[:5]))
    return out


def propose_definitions(lines: List[str], prov) -> List[dict]:
    """Ask the model what each question means. It supplies nothing else."""
    numbered = "\n".join(f"{i}. {l}" for i, l in enumerate(lines, 1))
    resp = prov.generate(
        pv.GenRequest(messages=[pv.Msg("user", "RESEARCH QUESTIONS\n\n" + numbered)],
                      system=DEFINITION_INSTRUCTION, json_schema=DEFINITION_SCHEMA,
                      **pv.sampling_of(prov)),
        on_retry=lambda code, wait: print(f"  HTTP {code}, retrying in {wait}s"))
    if resp.finish == "error" or not resp.text.strip():
        raise SystemExit(f"no usable response (finish={resp.provider_finish!r})")
    got = json.loads(resp.text).get("definitions") or []
    if len(got) != len(lines):
        # A model that returns a different number has merged or split questions,
        # and matching by position would then attach every later definition to
        # the wrong question — silently, and for the whole corpus.
        raise SystemExit(
            f"the model returned {len(got)} definition(s) for {len(lines)} question(s). "
            f"They are matched by position, so a mismatch would attach definitions to "
            f"the wrong questions. Re-run, or use --no-definitions and write them "
            f"yourself.")
    return got


def lines_proposal(lines: List[str], defs: Optional[List[dict]], title: str) -> dict:
    """The proposal shape normalize() consumes, built from the file, not the model."""
    questions = []
    for i, line in enumerate(lines):
        d = (defs or [{}] * len(lines))[i]
        questions.append({
            # as_asked is the line, character for character — normalize() then
            # locates it in the file itself, so it is a verified wording rather
            # than a reproduction of one.
            "as_asked": line,
            "label": str(d.get("label") or line).strip(),
            "definition": str(d.get("definition") or line).strip(),
            **({"include": d["include"]} if d.get("include") else {}),
            **({"exclude": d["exclude"]} if d.get("exclude") else {}),
        })
    return {"shape": "questions_only", "title": title,
            "sections": [{"title": title, "questions": questions}]}

# --------------------------------------------------------------------------- #
# Assembling the draft config
# --------------------------------------------------------------------------- #

def build_draft(proposal: dict, source: GuideSource, *, study_id: str,
                country: str, lang: str, locale: str, fold_scripts: List[str],
                tokenizer: str, settings: Optional[dict] = None,
                definitions_mode: str = "model") -> dict:
    guide, provenance = normalize(proposal, source)
    provenance["definitions_mode"] = definitions_mode

    # research/study_settings.json, where a researcher declares what software
    # cannot invent. Without it the vocabularies fall back to the command-line
    # flags and to ["unspecified"], which is a study that validates, codes and
    # reports while its group and time-frame columns hold the same value in
    # every row.
    st_ = settings or {}
    countries = st_.get("country") or [country]
    langs = st_.get("transcript_lang") or [lang]
    locale = st_.get("locale") or locale
    title = str(st_.get("title") or proposal.get("title") or study_id).strip()
    about = str(st_.get("about") or proposal.get("domain_statement") or "").strip()
    topic = str(st_.get("topic") or proposal.get("topic") or "the study topic").strip()

    vocab = {
        "_comment": (
            "From research/study_settings.json where one was given, else from the "
            "command line. Never from the model: these are the buckets every count "
            "in the paper falls into, and a model proposing them would be deciding "
            "the study's categories. Model proposals are in _suggestions, to "
            "promote by hand."
            if settings else
            "Taken from the command line, not from the model. These are the "
            "buckets every count in the paper falls into; a model proposing them "
            "would be deciding the study's categories. Model proposals are in "
            "_suggestions, to promote by hand."),
        "country": countries,
        "transcript_lang": langs,
        "time_frames": st_.get("time_frames") or ["unspecified"],
        "groups": st_.get("groups") or ["unspecified"],
    }
    if st_.get("level_referred"):
        vocab["level_referred"] = st_["level_referred"]
    # An axis the researcher declared absent with []. The vocabulary still has to
    # carry 'unspecified' — the record field is mandatory — so the DECLARATION is
    # what tells the workbook to report the column as not-in-use rather than as a
    # constant nobody noticed.
    if st_.get("axes_not_in_use"):
        vocab["axes_not_in_use"] = list(st_["axes_not_in_use"])
        for axis in st_["axes_not_in_use"]:
            vocab[axis] = ["unspecified"]

    text_block = {
        "fold_scripts": fold_scripts,
        "fold_overrides": {},
        "tokenizer": tokenizer,
        "legacy_encodings": ["cp1250"],
        "locale": locale,
    }
    if st_.get("id_pattern"):
        # Declaring it is what lets stage 0 TRUST a code it finds in a
        # transcript, instead of falling back to whoever spoke most.
        text_block["id_pattern"] = st_["id_pattern"]

    return {
        "_comment": (
            "GENERATED DRAFT. Read it, correct it, then change review_status. "
            "study.load_study() refuses this file while review_status begins 'draft'. "
            "See _provenance for which question wordings were checked against the "
            "source document and which were not."),
        "config_version": st.CONFIG_VERSION,
        "record_schema": "veriqualtool-1",
        "review_status": DRAFT_STATUS,
        "study": {
            "id": study_id,
            "title": title,
            "domain_statement": about,
            "topic": topic,
        },
        "text": text_block,
        "guide": guide,
        "vocabularies": vocab,
        "coverage": {"levels": [{"id": "none", "max": 0},
                                {"id": "partial", "max": 2},
                                {"id": "full", "max": None}]},
        "prompt": {
            "title": f"{title} — coding prompt",
            "role": about,
            "short_name": study_id,
            "synthesis_field": topic,
        },
        "_suggestions": {
            "_comment": "Model proposals. Every consumer ignores keys beginning '_'.",
            "groups": proposal.get("suggested_groups") or [],
            "time_frames": proposal.get("suggested_time_frames") or [],
            "level_referred": proposal.get("suggested_level_referred") or [],
        },
        "_provenance": provenance,
    }


# --------------------------------------------------------------------------- #
# The model call
# --------------------------------------------------------------------------- #

def propose(text: str, prov, timeout: int = 300) -> dict:
    resp = prov.generate(
        pv.GenRequest(messages=[pv.Msg("user", "INTERVIEW GUIDE\n\n" + text)],
                      system=INSTRUCTION, json_schema=RESPONSE_SCHEMA,
                      **pv.sampling_of(prov)),
        on_retry=lambda code, wait: print(f"  HTTP {code}, retrying in {wait}s"))
    if resp.finish == "error" or not resp.text.strip():
        raise SystemExit(f"no usable response (finish={resp.provider_finish!r})")
    return json.loads(resp.text)


# --------------------------------------------------------------------------- #
# --check: does an existing config round-trip?
# --------------------------------------------------------------------------- #

def check(path: Path) -> int:
    """Load a config and report what the rest of the pipeline will see in it.

    Everything printed here is read back through the same objects the pipeline
    uses, so a config that prints cleanly is one all five stages can start on.
    """
    import prompt as prompt_mod
    try:
        s = st.load_study(path)
    except st.ConfigError as e:
        print(f"REFUSED  {e}")
        return 1

    print(f"config      {path}")
    print(f"  sha256    {s.sha256}")
    print(f"  study     {s.id} — {s.title}")
    print(f"  shape     {s.guide.shape}")
    print(f"  sections  {len(s.guide.sections)}: {', '.join(s.guide.sections)}")
    print(f"  codes     {len(s.guide)}")
    print(f"  coverage  {s.describe_coverage_rule()}")
    print(f"  text      fold {sorted(s.text.fold_scripts)}, tokenizer {s.text.tokenizer}, "
          f"locale {s.text.locale}")

    problems = []
    for c in s.guide.codes:
        if s.guide.section_of(c) is None:
            problems.append(f"code {c!r} has no parent section")
        if not s.guide.label(c):
            problems.append(f"code {c!r} has no label")
    partition = sorted(c for sec in s.guide.sections for c in s.guide.codes_in(sec))
    if partition != sorted(s.guide.codes):
        problems.append("codes_in() does not partition the code list exactly once")
    try:
        text = prompt_mod.assemble(s, {"interview_id": "X", "country": "XX"})
        print(f"  prompt    assembles, {len(text.splitlines())} lines, "
              f"{len(text)} characters")
    except Exception as e:
        problems.append(f"prompt does not assemble: {e}")

    raw = json.loads(path.read_bytes().decode("utf-8"))
    prov = raw.get("_provenance")
    if prov:
        n_bad = prov.get("as_asked_unverified", 0)
        print(f"  guide     {prov.get('as_asked_verified', 0)} question wordings located in "
              f"the source document, {n_bad} not located")
        if n_bad:
            print(f"            unlocated: {', '.join(prov.get('as_asked_unverified_codes', []))}")

    if problems:
        print("\nPROBLEMS")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nround-trips: every stage can start on this config")
    return 0


# --------------------------------------------------------------------------- #

def _provider_message(e: Exception) -> str:
    """The API's own sentence, not the first line of its JSON body.

    A ProviderError reads "HTTP 401: {" followed by a pretty-printed error
    object, so taking line one leaves the reader with a dangling brace.
    """
    text = str(e)
    head = text.split(":", 1)[0].strip() if text[:4].upper() == "HTTP" else ""
    body = text.split(":", 1)[1].strip() if ":" in text else text
    try:
        obj = json.loads(body)
        msg = (obj.get("error") or {}).get("message") if isinstance(obj, dict) else None
    except (ValueError, AttributeError):
        msg = None
    if not msg:
        msg = next((l.strip() for l in text.splitlines() if l.strip()), text)
        return msg
    return f"{head}: {msg}" if head else msg


@contextlib.contextmanager
def provider_errors_as_stops(spec: dict):
    """Turn a provider failure into a sentence instead of a traceback.

    This stage is the first one a new researcher reaches, and the first that
    needs a key. Letting urllib's HTTPError chain print here means their first
    contact with the pipeline is forty lines of stack ending in someone else's
    file — which is the experience the wrapper exists to remove.
    """
    try:
        yield
    except pv.ProviderError as e:
        first = _provider_message(e)
        env = spec.get("api_key_env") or {"gemini": "GEMINI_API_KEY",
                                          "openrouter": "OPENROUTER_API_KEY",
                                          "openai": "OPENAI_API_KEY"}.get(spec.get("provider"))
        msg = [f"{spec.get('provider')}:{spec.get('model')} refused the request.",
               f"  {first}"]
        if any(t in str(e) for t in ("401", "403", "UNAUTHENTICATED", "PERMISSION_DENIED")):
            msg += ["", "That is an authentication failure: the key is missing, empty, "
                        "or no longer valid."]
            if env:
                msg += [f"    export {env}=...            # macOS / Linux",
                        f'    $env:{env} = "..."          # Windows PowerShell']
            msg += ["", "  python3 analyze.py check --model <name>"
                        "    checks a key without spending anything"]
        msg += ["", "Nothing was written. Re-run once it is fixed."]
        sys.exit("\n".join(msg))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage -1: turn an interview guide document into a draft study config.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--check", metavar="STUDY.JSON",
                    help="load an existing config and report what the pipeline sees")
    ap.add_argument("--in", dest="src", metavar="GUIDE",
                    help="the interview guide: .docx, .txt or .md")
    ap.add_argument("--from-lines", metavar="QUESTIONS.TXT",
                    help="a flat list of research questions, ONE PER LINE — the path "
                         "for a study with no interview-guide document. The file owns "
                         "the wordings and the order; the code assigns the identifiers; "
                         "the model is asked only what each question means")
    ap.add_argument("--no-definitions", action="store_true",
                    help="with --from-lines, use each line literally and invent nothing. "
                         "No model call is made at all")
    ap.add_argument("--settings", metavar="STUDY_SETTINGS.JSON", default=None,
                    help="research/study_settings.json: the site code, the languages, "
                         "the group and time-frame categories and the shape of your "
                         "interviewee codes")
    ap.add_argument("--from-json", metavar="FILE",
                    help="skip the model and normalise a proposal already in this file "
                         "(the same JSON the model would return) — for re-running the "
                         "id assignment and wording check without paying again")
    ap.add_argument("--out", metavar="STUDY.DRAFT.JSON",
                    help="where to write the draft (must end .draft.json)")
    ap.add_argument("--study-id", default="newstudy")
    ap.add_argument("--country", default="XX", help="site code for the vocabulary")
    ap.add_argument("--lang", default="en", help="transcript language code")
    ap.add_argument("--locale", default="en", help="language the reports are written in")
    ap.add_argument("--fold-scripts", default="LATIN",
                    help="comma-separated scripts whose diacritics may be folded")
    ap.add_argument("--tokenizer", default="prefix", choices=st.TOKENIZERS)
    ap.add_argument("--no-source-verification", action="store_true",
                    help="the guide was oral or is not available as a document; every "
                         "question wording is recorded as unverified rather than pretending")
    ap.add_argument("--profile", default=None,
                    help="run profile: a name in model_configs/ or a path to a JSON file")
    ap.add_argument("--provider", default=None,
                    help="gemini, openrouter, openai, openai-compatible, ollama, vllm")
    ap.add_argument("--model", default=None,
                    help=f"model id (default {DEFAULT_MODEL} on the gemini path)")
    ap.add_argument("--base-url", default=None,
                    help="endpoint root for an OpenAI-compatible provider")
    ap.add_argument("--api-key")
    ap.add_argument("--force", action="store_true", help="overwrite an existing draft")
    args = ap.parse_args(argv)

    if args.check:
        return check(Path(args.check))
    if not (args.src or args.from_json or args.from_lines):
        ap.error("give --check, or --in GUIDE, or --from-lines QUESTIONS.TXT, "
                 "or --from-json FILE")
    if args.no_definitions and not args.from_lines:
        ap.error("--no-definitions only means something with --from-lines: with a "
                 "guide document the model is what reads it")
    if not args.out:
        ap.error("--out is required")

    out = Path(args.out)
    if not out.name.endswith(".draft.json"):
        ap.error(
            f"--out must name a *.draft.json file, not {out.name!r}. This stage writes "
            f"drafts only: a generated coding frame decides every count in the study, "
            f"and it does not become the config until a person has read it.")
    if out.exists() and not args.force:
        return _fail(f"{out} exists. Pass --force to overwrite it.")

    study_settings = None
    if args.settings:
        import settings as _settings
        try:
            study_settings = _settings.load(args.settings)
        except _settings.SettingsError as e:
            return _fail(str(e))
        print(f"study settings from {args.settings}:")
        print(_settings.describe(study_settings))
        print()

    # With --from-lines the questions file IS the source document, so every
    # wording is verified against it character for character rather than being
    # trusted as the model's reproduction.
    src_path = Path(args.from_lines) if args.from_lines else (
        Path(args.src) if args.src else None)
    text = vc.read_transcript(src_path) if src_path else None
    source = GuideSource(None if args.no_source_verification else text)

    definitions_mode = "model"
    if args.from_lines:
        lines = read_question_lines(Path(args.from_lines))
        title = (study_settings or {}).get("title") or args.study_id
        if args.no_definitions:
            definitions_mode = "verbatim"
            print(f"{len(lines)} question(s) from {args.from_lines}, used literally — "
                  f"nothing is invented and no model is called.")
            proposal = lines_proposal(lines, None, title)
        else:
            prov, spec = syn.resolve_provider(args.profile, args.provider, args.model,
                                              args.base_url, args.api_key, 300, False)
            print(f"{len(lines)} question(s) from {args.from_lines}; asking "
                  f"{spec['provider']}:{spec['model']} what each one means ...")
            with provider_errors_as_stops(spec):
                proposal = lines_proposal(lines, propose_definitions(lines, prov), title)
    elif args.from_json:
        proposal = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
    else:
        # The same run profiles stages 1 and 4 use, so a researcher holding one
        # vendor's key can produce the study config that every other stage needs.
        prov, spec = syn.resolve_provider(args.profile, args.provider, args.model,
                                          args.base_url, args.api_key, 300, False)
        print(f"reading {args.src} ({len(text or '')} characters) with "
              f"{spec['provider']}:{spec['model']} ...")
        proposal = propose(text, prov)

    draft = build_draft(proposal, source, study_id=args.study_id, country=args.country,
                        lang=args.lang, locale=args.locale,
                        fold_scripts=[s.strip().upper() for s in args.fold_scripts.split(",")
                                      if s.strip()],
                        tokenizer=args.tokenizer, settings=study_settings,
                        definitions_mode=definitions_mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    p = draft["_provenance"]
    print(f"\nwrote {out}")
    print(f"  {len(draft['guide'].get('sections') or draft['guide'].get('questions'))} "
          f"top-level entries, {p['as_asked_verified'] + p['as_asked_unverified']} question wordings")
    if source.present:
        print(f"  {p['as_asked_verified']} located verbatim in the guide, "
              f"{p['as_asked_unverified']} NOT located")
        if p["as_asked_unverified_codes"]:
            print(f"    check by hand: {', '.join(p['as_asked_unverified_codes'])}")
    else:
        print("  no source document — NO wording has been checked against anything")
    if definitions_mode == "verbatim":
        print("  every `definition` is your own line, used literally — nothing was "
              "invented and no model was called")
    else:
        print("  every `definition` is the model's own synthesis and is unverified")
    if not vc.under_wrapper():
        print(f"\nnext: read {out.name}, correct it, change review_status, rename to study.json,")
        print("      then:  python normalize_guide.py --check <the renamed file>")
    return 0


def _fail(msg: str) -> int:
    print(msg, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
