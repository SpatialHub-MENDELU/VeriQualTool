#!/usr/bin/env python3
"""
study.py — the study definition, loaded from one JSON file.

Everything that describes a PARTICULAR study lives here: the interview guide or
coding frame, the vocabularies whose values are domain choices, the coverage
rule. Everything that describes the METHOD stays in code, because a study that
redefines the method is doing a different method and must not be able to call it
the same one.

    The config may describe the study; it may never weaken the method.

Why JSON and not YAML
---------------------
The config is part of a citable method, so its SHA-256 goes in every output and
must be stable: `json.dumps(sort_keys=True)` is one canonical byte string, YAML
round-trips ambiguously. JSON also adds no dependency to a project that
deliberately has three. And YAML 1.1 implicit typing is actively hostile to this
data — it reads an unquoted `NO` as boolean false, and `NO` is Norway's ISO-2
code. Any key beginning `_` is ignored, so `"_comment"` works anywhere.

The guide shapes
----------------
A study may be `sections_with_questions` (themes each holding questions),
`questions_only` (a flat list), or `sections_only` (the theme IS the coding
unit). All three normalise at load time into ONE internal object — an ordered
list of codes, an explicit parent for each, and the codes belonging to each
section. Nothing downstream infers a code's parent from its spelling.

That last point is not incidental. Reconstructing the parent-child relation at
every render site with a string-prefix test goes wrong in two ways:
`startswith(unit)` double-counts when one section id is
a prefix of another ("1" matching both "1a" and "10a"), and `subq[0]` silently
returns zeros for any section whose id is longer than a character. Two wrong
derivations of the same relation, failing in opposite directions. Here the
relation is data, established once.
"""

import difflib
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
# The study this pipeline loads when nothing else is named.
#
# It is deliberately not a real study. A real default would let an unset
# $STUDY_CONFIG pass quietly: the interviews would be coded against somebody
# else's coding frame, and every count in the resulting workbook would be
# computed over it without one warning anywhere.
#
# The default is a template that loads, assembles a prompt and passes every
# check, and that the coding stages refuse to run under
# (core.refuse_scaffold). An unset variable is therefore a loud stop with
# instructions instead of a wrong answer. Keeping a default at all is deliberate:
# core loads a study at import time for every stage, and removing it
# would make `python3 report.py --help` an error.
DEFAULT_STUDY = HERE / "studies" / "_scaffold" / "study.json"
SCAFFOLD_ID = "_scaffold"
ENV_VAR = "STUDY_CONFIG"


def study_roots() -> List[Path]:
    """Every folder that holds study folders, the researcher's own first.

    `studies/` is the working tree. Each benchmark corpus under verification/
    keeps its configs in its OWN studies/ folder, beside the transcripts and the
    human coding they are compared against, so a corpus travels as one folder
    and a config's relative `reference.path` keeps resolving. A new corpus
    folder is picked up by being there; which studies must exist is asserted by
    name elsewhere (selfcheck.SHIPPED_STUDIES), so a study that moves somewhere
    unexpected fails a check rather than dropping out of it.
    """
    return [HERE / "studies"] + sorted(p for p in (HERE / "verification").glob("*/studies")
                                       if p.is_dir())


def find_study(study_id) -> Optional[Path]:
    """The study.json of a study id, under the first root that has it, or None."""
    for root in study_roots():
        cfg = root / str(study_id) / "study.json"
        if cfg.is_file():
            return cfg
    return None

CONFIG_VERSION = "study-1"

# Every key each block may carry — that is, every key something actually READS.
# A key not in here is not a comment, it is a setting that does nothing, and the
# researcher gets a study that does not do what their file says.
BLOCK_KEYS = {
    "study":        {"id", "title", "domain_statement", "topic"},
    "guide":        {"shape", "sections", "questions", "intro",
                     "section_noun", "section_noun_plural"},
    "text":         {"fold_scripts", "fold_overrides", "tokenizer",
                     "legacy_encodings", "locale", "roles", "id_pattern",
                     "chars_per_token"},
    "vocabularies": {"country", "transcript_lang", "level_referred", "time_frames",
                     "groups", "extra_flags", "axes_not_in_use"},
    "prompt":       {"title", "role", "example_block", "tiebreaks",
                     "finding_id_example", "constructed_id_shape",
                     "example_interview_id", "short_name", "synthesis_field",
                     "sufficiency_hints", "deduplication"},
    "coverage":     {"levels"},
    # 'source' is the deposit's citation. Nothing reads it, but a reference that
    # does not say where it came from is not a reference, so it is kept.
    "reference":    {"path", "columns", "encoding", "frame", "label", "method",
                     "category_map", "outside_reference", "source"},
}

# Sentinel section id used when a study has no theme level. It is written into
# the `unit` field so the record shape stays constant across all three guide
# shapes: one CSV shape, one workbook shape, one JSON schema for the model to
# get wrong, and studies that are comparable with each other.
FLAT_SECTION = "_"

# Reserved: validate allows subq == "general" on note records.
RESERVED_CODES = {"general", FLAT_SECTION}


# --------------------------------------------------------------------------- #
# Frozen by the method. A study may not redefine these.
# --------------------------------------------------------------------------- #

METHOD_VOCAB: Dict[str, set] = {
    "interview_id_source": {"from_document", "constructed", "from_overrides"},
    "claim_type":      {"experience", "second_hand", "opinion", "speculation", "factual_claim"},
    "stance":          {"positive", "negative", "mixed", "neutral"},
    "coverage":        {"full", "partial", "none"},
    "consent_recording": {"yes", "no", "not_in_transcript"},
    "consent_quotation": {"yes", "no", "not_in_transcript"},
    "note_type":       {"contradiction", "evasion", "institutional_constraint",
                        "verification_needed", "follow_up_question", "translation_check",
                        "settings_check", "outside_guide", "sensitive", "other"},
}

# Flags a study may ADD to but never remove: each is load-bearing somewhere in
# the code or the prompt's rules.
METHOD_FLAGS = {"verification_needed", "translation_unclear", "contradiction", "denial",
                "no_knowledge", "sensitive", "marginal", "volunteered", "figures_given",
                "from_practice"}

# Display order for the method vocabularies. The VALUES are a set — membership
# is what the validator enforces — but the prompt is a document, and two
# assemblies of one config must produce the same bytes or the SHA recorded in
# the manifest means nothing. So the order the model is shown is declared here.
METHOD_VOCAB_ORDER: Dict[str, List[str]] = {
    'interview_id_source': ['from_document', 'constructed', 'from_overrides'],
    'claim_type': ['experience', 'second_hand', 'opinion', 'speculation', 'factual_claim'],
    'stance': ['positive', 'negative', 'mixed', 'neutral'],
    'coverage': ['full', 'partial', 'none'],
    'note_type': ['contradiction', 'evasion', 'institutional_constraint', 'verification_needed', 'follow_up_question', 'translation_check', 'settings_check', 'outside_guide', 'sensitive', 'other'],
    'consent_recording': ['yes', 'no', 'not_in_transcript'],
    'consent_quotation': ['yes', 'no', 'not_in_transcript'],
}

METHOD_FLAGS_ORDER: List[str] = ['verification_needed', 'translation_unclear', 'contradiction', 'denial', 'no_knowledge', 'sensitive', 'marginal', 'volunteered', 'figures_given', 'from_practice']

# Vocabularies whose VALUES are a domain choice. The study supplies them.
STUDY_SCALAR_VOCAB = ("country", "transcript_lang")
# Axes a study may declare it does not have, with vocabularies.axes_not_in_use.
OPTIONAL_AXES = ("groups", "time_frames", "level_referred")
STUDY_LIST_VOCAB = ("time_frames", "groups")

# --------------------------------------------------------------------------- #
# Language and script policy
#
# Diacritic folding is a deliberate recall/precision trade: a model reproducing
# Czech or Polish drops an accent often enough that strict matching rejects
# quotations that really are in the transcript. For Latin that trade is sound —
# at quote length an accent carries almost no discriminative power.
#
# It is NOT sound everywhere. Stripping combining marks conflates Cyrillic й
# with и and ё with е; it collapses Arabic أ إ آ onto ا; in Devanagari and
# Hebrew it removes vowels outright. Those are different letters, not accents,
# and folding them would let a quotation "verify" against a passage that says
# something else. So folding is gated by script, and the gate can only make it
# MORE conservative — a script that is not listed keeps every mark, which is
# exactly the behaviour a strict matcher would have had.
#
# Script names are the first word of unicodedata.name(): LATIN, CYRILLIC, GREEK,
# ARABIC, HEBREW, DEVANAGARI, HIRAGANA, KATAKANA, HANGUL, CJK, THAI.
# --------------------------------------------------------------------------- #

DEFAULT_FOLD_SCRIPTS = ["LATIN"]

# How `contains()` cuts text into comparable tokens. This backs a WARNING and
# stage 4's quote lookup; it never touches norm_map or recover_verbatim, so the
# verbatim guarantee is unaffected by the choice.
#
#   prefix    first 3-4 characters of each whitespace word — sees past Slavic
#             case endings, which is what this project needed
#   identity  the whole word — right for isolating languages and for any
#             language whose morphology a prefix cut would mangle
#   char      one token per character — the only workable unit for Chinese and
#             Japanese, which do not put spaces between words at all
TOKENIZERS = ("prefix", "identity", "char")


# The respondent speaker-code shape this project's own corpora use: PL_1, CZ01,
# SK-03, HU12, PL-LEGAL-01. Overridable per study — see text.id_pattern.
DEFAULT_ID_PATTERN = r"^[A-Z]{2}[-_]?[A-Za-z0-9_-]{1,20}$"


def _hint_key(label: str) -> str:
    """A speaker label reduced to its comparable form: NFKC, diacritics stripped,
    trailing colon and case removed. One entry then covers 'moderátor' and
    'moderator'. Duplicated from core deliberately — study.py must not
    import it, because core imports study.py."""
    import unicodedata as _ud
    s = _ud.normalize("NFKD", _ud.normalize("NFKC", label))
    return "".join(c for c in s if not _ud.combining(c)).strip().strip(":").lower()


class TextPolicy:
    """How this study's language is folded and tokenised."""

    def __init__(self, t: dict):
        scripts = t.get("fold_scripts", DEFAULT_FOLD_SCRIPTS)
        if not isinstance(scripts, list) or not all(isinstance(s, str) for s in scripts):
            raise ConfigError("text.fold_scripts must be a list of script names")
        for s in scripts:
            if not re.fullmatch(r"[A-Z][A-Z ]*", s):
                raise ConfigError(
                    f"text.fold_scripts entry {s!r} is not a script name. Use the first "
                    f"word of the Unicode character name, e.g. LATIN, CYRILLIC, GREEK.")
        self.fold_scripts = frozenset(scripts)

        # Characters with no canonical decomposition, so NFD leaves them alone
        # and they have to be stated outright: Ł, Đ, Ø, Turkish dotless ı.
        overrides = t.get("fold_overrides", {})
        if not isinstance(overrides, dict):
            raise ConfigError("text.fold_overrides must be an object of single characters")
        for k, v in overrides.items():
            # This is the assertion the whole verbatim layer rests on. norm_map
            # builds an index map with one entry per emitted character; a fold
            # that expanded 'ß' to 'ss' or 'æ' to 'ae' would shift every later
            # index and hand back the WRONG substring of the transcript — still
            # looking verbatim, still presented as verified, undetectable by eye.
            if len(k) != 1 or len(v) != 1:
                raise ConfigError(
                    f"text.fold_overrides[{k!r}] = {v!r}: a fold must map exactly one "
                    f"character to exactly one character. Anything else breaks the index "
                    f"map that makes recovered quotations exact substrings of the source.")
        self.fold_overrides = dict(overrides)

        tok = t.get("tokenizer", "prefix")
        if tok not in TOKENIZERS:
            raise ConfigError(f"text.tokenizer must be one of {TOKENIZERS}, got {tok!r}")
        self.tokenizer = tok

        # Legacy 8-bit encodings tried, in order, when a transcript is not UTF-8.
        # Every one of these decodes almost any byte string without complaint, so
        # a wrong guess is silent mojibake rather than an error — which is why a
        # hit is reported loudly and the list is short and study-declared.
        enc = t.get("legacy_encodings", ["cp1250"])
        if not isinstance(enc, list) or not all(isinstance(e, str) for e in enc):
            raise ConfigError("text.legacy_encodings must be a list of codec names")
        self.legacy_encodings = list(enc)

        self.locale = str(t.get("locale", "en"))

        # Characters per token, for the pre-send context check. English runs
        # nearer 4; Polish and Czech tokenise worse on most vocabularies, and a
        # script with no dedicated vocabulary entries — Devanagari, Amharic,
        # Georgian — can run below 1.5. An UNDER-estimate of the token count is
        # the exact failure the check exists to prevent, because a silently
        # truncated input is the one thing nothing downstream can see, so the
        # default is deliberately pessimistic for Latin script and a study on
        # another script should lower it.
        cpt = t.get("chars_per_token", 3)
        if not isinstance(cpt, (int, float)) or isinstance(cpt, bool) or cpt <= 0:
            raise ConfigError("text.chars_per_token must be a positive number")
        self.chars_per_token = float(cpt)

        # Which speaker labels name the interviewer and which name the person
        # being interviewed. The built-in lists cover five languages, and outside
        # them EVERY label is unrecognised — which makes the choice fall through
        # to who speaks the most. An interviewer reading out a long guide beats a
        # terse respondent on that signal, and when the interviewer wins, their
        # words become admissible evidence: both anti-fabrication checks pass on
        # interviewer speech, and the whole corpus is coded from the wrong side of
        # the conversation with nothing in any output to say so.
        #
        # Study-supplied labels are ADDED to the built-ins rather than replacing
        # them, so a transcript that mixes conventions still resolves. To silence
        # a built-in that is wrong for this study — a bare "R" meaning respondent
        # rather than researcher — list it on the other side: an explicit entry
        # wins, because the study knows and the default is guessing.
        roles = t.get("roles", {})
        if not isinstance(roles, dict):
            raise ConfigError("text.roles must be an object with 'researcher' and "
                              "'respondent' lists of speaker labels")
        for side in roles:
            if side not in ("researcher", "respondent"):
                raise ConfigError(f"text.roles.{side}: expected 'researcher' or "
                                  f"'respondent'")
            if not isinstance(roles[side], list) or \
                    not all(isinstance(x, str) for x in roles[side]):
                raise ConfigError(f"text.roles.{side} must be a list of speaker labels")
        self.researcher_labels = list(roles.get("researcher", []))
        self.respondent_labels = list(roles.get("respondent", []))
        clash = ({_hint_key(x) for x in self.researcher_labels} &
                 {_hint_key(x) for x in self.respondent_labels})
        if clash:
            raise ConfigError(
                f"text.roles lists {sorted(clash)} as both interviewer and respondent. "
                f"One label cannot be both, and a guess here decides whose words count "
                f"as evidence.")

        # How the respondent's own speaker code looks, when transcripts label the
        # interviewed party by code rather than by role. The default is this
        # project's own convention (PL_1, CZ01, SK-03); a study whose codes are
        # 'P01' or 'R1' matches nothing under it and falls through to the volume
        # guess above.
        pat = t.get("id_pattern", DEFAULT_ID_PATTERN)
        # Whether the study SAID so, or is living with the default. Downstream the
        # difference decides whether a code-shape match is evidence or a guess.
        self.id_pattern_declared = "id_pattern" in t
        try:
            self.id_pattern = re.compile(pat)
        except re.error as e:
            raise ConfigError(f"text.id_pattern is not a valid regular expression: {e}")

# The record shape. Constant across studies so two corpora remain comparable.
FIELDS: Dict[str, List[str]] = {
    "profile": ["schema", "record_type", "interview_id", "interview_id_source", "country",
                "transcript_lang", "settings_uncertain", "settings_derivation",
                "consent_recording", "consent_quotation", "years_experience",
                "work_share_stated", "position_description", "transcript_quality"],
    "finding": ["schema", "record_type", "interview_id", "country", "finding_id",
                "unit", "subq", "finding", "quote", "quote_en", "quote_loc", "claim_type",
                "stance", "level_referred", "time_frames", "groups", "actors",
                "programmes_laws", "figures", "is_solution", "flags"],
    "note":    ["schema", "record_type", "interview_id", "note_type", "subq", "note",
                "quote", "quote_en", "quote_loc"],
    "coverage": ["schema", "record_type", "interview_id", "country", "subq", "coverage",
                 "n_findings"],
}


class ConfigError(Exception):
    """A study config that cannot be trusted. Always fatal — never a warning."""


class Reference(object):
    """Where this study's HUMAN coding lives, if it has one.

    A benchmark that only reports how many of a model's quotations were found in
    the transcript rewards silence: a model that emits three findings and gets two
    verified scores 67%, and a model that emits thirteen and gets twelve scores
    92%, and nothing in those two numbers says the first model missed most of the
    interview. The human coding is the only thing that can say so, and it is study
    data — every corpus has a different one, or none — so it is declared here
    rather than assumed by the code.

    `columns` maps the four things the comparison needs onto whatever the
    reference file happens to call them. `frame` is an ASSERTION about whether the
    human coders used this study's own codes; leave it unset and the comparison
    works it out from the data and says which it found. Stating it wrong is
    reported, not silently believed.
    """

    FRAMES = ("study", "own")
    NEEDED = ("interview_id", "quote")

    def __init__(self, r: dict, base: Optional[Path]):
        if not isinstance(r, dict):
            raise ConfigError("reference must be an object")
        raw = str(r.get("path", "")).strip()
        if not raw:
            raise ConfigError("reference.path is required")
        # Resolved against the config's own folder, not the working directory, so
        # a study folder stays movable and a run from any cwd finds the same file.
        pth = Path(raw)
        self.path = pth if pth.is_absolute() else ((base / pth) if base else pth)
        self.columns = {k: str(v) for k, v in (r.get("columns") or {}).items()}
        missing = [k for k in self.NEEDED if not self.columns.get(k)]
        if missing:
            raise ConfigError(
                f"reference.columns must name a column for {', '.join(missing)} — "
                f"without them a human segment cannot be tied to an interview or "
                f"located in its transcript")
        frame = r.get("frame")
        if frame is not None and frame not in self.FRAMES:
            raise ConfigError(f"reference.frame must be one of {self.FRAMES}, got {frame!r}")
        self.frame = frame
        self.method = str(r.get("method", ""))
        self.label = str(r.get("label", "human coding"))
        # utf-8-sig, not utf-8: a CSV saved from Excel begins with a UTF-8 BOM,
        # and under plain utf-8 the first column's name comes back as
        # '\ufefffile' — so the column lookup fails with a message naming a
        # column that is visibly right there. utf-8-sig reads BOM-less UTF-8
        # identically, so this costs nothing.
        self.encoding = str(r.get("encoding", "utf-8-sig"))

        # Which of the MODEL's codes answer to each of the human's categories, for
        # agreement measured category by category. Declared, never inferred from
        # the data: a mapping read off the results would make the agreement it
        # produces circular. Each entry is a list of codes, or an object with
        # "codes" and a "rationale" saying why — the rationale is what a reader
        # needs to judge the mapping, so it is kept and reported. An empty list
        # declares that no code in the guide asks about that category.
        cm = r.get("category_map") or {}
        if not isinstance(cm, dict):
            raise ConfigError("reference.category_map must be an object: "
                              "{human category: [codes] or {codes, rationale}}")
        if cm and not self.columns.get("category"):
            raise ConfigError("reference.category_map needs reference.columns.category "
                              "— without it no human segment has a category to map")
        self.category_map: Dict[str, List[str]] = {}
        self.category_rationale: Dict[str, str] = {}
        for cat, v in cm.items():
            if isinstance(v, dict):
                codes, why = v.get("codes"), str(v.get("rationale", ""))
            else:
                codes, why = v, ""
            if not isinstance(codes, list) or not all(isinstance(c, str) for c in codes):
                raise ConfigError(f"reference.category_map[{cat!r}]: codes must be a "
                                  f"list of code ids")
            self.category_map[cat] = list(codes)
            self.category_rationale[cat] = why

        # The part of the guide the human did not code at all — a background
        # section, say, that no category of theirs answers to. The model codes it
        # like any other part, and whatever it marks there would count against it
        # as text the human passed over, when the human never looked. Declared
        # here, as code or section ids, and set aside from every comparison with
        # the reference, with the count reported. Resolved to codes by Study,
        # which knows the guide.
        out = r.get("outside_reference") or []
        if not isinstance(out, list) or not all(isinstance(c, str) for c in out):
            raise ConfigError("reference.outside_reference must be a list of code or "
                              "section ids the human coding did not cover")
        self.outside_declared: List[str] = list(out)
        self.outside: List[str] = []

    def column(self, role: str) -> Optional[str]:
        return self.columns.get(role) or None

def _strip_comments(obj):
    """Drop keys beginning '_', which is how a JSON config carries comments."""
    if isinstance(obj, dict):
        return {k: _strip_comments(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_comments(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# The guide
# --------------------------------------------------------------------------- #

class Guide:
    """The coding frame: an ordered list of codes, each with exactly one parent.

    This is not the interview guide, though in some studies the guide IS the
    coding frame. That is a special case: a framework-based thematic analysis
    codes against a codebook that is partly inductive and need not mirror the
    questions asked. What the model codes against is this object; the interview
    protocol, if there is one, is separate.
    """

    def __init__(self, shape, sections, codes, parent, labels, definitions,
                 section_titles, renders_sections, as_asked=None, headings=None,
                 notes=None, section_as_asked=None, intro="", boundaries=None):
        self.shape = shape
        self.sections: List[str] = sections
        self.codes: List[str] = codes
        self._parent: Dict[str, str] = parent
        self._labels: Dict[str, str] = labels
        self._definitions: Dict[str, Optional[str]] = definitions
        self._section_titles: Dict[str, str] = section_titles
        self.renders_sections: bool = renders_sections
        self._by_section: Dict[str, List[str]] = {s: [] for s in sections}
        for c in codes:
            self._by_section[parent[c]].append(c)
        # Prompt-facing extras. These are what the MODEL is shown; label() and
        # definition() are what the reports and the validator use.
        self._as_asked: Dict[str, str] = as_asked or {}
        # include/exclude: the boundary rules that say which of two adjacent
        # questions a passage belongs to. They are read here so that the whole
        # disambiguation layer reaches the model that has to apply it.
        self._bounds: Dict[str, tuple] = boundaries or {}
        self._headings: Dict[str, str] = headings or {}
        self._notes: Dict[str, List[str]] = notes or {}
        self._sec_as_asked: Dict[str, str] = section_as_asked or {}
        self.intro: str = intro

    def as_asked(self, code): return self._as_asked.get(code)

    def include(self, code): return (self._bounds.get(code) or ("", ""))[0]

    def exclude(self, code): return (self._bounds.get(code) or ("", ""))[1]

    def prompt_heading(self, section):
        return self._headings.get(section) or self.section_title(section)

    def notes(self, section): return self._notes.get(section, [])

    def section_as_asked(self, section): return self._sec_as_asked.get(section)

    def label(self, code: str) -> str:
        return self._labels.get(code, code)

    def definition(self, code: str) -> Optional[str]:
        return self._definitions.get(code)

    def section_title(self, section: str) -> str:
        return self._section_titles.get(section, section)

    def section_of(self, code: str) -> Optional[str]:
        """The code's parent, looked up — never derived from its spelling."""
        return self._parent.get(code)

    def codes_in(self, section: str) -> List[str]:
        return self._by_section.get(section, [])

    def __len__(self):
        return len(self.codes)


def _build_guide(g: dict) -> Guide:
    shape = g.get("shape")
    sections, codes, parent, labels, defs, titles = [], [], {}, {}, {}, {}
    asked, headings, notes, sec_asked, bounds = {}, {}, {}, {}, {}
    renders_sections = True

    def add_code(cid, item, sec):
        cid = str(cid)
        if cid in parent:
            raise ConfigError(f"duplicate code id {cid!r} — two questions would merge silently")
        if cid in RESERVED_CODES:
            raise ConfigError(f"code id {cid!r} is reserved by the method")
        codes.append(cid)
        parent[cid] = sec
        labels[cid] = str(item.get("label") or item.get("theme") or item.get("title") or cid)
        defs[cid] = item.get("definition") or item.get("operational_definition")
        if item.get("as_asked"):
            asked[cid] = item["as_asked"]
        inc, exc = item.get("include") or "", item.get("exclude") or ""
        if inc or exc:
            bounds[cid] = (inc, exc)

    if shape == "sections_with_questions":
        for s in g.get("sections", []):
            sid = str(s["id"])
            if sid in titles:
                raise ConfigError(f"duplicate section id {sid!r}")
            sections.append(sid)
            titles[sid] = str(s.get("title") or sid)
            if s.get("prompt_heading"):
                headings[sid] = s["prompt_heading"]
            if s.get("notes"):
                notes[sid] = list(s["notes"])
            if s.get("as_asked"):
                sec_asked[sid] = s["as_asked"]
            for q in s.get("questions", []):
                add_code(q["id"], q, sid)

    elif shape == "questions_only":
        # One synthetic section so the record shape stays constant. Its heading
        # is never rendered.
        sections.append(FLAT_SECTION)
        titles[FLAT_SECTION] = ""
        renders_sections = False
        for q in g.get("questions", []):
            add_code(q["id"], q, FLAT_SECTION)

    elif shape == "sections_only":
        # The theme is the coding unit: each section contributes exactly one code
        # with the same id, so `unit` and `subq` agree and nothing downstream has
        # to special-case a missing level.
        for s in g.get("sections", []):
            sid = str(s["id"])
            if sid in titles:
                raise ConfigError(f"duplicate section id {sid!r}")
            sections.append(sid)
            titles[sid] = str(s.get("title") or sid)
            add_code(sid, s, sid)
    else:
        raise ConfigError(
            f"guide.shape must be one of sections_with_questions, questions_only, "
            f"sections_only — got {shape!r}")

    if not codes:
        raise ConfigError("the guide defines no codes")

    # A section id that is a prefix of another is safe HERE, because parentage is
    # a lookup. It is refused anyway: any consumer that reaches for startswith()
    # would double-count, and that bug is invisible in the output.
    for a in sections:
        for b in sections:
            if a != b and b.startswith(a):
                raise ConfigError(
                    f"section id {a!r} is a prefix of {b!r}. Parentage here is explicit, "
                    f"but a prefix relation between section ids is a trap for anything "
                    f"that groups by string prefix — rename one of them.")
    return Guide(shape, sections, codes, parent, labels, defs, titles, renders_sections,
                 asked, headings, notes, sec_asked, g.get("intro", ""), bounds)


# --------------------------------------------------------------------------- #
# The study
# --------------------------------------------------------------------------- #

class Study:
    def __init__(self, cfg: dict, source: Optional[Path], raw_bytes: bytes):
        self.source = source
        self.sha256 = hashlib.sha256(raw_bytes).hexdigest()
        self.config_version = cfg.get("config_version", CONFIG_VERSION)
        self.record_schema = cfg.get("record_schema", "veriqualtool-1")

        s = cfg.get("study", {})
        self.id = s.get("id", "unnamed")
        self.title = s.get("title", self.id)
        self.domain_statement = s.get("domain_statement", "")
        # One noun phrase naming what the study is about, for report labels that
        # have to say it in passing ('Share of work on migration'). It is study
        # data rather than locale data: translating the report must not silently
        # rename the subject of the research.
        self.topic = s.get("topic", "the study topic")

        self.guide = _build_guide(cfg.get("guide", {}))
        self.fields = {k: list(v) for k, v in FIELDS.items()}
        self.text = TextPolicy(cfg.get("text", {}))

        self.vocab, self.list_vocab = self._vocabularies(cfg.get("vocabularies", {}))
        self._vocab_order = {k: list(v) for k, v in cfg.get("vocabularies", {}).items()
                             if isinstance(v, list)}

        pr = cfg.get("prompt", {})
        self.prompt_title = pr.get("title", f"{self.title} — coding prompt")
        self.role_paragraph = pr.get("role", self.domain_statement)
        self.example_block = pr.get("example_block", "")
        # The tie-break rules that name a study's OWN vocabulary values. Literal
        # lines in the prompt template would instruct every study's model to emit
        # values its own vocabulary may forbid. Supplied here, or generated from
        # the vocabulary.
        self.tiebreaks: Dict[str, str] = dict(pr.get("tiebreaks", {}))
        # Whether the prompt tells the model how many findings are ENOUGH.
        #
        # True (the default, and what every published figure was produced with)
        # keeps two numbers in the prompt: the completeness sweep's "at least one
        # finding for that code", and the coverage thresholds the model is told
        # about even though it is forbidden to emit coverage records. Measured on
        # the Bologna corpus, all ten of one model's per-question means fell
        # between 1.5 and 3.3 while the human coder's per-interview totals ranged
        # over 4.6x — output that does not move with the material in front of it.
        # A weaker model took the floor literally and returned exactly one finding
        # per question, ten times.
        #
        # False removes both. It states no quantity the model can satisfy and
        # stop at, leaving the standing instruction to be exhaustive. It is NOT
        # a Bologna setting: no study's own content appears in either wording,
        # and the default is unchanged so every pinned prompt sha still holds.
        self.sufficiency_hints = bool(pr.get("sufficiency_hints", True))
        # Three clauses that tell the model when NOT to emit a finding: the
        # recurrence rule (a point already made is not emitted again unless it
        # adds something new), the overlap rule (no two quotes may overlap), and
        # the absence of any statement about what shape a finished coding has.
        #
        # All three are defensible as written — they were put there to cut
        # run-to-run variance — and all three were measured against the Bologna
        # human coding, where they cost, in order: 279 of 874 segments (32%)
        # that re-use a code already used in that interview; 270 of 272
        # overlapping human spans, which are one passage coded under two
        # questions rather than one claim recorded twice; and the distribution
        # itself, the human using 6 of 16 codes with 34 findings in one while
        # the model used 10 of 10 with at most 5.
        #
        # True is the published wording, so every pinned prompt sha still holds.
        # False permits recurrence, permits one passage under two codes, and
        # states that an uneven profile is expected. See prompt.recurrence_rule,
        # prompt.overlap_rule and prompt.profile_expectation for each wording.
        self.deduplication = bool(pr.get("deduplication", True))
        self.finding_id_example = pr.get("finding_id_example", "")
        # How the model should name an interview whose transcript carries no code.
        # A literal such as "<COUNTRY>-XX (e.g. PL-XX)" would tell every study to
        # invent a Polish-shaped id — one line from the OVERRIDES block that
        # gives the real one. A model that meets an example and an instruction
        # disagreeing about the id follows the example, and has been observed
        # inventing exactly this shape.
        self.constructed_id_shape = pr.get("constructed_id_shape", "")
        # The interview id the worked example carries. Named so that assembly can
        # replace it with the real one: an example and an instruction that
        # disagree about the id are resolved by the model in favour of the example.
        self.example_interview_id = pr.get("example_interview_id", "")
        # What this study calls a section: 'unit' for a guide of units, 'section' by
        # default. It reaches the model as 'the four thematic units'.
        self.section_noun = str(cfg.get("guide", {}).get("section_noun", "section"))
        # Both forms, because a locale pack cannot pluralise a word the study
        # invented. English default; a study whose noun does not take -s says so.
        self.section_nouns = str(cfg.get("guide", {}).get("section_noun_plural",
                                                          self.section_noun + "s"))
        # Stage 4's model instruction. The project is named from the config, not
        # the source, because several studies share that module.
        self.short_name = pr.get("short_name", self.id)
        self.synthesis_field = pr.get("synthesis_field", self.topic)
        self.coverage_levels = self._coverage(cfg.get("coverage"))
        # Optional: the human coding this study is benchmarked against.
        ref = cfg.get("reference")
        self.reference = Reference(ref, source.parent if source else None) if ref else None
        if self.reference is not None:
            bad = {cat: [c for c in codes if c not in self.guide.codes]
                   for cat, codes in self.reference.category_map.items()}
            bad = {k: v for k, v in bad.items() if v}
            if bad:
                raise ConfigError(
                    f"reference.category_map names codes this study's guide does not have: "
                    f"{bad}. Known codes: {', '.join(self.guide.codes)}")
            outside: List[str] = []
            for x in self.reference.outside_declared:
                if x in self.guide.codes:
                    outside.append(x)
                elif x in self.guide.sections:
                    outside += self.guide.codes_in(x)
                else:
                    raise ConfigError(
                        f"reference.outside_reference names {x!r}, which is neither a "
                        f"code nor a section of this study's guide. Known sections: "
                        f"{', '.join(self.guide.sections)}")
            mapped = {c for codes in self.reference.category_map.values() for c in codes}
            both = sorted(set(outside) & mapped, key=self.guide.codes.index)
            if both:
                raise ConfigError(
                    f"reference.outside_reference and reference.category_map both name "
                    f"{', '.join(both)}: a code cannot answer to a human category and be "
                    f"outside what the human coded")
            self.reference.outside = [c for c in self.guide.codes if c in set(outside)]

    # -- vocabularies -------------------------------------------------------- #

    def _vocabularies(self, v: dict):
        overlap = set(v) & set(METHOD_VOCAB)
        if overlap:
            raise ConfigError(
                f"a study may not redefine method vocabularies: {sorted(overlap)}. "
                f"These encode the method rather than the domain; redefining one means "
                f"a different method.")

        scalar = {k: set(x) for k, x in METHOD_VOCAB.items()}
        for name in STUDY_SCALAR_VOCAB:
            if name not in v:
                raise ConfigError(f"vocabularies.{name} is required")
            scalar[name] = set(v[name])
        # level_referred has a generic default: a governance scale most studies
        # can use unchanged, which a study may extend, e.g. with eu / cross_border.
        scalar["level_referred"] = set(v.get(
            "level_referred", ["national", "regional", "local", "unspecified"]))

        lists = {}
        for name in STUDY_LIST_VOCAB:
            if name not in v:
                raise ConfigError(f"vocabularies.{name} is required")
            lists[name] = set(v[name])
        for name, required in (("time_frames", "unspecified"), ("groups", "unspecified")):
            if required not in lists[name]:
                raise ConfigError(f"vocabularies.{name} must include {required!r}")

        extra = set(v.get("extra_flags", []))
        clash = extra & METHOD_FLAGS
        if clash:
            raise ConfigError(f"extra_flags duplicate method flags: {sorted(clash)}")
        lists["flags"] = set(METHOD_FLAGS) | extra

        # An axis the researcher declared ABSENT, as opposed to one nobody
        # thought about. The vocabulary still has to carry 'unspecified' — the
        # record field is mandatory and the model must put something there — so
        # the two cases are indistinguishable in the data and have to be told
        # apart here. The workbook then reports the column as not-in-use rather
        # than as a constant, which is the difference between a stated design
        # decision and an oversight that looks like a measurement.
        absent = set(v.get("axes_not_in_use", []))
        unknown = absent - set(OPTIONAL_AXES)
        if unknown:
            raise ConfigError(
                f"vocabularies.axes_not_in_use names {sorted(unknown)}, which "
                f"{'is' if len(unknown) == 1 else 'are'} not an axis a study may "
                f"declare absent. Allowed: {', '.join(OPTIONAL_AXES)}.")
        for name in sorted(absent):
            values = lists.get(name) or scalar.get(name) or set()
            if values != {"unspecified"}:
                raise ConfigError(
                    f"vocabularies.axes_not_in_use lists {name!r}, but "
                    f"vocabularies.{name} declares {sorted(values)}. An axis is "
                    f"either absent or it has values; it cannot be both. Remove it "
                    f"from axes_not_in_use, or reduce {name} to [\"unspecified\"].")
        self.axes_not_in_use = absent
        return scalar, lists

    # -- coverage ------------------------------------------------------------ #

    def _coverage(self, c):
        levels = (c or {}).get("levels") if isinstance(c, dict) else None
        if not levels:
            levels = [{"id": "none", "max": 0}, {"id": "partial", "max": 2},
                      {"id": "full", "max": None}]
        ids = [l["id"] for l in levels]
        if set(ids) != METHOD_VOCAB["coverage"]:
            raise ConfigError(
                f"coverage levels must be exactly {sorted(METHOD_VOCAB['coverage'])}; "
                f"got {ids}. The thresholds are a study choice, the level names are not.")
        if levels[-1].get("max") is not None:
            raise ConfigError("the last coverage level must be open-ended (\"max\": null)")
        return levels

    def vocab_order(self, name, values):
        """Config order where the study gave one, else sorted — never set order.

        A set has no order, and the prompt is a document: two assemblies of the
        same config must produce the same bytes or the SHA in the manifest means
        nothing."""
        declared = self._vocab_order.get(name) or METHOD_VOCAB_ORDER.get(name)
        if name == "flags":
            declared = METHOD_FLAGS_ORDER + sorted(set(values) - set(METHOD_FLAGS_ORDER))
        if declared and set(declared) == set(values):
            return list(declared)
        return sorted(values)

    def cov_for(self, n: int) -> str:
        for lvl in self.coverage_levels:
            m = lvl.get("max")
            if m is None or n <= m:
                return lvl["id"]
        return self.coverage_levels[-1]["id"]

    def describe_coverage_rule(self, arrows: bool = False) -> str:
        """One sentence, generated, so the code and the prompt cannot disagree.

        Two renderings of one rule. The default is prose, for the Results
        document and the run manifest. `arrows=True` is the prompt's own
        typography — `` `0 → none` `` — and exists so the template can stop
        carrying the thresholds as a literal without changing a word of the text
        that is already published. The numbers come from the same place either
        way, which is the point.
        """
        parts = []
        prev = -1
        for lvl in self.coverage_levels:
            m = lvl.get("max")
            if m is None:
                span = f"{prev + 1} or more"
            elif m == prev + 1:
                span = f"{m}"
            else:
                span = f"{prev + 1}\u2013{m}"
            parts.append(f"`{span} \u2192 {lvl['id']}`" if arrows
                         else f"{span} is {lvl['id']}")
            prev = m if m is not None else prev
        return ", ".join(parts)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_study(path=None) -> Study:
    """Load the study config: explicit path, else $STUDY_CONFIG, else the default."""
    p = Path(path) if path else Path(os.environ.get(ENV_VAR) or DEFAULT_STUDY)
    if not p.exists():
        raise ConfigError(f"study config not found: {p}")
    raw = p.read_bytes()
    try:
        cfg = _strip_comments(json.loads(raw.decode("utf-8")))
    except json.JSONDecodeError as e:
        raise ConfigError(f"{p}: not valid JSON — {e}")

    # A misspelled or misplaced key is silently ignored, and the researcher gets a
    # study that does not do what the file says. That is the worst kind of config
    # error: everything runs, nothing warns, and the setting they carefully wrote
    # simply never took effect. Rejected outright, with the near-miss named.
    KNOWN = {"config_version", "record_schema", "review_status", "study", "guide",
             "text", "vocabularies", "prompt", "coverage", "reference",
             # Provenance, written by stage -1 and kept for citation. Read by
             # nothing at run time, but it is not a mistake to have it.
             "source_document"}
    unknown = [k for k in cfg if not k.startswith("_") and k not in KNOWN]
    if unknown:
        hints = []
        for k in unknown:
            near = difflib.get_close_matches(k, KNOWN, n=1, cutoff=0.7)
            hints.append(f"{k!r}" + (f" (did you mean {near[0]!r}?)" if near else ""))
        raise ConfigError(
            f"{p}: unknown top-level key(s): {', '.join(hints)}. Nothing reads them, so "
            f"whatever they were meant to configure is not configured. Known keys: "
            f"{', '.join(sorted(KNOWN))}. Prefix a key with '_' to keep it as a comment.")

    # The same rule one level down. A key inside a block that nothing reads would
    # be silently ignored — and the failure is invisible: a config carrying
    # study.short_name and study.synthesis_field, which nothing reads, would have
    # stage 4 write the study up under defaults while the config said otherwise.
    # A key that is valid in a DIFFERENT block is
    # named as such, because that is the mistake people actually make.
    for block, allowed in BLOCK_KEYS.items():
        sub = cfg.get(block)
        if not isinstance(sub, dict):
            continue
        stray = [k for k in sub if not k.startswith("_") and k not in allowed]
        if not stray:
            continue
        hints = []
        for k in stray:
            elsewhere = [b for b, ks in BLOCK_KEYS.items() if b != block and k in ks]
            if elsewhere:
                hints.append(f"{k!r} (that key belongs under {elsewhere[0]!r}, "
                             f"not {block!r})")
                continue
            near = difflib.get_close_matches(k, allowed, n=1, cutoff=0.7)
            hints.append(f"{k!r}" + (f" (did you mean {near[0]!r}?)" if near else ""))
        raise ConfigError(
            f"{p}: unknown key(s) in {block!r}: {', '.join(hints)}. Nothing reads "
            f"them, so whatever they were meant to configure is not configured. "
            f"Known keys in {block!r}: {', '.join(sorted(allowed))}. Prefix a key "
            f"with '_' to keep it as a comment.")

    # Built before the draft gate, so that a draft with an error in it is told
    # the error first, and a refused draft is known to be otherwise sound.
    study = Study(cfg, p, raw)
    status = str(cfg.get("review_status", "")).lower()
    if status.startswith("draft"):
        raise ConfigError(
            f"{p} is still marked {cfg.get('review_status')!r}. A generated draft must be "
            f"read before it can code a corpus — the ids and definitions in it determine "
            f"every count downstream. Everything else in it checks out. Read its "
            f"questions, definitions, include and exclude lines, then set "
            f"\"review_status\": \"reviewed\" in the file.")
    return study


def canonical_bytes(cfg: dict) -> bytes:
    """The byte string a config's SHA-256 is taken over."""
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
