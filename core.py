#!/usr/bin/env python3
"""
core.py — shared vocabulary, transcript handling and verbatim machinery
for VeriQualTool.

Imported by validate.py, report.py and synthesize.py so the
sub-question list, the closed vocabularies and — above all — the definition of
"this quote really is in the transcript" exist in exactly one place.

The verbatim layer finds each quotation in the source transcript and reports
the transcript's own text, with two features that Central European interview
material calls for:

  * Quote-character folding. The coding prompt forbids the `"` character inside
    any JSON string value and tells the model to render quotation marks in the
    source as 'single quotes'. A quote that is otherwise perfectly verbatim will
    therefore differ from the transcript exactly where the respondent quoted
    somebody. Folding every quotation mark to one sentinel keeps such quotes
    verifiable without weakening the check anywhere else.

  * Turn-aware search. Quotes are looked for in each turn separately rather than
    in the flat transcript. That yields the true `quote_loc` for free, and it
    turns prompt rule 5 — never quote an interviewer turn — from an instruction
    into a mechanical check: a quote found only in a Researcher turn is reported
    as such instead of passing silently.
"""

import contextlib
import glob
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

def _console_utf8() -> None:
    """Windows consoles default to a legacy code page, which mangles Polish
    characters and the marks used to flag bad quotes. Reports that flag problems
    are worth nothing if the flag itself is unreadable."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


_console_utf8()

# --------------------------------------------------------------------------- #
# The study definition
#
# The sub-question codes, unit titles, labels and vocabulary tables are exactly
# what differs from one study to the next.
#
# They are derived from one JSON config, so a study is described in a file that
# can be reviewed, hashed and cited rather than edited into the source. The
# module-level names below expose that config to the rest of the code.
#
# Which config: $STUDY_CONFIG, else study.DEFAULT_STUDY.
# --------------------------------------------------------------------------- #

import study as _study

# A refused config is an answer for the person running a stage, not a fault in
# the code, so it stops with the reason and no traceback. A program importing
# this module gets the same SystemExit, which carries the reason as its message.
try:
    STUDY = _study.load_study()
except _study.ConfigError as _e:
    raise SystemExit(f"stopped: {_e}") from None
GUIDE = STUDY.guide

SCHEMA = STUDY.record_schema

# Ordered coding frame. GUIDE.section_of() and GUIDE.codes_in() give a code's
# parent and a section's codes by lookup; do not derive either from spelling.
SUBQ = list(GUIDE.codes)
UNIT_TITLE = {s: GUIDE.section_title(s) for s in GUIDE.sections}
SUBQ_LABEL = {c: GUIDE.label(c) for c in SUBQ}

FIELDS = STUDY.fields
VOCAB = STUDY.vocab
LIST_VOCAB = STUDY.list_vocab

TRANSCRIPT_EXTS = (".txt", ".md", ".text", ".docx")


def refuse_scaffold(action: str = "code interviews") -> None:
    """Stop if the loaded study is the template rather than a real study.

    The template is what an unset $STUDY_CONFIG resolves to. It loads and passes
    every check on purpose — the tools need something valid to import — but
    coding under it would attach real interviews to an invented four-question
    frame and produce a workbook that looks entirely normal. Called from the
    main() of every stage that touches a corpus, and from none that does not:
    normalize_guide.py runs under the template legitimately, because writing the
    real config is its job.
    """
    if STUDY.id != _study.SCAFFOLD_ID:
        return
    sys.exit(
        f"refusing to {action}: no study is selected, so the TEMPLATE config is "
        f"loaded\n    ({STUDY.source})\n\n"
        f"Its guide is four invented questions and it describes no research. "
        f"Coding against it would produce a workbook that looks entirely normal "
        f"and means nothing.\n\n"
        f"Either name your study:\n"
        f"    export STUDY_CONFIG=studies/your-study/study.json      # macOS/Linux\n"
        f"    $env:STUDY_CONFIG = \"studies\\your-study\\study.json\"       # Windows\n\n"
        f"or create one from your research questions:\n"
        f"    python3 normalize_guide.py research/questions.txt ...\n")


# Set by analyze.py for every stage it runs. Under the wrapper a stage does not
# print its own `next:` line: the wrapper prints the next step itself, and two
# different "next" commands on one screen leave a reader not knowing which to type.
WRAPPER_ENV = "VERIQUALTOOL_WRAPPER"


def under_wrapper() -> bool:
    """True when this stage was started by analyze.py."""
    import os
    return os.environ.get(WRAPPER_ENV) == "1"


def next_command(script: str, *args) -> str:
    """The command a stage prints after `next:`, runnable exactly as printed.

    The command says `python3` (`python` on Windows), because `python` on macOS is
    Python 2 or nothing;
    it carries STUDY_CONFIG, because without it the command would run under the
    template study and be refused; and it quotes every argument, so a folder with
    a space in its name stays one argument. STUDY_CONFIG is carried as it was set,
    relative paths included — the command is meant for the same terminal, in the
    same folder.
    """
    import os
    import shlex
    cfg = os.environ.get("STUDY_CONFIG")
    if os.name == "nt":
        q = lambda s: s if re.fullmatch(r"[\w.:\\/=-]+", s) else "'" + s.replace("'", "''") + "'"
        env = f"$env:STUDY_CONFIG = {q(cfg)}; " if cfg else ""
        return env + " ".join(["python", q(script)] + [q(str(a)) for a in args])
    env = f"STUDY_CONFIG={shlex.quote(cfg)} " if cfg else ""
    return env + " ".join(["python3", shlex.quote(script)] + [shlex.quote(str(a)) for a in args])


def cov_for(n: int) -> str:
    """The coverage rule for this study, e.g. 0 -> none, 1-2 -> partial, 3+ -> full."""
    return STUDY.cov_for(n)


# The words the two report documents are written in. Loaded here so stages 3 and
# 4 share one pack, chosen by the study, rather than each reaching for its own.
#
# What is localised: prose in the Word documents. What is NOT, ever: workbook
# column names, sheet names, record field names, vocabulary values and the
# verification_code token. Those are the contract stage 4 reads by name, and a
# translated contract is how a corpus silently rejects all of itself.
import locale_packs as _lp

LOCALE = _lp.load(STUDY.text.locale)
# What this study calls its sections, available to every message in the pack. The
# pack owns the sentence; the study owns the noun. Without this, 'Unit 2' headed
# a table in a study that has no units, and the Results section told every reader
# the material was coded against thematic units whatever the guide called them.
LOCALE.defaults = {
    "section_noun": STUDY.section_noun,
    "section_nouns": STUDY.section_nouns,
    "Section_noun": STUDY.section_noun[:1].upper() + STUDY.section_noun[1:],
}


# --------------------------------------------------------------------------- #
# Loose normalisation, used for the inflection-tolerant `contains` check
# --------------------------------------------------------------------------- #

def norm(s) -> List[str]:
    """Loose normalisation for containment checks: alphanumerics and spaces only.

    Diacritics fold here too, via the same `_fold` the verbatim matcher uses, so the
    'value does not appear verbatim in quote' warning stops firing on an accent alone.
    No index map is kept on this path, so nothing depends on the fold being 1:1.
    """
    s = unicodedata.normalize("NFKC", str(s))
    s = "".join(_fold(ch) for ch in s)
    return "".join(ch for ch in s if ch.isalnum() or ch.isspace()).split()


def stem(word: str) -> str:
    """Crude stemmer: enough to see past Slavic case endings.

    'procedura'/'procedury' -> 'proce', 'Prawo'/'Prawa' -> 'praw',
    'wiza'/'wizę' -> 'wiz'. Deliberately loose — this backs a warning, and a
    missed warning costs less than a false one that trains you to ignore them.
    """
    return word[:4] if len(word) > 4 else word[:3]


TOKENIZER = STUDY.text.tokenizer


def default_country():
    """The site code to assume when a register row does not name one.

    Taken from the study, never from a literal. A single-site study answers this
    unambiguously; a multi-site one must be told, because guessing would file an
    interview under the wrong country and every cross-site count would be wrong.
    """
    codes = sorted(VOCAB.get("country") or ())
    return codes[0] if len(codes) == 1 else None



def tokens(s) -> List[str]:
    """Cut text into the units `contains` compares.

    Three strategies, chosen by the study, because no single one works across
    language families. The prefix cut this project was built on assumes words
    are whitespace-separated and inflect at the end — true of Czech and Polish,
    false of Chinese and Japanese, which write no spaces between words at all
    and would arrive here as one enormous token that matches nothing.

    Whichever is chosen, this path backs a WARNING and stage 4's quote lookup.
    It never touches norm_map or recover_verbatim, so no choice made here can
    weaken the verbatim guarantee — the worst a wrong tokenizer can do is make a
    warning fire, or fail to.
    """
    words = norm(s)
    if TOKENIZER == "char":
        return [ch for w in words for ch in w]
    if TOKENIZER == "identity":
        return words
    return [stem(w) for w in words]


def contains(hay, needle) -> bool:
    """True if the needle appears in the haystack, allowing for inflection."""
    h, n = tokens(hay), tokens(needle)
    if not n:
        return True
    return any(h[i:i + len(n)] == n for i in range(len(h) - len(n) + 1))


# --------------------------------------------------------------------------- #
# Strict verbatim recovery (index-preserving character folding)
# --------------------------------------------------------------------------- #

# Every quotation mark folds to one sentinel. The coding prompt bans `"` inside
# JSON string values and asks for 'single quotes' instead, so a faithful quote
# still differs from the transcript wherever the respondent quoted somebody.
#
# The CJK and fullwidth forms have to be listed EXPLICITLY. It would be tempting
# to reach for NFKC, which maps ＂ to " and ｜ to | in one call — but NFKC also
# expands ﬁ to fi and ½ to 1⁄2, one character becoming two, which is precisely
# what the index map below cannot survive. So compatibility equivalence is spelled
# out, character by character, only where it stays 1:1.
_QUOTES = "\"'‘’‚‛“”„‟«»‹›`´「」『』〝〞〟＂＇﹁﹂﹃﹄"
_DASHES = "‐‑‒–—―−­－"
# Ellipsis, in every spelling: U+2026, the two- and three-dot leaders, and the
# fullwidth stop. All fold to "." and are then run-collapsed, so "…" and "..."
# and "．．．" are one string by the time anything is compared.
_DOTS = "…‥⋯．"

# Invisible formatting characters, dropped outright rather than folded. A model
# never reproduces a zero-width space, so leaving one in the source guarantees a
# mismatch in the middle of an otherwise perfect quotation. Dropping is safe for
# the index map for the same reason collapsing a run of spaces is: the map keeps
# one entry per EMITTED character, and the recovered substring spans the gap.
#
# ZWNJ (U+200C) and ZWJ (U+200D) are deliberately NOT here: in Persian, Arabic
# and the Indic scripts they are orthographic, and dropping them would join words
# that the writer separated.
# Written as escapes on purpose: these characters are invisible in an editor, so
# a literal set would be a blank-looking string nobody could review or maintain.
_DROP = frozenset("\u200b\u2060\ufeff")

_PUNCT_FOLD: Dict[str, str] = {}
for _c in _QUOTES:
    _PUNCT_FOLD[_c] = "'"
for _c in _DASHES:
    _PUNCT_FOLD[_c] = "-"
for _c in _DOTS:
    _PUNCT_FOLD[_c] = "."

# Diacritics fold too, WHERE THE SCRIPT ALLOWS IT. A model reproducing Czech,
# Slovak or Polish drops or mangles an accent often enough that strict matching
# rejects quotations that really are in the transcript — and a rejected quotation
# is treated as a finding with no evidence, so an accent becomes a lost respondent.
# Folding cannot launder anything: a match still returns the EXACT transcript
# substring, accents and all, so what reaches the page is the source's spelling
# rather than the model's. Nor does it weaken the anti-fabrication check in any way
# that matters — at quote length, accents carry almost no discriminative power, and
# every word must still occur in sequence.
#
# That argument is about ACCENTS, and it does not survive the move to other
# scripts, where the same combining marks distinguish letters rather than decorate
# them. study.TextPolicy holds the gate; see the note there. The default is LATIN
# alone.
FOLD_SCRIPTS = STUDY.text.fold_scripts

# Ł, Đ and Ø have no canonical decomposition, so NFD leaves them alone and they
# need stating outright. Turkish ı likewise: it is a letter in its own right, not
# an i stripped of its dot, and NFD will not touch it. A study may add to this
# through text.fold_overrides, which asserts each entry is one character to one.
_NO_DECOMPOSITION = {"ł": "l", "đ": "d", "ø": "o", "ı": "i"}
_NO_DECOMPOSITION.update(STUDY.text.fold_overrides)

# The Combining Diacritical Marks block — the generic accents that sit on Latin,
# Greek and Cyrillic bases. Marks belonging to a particular script (Arabic hamza,
# Devanagari nukta, the Japanese dakuten) live elsewhere and are named for their
# script, so they never fall in this range and are never dropped by accident.
_GENERIC_MARKS = ("\u0300", "\u036f")

# One character in, AT MOST one character out — always. norm_map builds an index
# map with one entry per emitted character, and a fold that expanded 'ﬁ' to 'fi'
# or 'ß' to 'ss' would shift every later index and hand back the wrong substring.
# NFD (canonical), not NFKD, precisely because NFKD performs those expansions;
# anything that does not reduce to a single character is left untouched.
_FOLD_CACHE: Dict[str, str] = {}
_SCRIPT_CACHE: Dict[str, str] = {}


def script_of(ch: str) -> str:
    """The character's script, as the first word of its Unicode name.

    'LATIN SMALL LETTER A WITH ACUTE' -> LATIN, 'CYRILLIC SMALL LETTER SHORT I'
    -> CYRILLIC, 'CJK UNIFIED IDEOGRAPH-4E2D' -> CJK. Crude, and exactly right
    for the one question asked of it: may this character's marks be folded away?
    No dependency, no table to keep current.
    """
    hit = _SCRIPT_CACHE.get(ch)
    if hit is None:
        name = unicodedata.name(ch, "")
        hit = _SCRIPT_CACHE[ch] = name.split(" ", 1)[0] if name else ""
    return hit


def folds_diacritics(ch: str) -> bool:
    return script_of(ch) in FOLD_SCRIPTS


def _compute_fold(ch: str) -> str:
    hit = _PUNCT_FOLD.get(ch)
    if hit is not None:
        return hit
    if ch in _DROP:
        return ""
    if folds_diacritics(ch):
        hit = _NO_DECOMPOSITION.get(ch) or _NO_DECOMPOSITION.get(ch.lower())
        if hit is not None:
            return hit
        # NFD on the character itself, not on its lowercase. Turkish İ lowercases
        # to a TWO-character sequence (i + combining dot above), so folding the
        # lowercase form first bailed out on the length guard and left a capital
        # İ standing in an otherwise lowercased string, where nothing matched it.
        base = "".join(c for c in unicodedata.normalize("NFD", ch)
                       if not unicodedata.combining(c))
        if len(base) == 1:
            ch = base
    low = ch.lower()
    return low if len(low) == 1 else ch


def _fold(ch: str) -> str:
    hit = _FOLD_CACHE.get(ch)
    if hit is None:
        hit = _FOLD_CACHE[ch] = _compute_fold(ch)
    return hit


def norm_map(source: str) -> Tuple[str, List[int]]:
    """Return (normalized, index_map).

    `normalized` collapses runs of whitespace to one space, lowercases, folds
    quotation marks, dashes and diacritics to canonical forms, and collapses a run
    of dots to a single dot. index_map[i] is the index in `source` of normalized
    character i, so the EXACT original substring can always be recovered after a
    tolerant match.

    The dot run matters as much as the whitespace run. An ellipsis is written two
    ways — one character U+2026, or three periods — and transcription software and
    the coding model do not always agree on which. Folding U+2026 to "." alone does
    not reconcile them: it leaves one dot facing three, so a quotation that is
    perfectly verbatim is rejected as absent from the transcript and its finding is
    counted as evidence-free. Collapsing runs on both sides makes the two spellings
    the same string. It is the same many-to-one trick already used for whitespace,
    so the index map still points at real source positions: a collapsed run maps to
    its first character, exactly as a collapsed run of spaces does.

    Decomposed input is handled here rather than in the fold, because whether an
    accent may be dropped depends on the BASE it sits on, which a per-character
    fold cannot see. A transcript saved on macOS may hold 'e' + U+0301 where the
    model wrote a precomposed 'é'; folding the precomposed form to 'e' and leaving
    the sequence at two characters would make a perfect quotation unmatchable. So
    a generic combining mark is dropped exactly when the character it modifies is
    one whose diacritics this study folds — か followed by a dakuten keeps it, e
    followed by an acute does not.

    This is also `_norm_needle`'s implementation, so the two sides of every
    comparison normalise through the same code and cannot drift apart.
    """
    chars: List[str] = []
    idx_map: List[int] = []
    prev_space = prev_dot = drop_marks = False
    lo, hi = _GENERIC_MARKS
    for i, ch in enumerate(source):
        if ch.isspace():
            if prev_space:
                continue
            chars.append(" ")
            idx_map.append(i)
            prev_space, prev_dot, drop_marks = True, False, False
        else:
            if lo <= ch <= hi and unicodedata.combining(ch):
                if drop_marks:
                    continue
            else:
                drop_marks = folds_diacritics(ch)
            folded = _fold(ch)
            if not folded:
                continue
            if len(folded) != 1:
                # The invariant, checked where it is created rather than trusted.
                # Everything downstream indexes idx_map by position in `chars`, so
                # a two-character fold silently shifts every index after it and
                # recover_verbatim starts handing back spans that are off by one,
                # then two, then more — real substrings of the transcript, still
                # presented as verified, each one slightly not what was said.
                #
                # Round-tripping the recovered span cannot catch this: both sides
                # of that comparison go through the same broken fold and agree
                # with each other. Only the length can catch it, and here is the
                # only place it is knowable.
                raise RuntimeError(
                    f"character fold is not 1:1: {ch!r} folds to {folded!r}. "
                    f"A fold must map exactly one character to exactly one "
                    f"character (or to nothing). Check text.fold_overrides in the "
                    f"study config and the fold tables in this module.")
            if folded == ".":
                if prev_dot:
                    continue
                prev_dot = True
            else:
                prev_dot = False
            chars.append(folded)
            idx_map.append(i)
            prev_space = False
    return "".join(chars), idx_map


def _norm_needle(citation: str) -> str:
    return norm_map(citation)[0].strip()


def recover_span(citation: str, source: str,
                 norm_source: str, idx_map: List[int]) -> Optional[Tuple[int, int]]:
    """The half-open character span `[start, end)` of `citation` inside `source`,
    or None if it does not occur there under the normalisation above.

    Split out of `recover_verbatim` so that two spans can be compared for overlap
    without either side losing its position. Measuring whether a model's quotation
    covers the same passage a human coder marked needs offsets, not text: two
    different substrings of the same sentence are the same evidence, and two
    identical short phrases occurring twice in one turn are not.

    One fallback is allowed: a citation whose only mismatch is trailing
    punctuation. The prompt permits an ellipsis at the end of a genuinely
    unfinished sentence, and transcripts render that inconsistently.
    """
    c = _norm_needle(citation)
    if not c:
        return None
    pos = norm_source.find(c)
    if pos == -1:
        trimmed = c.rstrip(" .,;:-!?")
        if len(trimmed) < 15 or trimmed == c:
            return None
        pos = norm_source.find(trimmed)
        if pos == -1:
            return None
        c = trimmed
    start = idx_map[pos]
    end = idx_map[pos + len(c) - 1]
    # A collapsed run maps to its FIRST character, so a match ending inside a run of
    # dots would otherwise hand back "text." where the transcript reads "text...".
    # Extend through the rest of the run: still an exact substring, and the whole
    # span the respondent actually trailed off over.
    if _fold(source[end]) == ".":
        while end + 1 < len(source) and _fold(source[end + 1]) == ".":
            end += 1
    out = source[start:end + 1]

    # The one assertion the whole method rests on, checked rather than assumed.
    #
    # Everything above trusts that the index map has exactly one entry per emitted
    # character. A fold that broke that — a config override expanding 'ß' to 'ss',
    # a future normalisation that emitted two characters for one — would shift
    # every index after it and return the WRONG substring of the transcript. That
    # substring would still be a real passage from a real respondent turn; it would
    # still be presented as verified; and nothing about it would look wrong on the
    # page. Round-tripping the recovered span back through the same normaliser
    # catches the entire class in microseconds.
    if _norm_needle(out) != c:
        _fold_invariant_broken(citation, out, c)
        return None
    return start, end + 1


def recover_verbatim(citation: str, source: str,
                     norm_source: str, idx_map: List[int]) -> Optional[str]:
    """If `citation` occurs in `source` under the normalisation above, return the
    EXACT substring of `source` — guaranteed verbatim, whatever the model wrote.
    Otherwise None."""
    span = recover_span(citation, source, norm_source, idx_map)
    return None if span is None else source[span[0]:span[1]]


_FOLD_ALARM = {"raised": False}


def _fold_invariant_broken(citation: str, recovered: str, needle: str) -> None:
    """Report a broken fold once, loudly, and never silently.

    Returning None from recover_verbatim is the safe direction — the finding is
    reported as having no evidence rather than being given somebody else's words —
    but it looks exactly like a model failure in the output, so the cause has to
    be said out loud or it would be diagnosed as a bad model for weeks.
    """
    if _FOLD_ALARM["raised"]:
        return
    _FOLD_ALARM["raised"] = True
    print(
        f"\n!! CHARACTER FOLD IS NOT 1:1 — verification is degraded.\n"
        f"   A recovered span did not normalise back to the quotation that matched it,\n"
        f"   which means the index map no longer lines up with the source. Every quote\n"
        f"   affected is being reported as not found rather than risk quoting the wrong\n"
        f"   passage. Check text.fold_overrides in the study config: each entry must map\n"
        f"   exactly one character to exactly one character.\n"
        f"     quotation began: {citation[:60]!r}\n"
        f"     span recovered : {recovered[:60]!r}\n"
        f"     normalised to  : {_norm_needle(recovered)[:60]!r}\n"
        f"     expected       : {needle[:60]!r}\n",
        file=sys.stderr)


# --------------------------------------------------------------------------- #
# Transcripts: reading and turn parsing
# --------------------------------------------------------------------------- #

@dataclass
class Turn:
    number: int          # 1-based, as printed in the prepared transcript
    speaker: str         # the label as it appears, e.g. "Researcher", "PL_1"
    role: str            # "researcher" | "respondent" | "unknown"
    text: str            # the turn's own text, verbatim
    norm: str = ""       # normalised form of `text`
    idx_map: List[int] = field(default_factory=list)

    def index(self) -> None:
        self.norm, self.idx_map = norm_map(self.text)


# `[001] Researcher: text...` — the format written by prepare.py.
# The separator accepts the fullwidth colon as well as the ASCII one, and the
# speaker class must exclude BOTH. Excluding only ":" would let a label written
# with a fullwidth colon swallow the whole line as the speaker name.
TURN_RE = re.compile(r"^\s*\[(\d+)\]\s*([^:\uff1a]{1,60}?)\s*[:\uff1a]\s*(.*)$")

# prepare.py records which label it decided was the respondent, so the roles
# established (and checked by a human) at stage 0 are the ones used everywhere
# after. Without it, every later stage re-guesses from the label text, and a
# transcript whose interviewer is called something unrecognised — 'Osoba A',
# 'Speaker 1' — would have its interviewer turns treated as respondent evidence.
RESPONDENT_HEADER = re.compile(r"^\s*#\s*respondent:\s*(.+?)\s*$")

# Compared with diacritics stripped, so one entry covers every spelling a
# transcriber might use: 'moderátor' and 'moderator', 'výzkumník' and 'vyzkumnik'.
# All four project languages are listed — a label not recognised here is treated
# as a respondent, which would silently admit interviewer turns as evidence.
RESEARCHER_HINTS = {
    # English
    # "r" is deliberately ABSENT. It abbreviates researcher and respondent
    # equally, in every language below, and guessing wrong swaps the two roles
    # for a whole corpus — which makes the interviewer's words the admissible
    # evidence and discards the respondent's. A study whose transcripts use it
    # says which it means in text.roles; unclaimed, it stays unknown and
    # prepare reports that it could not settle the roles.
    "researcher", "interviewer", "moderator", "interview", "int", "i",
    # Czech
    "tazatel", "tazatelka", "vyzkumnik", "vyzkumnice", "vyzkumnicka", "badatel",
    "anketar", "anketarka", "dotazovatel", "dotazovatelka",
    # Slovak
    "vyskumnik", "vyskumnicka", "opytujuci", "moderatorka", "anketar", "anketarka",
    # Polish
    "badacz", "badaczka", "prowadzacy", "prowadzaca", "ankieter", "ankieterka",
    # NOT "rozmowca": Polish *rozmówca* is the person being talked TO, and it is
    # an ordinary transcript label for the interviewee. Listed here, it would
    # settle the roles the wrong way round, because a role word is trusted
    # evidence: a loud volume guess would turn into a silent swap that makes the
    # interviewer's words the corpus's evidence. It is in RESPONDENT_HINTS below.
    # "wywiadowca" means a scout, not an interviewer, and is not listed.
    # Hungarian
    "kutato", "kerdezo", "interjuztato", "interjukeszito",
    # Italian. The Bologna benchmark corpus is in Italian and matched NEITHER
    # list, so every file in it fell through to the who-spoke-most branch —
    # the one step this ladder exists to avoid reaching.
    "intervistatore", "intervistatrice", "ricercatore", "ricercatrice",
    "moderatore", "moderatrice",
    # Spanish
    "entrevistador", "entrevistadora", "investigador", "investigadora",
    "moderador", "moderadora",
    # German
    "interviewer", "interviewerin", "forscher", "forscherin",
    "befrager", "befragerin", "moderatorin",
    # French
    "enqueteur", "enquetrice", "chercheur", "chercheuse", "intervieweur",
    "intervieweuse", "animateur", "animatrice",
    # Portuguese
    "entrevistador", "entrevistadora", "investigador", "investigadora",
    "moderador", "moderadora", "pesquisador", "pesquisadora",
}

# The counterpart list, and the reason it exists: many transcripts label BOTH
# parties by role rather than by code — 'Anketár' and 'Respondent'. Recognising
# only the interviewer side would leave every other label a candidate respondent,
# so the choice would fall through to who speaks the most, which is a weak
# signal: an interviewer reading out a long guide can outweigh a terse
# respondent. On one real corpus that picked the INTERVIEWER as respondent in 3
# files of 58, which admits the interviewer's words as evidence — the single
# failure this pipeline exists to prevent.
#
# Recognising the respondent POSITIVELY settles the roles without guessing.
# Matched with diacritics stripped, like RESEARCHER_HINTS.
RESPONDENT_HINTS = {
    # English
    "respondent", "interviewee", "participant", "informant",
    # Czech
    "dotazovany", "dotazovana", "ucastnik", "ucastnice",
    # Slovak
    "opytovany", "opytovana", "respondentka",
    # Polish
    "respondentka", "badany", "badana", "uczestnik", "uczestniczka", "rozmowca",
    # Hungarian
    "valaszado", "interjualany", "resztvevo",
    # Italian
    "intervistato", "intervistata", "partecipante", "informatore", "informatrice",
    # Spanish
    "entrevistado", "entrevistada", "participante", "informante",
    # German
    "befragter", "befragte", "teilnehmer", "teilnehmerin", "interviewte",
    "interviewter", "gespraechspartner", "gesprachspartner",
    # French
    "enquete", "enquetee", "repondant", "repondante", "participante",
    "interviewe", "interviewee",
    # Portuguese
    "entrevistado", "entrevistada", "participante", "informante",
}


def _strip_diacritics(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c))


def _hint_key(label: str) -> str:
    return _strip_diacritics(unicodedata.normalize("NFKC", label)).strip().strip(":").lower()


# The study's own labels, folded in on top of the built-ins. An explicit entry
# WINS over a built-in on the other side: the study knows its transcripts and the
# default list is guessing. That is how a corpus whose "R" means respondent
# escapes the built-in "r" meaning researcher without editing this file.
_STUDY_RESEARCHER = {_hint_key(x) for x in STUDY.text.researcher_labels}
_STUDY_RESPONDENT = {_hint_key(x) for x in STUDY.text.respondent_labels}


def _looks_like_researcher(label: str) -> bool:
    k = _hint_key(label)
    if k in _STUDY_RESEARCHER:
        return True
    if k in _STUDY_RESPONDENT:
        return False
    return k in RESEARCHER_HINTS


def _looks_like_respondent(label: str) -> bool:
    """True for a label that names the interviewed party by role rather than by code."""
    k = _hint_key(label)
    if k in _STUDY_RESPONDENT:
        return True
    if k in _STUDY_RESEARCHER:
        return False
    return k in RESPONDENT_HINTS


def read_transcript(path: Path) -> str:
    """Read .txt/.md/.docx into plain text. .docx paragraphs and table cells are
    both extracted, in document order, so nothing hidden in a table is lost.

    Legacy .doc is refused rather than read. Its bytes are an OLE container, not
    text, so every encoding below would "succeed" and return binary noise — and a
    transcript of noise makes every quotation unverifiable, which surfaces three
    stages later as 100% of findings having no evidence.
    """
    suffix = path.suffix.lower()
    if suffix == ".doc":
        sys.exit(f"{path.name}: legacy .doc is not readable — convert it to .docx or .txt first")
    if suffix == ".docx":
        return "\n".join(_docx_lines(path))
    return decode_text(path.read_bytes(), path)


# Byte-order marks, longest first: the UTF-32 marks BEGIN with the UTF-16 LE mark,
# so testing in the other order reads a UTF-32 file as UTF-16 and gets every other
# character as a NUL.
_BOMS = (
    (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\xfe\xff", "utf-16"),
    (b"\xff\xfe", "utf-16"),
    (b"\xef\xbb\xbf", "utf-8-sig"),
)


def decode_text(data: bytes, path: Path) -> str:
    """Decode transcript bytes, or refuse — never guess silently.

    A ladder that ended in latin-1 would never raise: every byte string is valid
    latin-1, so a UTF-8 file that failed for any reason would be decoded as
    mojibake and returned without a word of complaint.

    That failure is expensive and arrives late. A mojibake transcript parses into
    turns, codes fine, costs a full API bill, and then produces a workbook in
    which one hundred percent of quotations cannot be found — which reads exactly
    like a catastrophic model failure and is diagnosed as one.

    So: a byte-order mark decides outright; otherwise UTF-8, which is strict
    enough that a wrong guess raises. Only then are the study's declared legacy
    codecs tried, and a hit is announced rather than assumed. Nothing decodes,
    nothing is returned.
    """
    for bom, enc in _BOMS:
        if data.startswith(bom):
            return data.decode(enc)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    for enc in STUDY.text.legacy_encodings:
        try:
            text = data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        print(f"  ! {path.name}: not valid UTF-8; read as {enc}. Check the accented "
              f"characters, and re-save the file as UTF-8 to remove the doubt.",
              file=sys.stderr)
        return text
    tried = ", ".join(STUDY.text.legacy_encodings)
    fallbacks = (f" or as any of {tried}" if tried else
                 ", and this study declares no legacy encodings to fall back on")
    raise SystemExit(
        f"{path}: cannot be decoded as UTF-8{fallbacks}.\n"
        f"  Re-save it as UTF-8, or add its encoding to text.legacy_encodings in the "
        f"study config. It is NOT read with replacement characters: a transcript full "
        f"of them makes every quotation unverifiable, and you would not find out until "
        f"after the coding run had been paid for.")


def _docx_lines(path: Path) -> List[str]:
    try:
        from docx import Document
        from docx.document import Document as _DocxDocument
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table, _Cell
        from docx.text.paragraph import Paragraph
    except ImportError:
        sys.exit("python-docx is needed for .docx files:  pip install python-docx")

    def block_items(parent):
        if isinstance(parent, _DocxDocument):
            parent_elm = parent.element.body
        elif isinstance(parent, _Cell):
            parent_elm = parent._tc
        else:
            return
        for child in parent_elm.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, parent)
            elif isinstance(child, CT_Tbl):
                yield Table(child, parent)

    def lines(parent):
        for block in block_items(parent):
            if isinstance(block, Paragraph):
                txt = block.text.strip()
                if txt:
                    yield txt
            else:
                for row in block.rows:
                    cells, prev = [], None
                    for cell in row.cells:
                        ctext = " ".join(lines(cell)).strip()
                        if ctext and ctext != prev:      # merged cells repeat
                            cells.append(ctext)
                        prev = ctext
                    if cells:
                        yield "\t".join(cells)

    return list(lines(Document(str(path))))


def parse_turns(text: str, respondent_label: Optional[str] = None) -> List[Turn]:
    """Parse a prepared, turn-numbered transcript into Turn objects.

    Only the `[NNN] Speaker: text` form is accepted here — producing that form
    from a raw transcript is prepare.py's job, deliberately kept separate
    so that guessing at speaker labels never happens silently during analysis.
    """
    if respondent_label is None:
        for raw in text.splitlines():
            h = RESPONDENT_HEADER.match(raw)
            if h:
                respondent_label = h.group(1)
                break
            if TURN_RE.match(raw):
                break            # header, if any, precedes the first turn

    turns: List[Turn] = []
    for raw in text.splitlines():
        m = TURN_RE.match(raw)
        if m:
            number, speaker, body = int(m.group(1)), m.group(2).strip(), m.group(3)
            if respondent_label is not None:
                role = "respondent" if speaker == respondent_label else "researcher"
            else:
                role = "researcher" if _looks_like_researcher(speaker) else "respondent"
            turns.append(Turn(number, speaker, role, body))
        elif turns:
            turns[-1].text += "\n" + raw
    for t in turns:
        t.text = t.text.strip()
        t.index()
    return turns


def respondent_text(turns: List[Turn]) -> str:
    return "\n\n".join(t.text for t in turns if t.role == "respondent")


# --------------------------------------------------------------------------- #
# Locating a quote in a parsed transcript
# --------------------------------------------------------------------------- #

@dataclass
class QuoteHit:
    verbatim: str        # the exact substring of the transcript
    turn: int            # turn number it was found in
    speaker: str
    role: str
    redacted: bool = False   # matched only once anonymisation gaps were allowed
    # Character offsets into that turn's own text, half-open. Carried so two
    # quotations can be tested for overlap — the only frame-free way to ask
    # whether a model and a human coder pointed at the same passage.
    start: Optional[int] = None
    end: Optional[int] = None

    def overlaps(self, other: "QuoteHit") -> int:
        """Characters this hit and `other` have in common. 0 if they are in
        different turns, or if either was located without offsets."""
        if other is None or self.turn != other.turn:
            return 0
        if None in (self.start, self.end, other.start, other.end):
            return 0
        return max(0, min(self.end, other.end) - max(self.start, other.start))

    def __len__(self) -> int:
        if None in (self.start, self.end):
            return len(self.verbatim)
        return self.end - self.start


# Prompt rule 9 requires identifying details to be replaced INSIDE the quote, in
# both languages: 'in the X region, where I live' becomes 'in [a region], where I
# live'. Rule 8 requires quotes to be verbatim. The two pull against each other,
# and a correctly anonymised quote will never be found in the raw transcript —
# the transcript still holds the real name. Treating that as a fabricated quote
# would punish the model for obeying the anonymity rule, so bracketed spans are
# matched as gaps.
#
# A placeholder names what it stands for, so it holds at least one letter or
# digit. '[...]' and '[…]' name nothing: they are elisions, and an elision joins
# two passages the respondent did not say together. An unbracketed '...' is not
# a gap, so a bracketed one is not either.
REDACTION = re.compile(r"\[(?=[^\[\]]*[^\W_])[^\[\]]{1,80}\]")
MAX_REDACTION_GAP = 90       # characters a single [placeholder] may stand in for
MIN_LITERAL_CHARS = 20       # total real text required, so a match means something


def has_redaction(quote: str) -> bool:
    return bool(REDACTION.search(quote))


def _redaction_regex(quote: str) -> Optional[re.Pattern]:
    """Build a normalised pattern where each [placeholder] becomes a bounded gap."""
    frags = [_norm_needle(p) for p in REDACTION.split(quote)]
    if sum(len(f) for f in frags) < MIN_LITERAL_CHARS:
        return None          # too little real text left to claim a match
    pieces: List[str] = []
    for i, f in enumerate(frags):
        if f:
            pieces.append(re.escape(f))
        if i < len(frags) - 1:
            pieces.append(r".{0,%d}?" % MAX_REDACTION_GAP)
    return re.compile("".join(pieces)) if pieces else None


def has_words(quote) -> bool:
    """Whether a quotation has anything in it that could be speech: one letter or
    digit, in any script.

    '', '…', '.' and '-' have none. A mark is not something a respondent said, but
    it IS a substring of nearly every turn, so without this a quote of a bare
    ellipsis would be 'located' in the first respondent turn that trailed off, and
    the finding it belonged to would be admitted as evidence.
    """
    return any(ch.isalnum() for ch in str(quote or ""))


def locate_quote(quote: str, turns: List[Turn]) -> Optional[QuoteHit]:
    """Find `quote` in the transcript, respondent turns first.

    A quotation with no letter or digit in it is never located (has_words): there
    is nothing in it to find. This is the one place that is decided, so every
    stage that asks where a quotation lies — verification, coverage, the gap
    round, the comparison — gets the same answer.

    Respondent turns are searched before researcher turns so that a phrase the
    interviewer repeated back is still credited to the respondent who said it
    first. A hit whose role is "researcher" means the phrase occurs ONLY in an
    interviewer turn — a breach of prompt rule 5, reported rather than repaired.

    Exact matching is tried across every turn before the redaction-tolerant pass,
    so a quote that is plainly verbatim is never reported as merely 'redacted'.
    """
    if not has_words(quote):
        return None
    for wanted in ("respondent", "researcher", "unknown"):
        for t in turns:
            if t.role != wanted:
                continue
            span = recover_span(quote, t.text, t.norm, t.idx_map)
            if span is not None:
                return QuoteHit(t.text[span[0]:span[1]], t.number, t.speaker,
                                t.role, start=span[0], end=span[1])

    if not has_redaction(quote):
        return None
    pattern = _redaction_regex(quote)
    if pattern is None:
        return None
    for wanted in ("respondent", "researcher", "unknown"):
        for t in turns:
            if t.role != wanted:
                continue
            m = pattern.search(t.norm)
            if m:
                # The model's redacted text is kept deliberately. Recovering the
                # transcript span would put the identifying detail straight back
                # into the dataset, undoing the anonymisation this match proves
                # was applied. The OFFSETS are safe to keep and are what overlap
                # is measured on, so a correctly anonymised quotation still counts
                # as evidence for the passage it came from.
                lo = t.idx_map[m.start()] if m.start() < len(t.idx_map) else 0
                hi = (t.idx_map[m.end() - 1] + 1) if m.end() - 1 < len(t.idx_map) else len(t.text)
                return QuoteHit(quote, t.number, t.speaker, t.role, redacted=True,
                                start=lo, end=hi)
    return None


# --------------------------------------------------------------------------- #
# The folding diagnostic
#
# Script-gated folding is conservative by design, and conservatism costs recall:
# a Cyrillic or Arabic corpus will show quotations as not found that a Latin
# corpus would have matched. In a model comparison that is actively misleading —
# it makes a model look worse on Russian than on Polish for a reason that has
# nothing to do with the model.
#
# So when a quotation cannot be found, it is tried once more with every script
# folded. The result NEVER enters evidence, is never recovered, and cannot change
# a finding's status. It only labels the failure: 'not found' versus 'not found,
# but would match if this script's marks were folded' are different facts about
# the corpus, and only the second one is a folding decision rather than a model's.
# --------------------------------------------------------------------------- #

class _AllScripts(frozenset):
    def __contains__(self, item):
        return True


@contextlib.contextmanager
def folding_scripts(scripts):
    """Fold a different set of scripts for the duration of the block.

    The fold set is module state because it is read once per character in the
    innermost loop of the whole pipeline, and threading it through every call
    would cost more than it explains. Swapping it is therefore a scoped
    operation with the cache swapped alongside — a stale cache would answer with
    the previous policy and be far harder to notice than an outright error.

    Used by the folding diagnostic below, and by the tests. Nothing in a coding
    or reporting path may leave it changed.
    """
    global FOLD_SCRIPTS, _FOLD_CACHE
    keep_scripts, keep_cache = FOLD_SCRIPTS, _FOLD_CACHE
    FOLD_SCRIPTS, _FOLD_CACHE = scripts, {}
    try:
        yield
    finally:
        FOLD_SCRIPTS, _FOLD_CACHE = keep_scripts, keep_cache


def _aggressive_folding():
    """Swap in the loosest possible fold, restoring the study's on the way out."""
    return folding_scripts(_AllScripts())


def would_match_folded(quote: str, turns: List[Turn]) -> bool:
    """Would this quotation have been found if every script's marks were folded?

    Re-indexes each turn locally under the loose fold. The Turn objects are left
    exactly as they were: nothing this function computes may reach the report.
    """
    # Early out, and not only for speed: if every letter in the quotation already
    # belongs to a script this study folds, the loose fold IS this study's fold
    # and the answer is known without touching the transcript.
    if all(folds_diacritics(ch) for ch in quote if ch.isalpha()):
        return False
    with _aggressive_folding():
        for t in turns:
            n, im = norm_map(t.text)
            if recover_verbatim(quote, t.text, n, im) is not None:
                return True
    return False


@dataclass
class Verification:
    """The verdict on one finding's quote, computed from the transcript alone."""
    finding_id: str
    # "verified" | "verified_redacted" | "interviewer_turn" | "not_found" | "no_transcript"
    status: str
    verbatim: str        # exact transcript substring when verified, else the model's text
    turn: Optional[int] = None
    speaker: str = ""
    loc_stated: str = ""
    loc_ok: Optional[bool] = None   # did quote_loc agree with where it was found?
    # Diagnostic only, set on not_found: the quote would have matched under a
    # fold that ignores script. Never admissible, never counted as evidence.
    folding_hint: bool = False

    @property
    def ok(self) -> bool:
        """A correctly anonymised quote is verified evidence, not a failure — the
        gap is the redaction the anonymity rule required."""
        return self.status in ("verified", "verified_redacted")


def _loc_number(loc: str) -> Optional[int]:
    digits = "".join(ch for ch in str(loc) if ch.isdigit())
    return int(digits) if digits else None


def verify_findings(findings: List[dict], turns: List[Turn]) -> Dict[str, Verification]:
    """Check every finding's quote against the transcript.

    The guarantee: what reaches the reports is
    the substring copied out of the source file by this code, not the model's
    reproduction of it. A quote that cannot be found is never silently presented
    as evidence.
    """
    out: Dict[str, Verification] = {}
    for f in findings:
        fid = str(f.get("finding_id", ""))
        quote = str(f.get("quote", ""))
        loc = str(f.get("quote_loc", ""))
        if not turns:
            out[fid] = Verification(fid, "no_transcript", quote, loc_stated=loc)
            continue
        hit = locate_quote(quote, turns)
        if hit is None:
            # No folding hint for a quote with no words: a looser fold would
            # 'find' its mark, and that is not a folding decision.
            out[fid] = Verification(fid, "not_found", quote, loc_stated=loc,
                                    folding_hint=has_words(quote)
                                    and would_match_folded(quote, turns))
            continue
        if hit.role != "respondent":
            status = "interviewer_turn"
        else:
            status = "verified_redacted" if hit.redacted else "verified"
        stated = _loc_number(loc)
        loc_ok = None if stated is None else (stated == hit.turn)
        out[fid] = Verification(fid, status, hit.verbatim, hit.turn, hit.speaker, loc, loc_ok)
    return out


def verify_in_order(findings: List[dict], turns: List[Turn]) -> List[Verification]:
    """verify_findings' verdicts as a list, entry i for findings[i].

    verify_findings files each verdict under the finding's id, and it is the
    verifier: it is not changed to suit a caller. Two findings sharing an id —
    windows that each numbered from 01, a model reusing one — therefore came
    back as ONE verdict, and whatever read it by id gave the second finding's
    verdict, and its transcript text, to the first. So the verifier is handed
    copies whose ids are their positions, which cannot collide, and each verdict
    gets its finding's own id back. The quotation, the locator and the
    transcript are exactly what it would otherwise have seen.
    """
    from dataclasses import replace
    keyed = [dict(f, finding_id=str(i)) for i, f in enumerate(findings)]
    by_pos = verify_findings(keyed, turns)
    return [replace(by_pos[str(i)], finding_id=str(f.get("finding_id", "")))
            for i, f in enumerate(findings)]


def subq_named_by_id(finding_id, interview_id, codes=None) -> Optional[str]:
    """The sub-question code a finding's own id names, or None.

    finding_id is `<interview_id>-<subq>-NN` — the prompt says so, and stage 1
    numbers windowed and gap-round findings that way. A model that leaves the
    `subq` field out of a finding has usually still written the id, and the
    code in it is the model's own statement of the sub-question: read, never
    guessed.

    Read only from an id that is whole: this interview's id, a hyphen, a code
    on the study's closed list, a hyphen and a number — `IT-XX-Q2-01` for
    interview `IT-XX`. Anchoring on the interview id is what makes the reading
    safe where codes are numbers: in a flat guide coded 01, 02, ... an id that
    lacks its code (`IT-03-02` for interview `IT-03`) would otherwise read the
    interview's own number as the code. An id under another interview's name,
    or one that is not text, names nothing.
    """
    if not isinstance(finding_id, str) or not interview_id:
        return None
    head = f"{interview_id}-"
    if not finding_id.startswith(head):
        return None
    m = re.fullmatch(r"(.+)-\d+", finding_id[len(head):].rstrip())
    known = [str(c) for c in (SUBQ if codes is None else codes)]
    return m.group(1) if m and m.group(1) in known else None


# --------------------------------------------------------------------------- #
# How much of what the respondent said a coding takes in
#
# Measured on the Bologna benchmark, this is where a model and a human coder
# differ most. The human marked 88% of respondent speech in every interview,
# long or short; Gemini marked 59% overall, and on the longest interviews less
# than half — it writes about the same amount per call whatever it is given.
# Chance-corrected agreement cannot rise while that gap stands.
#
# Nothing here needs a human reference, so it can be reported for any study.
# It uses locate_quote read-only, exactly as verification does, and never
# changes a verdict: a quote that does not locate in a respondent turn simply
# covers nothing.
# --------------------------------------------------------------------------- #

def merge_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Half-open spans merged into a sorted, disjoint list."""
    out: List[List[int]] = []
    for a, b in sorted(x for x in spans if x[1] > x[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def respondent_coverage(findings: List[dict], turns: List[Turn]) -> dict:
    """The respondent speech a coding's quotes lie in, merged per turn.

    A UNION: two findings quoting one passage under two codes take in that text
    once. `spans` maps a respondent turn's number to its covered offsets within
    that turn's own text. `density` is None when there is no respondent speech
    to divide by, never zero — an interview with nothing to code is not an
    interview the model coded none of.
    """
    resp = {t.number: t for t in turns if t.role == "respondent"}
    by_turn: Dict[int, List[Tuple[int, int]]] = {}
    located = unlocated = elsewhere = 0
    for f in findings:
        hit = locate_quote(str(f.get("quote", "")), turns) if turns else None
        if hit is None or hit.start is None or hit.end is None:
            unlocated += 1
            continue
        if hit.role != "respondent" or hit.turn not in resp:
            elsewhere += 1
            continue
        located += 1
        by_turn.setdefault(hit.turn, []).append((hit.start, hit.end))
    spans = {t: merge_spans(v) for t, v in by_turn.items()}
    total = sum(len(t.text) for t in resp.values())
    coded = sum(b - a for v in spans.values() for a, b in v)
    return {"respondent_chars": total, "coded_chars": coded,
            "density": (coded / total) if total else None,
            "spans": spans, "located": located, "unlocated": unlocated,
            "outside_respondent": elsewhere}


def uncovered_stretches(turns: List[Turn], spans: Dict[int, List[Tuple[int, int]]],
                        min_chars: int) -> List[Tuple[int, int, int]]:
    """Stretches of respondent speech no quote covers, as (turn, start, end).

    Edges are trimmed of whitespace and punctuation, so a stretch that begins
    where a quote ended mid-sentence does not start on a stray comma. Stretches
    shorter than `min_chars` after trimming are left out: a clause between two
    quotes is not a passage anyone would code on its own. Offsets are into the
    turn's own text, like QuoteHit's.
    """
    def edge(ch: str) -> bool:
        return ch.isspace() or unicodedata.category(ch).startswith("P")

    out: List[Tuple[int, int, int]] = []
    for t in turns:
        if t.role != "respondent":
            continue
        pos = 0
        bounds = merge_spans(spans.get(t.number, [])) + [(len(t.text), len(t.text))]
        for a, b in bounds:
            lo, hi = pos, a
            while lo < hi and edge(t.text[lo]):
                lo += 1
            while hi > lo and edge(t.text[hi - 1]):
                hi -= 1
            if hi - lo >= max(1, min_chars):
                out.append((t.number, lo, hi))
            pos = max(pos, b)
    return out


# --------------------------------------------------------------------------- #
# JSONL loading, with the conservative repairs from validate.py
# --------------------------------------------------------------------------- #

def repair_line(line: str, max_fix: int = 60):
    """Escape unescaped double quotes inside string values. Nothing else."""
    fixed = 0
    while fixed < max_fix:
        try:
            return json.loads(line), line, fixed
        except json.JSONDecodeError as e:
            i = line.rfind('"', 0, e.pos)
            if i <= 0:
                return None, line, fixed
            line = line[:i] + '\\"' + line[i + 1:]
            fixed += 1
    return None, line, fixed


def unwrap(path):
    """Rejoin records that a copy-paste or editor hard-wrapped across several lines.

    A record always starts at the beginning of a line with '{'. Anything else is a
    continuation and is rejoined with a single space, which is what the wrap replaced.
    Returns (list_of_lines, n_rejoined).
    """
    out, joined = [], 0
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            if raw.lstrip().startswith("{") and (not out or out[-1].rstrip().endswith("}")):
                out.append(raw.strip())
            elif out:
                out[-1] = out[-1].rstrip() + " " + raw.strip()
                joined += 1
            else:
                out.append(raw.strip())
    return out, joined


def load(path):
    """Return (records, lines, errors, warnings, n_repairs).

    `records` is a list of (line_number, dict).
    """
    errors, warnings, lines, records, n_repairs = [], [], [], [], 0
    src, joined = unwrap(path)
    if joined:
        warnings.append(f"rejoined {joined} hard-wrapped line(s) — "
                        f"the file was not one record per line")
    for n, raw in enumerate(src, 1):
        raw = raw.strip()
        if not raw:
            continue
        obj, line, fixes = repair_line(raw)
        n_repairs += fixes
        if obj is None:
            errors.append(f"line {n}: unparseable JSON, not auto-repairable")
            lines.append(raw)
            continue
        if fixes:
            warnings.append(f"line {n}: repaired {fixes} unescaped quote(s) — "
                            f"check the text is intact")
        lines.append(line)
        records.append((n, obj))
    return records, lines, errors, warnings, n_repairs


def findings_of(records) -> List[dict]:
    return [r for _, r in records if r.get("record_type") == "finding"]


def notes_of(records) -> List[dict]:
    return [r for _, r in records if r.get("record_type") == "note"]


def profile_of(records) -> dict:
    return next((r for _, r in records if r.get("record_type") == "profile"), {})


# --------------------------------------------------------------------------- #
# Path expansion (Windows shells do not glob)
# --------------------------------------------------------------------------- #

def expand(patterns, skip_repaired: bool = True) -> List[str]:
    """Accept file names, wildcard patterns and directories.

    Generated *.repaired.jsonl files are skipped unless named explicitly, so a
    second run does not count the same findings twice.
    """
    out: List[str] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            hits = sorted(str(f) for f in p.glob("*.jsonl"))
        elif any(ch in pat for ch in "*?["):
            hits = sorted(glob.glob(pat))
        else:
            out.append(pat)
            continue
        out += [h for h in hits if not (skip_repaired and h.endswith(".repaired.jsonl"))]
    if not out:
        sys.exit(f"no files matched: {' '.join(patterns)}")
    seen, uniq = set(), []
    for f in out:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return sorted(uniq, key=lambda p: natural_key(Path(p).name))


def is_coding_file(path) -> bool:
    """Is this file in a coded folder one of the model's codings?

    Not everything matching *.jsonl is. `_run_manifest.json` and its temporary
    sibling are the run's own bookkeeping, and macOS writes an AppleDouble
    sidecar `._name.jsonl` beside a file copied off a non-native filesystem —
    pathlib's glob matches dotfiles, unlike glob.glob, so that sidecar would be
    counted as an interview and reported as a coding with no provenance.
    """
    p = Path(path)
    return p.is_file() and not p.name.startswith((".", "_"))


def pick_codings(paths) -> Tuple[List[str], List[str]]:
    """One coding file per interview, preferring stage 2's repair. (files, notes).

    `<id>.repaired.jsonl` is read in place of the `<id>.jsonl` beside it. Stage 2
    writes it from the model's file with the exact transcript text and the
    locators corrected, the `subq` a finding left out restored, and an id of its
    own given to a finding whose id another already held. Reading the model's
    file instead would drop those repairs from every later figure: a finding
    without its code would sit in no sub-question, and two sharing an id would
    both be kept out of the evidence.

    Except when it is STALE — older than the model's file beside it. The
    interview was coded again after stage 2 ran, so the repair describes the
    coding that was replaced, and reading it would put the old findings in the
    new one's place. The model's file is read instead, and a note says so.
    Where stage 2 was run on its own output (`<id>.repaired.repaired.jsonl`),
    the newest repair that is not stale is read.

    Grouped by folder and interview, so one id in two folders is two codings.
    Only what `paths` offers is chosen from: a file named on its own is read as
    named, because nothing beside it was offered.
    """
    def mtime(p: Path) -> Optional[float]:
        try:
            return p.stat().st_mtime
        except OSError:
            return None

    groups: Dict[Tuple[str, str], List[Path]] = {}
    for f in paths:
        p = Path(f)
        groups.setdefault((str(p.parent), base_id(p.stem)), []).append(p)
    files: List[str] = []
    notes: List[str] = []
    for cands in groups.values():
        raw = next((p for p in cands if base_id(p.stem) == p.stem), None)
        repairs = [p for p in cands if base_id(p.stem) != p.stem]
        if not repairs:
            files += [str(p) for p in cands]
            continue
        t_raw = mtime(raw) if raw is not None else None
        fresh = [p for p in repairs if mtime(p) is not None
                 and (t_raw is None or mtime(p) >= t_raw)]
        if fresh:
            files.append(str(max(fresh, key=lambda p: (mtime(p), len(p.name)))))
        elif raw is None:
            # Named, but not on disk: passed on, for the stage to say so.
            files += [str(p) for p in repairs]
        else:
            files.append(str(raw))
            notes.append(f"{repairs[0].name} is older than {raw.name}, so it repairs a "
                         f"coding that has since been replaced; {raw.name} is read "
                         f"instead. Run validate.py on the folder again to "
                         f"repair the new one.")
    return files, notes


def base_id(stem: str) -> str:
    """`interview01.repaired` -> `interview01`.

    Stage 2 names its output `<name>.repaired.jsonl`, and it takes the whole
    filename as the name — so validating a repaired file writes
    `interview01.repaired.repaired.jsonl`, which a shell glob then hands back to
    it. Stripping one marker would report that as an interview of its own.
    """
    return re.sub(r"(\.repaired)+$", "", stem)


INCOMPLETE_SUFFIX = ".jsonl.incomplete"


def incomplete_codings(paths) -> List[str]:
    """The interviews a coded folder holds only a PARTIAL coding of.

    Stage 1 parks a coding whose calls did not all complete — an API failure,
    an interruption — under `<id>.jsonl.incomplete`, so that nothing reads it as
    finished. That is right, but the interview would silently vanish: every
    later stage globs `*.jsonl`, counts the interviews it finds, and would report
    "18 of 18" for a corpus of 19. This names them, so each stage can say so.

    `paths` are what a stage was given: folders, files or glob patterns. A
    file or pattern stands for the folder it is in. An interview with a
    finished `<id>.jsonl` beside its `.incomplete` is not listed: a re-run
    replaced the partial coding, and only the finished one is read.
    """
    folders = set()
    for p in paths:
        p = Path(str(p))
        folders.add(p if p.is_dir() else p.parent)
    out = set()
    for d in folders:
        if not d.is_dir():
            continue
        done = {base_id(f.stem) for f in d.glob("*.jsonl") if is_coding_file(f)}
        for f in d.glob("*" + INCOMPLETE_SUFFIX):
            if f.name.startswith((".", "_")):
                continue
            iid = f.name[:-len(INCOMPLETE_SUFFIX)]
            if iid not in done:
                out.add(iid)
    return sorted(out, key=natural_key)


def incomplete_warning(ids: List[str], n_read: int) -> str:
    """The warning a stage prints when interviews are missing for that reason."""
    shown = ", ".join(ids[:10]) + (", ..." if len(ids) > 10 else "")
    return (f"! {len(ids)} interview(s) are NOT in this result: their coding did not "
            f"finish, so only {INCOMPLETE_SUFFIX} file(s) exist for {shown}.\n"
            f"  Every count here is over the {n_read} interview(s) that finished, not "
            f"the whole corpus. Re-run stage 1 for them (with the wrapper: "
            f"`analyze.py run --model NAME --only ID`, with the same --window and "
            f"--fill-gaps as before), then this stage again.")


def natural_key(s: str):
    """Sort PL_2 before PL_10. Plain lexicographic ordering puts PL_10 ... PL_15
    between PL_1 and PL_2, which scrambles every report and respondent list once
    the batch reaches double digits."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(s))]


def check_expected(found: List[str], spec: Optional[str]) -> List[str]:
    """Compare the interviews actually processed against what the batch should hold.

    Every figure in the Results section is 'n of TOTAL'. If one interview fails to
    code and nobody notices, TOTAL silently drops and every proportion in the paper
    is computed against the wrong denominator — a quiet error that no amount of
    quote verification would catch. `spec` is either a count ("15") or an explicit
    list ("PL_1,PL_2,..."); the list form also names which one is missing.
    """
    if not spec:
        return []
    spec = spec.strip()
    seen = list(dict.fromkeys(found))
    if spec.isdigit():
        want = int(spec)
        if len(seen) != want:
            verb = "only " if len(seen) < want else ""
            return [f"expected {want} interview(s), {verb}{len(seen)} present: "
                    f"{', '.join(sorted(seen, key=natural_key))}"]
        return []

    want_ids = [x.strip() for x in spec.split(",") if x.strip()]
    missing = [i for i in want_ids if i not in seen]
    extra = [i for i in seen if i not in want_ids]
    msgs = []
    if missing:
        msgs.append(f"MISSING {len(missing)} expected interview(s): "
                    f"{', '.join(sorted(missing, key=natural_key))}")
    if extra:
        msgs.append(f"{len(extra)} unexpected interview(s) present: "
                    f"{', '.join(sorted(extra, key=natural_key))}")
    return msgs


def expand_id_range(spec: str) -> str:
    """Expand 'PL_1..PL_15' into a comma-separated list. Any other spec is
    returned unchanged, so counts and explicit lists still work.

    Zero-padding in the low bound is preserved: 'CZ01..CZ15' expands to
    CZ01...CZ15, not CZ1...CZ15. The Czech and Hungarian files code the
    respondent with a padded number, and dropping the padding turned every
    such id into one this batch does not contain — which stage 4 reads as a
    missing interview and refuses to synthesize.
    """
    m = re.fullmatch(r"\s*(.*?)(\d+)\s*\.\.\s*(?:\1)?(\d+)\s*", spec)
    if not m:
        return spec
    prefix, lo_digits = m.group(1), m.group(2)
    lo, hi = int(lo_digits), int(m.group(3))
    if hi < lo or hi - lo > 999:
        return spec
    width = len(lo_digits) if lo_digits.startswith("0") else 0
    return ",".join(f"{prefix}{i:0{width}d}" for i in range(lo, hi + 1))


def find_transcript(interview_id: str, transcript_dir: Optional[Path]) -> Optional[Path]:
    """Match a coded JSONL back to its prepared transcript by interview_id.

    Matching is anchored at a token boundary, never a bare substring: `PL_1` is a
    prefix of `PL_15`, so a loose `interview_id in stem` test would happily hand
    PL_1's coding the wrong transcript and then 'verify' its quotes against
    somebody else's interview. A suffixed name like `PL_1_prepared.txt` still
    resolves, because the character after the id is not alphanumeric.

    An ambiguous match returns None rather than a guess — the caller reports a
    missing transcript, which is recoverable; the wrong transcript is not.
    """
    if not transcript_dir or not transcript_dir.is_dir():
        return None
    for ext in TRANSCRIPT_EXTS:
        cand = transcript_dir / f"{interview_id}{ext}"
        if cand.exists():
            return cand

    hits = []
    for p in sorted(transcript_dir.iterdir(), key=lambda x: natural_key(x.name)):
        if p.suffix.lower() not in TRANSCRIPT_EXTS:
            continue
        stem = p.stem
        if stem == interview_id:
            return p
        if stem.startswith(interview_id) and not stem[len(interview_id):][:1].isalnum():
            hits.append(p)
    if len(hits) == 1:
        return hits[0]
    if hits:
        # Returning None here is right — the wrong transcript is unrecoverable and
        # a missing one is not — but staying quiet about it is not. Downstream the
        # symptom is an interview whose every quotation is 'unchecked', which reads
        # as a transcript that was never supplied rather than one that was supplied
        # twice under names this id cannot tell apart.
        print(f"  ! {interview_id}: {len(hits)} transcripts match "
              f"({', '.join(h.name for h in hits[:4])}). Refusing to guess; this "
              f"interview will be reported as having no transcript. Give it an id that "
              f"matches exactly one file.", file=sys.stderr)
    return None
