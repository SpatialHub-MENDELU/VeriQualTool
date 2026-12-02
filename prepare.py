#!/usr/bin/env python3
"""
prepare.py — turn raw interview transcripts into numbered turns.

Stage 0 of the pipeline. Reads the transcripts as they come out of transcription
software, in either of the two shapes they arrive in — the speaker label on its own
line:

    Researcher
    Transkrypcja się już o nagrywanie i transkrypcja...

    PL_1
    Jasne, oczywiście rozumiem. Tak jest, zgadza się wszystko.

or the label inline, at the head of the speech:

    Robert: Jak dlouho se věnujete migrační problematice?

    CZ12: Já se tomu věnuji zhruba dvanáct let.

An elapsed timestamp after the label ("Researcher  0:04", "Robert 1:02:33") is
stripped either way. Both shapes are written as:

    [001] Researcher: Transkrypcja się już o nagrywanie i transkrypcja...
    [002] PL_1: Jasne, oczywiście rozumiem. Tak jest, zgadza się wszystko.

Why this matters more than it looks
-----------------------------------
The coding prompt says `quote_loc` must be `"unspecified"` unless the transcript
carries a real locator, and that inventing one is worse than having none. Without
this stage every quote in the dataset is unlocatable, and the two checks that
catch a fabricated quote — is it in the transcript at all, and is it in a
RESPONDENT turn — cannot run. Numbering the turns is what makes the rest of the
pipeline able to verify anything.

Speaker detection is reported, never silent: the script prints the labels it
found and how many turns each got, so a misparse is visible before you spend
credits coding the file. Use --speakers to state them outright when the
auto-detection gets it wrong.

Usage
-----
    python prepare.py --in ./raw --out ./transcripts
    python prepare.py --in ./raw --out ./transcripts --register register.csv
    python prepare.py --in ./raw --out ./transcripts --speakers "Researcher,PL_1"
    python prepare.py --in ./raw --out ./transcripts --dry-run
"""

import argparse
import csv
import json as _json
import re
import sys
from fnmatch import fnmatch
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import core as vc

# A speaker label is a short line on its own. Anything longer, or ending in
# sentence punctuation, is speech.
MAX_LABEL_LEN = 48
MAX_LABEL_WORDS = 5
SENTENCE_END = ".!?,;"

# The shape of a respondent's own speaker code, when transcripts label the
# interviewed party by code rather than by role: PL_1, CZ01, SK-03, HU12,
# PL-LEGAL-01. The separator is optional — the Czech and Hungarian files code the
# respondent as CZ01 with no underscore, and requiring one would stop those
# labels being recognised when an interview has more than one speaker.
#
# It is the study's, not this file's. A corpus whose codes are 'P01' or 'R1'
# matches nothing under the default and falls through to the speech-volume guess
# below, which an interviewer reading out a long guide wins.
CODE_RE = vc.STUDY.text.id_pattern

# Transcription software writes the elapsed time after the speaker label, on the
# label's own line: "Researcher  0:04". Left in place it breaks this stage twice
# over. detect_speakers() counts recurring label lines, and a timestamp makes every
# one of them unique, so no label ever reaches the threshold and the file reports
# NO SPEAKER LABELS FOUND. Worse, if such a label did get through, render() would
# emit "[001] Researcher  0:04: text" and TURN_RE - whose speaker group stops at the
# first colon - would read the speaker as "Researcher  0" and prepend "04: " to the
# turn text, corrupting both silently.
#
# The pattern matches ONE trailing time, with an optional separator and optional
# brackets. clean_label applies it in a short loop rather than repeating it inside
# the pattern: a time and a colon can interleave ("Speaker 1 (00:04):"), and a range
# leaves a second time behind ("Researcher 0:04 - 0:31"), so stripping has to
# alternate until it settles.
#
# The leading run is bounded {0,8} on purpose. With an unbounded quantifier there,
# a line holding a long internal whitespace run backtracks catastrophically -
# "Researcher" followed by 1600 spaces and an "x" did not finish in two minutes.
# A separator before a timestamp is never more than a few characters, so the bound
# costs nothing and keeps the match linear.
#
# (?<!\d) is load-bearing. Without it the match can begin in the MIDDLE of a number:
# a two-digit minutes field would turn "Researcher  105:23" into "Researcher  1" by
# consuming only "05:23". Past the 100-minute mark - routine for a two-hour expert
# interview whose tool does not roll over to h:mm:ss - every label would grow a stray
# digit, and the damage would be silent in both directions. A residue seen fewer than three times
# falls below detect_speakers' threshold, so split_turns absorbs the label line as
# BODY TEXT and the interviewer's question lands inside the respondent's turn, where
# respondent_text() serves it up as respondent speech - the pipeline certifying the
# interviewer's words as evidence. A residue seen three or more times becomes its own
# speaker, so real respondent turns stop matching the recorded label and are dropped.
#
# Minutes are allowed three digits and seconds constrained to [0-5]\d, which also
# buys a fail-safe: a four-digit minutes field matches NOTHING, so the label keeps
# its timestamp, stays unique, and the file fails loudly with NO SPEAKER LABELS FOUND
# instead of being quietly corrupted. For this pipeline that is the right direction.
LABEL_TIMESTAMP = re.compile(
    "[\\s\u00a0\\-\u2013\u2014,]{0,8}[\\[(<]?"
    "(?<!\\d)\\d{1,3}:[0-5]\\d(?::[0-5]\\d)?(?:[.,]\\d{1,3})?[\\])>]?\\s*$")

# Cheap O(1) gate: a timestamp can only end in a digit or a closing bracket, so
# ordinary speech never reaches the regex at all.
_TS_TAIL = frozenset("0123456789)]>")


def clean_label(line: str) -> str:
    """Strip whitespace, a stray byte-order mark, any transcription timestamp, and a
    trailing colon.

    Loops because the timestamp and the colon can be interleaved either way round:
    "Researcher 0:04:" needs the colon off first, while "Speaker 1 (00:04):" hides
    the time behind the colon. Four passes is more than any real label needs; it
    stops as soon as nothing changes.
    """
    s = line.strip().lstrip("\ufeff").strip()
    for _ in range(4):
        prev = s
        if s[-1:] in _TS_TAIL:
            s = LABEL_TIMESTAMP.sub("", s, count=1)
        s = s.strip().rstrip(":\uff1a").strip()
        if s == prev:
            break
    return s


def is_label_line(line: str) -> bool:
    s = clean_label(line)
    if not s or len(s) > MAX_LABEL_LEN:
        return False
    if len(s.split()) > MAX_LABEL_WORDS:
        return False
    if s[-1] in SENTENCE_END:
        return False
    # A label is a name or a code, not a sentence: no lowercase-only prose.
    #
    # `not islower()` rather than `isupper()`. The two differ on every script that
    # has no case at all: Han, Arabic, Hebrew, Devanagari, Thai, Hiragana. For those
    # `isupper()` is False for every character, so a Japanese or Arabic speaker label
    # would fail this test, no labels would be detected, and the file would report NO
    # SPEAKER LABELS FOUND. `not islower()` still rejects what the comment says this
    # test is for — lowercase Czech and Polish prose — and admits caseless names.
    return bool(CODE_RE.match(s)) or not s[0].islower() or vc._looks_like_researcher(s)


# Some transcripts put the label INLINE, at the head of the speech itself, rather
# than on a line of its own:
#
#     Robert: A souhlasite s anonymnim citovanim...
#     CZ12: Ano, ano, souhlasim.
#
# is_label_line only ever sees the whole line, which is far too long to be a label,
# so detect_speakers finds nothing and the file reports NO SPEAKER LABELS FOUND.
# Rather than teach every downstream function a second shape, such a file is
# rewritten into the own-line form once, up front, and the existing machinery runs
# on it unchanged.
INLINE_RE = re.compile(r"^\s*([^:\uff1a]{1,48}?)\s*[:\uff1a]\s*(.+)$")


# A two-column Word table reaches here as "Label<TAB>speech", because
# core._docx_lines joins table cells with a tab. Both label detectors
# required a colon, so a corpus transcribed as a table produced NO SPEAKER
# LABELS FOUND on every file with nothing to say why.
#
# Off by default, and deliberately so: read_transcript's output is the text
# stages 2, 3 and 4 verify quotations against, and a corpus already prepared
# must keep parsing exactly as it did. The wrapper passes --tables; an existing
# benchmark script does not.
TAB_RE = re.compile(r"^[ \t]*([^\t]{1,60}?)[ \t]*\t+[ \t]*(.+)$")
TABLE_LABELS = {"on": False}


def label_prefix(line: str):
    """If the line opens 'Label: speech', return (label, speech); else None.

    The prefix has to clear the same bar a standalone label does - short, few words,
    not ending in sentence punctuation, and shaped like a name or a code. Czech and
    Polish prose is full of colons ('to znamena: ...'), and without that bar every
    such sentence would open a spurious turn.
    """
    m = INLINE_RE.match(line)
    from_tab = False
    if not m and TABLE_LABELS["on"]:
        m = TAB_RE.match(line)
        from_tab = m is not None
    if not m:
        return None
    label, rest = clean_label(m.group(1)), m.group(2).strip()
    if not label or not rest:
        return None
    if len(label) > MAX_LABEL_LEN or len(label.split()) > MAX_LABEL_WORDS:
        return None
    if label[-1] in SENTENCE_END:
        return None
    if not (CODE_RE.match(label) or not label[0].islower() or vc._looks_like_researcher(label)):
        return None
    if from_tab and not (CODE_RE.match(label)
                         or vc._looks_like_researcher(label)
                         or vc._looks_like_respondent(label)
                         or len(label.split()) <= 2):
        # A colon after a short capitalised phrase is already a strong signal.
        # A TAB is not: it appears in ordinary prose, in indented continuation
        # lines and in numbered lists, so a four-word sentence opening would
        # otherwise become a speaker. A tab-separated label has to look like a
        # label on its own — a code, a known role word, or at most two words
        # ('Osoba A', 'Speaker 1', 'Intervistatore principale').
        return None
    return label, rest


# A horizontal rule: three or more of the SAME rule character and nothing else.
RULE_RE = re.compile(r"^\s*([-\u2010-\u2015_=*~\u2500\u2501\uff0d])\1{2,}\s*$")

# How far into a file a front-matter rule may sit. A rule further down is a scene
# break inside the conversation, and stripping everything above it would delete
# the interview.
FRONT_MATTER_MAX_LINES = 40


def split_front_matter(lines: List[str]):
    """Separate a metadata header from the dialogue. Returns (header, body).

    Transcripts commonly open with a block of `Field: value` lines — id, wave,
    sector, anonymisation notice — closed by a horizontal rule before the talking
    starts. Those lines are indistinguishable from inline speaker turns: `ID: F2.01`
    has exactly the shape of `Respondent: Áno.` So without this, a header becomes
    half a dozen one-turn 'speakers', it pollutes the interviewer/respondent
    decision, and — the part that matters — its text becomes quotable as
    respondent speech, verifiable against the source, and admissible as evidence.

    The header is dropped rather than numbered. Interview metadata belongs in the
    register and in the profile record, not in the turn stream where a quotation
    search can reach it. The caller reports what was removed; nothing is silent.
    """
    for i, line in enumerate(lines[:FRONT_MATTER_MAX_LINES]):
        if RULE_RE.match(line):
            return lines[:i], lines[i + 1:]
    return [], lines


def is_inline_format(lines: List[str]) -> bool:
    """Inline only when it plainly dominates: at least three inline labels, and more
    of them than standalone ones. A file in the own-line form keeps its old path even
    if a few prose lines happen to start 'Word: ...'."""
    inline = sum(1 for l in lines if label_prefix(l))
    own = sum(1 for l in lines if is_label_line(l))
    return inline >= 3 and inline > own


def to_own_lines(lines: List[str]) -> List[str]:
    """Split 'Label: speech' into a label line followed by its speech line.

    The label half keeps its colon. That is the only thing that distinguishes it
    from a short line of speech: 'Respondent: Áno' splits into 'Respondent' and
    'Áno', and by shape alone 'Áno' is as much a label as 'Anketárka' is —
    capitalised, one word, no terminal punctuation. Keeping the colon means a
    label is known to be a label rather than guessed to be one.
    """
    return to_own_lines_marked(lines)[0]


def to_own_lines_marked(lines: List[str]) -> Tuple[List[str], Set[int]]:
    """to_own_lines, and the positions in its output of the speech halves.

    A speech half is known to be speech: it followed a label on the same line.
    Looked at again on its own, a one-word answer that happens to BE a speaker's
    label — 'Researcher', asked for one's role; 'Interviewer'; a colleague's
    name — would be read as that speaker. It would open an empty turn, the answer's
    own turn would be left empty and dropped, and nothing would be reported. The positions let
    detect_speakers and split_turns leave these lines as the speech they are.
    """
    out: List[str] = []
    speech: Set[int] = set()
    for line in lines:
        hit = label_prefix(line)
        if hit:
            out.append(hit[0] + ":")
            speech.add(len(out))
            out.append(hit[1])
        else:
            out.append(line)
    return out, speech


def detect_speakers(lines: List[str], min_turns: int = 3,
                    speech: Set[int] = frozenset()) -> List[str]:
    """Labels are the short standalone lines that recur through the file. A line
    in `speech` (to_own_lines_marked) is not a candidate: three identical short
    answers are not a speaker."""
    counts = Counter(clean_label(l) for i, l in enumerate(lines)
                     if i not in speech and is_label_line(l))
    return [lab for lab, n in counts.most_common() if n >= min_turns]


def already_numbered(text: str) -> bool:
    hits = sum(1 for l in text.splitlines() if vc.TURN_RE.match(l))
    return hits >= 3


def split_turns(lines: List[str], speakers: List[str], speech: Set[int] = frozenset(),
                tally: Optional[Dict[str, int]] = None
                ) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Walk the lines, opening a new turn at each speaker label.

    Returns (turns, minor_labels).

    A label that appears only once or twice never reaches detect_speakers'
    threshold — a second interviewer who takes over for one question, an operator
    joining the call, a stray heading. Were those lines appended to the open
    turn, ANOTHER PERSON'S WORDS would sit INSIDE THE
    RESPONDENT'S TURN. That is the one error this pipeline exists to prevent: the
    text is then verifiable, attributed to the respondent, and admissible.

    So any line that looks like a speaker label opens a turn under that label,
    known speaker or not. Rendering names the respondent explicitly and every
    other label is an interviewer from then on, so an unrecognised party's words
    are kept, attributed, and excluded from evidence rather than absorbed.

    A line in `speech` (to_own_lines_marked) is never a label, whatever it
    looks like. `tally["empty"]` counts the turns dropped for having a label
    and no speech, so that a turn cannot vanish without a word.
    """
    known = {unicodedata.normalize("NFKC", s).strip().lower() for s in speakers}
    turns: List[Tuple[str, List[str]]] = []
    minor: List[str] = []
    for i, raw in enumerate(lines):
        s = raw.strip().lstrip("﻿").strip()
        if not s:
            continue
        if i in speech:
            if turns:
                turns[-1][1].append(s)
            continue
        label = clean_label(s)
        key = unicodedata.normalize("NFKC", label).lower()
        if key in known:
            turns.append((label, []))
        elif turns and _is_bare_label(s):
            minor.append(label)
            turns.append((label, []))
        elif turns:
            turns[-1][1].append(s)
        # text before the first label is front matter and is dropped
    out = []
    empty = 0
    for label, body in turns:
        text = " ".join(body).strip()
        text = re.sub(r"\s+", " ", text)
        if text:
            out.append((label, text))
        else:
            empty += 1
    if tally is not None:
        tally["empty"] = empty
    return out, sorted(set(minor))


def _is_bare_label(line: str) -> bool:
    """Is this line a speaker label rather than speech?

    The trailing colon is the whole test, and it has to be: by shape alone a short
    reply is indistinguishable from a name. 'Respondent: Áno' splits into
    'Respondent:' and 'Áno', and 'Áno' is capitalised, one word and unpunctuated —
    every property a label has. to_own_lines keeps the colon on the label half
    precisely so this question has an answer rather than a guess.

    A transcript written on its own lines WITHOUT colons therefore gets the
    conservative treatment for an unrecognised label. That is the conservative direction: the
    cost is a rare speaker being absorbed, and the cost of the other error is
    treating ordinary speech as a speaker boundary in every file.
    """
    return is_label_line(line) and line.strip().endswith((":", "\uff1a"))


def pick_respondent(speakers: List[str], turns: List[Tuple[str, str]],
                    override: Optional[str], why: Optional[list] = None
                    ) -> Optional[str]:
    """Decide which speaker is the respondent, preferring evidence over guessing.

    In order:
      1. what you told us (--respondent);
      2. a label that NAMES the respondent by role ('Respondent', 'Dotazovaný');
      3. a label shaped like a project code (PL_1, CZ01), among non-interviewers;
      4. only then, who speaks the most.

    Steps 2 and 3 come before 4 because speech volume is a weak signal and gets
    the answer catastrophically wrong when it is wrong: an interviewer reading a
    long guide can outweigh a terse respondent, and picking the interviewer means
    every one of their utterances becomes admissible evidence while the
    respondent's are discarded. Volume remains the last resort, not the first.
    """
    if override:
        if why is not None:
            why.append("told")
        return override

    def decided(label, how):
        if why is not None:
            why.append(how)
        return label

    named = [s for s in speakers if vc._looks_like_respondent(s)]
    if len(named) == 1:
        return decided(named[0], "named")

    candidates = [s for s in speakers if not vc._looks_like_researcher(s)]
    if not candidates:
        return decided(None, "none")
    if len(candidates) == 1:
        return decided(candidates[0], "sole non-interviewer")

    coded = [s for s in candidates if CODE_RE.match(s)]
    pool = coded or (named or candidates)
    if len(pool) == 1:
        # One candidate matched the study's code shape and the others did not.
        # That discriminates only if the shape is actually specific to
        # respondents: an all-caps interviewer label like MODERADOR matches the
        # default pattern too, and when it is the ONLY match this step hands the
        # interviewer the respondent role with no warning anywhere.
        return decided(pool[0], "code shape" if coded else "sole candidate")
    # Nothing named the respondent and nothing matched the study's code shape, so
    # the only signal left is who spoke more — and that is a weak one: an
    # interviewer reading out a long guide outweighs a terse respondent. The
    # answer is still returned, because a guess a human can check beats no file
    # at all, but the caller is told the roles were GUESSED so it can refuse to
    # go on silently. Getting this wrong makes the interviewer's words the
    # admissible evidence for the whole corpus.
    volume = Counter()
    for label, text in turns:
        if label in pool:
            volume[label] += len(text)
    return decided(volume.most_common(1)[0][0] if volume else pool[0], "volume")


# Below this many turns the volume and question ratios are noise.
MIN_TURNS_FOR_ROLE_CHECK = 10


def role_sanity(turns: List[Tuple[str, str]], respondent: Optional[str]) -> str:
    """Does the speech itself agree with the role the labels claim? Warn if not.

    A role word is trusted evidence — 'Respondent' says who the respondent is —
    but a transcript can carry the two labels swapped, and then every interviewer
    utterance becomes admissible evidence while the respondent's are discarded.
    Nothing downstream can detect that, because every later stage takes the roles
    as given.

    Two structural signals, neither conclusive alone, so this warns and never
    reassigns: an interviewer asks most of the questions, and in a semi-structured
    interview the respondent usually holds most of the words. Reassigning on a
    guess would be the same error in the other direction.
    """
    if not respondent or len(turns) < MIN_TURNS_FOR_ROLE_CHECK:
        return ""      # on a handful of turns these ratios are noise, not evidence
    mine = [t for lab, t in turns if lab == respondent]
    theirs = [t for lab, t in turns if lab != respondent]
    if not mine or not theirs:
        return ""

    def q_rate(texts):
        return sum(1 for t in texts if "?" in t) / len(texts)

    def share(texts):
        total = sum(len(t) for t in mine) + sum(len(t) for t in theirs)
        return sum(len(t) for t in texts) / total if total else 0.0

    reasons = []
    if q_rate(mine) > 0.5 and q_rate(mine) > q_rate(theirs) * 2:
        reasons.append(f"{q_rate(mine):.0%} of their turns ask a question, against "
                       f"{q_rate(theirs):.0%} of the other speaker's")
    # Measured over 232 transcripts: the median respondent holds 67% of the words,
    # and a normal but terse respondent still holds ~30%. Below a quarter is worth
    # a look; it is the weaker of the two signals and never fires alone in
    # practice on a correctly-labelled file.
    if share(mine) < 0.25 and share(theirs) > 0.60:
        reasons.append(f"they hold only {share(mine):.0%} of the words")
    if not reasons:
        return ""
    return (f"the speaker taken for the respondent ({respondent!r}) does not behave like one: "
            + "; ".join(reasons)
            + ". The labels may be swapped in this file. Confirm before coding, and pass "
              "--respondent if they are.")


def render(turns: List[Tuple[str, str]], respondent: Optional[str] = None) -> str:
    """Write the numbered transcript, led by the respondent label this stage settled on.

    Recording it means every later stage uses the roles you checked here, instead of
    re-guessing from the label text. That is what makes a transcript whose interviewer
    is called something unrecognised safe to process.
    """
    width = max(3, len(str(len(turns))))
    body = "\n\n".join(f"[{i:0{width}d}] {label}: {text}"
                       for i, (label, text) in enumerate(turns, 1))
    return (f"# respondent: {respondent}\n\n{body}" if respondent else body)


def prepare_one(path: Path, speakers_override: Optional[List[str]],
                respondent_override: Optional[str]):
    """Return (rendered_text, respondent_label, report_dict)."""
    text = vc.read_transcript(path)

    if already_numbered(text):
        parsed = vc.parse_turns(text, respondent_override)
        respondent = respondent_override or next(
            (t.speaker for t in parsed if t.role == "respondent"), None)
        return text, respondent, {
            "status": "already numbered — passed through unchanged",
            "turns": len(parsed),
            "speakers": Counter(t.speaker for t in parsed),
        }

    lines = text.splitlines()
    header, body = split_front_matter(lines)

    def build(src):
        was_inline = is_inline_format(src)
        own, speech = to_own_lines_marked(src) if was_inline else (src, set())
        return (own, speakers_override or detect_speakers(own, speech=speech),
                was_inline, speech)

    lines, speakers, inline, speech = build(body)
    # A rule that turned out not to be closing a header — a scene break, a
    # decorative divider — would have eaten the dialogue above it. If the body
    # alone yields no speakers, the split was wrong: undo it.
    if header and not speakers:
        header = []
        lines, speakers, inline, speech = build(text.splitlines())
    if not speakers:
        return None, None, {"status": "NO SPEAKER LABELS FOUND", "turns": 0,
                            "speakers": Counter()}

    split_tally: Dict[str, int] = {}
    turns, minor = split_turns(lines, speakers, speech, split_tally)
    if not turns:
        return None, None, {"status": "labels found but no turns built", "turns": 0,
                            "speakers": Counter()}

    why: List[str] = []
    respondent = pick_respondent(speakers, turns, respondent_override, why)
    seen = Counter(label for label, _ in turns)

    # An interview has at least two speakers. Finding one means a label was read as
    # speech, and its turns were swallowed into the neighbouring speaker's — which
    # would let interviewer words be quoted as the respondent's. Never silent.
    # The interviewer is often a person's name — 'Robert', 'Osoba A' — which no list
    # of hints will ever cover. That is only dangerous when it leaves the respondent
    # in doubt: render() records the respondent, and every other label is the
    # interviewer from then on. So when the respondent is a project code and there is
    # exactly one other speaker, the roles are settled and this is a note, not a fault.
    warning = note = ""
    if len(seen) < 2:
        warning = ("only ONE speaker was detected — the interviewer's label was read as "
                   "speech and their turns are now inside the respondent's. Re-run with "
                   "--speakers listing both labels exactly as they appear.")
    elif respondent_override is None and not any(vc._looks_like_researcher(lab) for lab in seen):
        others = [lab for lab in seen if lab != respondent]
        # The code shape settles the roles only when it distinguishes: if the
        # OTHER label matches it too, the pattern said nothing and this is a
        # guess. It is a warning, not a note: a note does not count as needing
        # attention, so an all-caps interviewer label would pick up the
        # respondent role and the run would report "0 needing attention".
        # The code shape settles this only if the shape is knowledge rather than a
        # guess. The DEFAULT pattern is this project's own convention, and an
        # all-caps interviewer label — MODERADOR, INTERVIEWER — matches it just as
        # well as PL_1 does. When it is the interviewer's label that matched, the
        # interviewer is handed the respondent role and the run reports "0 needing
        # attention". So the reassuring note is earned only by a study that
        # DECLARED what its respondent codes look like.
        shape_declared = vc.STUDY.text.id_pattern_declared
        shape_discriminates = (respondent and CODE_RE.match(respondent)
                               and not any(CODE_RE.match(o) for o in others))
        if shape_declared and shape_discriminates and len(others) == 1:
            note = (f"no label matched the known interviewer names, but {respondent!r} "
                    f"matches this study's respondent code pattern and {others[0]!r} does "
                    f"not, so {others[0]!r} is treated as the interviewer. Confirm that is "
                    f"right.")
        else:
            warning = ("no label was recognised as the interviewer, and the respondent could "
                       "not be settled from the labels either. Check the roles above and pass "
                       "--respondent naming the respondent, or declare this study's speaker "
                       "labels in study.json under text.roles; every other label becomes the "
                       "interviewer.")
    if not warning and why and why[-1] == "volume":
        # The single failure this pipeline exists to prevent, reported as such.
        warning = (f"the respondent was chosen by who SPOKE MOST, not by any label: "
                   f"{respondent!r}. An interviewer reading out a long guide wins that "
                   f"comparison. If it is wrong, every quotation checked from here on is "
                   f"checked against the interviewer's words. Pass --respondent, or add "
                   f"this study's speaker labels to study.json under text.roles.")

    swapped = role_sanity(turns, respondent)
    if swapped and respondent_override is None:
        warning = (warning + " " if warning else "") + swapped

    if minor:
        warning = (warning + " " if warning else "") + (
            f"minor speaker label(s) {', '.join(minor)} appear too rarely to be detected "
            f"as speakers. Their lines are now turns of their own rather than being "
            f"absorbed into the turn above — check the roles: only {respondent!r} is "
            f"treated as the respondent, so anything else is excluded from evidence.")

    if split_tally.get("empty"):
        n = split_tally["empty"]
        note = (note + " " if note else "") + (
            f"{n} turn(s) had a speaker label and no speech, and were dropped, not "
            f"numbered.")

    if header:
        fields = [label_prefix(h)[0] for h in header
                  if h.strip() and label_prefix(h)]
        shown = ", ".join(fields[:6]) + ("..." if len(fields) > 6 else "")
        note = (note + " " if note else "") + (
            f"{len([h for h in header if h.strip()])} line(s) of front matter above the "
            f"rule were removed, not numbered ({shown or 'no Field: value lines'}). "
            f"Header text must not be quotable as speech.")

    return render(turns, respondent), respondent, {
        "status": "numbered",
        "front_matter_lines": len([h for h in header if h.strip()]),
        "turns": len(turns),
        "speakers": seen,
        # How the respondent was settled, and how much each label actually says.
        # Recorded so downstream can tell a respondent named by their label from
        # one guessed at by volume — the difference that decides whether a run is
        # safe to continue.
        "why": list(why),
        "chars": Counter({lab: sum(len(t) for l, t in turns if l == lab)
                          for lab in seen}),
        "warning": warning,
        "note": note,
        "inline": inline,
    }


def _is_role_word(label: str) -> bool:
    """Is this label a generic party name — 'Respondent', 'Anketár' — not an id?"""
    return vc._looks_like_researcher(label) or vc._looks_like_respondent(label)


def read_roles_csv(path: Path) -> dict:
    """{file: {"respondent": ..., "interviewer": ...}} from a three-column CSV.

    Per FILE, which is the difference from --speakers. A batch-global speaker
    list on a corpus whose labels vary
    pushes every file into the who-spoke-most branch — the one the ladder exists
    to avoid reaching.
    """
    rows = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rdr = csv.DictReader(fh)
            header = rdr.fieldnames or []
            # The header is accepted case- and space-insensitively, so the ROWS
            # have to be read the same way. Reading them with exact lowercase
            # keys would let 'File,Respondent,Interviewer' (what Excel writes) and
            # 'file, respondent, interviewer' (what a person types) both pass
            # validation and then return empty strings for every field — and
            # for_file() would see no names and carry on exactly as if --roles had
            # never been given. Silently applying no roles is the worst possible
            # outcome for a flag whose whole purpose is to stop a guess.
            key_for = {(c or "").strip().lower(): c for c in header}
            missing = {"file", "respondent"} - set(key_for)
            if missing:
                sys.exit(f"{path}: missing column(s) {sorted(missing)}. The header must "
                         f"read: file,respondent,interviewer\n"
                         f"    found: {', '.join(repr(c) for c in header) or '(no header)'}")

            def cell(row, name):
                return str(row.get(key_for.get(name, name)) or "").strip()

            for r in rdr:
                name = cell(r, "file")
                if not name:
                    continue
                rows[name] = {"respondent": cell(r, "respondent"),
                              "interviewer": cell(r, "interviewer")}
    except OSError as e:
        sys.exit(f"{path}: {e}")
    if not rows:
        sys.exit(f"{path} names no files. One row per transcript: "
                 f"file,respondent,interviewer")
    return rows


def choose_id_source(labels: List[Optional[str]], stems: List[str],
                     id_from: str = "auto"):
    """Decide whether interview ids come from respondent labels or file names.

    Returns (use_label, note). Raises ValueError if the request cannot be honoured.

    Naming a file after the respondent's label only works when that label IS an
    identifier — PL_1, CZ01. Transcripts that label both parties by role give
    every interview in the batch the same label, and writing them out one at a
    time overwrites all but the last. The test is convention-free: an interview
    id must be unique within its batch, so labels that are not unique are not ids.

    Uniqueness alone is not enough, because it is a property of the BATCH. A
    corpus that labels its respondent 'Respondent' passes the test whenever it is
    run one file at a time and fails it as soon as the whole corpus is run — so
    the same interview would be called 'Respondent' today and 'F2_01_clean'
    tomorrow, and no two runs of the same corpus could be compared. A label that
    is a generic role noun in any of the languages this pipeline knows is a role,
    never an identifier, whatever the batch size.
    """
    roles = sorted({l for l in labels if l and _is_role_word(l)})
    # Over the files that PARSED, not over every file. `all(labels)` is False
    # whenever one file in the batch failed, so a single unreadable transcript
    # would re-key the entire corpus from respondent codes to file stems — and say
    # the labels were not unique, which would not be what had happened.
    got = [l for l in labels if l]
    unparsed = len(labels) - len(got)
    unique = bool(got) and len(set(got)) == len(got)
    usable = unique and not roles and not unparsed

    if id_from == "label":
        if roles:
            raise ValueError(
                f"--id-from label was given, but the respondent label(s) {roles} name a "
                f"ROLE, not an interview. Every interview in the corpus carries the same "
                f"one, so they would all be written to the same file — and a single-file "
                f"run would silently disagree with a whole-corpus run about the id. Use "
                f"--id-from filename, or give the transcripts distinct respondent codes.")
        if not unique:
            dupes = sorted({l for l in labels if l and labels.count(l) > 1})
            raise ValueError(
                f"--id-from label was given, but the respondent labels are not unique "
                f"across this batch: {dupes or 'some files have no label'}. Each interview "
                f"would overwrite the last. Use --id-from filename, or give the transcripts "
                f"distinct respondent codes.")
        if unparsed:
            # `unique` is computed over the files that PARSED. A file with no
            # label falls back to its own stem, and nothing checks that stem
            # against the labels — so a transcript called `CZ01.txt` that failed
            # to parse takes the id `CZ01`, which a transcript that DID parse
            # also has, and one output file overwrites the other.
            raise ValueError(
                f"--id-from label was given, but {unparsed} file(s) produced no "
                f"respondent label. Those fall back to their file name, which is "
                f"not checked against the labels — two interviews can end up with "
                f"one id and one output file overwriting the other. Fix the file(s) "
                f"marked above, or use --id-from filename for the whole batch.")
        return True, ""

    if id_from == "auto" and usable:
        return True, ""

    if len(set(stems)) != len(stems):
        raise ValueError(f"file names are not unique either: "
                         f"{sorted({s for s in stems if stems.count(s) > 1})}")
    note = ""
    if id_from == "auto" and unparsed and unique and not roles:
        # The labels ARE usable ids; what stopped them being used is that some
        # file could not be read at all. Naming the real cause matters: the
        # remedy is to fix that file, not to change --id-from.
        note = (f"note: {unparsed} file(s) produced no respondent label, so the ids "
                f"of the whole batch are taken from file names instead — otherwise "
                f"a later run that reads those files would rename every interview. "
                f"Fix the file(s) marked above, or pass --id-from filename to make "
                f"this the deliberate choice.")
    elif id_from == "auto" and roles:
        note = (f"note: the respondent label(s) {', '.join(roles)} name a role rather than "
                f"an interview, so interview ids are taken from the file names. Override "
                f"with --id-from.")
    elif id_from == "auto" and any(labels):
        shown = ", ".join(sorted({l for l in labels if l})[:4])
        note = (f"note: respondent labels are not unique across the batch ({shown}), so "
                f"interview ids are taken from the file names. Override with --id-from.")
    return False, note


def main():
    ap = argparse.ArgumentParser(
        description="Number the turns in raw interview transcripts so that quotes "
                    "become locatable and verifiable.")
    ap.add_argument("--match", action="append", default=[], metavar="GLOB",
                    help="only files whose name matches this glob; repeatable. A "
                         "published corpus often ships translations beside the "
                         "originals, and coding both makes one interview into two "
                         "respondents in every later count")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="skip files whose name matches this glob; repeatable. "
                         "Applied after --match")
    ap.add_argument("--in", dest="src", type=Path, required=True,
                    help="folder of raw transcripts (.docx/.txt/.md)")
    ap.add_argument("--out", dest="dst", type=Path,
                    help="folder for the numbered .txt transcripts")
    ap.add_argument("--register", type=Path,
                    help="also write a code_interviews.py register CSV: file,interview_id,country")
    ap.add_argument("--country", default=None,
                    help="site code for the register. Defaults to the study's country\n                         vocabulary when that names exactly one site")
    ap.add_argument("--speakers", help="comma-separated speaker labels, if auto-detection fails")
    ap.add_argument("--respondent", help="the respondent's label, if it is picked wrongly")
    ap.add_argument("--id-from", choices=("auto", "label", "filename"), default="auto",
                    help="where each interview_id comes from. auto (default) uses the "
                         "respondent's label when those are unique across the batch, and "
                         "the file name otherwise")
    ap.add_argument("--dry-run", action="store_true", help="report what would happen, write nothing")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any file needs attention. The default is to "
                         "report and carry on, which is what the benchmark scripts rely "
                         "on; a wrapper driving a researcher's corpus passes this")
    ap.add_argument("--report", metavar="FILE.json", type=Path,
                    help="write one row per file — status, chosen respondent, how it was "
                         "chosen, every label with its turn count and character share, "
                         "and any problem. This is the speaker table, machine-readable")
    ap.add_argument("--roles", metavar="FILE.csv", type=Path,
                    help="per-file roles: a CSV with columns file,respondent,interviewer. "
                         "Unlike --speakers, which applies one list to every file in the "
                         "batch, this names them per transcript — which is what a corpus "
                         "whose labels differ from file to file actually needs")
    ap.add_argument("--tables", action="store_true",
                    help="read two-column Word tables, where the speaker is in the first "
                         "cell and the speech in the second. Off by default: it changes "
                         "how a transcript parses, and an already-prepared corpus must "
                         "keep parsing exactly as it did")
    args = ap.parse_args()
    # After parsing, so --help still works with no study selected.
    vc.refuse_scaffold("prepare transcripts")

    if not args.dry_run and not args.dst:
        sys.exit("--out is required unless --dry-run is given")
    if not args.src.is_dir():
        sys.exit(f"not a folder: {args.src}")

    intake_problems = 0
    all_files = sorted((p for p in args.src.iterdir() if p.is_file()),
                       key=lambda p: vc.natural_key(p.name))
    files = [p for p in all_files if p.suffix.lower() in vc.TRANSCRIPT_EXTS]

    # A file that is silently skipped is an interview missing from every later
    # denominator with nobody told. .doc is the case that matters: it is what a
    # transcriber sends, it is not .docx, and python-docx cannot read it.
    skipped = [p for p in all_files
               if p not in files and p.suffix.lower() not in (".json", ".csv")
               and not p.name.startswith(".")]
    if skipped:
        docs = [p.name for p in skipped if p.suffix.lower() == ".doc"]
        other = [p.name for p in skipped if p.suffix.lower() != ".doc"]
        print(f"\n! {len(skipped)} file(s) in {args.src} were NOT read, because this "
              f"stage reads only {', '.join(vc.TRANSCRIPT_EXTS)}:", file=sys.stderr)
        if docs:
            print("    " + ", ".join(docs[:8]) + ("..." if len(docs) > 8 else ""),
                  file=sys.stderr)
            print("    These are the OLD Word format. Open each in Word or "
                  "LibreOffice and\n    'Save As' .docx, or convert the folder at once:\n"
                  "        soffice --headless --convert-to docx --outdir "
                  f"{args.src} {args.src}/*.doc", file=sys.stderr)
        if other:
            print("    " + ", ".join(other[:8]) + ("..." if len(other) > 8 else ""),
                  file=sys.stderr)
        print(file=sys.stderr)
        # A file that was never read is an interview missing from every later
        # denominator. It belongs in the count --strict acts on.
        intake_problems += len(skipped)
    if args.match:
        files = [p for p in files if any(fnmatch(p.name, g) for g in args.match)]
    if args.exclude:
        files = [p for p in files if not any(fnmatch(p.name, g) for g in args.exclude)]
    if not files:
        sys.exit(f"no transcripts found in {args.src}" +
                 (" matching " + ", ".join(args.match + args.exclude)
                  if (args.match or args.exclude) else ""))

    # The same interview rendered twice — a translation, a second transcription
    # pass — becomes two interviews with two ids, and every later count treats
    # them as two respondents. n doubles and nobody is told.
    stems = sorted(f.stem for f in files)
    twins = [(a, b) for a in stems for b in stems
             if a != b and b.startswith(a) and not b[len(a):][:1].isalnum()]
    if twins:
        shown = "\n".join(f"    {a}  +  {b}" for a, b in twins[:6])
        more = f"\n    ... and {len(twins) - 6} more pair(s)" if len(twins) > 6 else ""
        print(f"\n  ! {len(twins)} pair(s) of files look like the SAME interview in two "
              f"renderings:\n{shown}{more}\n"
              f"    Each becomes a separate interview id, so the corpus would be counted "
              f"twice — and half of it coded from a translation rather than from what the\n"
              f"    respondent said. Prepare one rendering per interview.\n",
              file=sys.stderr)
        # Same reason: coding both halves of a twin pair doubles n silently.
        intake_problems += len(twins)

    TABLE_LABELS["on"] = args.tables

    speakers_override = [s.strip() for s in args.speakers.split(",")] if args.speakers else None
    per_file = read_roles_csv(args.roles) if args.roles else {}
    # Prepared files are named from the input stems, so --out pointing at --in
    # rewrites the sources in place. When the source is a published dataset that
    # is unrecoverable, and one mistyped flag is all it takes.
    if args.dst and args.src.resolve() == args.dst.resolve():
        sys.exit(f"--out is the same folder as --in ({args.src}).\n\n"
                 f"Prepared files take their names from the input files, so this would "
                 f"overwrite every source transcript with its numbered version. Write "
                 f"somewhere else.")
    if args.dst and not args.dry_run:
        args.dst.mkdir(parents=True, exist_ok=True)

    # Prepare everything first, then decide the ids. Naming a file after the
    # respondent's label only works when that label IS an identifier (PL_1, CZ01).
    # Transcripts that label both parties by role — 'Anketár' / 'Respondent' —
    # give every interview in the batch the SAME label, and writing them out one
    # by one silently overwrote 56 of 58 corpora before this check existed. The
    # rule is convention-free: an interview id has to be unique within its batch,
    # so if the labels are not, they are not ids and the file name is used instead.
    def for_file(p):
        """The speakers and respondent to use for THIS file.

        A batch-global --speakers is the README's own documented remedy, and it
        is wrong for any corpus whose labels differ between files: a label list
        naming speakers that do not appear in this transcript leaves it with none
        of its own, and it falls into the who-spoke-most branch. Filter the
        global list to what is actually in the file, and let --roles override it
        per file.
        """
        row = per_file.get(p.name) or per_file.get(p.stem) or {}
        respondent = row.get("respondent") or args.respondent
        named = [x for x in (row.get("respondent"), row.get("interviewer")) if x]
        if named:
            return named, respondent
        if not speakers_override:
            return None, respondent
        # min_turns=1, NOT the default 3. The point of this filter is to drop
        # labels that are not in THIS file; a label the user named that speaks
        # once or twice is in it, and dropping it means split_turns does not
        # know it — so that person's words are appended to the turn above,
        # inside the respondent's, which is the one error the whole pipeline
        # exists to prevent. Nothing would report it: an unknown label never
        # reaches `minor` either.
        own, speech = to_own_lines_marked(vc.read_transcript(p).splitlines())
        present = detect_speakers(own, min_turns=1, speech=speech)
        keep = [x for x in speakers_override if x in present]
        return (keep or speakers_override), respondent

    prepared = []
    for p in files:
        speakers_here, respondent_here = for_file(p)
        prepared.append((p,) + tuple(prepare_one(p, speakers_here, respondent_here)))

    try:
        use_label, note = choose_id_source([r for _, _, r, _ in prepared],
                                           [p.stem for p, _, _, _ in prepared],
                                           args.id_from)
    except ValueError as e:
        sys.exit(str(e))
    if note:
        print(note)

    register_rows, problems = [], 0
    report_rows = []
    for path, rendered, respondent, rep in prepared:
        print(f"\n{path.name}")
        print(f"    {rep['status']}, {rep['turns']} turn(s)")
        for label, n in rep["speakers"].most_common():
            # The role actually written into the transcript, not a guess from the
            # label text — this is the table you are asked to check, so it has to
            # show what the pipeline will really do.
            if respondent is not None:
                role = "respondent" if label == respondent else "researcher"
            else:
                role = "researcher" if vc._looks_like_researcher(label) else "respondent"
            mark = "  <- quotes may come from here" if label == respondent else ""
            print(f"      {label:<24} {n:>4} turns   ({role}){mark}")

        if rep.get("inline"):
            print("      (inline 'Speaker: text' labels detected and split out)")
        if rep.get("note"):
            print(f"      - {rep['note']}")
        if rep.get("warning"):
            problems += 1
            print(f"      ! {rep['warning']}")

        if rendered is None:
            problems += 1
            print("      ! nothing written — pass --speakers with the labels used in this file")
            continue
        if respondent is None:
            problems += 1
            print("      ! no respondent label identified — pass --respondent")

        interview_id = (respondent if (use_label and respondent) else path.stem)
        target = (args.dst / f"{interview_id}.txt") if args.dst else None
        if args.dry_run:
            print(f"      would write {target.name if target else '(no --out)'}")
        else:
            target.write_text(rendered + "\n", encoding="utf-8")
            print(f"      wrote {target.name}")
        register_rows.append({"file": (target.name if target else path.name),
                              "interview_id": interview_id,
                              "country": args.country or vc.default_country() or ""})

    # One row per file, whatever happened to it. This is the speaker table the
    # wrapper reads to decide whether to stop: the same facts the human sees
    # above, in a shape a program can act on.
    for path, rendered, respondent, rep in prepared:
        chars = rep.get("chars") or {}
        total = sum(chars.values()) or 1
        report_rows.append({
            "file": path.name,
            "status": rep.get("status", ""),
            "turns": rep.get("turns", 0),
            "respondent": respondent,
            # How the respondent was chosen: told / named / sole non-interviewer
            # / code shape / volume / none. 'volume' is the one that must stop a
            # run — an interviewer reading out a long guide wins that comparison.
            "why": (rep.get("why") or [None])[-1],
            "speakers": [{"label": lbl,
                          "turns": n,
                          "char_share": round(chars.get(lbl, 0) / total, 3)}
                         for lbl, n in rep.get("speakers", {}).most_common()],
            "interview_id": (respondent if (use_label and respondent) else path.stem),
            "problem": rep.get("warning") or
                       ("nothing written — no speaker labels found" if rendered is None
                        else ("no respondent label identified" if respondent is None
                              else "")),
            "note": rep.get("note", ""),
        })
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(_json.dumps({
            "source": str(args.src),
            # Files that never reached the loop at all. A wrapper reading only
            # `files` would see a clean batch and never learn that a transcript
            # was skipped unread.
            "skipped_unread": [p.name for p in skipped],
            "same_interview_twice": [f"{a} + {b}" for a, b in twins],
            "study": vc.STUDY.id,
            "id_pattern_declared": vc.STUDY.text.id_pattern_declared,
            "id_source": "respondent label" if use_label else "file name",
            "files": report_rows,
            "problems": sum(1 for r in report_rows if r["problem"]),
            "guessed_from_volume": [r["file"] for r in report_rows
                                    if r["why"] == "volume"],
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nreport -> {args.report}")

    if args.register and register_rows and not args.dry_run:
        with open(args.register, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "interview_id", "country"])
            w.writeheader()
            w.writerows(register_rows)
        print(f"\nregister -> {args.register}")

    guessed = [r["file"] for r in report_rows if r["why"] == "volume"]
    if guessed:
        print(f"\n! {len(guessed)} file(s) had the respondent chosen by who spoke MOST, "
              f"because nothing named a respondent and nothing matched the study's code "
              f"shape:\n    " + "\n    ".join(guessed[:8])
              + ("\n    ..." if len(guessed) > 8 else "")
              + "\n  That is the weakest signal available and it fails in the worst "
                "direction: an interviewer reading out a long guide outweighs a terse "
                "respondent, and\n  picking the interviewer makes their words the "
                "admissible evidence for the whole corpus. Check the table above, then "
                "name the roles per file with --roles.")

    print(f"\n{len(register_rows)} transcript(s) prepared, {problems} needing attention.")
    print("\nCheck the speaker split above before coding — a label read as speech, or "
          "the wrong speaker taken for the respondent, corrupts every quote check "
          "downstream.")
    if not vc.under_wrapper():
        print("next: "
              + vc.next_command("code_interviews.py", "--transcripts", args.dst or "./transcripts",
                                "--out", "./coded",
                                *(["--register", args.register] if args.register else [])))

    # The default stays 0 whatever happened: the benchmark scripts run under
    # `set -e` and a non-zero exit here would stop a run that is behaving
    # correctly. --strict is how a wrapper asks for the refusal.
    if args.strict and (problems or guessed or intake_problems):
        sys.exit(2)


if __name__ == "__main__":
    main()
