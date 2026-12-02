#!/usr/bin/env python3
"""
qda_import.py — import a coded QDA project as a corpus and a human reference.

Stage 0 for a corpus that arrives already coded. Two formats:

  --qda PROJECT.qda     a QualCoder project, read from its own database
  --qdpx PROJECT.qdpx   a REFI-QDA project — the open exchange format ATLAS.ti,
                        MAXQDA, NVivo and QualCoder all export. A project kept
                        in one of those programs' own formats (.atlproj, .mx24,
                        .nvp ...) is exported to .qdpx from inside the program
                        first; their native files are undocumented, and a
                        reader guessing at one would guess at offsets.

A QualCoder (.qda) project does not store a coded segment as a quotation. It
stores a pair of character offsets into the source text, plus a cached copy of
the substring those offsets select. That difference is the entire reason this
importer exists. A reference built from offsets cannot have been retyped,
tidied, elided or re-punctuated on its way into a spreadsheet, so the question
that dominates a reference built from a published quotation table — can this be
located in the transcript at all — is settled before the import begins, by
arithmetic rather than by search.

What it does
------------
1. Verifies the offset contract. Every coded segment must satisfy

       seltext == fulltext[pos0:pos1]

   modulo the one substitution named in SOFT_EQUIV. If any row fails, the import
   stops and says how many and in which sources. A project that fails this has
   been edited outside its own software, and its offsets no longer point at what
   the coder saw.

2. Writes the transcripts out of the DATABASE, not off the disk. The published
   .txt files in such a deposit are usually not byte-identical to the text the
   offsets address — a BOM, CRLF line endings, an editor's paragraph separator —
   and each of those differences displaces every later offset by a growing amount
   without raising anything at all. The result would still look like a verbatim
   quotation; it would simply be the wrong stretch of the interview. Pass
   --verify-against to have the difference measured and reported rather than
   assumed either way.

3. Writes the human coding as a reference CSV in the shape compare.py
   already reads, carrying the verbatim `seltext` as the quotation. Nothing
   downstream changes, and no new trust is extended to this script: the existing
   verifier re-locates every segment in the prepared transcript from scratch,
   exactly as it does a model's quotation. The offsets travel in the CSV as
   provenance only. They are never the thing that is believed.

Roles
-----
A QDA project has no notion of who is speaking; a source is plain text. Where a
corpus marks the interviewer's turns by a typographic convention, name it with
--researcher-regex and the export becomes role-aware. Without it each transcript
is written as a single unattributed turn — what the raw path already does — and
the role checks downstream report "unknown" rather than guessing.

A coded segment that runs from an interviewer turn into a respondent turn cannot
be located within any one turn, so it cannot carry a character span and cannot
enter a span-overlap comparison. Those are counted and reported here, before a
model runs, so the reference's usable size is known in advance rather than
discovered as an unexplained shortfall afterwards.

Usage
-----
    python3 qda_import.py --qda PROJECT.qda --out-transcripts ./raw_x \
        --out-reference ./studies/x/reference.csv

    # role-aware, where the interviewer's lines carry a marker (here '*...*')
    python3 qda_import.py --qda PROJECT.qda --out-transcripts ./raw_x \
        --out-reference ./studies/x/reference.csv \
        --researcher-regex '^\\s*\\*' \
        --researcher-label Intervistatrice --respondent-label Intervistato

REFI-QDA
--------
A .qdpx is a zip holding project.qde (XML) and the plain text of each source.
A selection there is a pair of character positions and nothing else: no copy
of the selected text is stored, so the contract above cannot be checked
character by character. Two checks stand in for it, and either failing stops
the import:

- every selection lies inside its source;
- its two ends fall between words. A coder's selection starts and ends at a
  word boundary almost always, while positions read under the wrong convention
  — CRLF counted as one character or two, an end position meant inclusively —
  cut words at a rate that grows along the document. The share that fits is
  printed for each convention the file could be using, so a wrong one is named
  rather than silently repaired: --offsets and --end select the convention.

Where a selection's `name` carries the start of its text, as some programs
write it, that is compared as well.

A project can hold more than the interviews: a survey's responses, memos, a
questionnaire. --sources REGEX keeps the sources whose names match, and
--id-from REGEX takes each interview id from its source's name (the first
group, or the whole match), so 'Interview Transcript_IP3' becomes IP3.

Speakers
--------
Three layouts, one option each:

- the interviewer's lines carry a mark ('*...*', 'Q:'): --researcher-regex;
- every turn carries a label ('Interviewer: ...', 'IP3: ...'): --as-is writes
  the text as it stands and leaves the speakers to stage 0;
- the answers carry a label and the questions do not: --respondent-regex. A
  labelled line opens a respondent turn, which runs on over the answer's
  further paragraphs until a line matching --researcher-regex (by default,
  one opening with a question number) — the next question, or what the
  interviewer read out before it. A line of 25 characters or more that recurs
  word for word in at least half the interviews ends an answer too, whatever it
  says: it is the interviewer's script, and two people do not give the same
  25 characters.

A bilingual transcript — each answer as given, then translated — whose coder
coded one language is reduced to it with --keep-script (LATIN, CYRILLIC, CJK
...): the other lines are dropped and every segment kept is moved onto the new
text, selecting the same characters as before.

Without any of them every transcript is one unattributed turn. The import
prints the labels it sees at line starts (the recurring ones, with counts) and
a per-interview line layout — how many lines are unlabelled, end with a
question mark, continue an answer, open with a question number, or are in
another script — so the choice can be made without opening a file. With a
role option it prints how many lines went where, and whether the coder's
segments lie inside respondent turns.

Nothing in this script prints a quotation or a line of transcript. Its entire
output is counts, the labels speakers are given, the names of sources and of
the coder's root categories — the categories a study's category_map is declared
against.
"""

import argparse
import csv
import re
import sqlite3
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

# The one difference between a cached selection and its source that is a display
# artefact rather than an edit. Qt's rich-text editors write U+2029 PARAGRAPH
# SEPARATOR where the stored document has a newline; the offsets are unaffected
# and the lengths are equal. Anything else is a real divergence and is refused.
SOFT_EQUIV = {" ": "\n"}

BOM = "﻿".encode("utf-8")
CRLF = "\r\n".encode("ascii")

# Lines matching neither role marker belong to whoever spoke last. A file that
# opens on an unmarked line has no speaker yet, so it opens as the respondent:
# transcripts begin with the interviewer's marked question or with speech, never
# with an unmarked interviewer turn.
DEFAULT_RESEARCHER = "Researcher"
DEFAULT_RESPONDENT = "Respondent"

REFERENCE_COLUMNS = ["interview_id", "code", "code_root", "code_path", "label",
                     "quote", "char_start", "char_end", "role", "coder"]


def _soften(s: str) -> str:
    for a, b in SOFT_EQUIV.items():
        s = s.replace(a, b)
    return s


# --------------------------------------------------------------------------- #
# Reading the project
# --------------------------------------------------------------------------- #

def open_project(path: Path) -> sqlite3.Connection:
    """Accept either the .qda project folder or the data.qda inside it."""
    db = path / "data.qda" if path.is_dir() else path
    if not db.exists():
        sys.exit(f"no QualCoder database at {db} — pass the .qda folder or the "
                 f"data.qda file inside it")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    have = {r[0] for r in con.execute(
        "select name from sqlite_master where type='table'")}
    missing = {"source", "code_text", "code_name", "code_cat"} - have
    if missing:
        sys.exit(f"{db}: not a QualCoder project — missing table(s) "
                 f"{', '.join(sorted(missing))}")
    return con


def category_paths(con: sqlite3.Connection) -> Dict[int, List[str]]:
    """catid -> the category names from the root down, inclusive.

    The tree is read from the file, so it may be malformed. A cycle is broken and
    reported rather than followed, because following one hangs the import on a
    corpus nobody will think to suspect.
    """
    cats = {c: (n, s) for c, n, s in
            con.execute("select catid, name, supercatid from code_cat")}
    out: Dict[int, List[str]] = {}
    for cid in cats:
        chain, seen, cur = [], set(), cid
        while cur is not None and cur in cats and cur not in seen:
            seen.add(cur)
            name, sup = cats[cur]
            chain.append(name)
            cur = sup
        out[cid] = list(reversed(chain))
    return out


# --------------------------------------------------------------------------- #
# The offset contract
# --------------------------------------------------------------------------- #

def check_offsets(con: sqlite3.Connection) -> Tuple[int, int, int, List[str]]:
    """(exact, softened, empty, complaints) over every coded segment."""
    exact = softened = empty = 0
    bad: List[str] = []
    rows = con.execute("""select ct.ctid, s.name, ct.seltext, ct.pos0, ct.pos1,
                                 s.fulltext
                            from code_text ct join source s on s.id = ct.fid""")
    for ctid, src, seltext, p0, p1, fulltext in rows:
        if p0 is None or p1 is None:
            bad.append(f"ctid {ctid} ({src}): no character offsets — not a text "
                       f"selection")
            continue
        if p1 <= p0:
            empty += 1
            continue
        want = fulltext[p0:p1]
        got = seltext or ""
        if got == want:
            exact += 1
        elif _soften(got) == want:
            softened += 1
        else:
            bad.append(f"ctid {ctid} ({src}): the stored selection does not match "
                       f"characters {p0}:{p1} of the source "
                       f"({len(got)} chars stored, {len(want)} selected)")
    return exact, softened, empty, bad


def compare_on_disk(con: sqlite3.Connection, folder: Path) -> List[str]:
    """Report how the published files differ from the text the offsets address.

    Not a failure: the deposit is free to publish whatever rendering it likes.
    What matters is that the import does not silently take one for the other.
    """
    return compare_texts(con.execute("select name, fulltext from source"), folder)


def compare_texts(named_texts, folder: Path) -> List[str]:
    """compare_on_disk for any project: (source name, text) pairs against the
    .txt files in `folder`, found by the name as given or with .txt added."""
    notes: List[str] = []
    for name, fulltext in named_texts:
        p = next((c for c in (folder / name, folder / f"{name}.txt",
                              folder / f"{stem_of(name)}.txt") if c.is_file()), None)
        if p is None:
            notes.append(f"{name}: not in {folder}")
            continue
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            notes.append(f"{name}: not valid UTF-8 on disk")
            continue
        if text == fulltext:
            continue
        why = []
        if raw.startswith(BOM):
            why.append("UTF-8 BOM")
        if CRLF in raw:
            why.append(f"{raw.count(CRLF)} CRLF")
        if text.replace("\r\n", "\n") == fulltext:
            notes.append(f"{name}: differs only by {' and '.join(why) or 'line endings'}")
        else:
            notes.append(f"{name}: differs beyond {' and '.join(why) or 'formatting'} "
                         f"({len(text)} chars on disk, {len(fulltext)} in the project)")
    return notes


# --------------------------------------------------------------------------- #
# Turns
# --------------------------------------------------------------------------- #

def split_turns(text: str, researcher: Optional[re.Pattern]
                ) -> List[Tuple[str, int, int]]:
    """(role, start, end) over `text`, half-open, covering it completely.

    Offsets are into `text` itself, so a coded segment can be tested against them
    without re-finding anything. Consecutive lines of one role are one turn: a
    respondent's answer is a turn, not one turn per paragraph.
    """
    if researcher is None:
        return [("unknown", 0, len(text))]
    turns: List[List] = []
    pos = 0
    for line in text.split("\n"):
        end = pos + len(line)
        if line.strip():
            role = "researcher" if researcher.search(line) else "respondent"
            if turns and turns[-1][0] == role:
                turns[-1][2] = end
            else:
                turns.append([role, pos, end])
        elif turns:
            turns[-1][2] = end
        pos = end + 1
    if not turns:
        return [("unknown", 0, len(text))]
    turns[0][1] = 0
    turns[-1][2] = len(text)
    return [(r, a, b) for r, a, b in turns]


def split_by_answers(text: str, respondent: re.Pattern, ends: re.Pattern,
                     tally: Optional[Dict[str, int]] = None,
                     scripted: Optional[set] = None) -> List[Tuple[str, int, int]]:
    """split_turns for transcripts that label the answers and not the questions.

    A line matching `respondent` opens a respondent turn, and the turn runs on
    over the lines after it — the further paragraphs of the answer — until a
    line matching `ends`, or one of the `scripted` lines (shared_lines), which
    are the interviewer's: the next question, or something read out before it.
    Every line outside an answer is the interviewer's. `tally` counts the
    lines by how they were placed; `scripted` counts the interviewer's lines
    that ended an answer only because they recur — without that rule they
    would have continued it. A recurring question that `ends` catches anyway
    is not among them.
    """
    turns: List[List] = []
    t = tally if tally is not None else {}
    for k in ("labelled", "continued", "interviewer", "scripted"):
        t.setdefault(k, 0)
    pos, in_answer = 0, False
    for line in text.split("\n"):
        end = pos + len(line)
        if line.strip():
            if respondent.search(line):
                role, in_answer = "respondent", True
                t["labelled"] += 1
            elif scripted and " ".join(line.split()) in scripted:
                if in_answer and not ends.search(line):
                    t["scripted"] += 1
                role, in_answer = "researcher", False
                t["interviewer"] += 1
            elif in_answer and not ends.search(line):
                role = "respondent"
                t["continued"] += 1
            else:
                role, in_answer = "researcher", False
                t["interviewer"] += 1
            if turns and turns[-1][0] == role:
                turns[-1][2] = end
            else:
                turns.append([role, pos, end])
        elif turns:
            turns[-1][2] = end
        pos = end + 1
    if not turns:
        return [("unknown", 0, len(text))]
    turns[0][1] = 0
    turns[-1][2] = len(text)
    return [(r, a, b) for r, a, b in turns]


def role_of_span(turns: List[Tuple[str, int, int]], p0: int, p1: int) -> str:
    """The role a coded span lies in, or 'crosses' if it spans more than one."""
    touched = {r for r, a, b in turns if a < p1 and p0 < b}
    if len(touched) == 1:
        return touched.pop()
    return "crosses"


def label_spans(text: str, respondent: re.Pattern) -> List[Tuple[int, int]]:
    """Where the answer labels are: (start, end) of each, the spaces after it
    included, on the lines split_by_answers opened a respondent turn on.

    Once a turn is written as 'Respondent: ...' its own label is a second one,
    and a stage-0 reader takes a label met again inside a turn — an answer
    given in two labelled paragraphs — for another speaker. The label can also
    be a participant's name. Only a match that ends in a colon counts, so a
    --respondent-regex that runs on into the answer loses none of it.
    """
    out, pos = [], 0
    for line in text.split("\n"):
        m = respondent.search(line)
        if (m and not line[:m.start()].strip()
                and m.group(0).rstrip().endswith((":", "\uff1a"))):
            b = m.end()
            while b < len(line) and line[b] in " \t":
                b += 1
            out.append((pos + m.start(), pos + b))
        pos += len(line) + 1
    return out


def visible(s: str) -> bool:
    """Does the text hold anything a reader would see? Whitespace and format
    characters — a zero-width no-break space (U+FEFF) left mid-text by a Word
    export, a zero-width joiner, a soft hyphen — are not speech. Stage 0 strips
    U+FEFF from a line, so a turn holding only that would reach it empty and be
    dropped without a word, where it should be counted as unanswered."""
    return any(not c.isspace() and unicodedata.category(c) != "Cf" for c in s)


def without(text: str, a: int, b: int, drop: List[Tuple[int, int]]) -> str:
    """text[a:b] with the characters inside any of the (sorted) `drop` spans removed."""
    pieces, cur = [], a
    for s, e in drop:
        if e <= cur or s >= b:
            continue
        pieces.append(text[cur:max(s, cur)])
        cur = min(e, b)
    pieces.append(text[cur:b])
    return "".join(pieces)


def render(text: str, turns: List[Tuple[str, int, int]],
           researcher_label: str, respondent_label: str,
           drop: List[Tuple[int, int]] = ()) -> str:
    """Write the turns in the inline 'Label: speech' shape prepare reads.

    The speech is emitted with its own characters untouched — every marker,
    bracket and ellipsis the coder saw stays where it was — except the answer
    labels in `drop` (label_spans), which the turn's own label replaces. Only
    the line breaks inside one turn are folded to spaces, because a turn is
    one line in this shape and because the verifier's normaliser collapses
    whitespace anyway.
    """
    labels = {"researcher": researcher_label, "respondent": respondent_label,
              "unknown": respondent_label}
    out = []
    for role, a, b in turns:
        speech = " ".join(without(text, a, b, list(drop)).split())
        if visible(speech):
            out.append(f"{labels[role]}: {speech}")
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# One shape for either format
# --------------------------------------------------------------------------- #

class Segment(NamedTuple):
    """One application of one code to one span of one source."""
    source: str                 # the source's key in Project.sources
    p0: int
    p1: int
    code: Optional[str]         # None: the code is gone from the codebook
    chain: List[str]            # the categories above the code, root first
    coder: str
    stored: Optional[str]       # QualCoder: its copy of the selected text, checked
                                # against the offsets. REFI: the selection's name,
                                # which some programs fill with a preview of it
    ref: str                    # the project's id for it, for complaints


class Project(NamedTuple):
    kind: str                           # "QualCoder" or "REFI-QDA"
    sources: Dict[str, Tuple[str, str]]  # key -> (name, text)
    segments: List[Segment]
    notes: List[str]                     # what was read but not imported, as counts


def load_qualcoder(con: sqlite3.Connection) -> Project:
    """The QualCoder project as a Project. Empty selections are kept here and
    dropped by the caller, which counts them."""
    paths = category_paths(con)
    sources = {str(i): (n, t) for i, n, t in
               con.execute("select id, name, fulltext from source")}
    segs = []
    # LEFT JOIN on purpose. A code deleted from the codebook does not take its
    # applications with it, and an inner join would drop those segments without
    # saying so — the coder marked a real passage and the import would quietly
    # shrink the reference. Counted by the caller, dropped, and reported.
    for ctid, sid, seltext, p0, p1, code, catid, owner in con.execute("""
            select ct.ctid, ct.fid, ct.seltext, ct.pos0, ct.pos1,
                   cn.name, cn.catid, ct.owner
              from code_text ct
              left join code_name cn on cn.cid = ct.cid
             order by ct.fid, ct.pos0, ct.pos1"""):
        if p0 is None or p1 is None or str(sid) not in sources:
            continue
        segs.append(Segment(str(sid), p0, p1, code,
                            paths.get(catid, []) if code is not None else [],
                            owner or "", _soften(seltext or ""), f"ctid {ctid}"))
    return Project("QualCoder", sources, segs, [])


# --------------------------------------------------------------------------- #
# REFI-QDA
# --------------------------------------------------------------------------- #

# Positions under each convention a .qdpx may use, as (offsets, end). The REFI
# standard names the character positions but not how a CRLF counts, and
# exporters have differed on whether the end is the last selected character or
# the one after it.
CONVENTIONS = [("as-stored", "exclusive"), ("lf", "exclusive"),
               ("as-stored", "inclusive"), ("lf", "inclusive")]

# Below this share of selections with both ends between words, the positions are
# not being read the way the exporter wrote them. Coders' selections fit almost
# always; positions read under the wrong convention fit far less, and less the
# further into a document they fall.
BOUNDARY_MIN = 0.85
# A selection whose `name` holds at least this much text is compared with the
# text its positions select.
NAME_MIN_CHARS = 12
NAME_AGREE_MIN = 0.9


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(el, name):
    return [c for c in el if _local(c.tag) == name]


def _qde(z: zipfile.ZipFile) -> str:
    names = [n for n in z.namelist() if n.lower().endswith(".qde") and "/" not in n]
    if not names:
        sys.exit("no project.qde at the top of this .qdpx — it is not a REFI-QDA "
                 "project export")
    return "project.qde" if "project.qde" in names else sorted(names)[0]


def _source_text(z: zipfile.ZipFile, el, qdpx: Path) -> Optional[str]:
    """A TextSource's plain text: inline, inside the archive, or beside it."""
    inline = _children(el, "PlainTextContent")
    if inline and inline[0].text is not None:
        return inline[0].text
    path = el.get("plainTextPath") or ""
    if path.startswith("internal://"):
        member = "sources/" + path[len("internal://"):]
        if member not in z.namelist():
            return None
        raw = z.read(member)
    elif path.startswith("relative://"):
        f = qdpx.parent / path[len("relative://"):]
        if not f.is_file():
            return None
        raw = f.read_bytes()
    elif path.startswith("absolute://"):
        f = Path(path[len("absolute://"):])
        if not f.is_file():
            return None
        raw = f.read_bytes()
    else:
        return None
    return raw.decode("utf-8-sig")


def load_refi(qdpx: Path, offsets: str = "as-stored", end: str = "exclusive") -> Project:
    """A .qdpx as a Project, its positions read under one convention.

    `offsets` "lf" reads positions against the text with each CRLF counted as
    one character; `end` "inclusive" takes the end position as the last
    selected character. Only text sources are read; the others are counted.
    """
    if not zipfile.is_zipfile(qdpx):
        sys.exit(f"{qdpx} is not a .qdpx: a REFI-QDA project is a zip archive")
    with zipfile.ZipFile(qdpx) as z:
        root = ET.fromstring(z.read(_qde(z)))
        users = {u.get("guid"): u.get("name") or ""
                 for u in root.iter() if _local(u.tag) == "User"}
        codes: Dict[str, Tuple[str, List[str]]] = {}

        def walk(el, chain):
            for c in _children(el, "Code"):
                name = c.get("name") or ""
                codes[c.get("guid")] = (name, list(chain))
                walk(c, chain + [name])

        for book in (e for e in root.iter() if _local(e.tag) == "CodeBook"):
            for group in _children(book, "Codes"):
                walk(group, [])

        sources: Dict[str, Tuple[str, str]] = {}
        segs: List[Segment] = []
        other: Dict[str, int] = {}
        unreadable = uncoded = 0
        for group in (e for e in root.iter() if _local(e.tag) == "Sources"):
            for el in group:
                kind = _local(el.tag)
                if kind != "TextSource":
                    other[kind] = other.get(kind, 0) + 1
                    continue
                text = _source_text(z, el, qdpx)
                if text is None:
                    unreadable += 1
                    continue
                if offsets == "lf":
                    text = text.replace("\r\n", "\n")
                key = el.get("guid") or el.get("name") or str(len(sources))
                sources[key] = (el.get("name") or key, text)
                for sel in _children(el, "PlainTextSelection"):
                    try:
                        p0, p1 = int(sel.get("startPosition")), int(sel.get("endPosition"))
                    except (TypeError, ValueError):
                        continue
                    if end == "inclusive":
                        p1 += 1
                    codings = _children(sel, "Coding")
                    if not codings:
                        uncoded += 1
                    for cod in codings:
                        ref = _children(cod, "CodeRef")
                        target = ref[0].get("targetGUID") if ref else None
                        name, chain = codes.get(target, (None, []))
                        who = cod.get("creatingUser") or sel.get("creatingUser")
                        # The selection's name travels in `stored` for
                        # refi_fit only: a preview some programs write, never
                        # the quotation, which is always the text the
                        # positions select.
                        segs.append(Segment(key, p0, p1, name, chain,
                                            users.get(who, who or ""),
                                            sel.get("name"), sel.get("guid") or ""))
    notes = []
    if other:
        notes.append("not text, so not imported: " + ", ".join(
            f"{n} {k}" for k, n in sorted(other.items())))
    if unreadable:
        notes.append(f"{unreadable} text source(s) whose text is not in the archive "
                     f"or beside it")
    if uncoded:
        notes.append(f"{uncoded} selection(s) carrying no code (annotations, memos)")
    return Project("REFI-QDA", sources, segs, notes)


def _between_words(text: str, i: int) -> bool:
    return i <= 0 or i >= len(text) or not (text[i - 1].isalnum() and text[i].isalnum())


def refi_fit(project: Project) -> Dict[str, float]:
    """How well a REFI project's positions fit its texts: counts and shares.

    `in_range`: selections inside their source. `boundary`: of those, the
    share with both ends between words. `named` / `name_agrees`: selections
    whose name holds text, and the share of them the selected text begins
    with (or that begins with it).
    """
    seen = set()
    n = in_range = fits = named = agrees = 0
    for g in project.segments:
        key = (g.source, g.p0, g.p1)
        if key in seen:          # one selection coded twice is one selection
            continue
        seen.add(key)
        n += 1
        text = project.sources[g.source][1]
        if not (0 <= g.p0 < g.p1 <= len(text)):
            continue
        in_range += 1
        fits += _between_words(text, g.p0) and _between_words(text, g.p1)
        hint = " ".join((g.stored or "").split()).rstrip(".…").strip()
        if len(hint) >= NAME_MIN_CHARS:
            named += 1
            got = " ".join(text[g.p0:g.p1].split())
            agrees += got.startswith(hint) or hint.startswith(got)
    return {"selections": n, "in_range": in_range,
            "boundary": fits / in_range if in_range else 0.0,
            "named": named, "name_agrees": agrees / named if named else 1.0}


# --------------------------------------------------------------------------- #
# What the texts look like, as counts
# --------------------------------------------------------------------------- #

# A speaker label at the start of a line: a word or three, then a colon.
LABEL_RE = re.compile(r"^\s*([^\W\d_][\w.'’ -]{0,29}?)\s*[:：]")


def label_census(texts: List[str]) -> List[Tuple[str, int, int]]:
    """(label, lines, sources) for labels recurring at line starts, commonest first.

    Only a label that recurs — on three lines or more, and in two sources or on
    five lines — and runs to three words at most is reported: a speaker label
    recurs by nature, a phrase that happens to precede a colon does not, and
    this is printed.
    """
    lines: Dict[str, int] = {}
    where: Dict[str, set] = {}
    for i, t in enumerate(texts):
        for line in t.splitlines():
            m = LABEL_RE.match(line)
            if not m:
                continue
            label = " ".join(m.group(1).split())
            if len(label.split()) > 3:
                continue
            lines[label] = lines.get(label, 0) + 1
            where.setdefault(label, set()).add(i)
    keep = [(l, n, len(where[l])) for l, n in lines.items()
            if n >= 3 and (len(where[l]) >= 2 or n >= 5)]
    return sorted(keep, key=lambda x: (-x[1], x[0]))


# A line opening with a question's number: IQ2.1, Q3, 4. or 4) — how an
# interview guide's questions are often carried into a transcript.
QCODE_RE = re.compile(r"^\s*(?:I?Q\s*\d|\d+(?:\.\d+)*[.)]\s)")


def in_script(s: str, script: str) -> bool:
    """Are at least half of this text's letters in `script` — a Unicode script
    name as character names begin with it: LATIN, CYRILLIC, GREEK, CJK...?
    A text with no letters is in every script."""
    letters = [c for c in s if c.isalpha()]
    own = sum(1 for c in letters if unicodedata.name(c, "").startswith(script))
    return not letters or own * 2 >= len(letters)


def non_latin(s: str) -> bool:
    """Are most of this text's letters outside the Latin script — the original
    language of a bilingual transcript, say?"""
    return any(c.isalpha() for c in s) and not in_script(s, "LATIN")


def keep_script(text: str, segs: List[Segment], script: str
                ) -> Tuple[str, List[Segment], int, int]:
    """The text without its lines in another script, and the segments moved onto it.

    For a bilingual transcript — each answer in the language it was given in,
    then translated — whose coder coded one of the two. Left in, the other
    copy is text a model can code and the coder never looked at. Returns (new
    text, segments with their positions in it, lines dropped, segments
    dropped because they lay in a dropped line). A segment kept selects the
    same characters it did, checked.
    """
    where = [-1] * (len(text) + 1)
    kept, pos, n_new, gone = [], 0, 0, 0
    for line in text.split("\n"):
        end = pos + len(line)
        if not line.strip() or in_script(line, script):
            for j in range(pos, end + 1):
                where[j] = n_new + (j - pos)
            kept.append(line)
            n_new += len(line) + 1
        else:
            gone += 1
        pos = end + 1
    new = "\n".join(kept)
    out, lost = [], 0
    for g in segs:
        inside = g.p1 > g.p0 and all(where[j] >= 0 for j in range(g.p0, g.p1))
        if inside:
            a, b = where[g.p0], where[g.p1 - 1] + 1
            if new[a:b] == text[g.p0:g.p1]:
                out.append(g._replace(p0=a, p1=b))
                continue
        if g.p1 > g.p0:
            lost += 1
        else:
            out.append(g)
    return new, out, gone, lost


# A line at least this long, recurring word for word in at least half the
# transcripts, is the interviewer's script — a preamble read out before a
# question — not an answer: two people do not give the same 25 characters.
SHARED_MIN_CHARS = 25


def shared_lines(texts: List[str]) -> set:
    """Lines (whitespace collapsed) of SHARED_MIN_CHARS or more that occur in at
    least half of the texts, and in two at the least."""
    need = max(2, (len(texts) + 1) // 2)
    seen: Dict[str, set] = {}
    for i, t in enumerate(texts):
        for l in {" ".join(x.split()) for x in t.splitlines()}:
            if len(l) >= SHARED_MIN_CHARS:
                seen.setdefault(l, set()).add(i)
    return {l for l, where in seen.items() if len(where) >= need}


def line_shapes(text: str) -> Dict[str, object]:
    """How one transcript's lines are laid out, as counts — never their words.

    `labels`: the speaker labels recurring at this transcript's line starts
    (three lines or more), with their counts. Of the lines opening with none
    of them: how many there are, how many end with a question mark, and how
    many continue an answer — they follow a labelled line or another such
    line, and neither end with a question mark nor open with a question
    number. Continuations decide how the speakers can be told apart: with
    none, every unlabelled line is a question; with many, an answer runs to
    several paragraphs and only a mark on the questions separates them. Plus
    the lines opening with a question number.
    """
    rows = [l for l in text.splitlines() if l.strip()]
    found = [(LABEL_RE.match(l), l) for l in rows]
    counts: Dict[str, int] = {}
    for m, _ in found:
        if m and len(m.group(1).split()) <= 3:
            lab = " ".join(m.group(1).split())
            counts[lab] = counts.get(lab, 0) + 1
    labels = {k: v for k, v in counts.items() if v >= 3}
    unl = qmark = cont = 0
    in_answer = False
    for m, l in found:
        lab = " ".join(m.group(1).split()) if m else None
        if lab in labels:
            in_answer = True
            continue
        unl += 1
        asks = l.rstrip().endswith(("?", "？")) or bool(QCODE_RE.match(l))
        qmark += l.rstrip().endswith(("?", "？"))
        if in_answer and not asks:
            cont += 1
        else:
            in_answer = False
    return {"lines": len(rows), "labels": labels, "unlabelled": unl,
            "unlabelled_q": qmark, "continuations": cont,
            "numbered": sum(1 for l in rows if QCODE_RE.match(l)),
            "non_latin": sum(1 for l in rows if non_latin(l))}


def coded_share(text: str, spans: List[Tuple[int, int]]) -> float:
    """The share of a text's characters inside at least one span."""
    if not text:
        return 0.0
    covered, end = 0, 0
    for a, b in sorted(spans):
        a, b = max(a, end), min(b, len(text))
        if b > a:
            covered += b - a
            end = b
    return covered / len(text)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

def stem_of(name: str) -> str:
    return Path(name).stem


def interview_ids(names: List[str], id_from: Optional[str]) -> Dict[str, str]:
    """Source name -> interview id: the name's stem, or what --id-from matches."""
    if not id_from:
        return {n: stem_of(n) for n in names}
    rx = re.compile(id_from)
    out, missing = {}, []
    for n in names:
        m = rx.search(n)
        if not m:
            missing.append(n)
            continue
        out[n] = m.group(1) if m.groups() else m.group(0)
    if missing:
        sys.exit(f"--id-from {id_from!r} matches no part of {len(missing)} source "
                 f"name(s): {', '.join(missing[:5])}. Narrow the sources with "
                 f"--sources, or widen the pattern. Nothing was written.")
    seen: Dict[str, str] = {}
    for n, i in out.items():
        if i in seen:
            sys.exit(f"--id-from gives two sources the id {i!r}: {seen[i]!r} and "
                     f"{n!r}. Nothing was written.")
        seen[i] = n
    return out


def _check_qualcoder(con) -> None:
    exact, softened, empty, bad = check_offsets(con)
    total = exact + softened + empty + len(bad)
    print(f"  coded segments                            : {total}")
    print(f"  recover exactly from their offsets        : {exact}")
    if softened:
        print(f"  recover once U+2029 is read as a newline   : {softened}")
    if empty:
        print(f"  empty selections (pos0 == pos1), dropped  : {empty}")
    if bad:
        print(f"  DO NOT RECOVER                            : {len(bad)}")
        for line in bad[:10]:
            print(f"      ! {line}")
        if len(bad) > 10:
            print(f"      ... and {len(bad) - 10} more")
        sys.exit("\nthe offsets in this project do not address its own sources. "
                 "Nothing was written. A reference built from them would point at "
                 "the wrong passages while looking verbatim.")


def _check_refi(qdpx: Path, args) -> Project:
    """Load under the chosen convention, print the fit of every convention,
    and stop unless the chosen one fits."""
    chosen = (args.offsets, args.end)
    stored = load_refi(qdpx)
    # With no CRLF anywhere, counting one as one character or two is the same
    # reading, and listing it twice would offer a choice that is not one.
    crlf = any("\r\n" in t for _, t in stored.sources.values())
    convs = [c for c in CONVENTIONS if crlf or c[0] == "as-stored" or c == chosen]
    loaded = {conv: load_refi(qdpx, *conv) for conv in convs}
    fits = {conv: refi_fit(pr) for conv, pr in loaded.items()}
    project = loaded[chosen]
    f = fits[chosen]
    print(f"  selections (a span coded twice counts once): {f['selections']}")
    print(f"  inside their source                        : {f['in_range']}")
    print("  both ends between words, by convention"
          + ("" if crlf else " (no source has CRLF line endings)") + ":")
    for conv in convs:
        g = fits[conv]
        mark = "  <- used" if conv == chosen else ""
        print(f"      --offsets {conv[0]:<9} --end {conv[1]:<9}: "
              f"{100 * g['boundary']:5.1f}%{mark}")
    if f["named"]:
        print(f"  selections whose name holds text           : {f['named']}, of which "
              f"{100 * f['name_agrees']:.1f}% begin as their selected text does")
    bad = []
    if f["in_range"] < f["selections"]:
        bad.append(f"{f['selections'] - f['in_range']} selection(s) lie outside their "
                   f"source")
    if f["boundary"] < BOUNDARY_MIN:
        # An exclusive end read inclusively takes in the space after a word and
        # still fits, so two readings can pass. The one nearest the choice made
        # is named: the same --end first, then the same --offsets.
        better = sorted((c for c in convs if fits[c]["boundary"] >= BOUNDARY_MIN
                         and fits[c]["in_range"] == fits[c]["selections"]),
                        key=lambda c: (c[1] != chosen[1], c[0] != chosen[0]))
        bad.append(f"only {100 * f['boundary']:.1f}% of selections have both ends "
                   f"between words (at least {100 * BOUNDARY_MIN:.0f}% expected)"
                   + (f"; --offsets {better[0][0]} --end {better[0][1]} fits"
                      if better else ""))
    if f["named"] and f["name_agrees"] < NAME_AGREE_MIN:
        bad.append(f"only {100 * f['name_agrees']:.1f}% of named selections begin as "
                   f"their selected text does")
    if bad:
        for line in bad:
            print(f"      ! {line}")
        sys.exit("\nthe positions in this project do not select what its coder "
                 "selected under this convention. Nothing was written. A reference "
                 "built from them would point at the wrong passages while looking "
                 "verbatim.")
    return project


def run(args) -> int:
    where = Path(args.qdpx or args.qda)
    print(f"\n{where.name}")
    if args.qdpx:
        project = _check_refi(where, args)
    else:
        con = open_project(where)
        _check_qualcoder(con)
        project = load_qualcoder(con)
    for note in project.notes:
        print(f"  {note}")

    # Which sources, and under which ids
    all_names = [n for n, _ in project.sources.values()]
    names = sorted(set(all_names))
    if len(names) < len(all_names):
        twice = sorted({n for n in all_names if all_names.count(n) > 1})
        sys.exit(f"{len(twice)} source name(s) occur twice in this project: "
                 f"{', '.join(twice[:5])}. Their transcripts would overwrite each "
                 f"other. Rename them in the project and export again. Nothing was "
                 f"written.")
    if args.sources:
        rx = re.compile(args.sources)
        kept = [n for n in names if rx.search(n)]
        print(f"\n--sources keeps {len(kept)} of {len(names)} source(s)")
        if not kept:
            sys.exit("no source name matches --sources. Nothing was written.")
        names = kept
    ids = interview_ids(names, args.id_from)
    keys = sorted((k for k, (n, _) in project.sources.items() if n in ids),
                  key=lambda k: ids[project.sources[k][0]])
    iid = {k: ids[project.sources[k][0]] for k in keys}
    texts = {k: project.sources[k][1] for k in keys}
    if args.id_from:
        print(f"interview ids: {', '.join(iid[k] for k in keys)}")

    if args.verify_against:
        notes = compare_texts(((project.sources[k][0], texts[k]) for k in keys),
                              Path(args.verify_against))
        print(f"\npublished transcripts in {args.verify_against}:")
        if notes:
            print(f"  {len(notes)} of {len(keys)} file(s) differ from the text the "
                  f"offsets address; the export uses the project's text")
            for line in notes[:5]:
                print(f"      - {line}")
            if len(notes) > 5:
                print(f"      ... and {len(notes) - 5} more")
        else:
            print("  byte-identical to the text the offsets address")

    segments = [g for g in project.segments if g.source in iid]
    if args.keep_script:
        by: Dict[str, List[Segment]] = {k: [] for k in keys}
        for g in segments:
            by[g.source].append(g)
        lines_gone, segs_gone, per = 0, 0, []
        for k in keys:
            texts[k], by[k], gone, lost = keep_script(texts[k], by[k], args.keep_script)
            lines_gone += gone
            segs_gone += lost
            if gone:
                per.append(f"{iid[k]} {gone}")
        segments = [g for k in keys for g in by[k]]
        print(f"\n--keep-script {args.keep_script}: dropped {lines_gone} line(s) mostly in "
              f"another script" + (f" ({', '.join(per)})" if per else "")
              + f"; {segs_gone} coded segment(s) lay in them and were dropped with them")

    researcher = re.compile(args.researcher_regex) if args.researcher_regex else None
    respondent = re.compile(args.respondent_regex) if args.respondent_regex else None
    census = label_census([texts[k] for k in keys])
    if census:
        print("\nlabels at line starts (recurring ones only):")
        for label, n_lines, n_src in census[:8]:
            print(f"  {label!r:<24} {n_lines:5} line(s) in {n_src} source(s)")
    if keys:
        print("\nline layout per interview (counts only):")
        print(f"  {'interview':<12}{'lines':>6}  {'unlabelled':>10}  {'ending ?':>8}  "
              f"{'continuing':>10}  {'numbered':>8}  {'non-Latin':>9}  labels")
        for k in keys:
            sh = line_shapes(texts[k])
            labs = ", ".join(f"{l!r} {n}" for l, n in
                             sorted(sh["labels"].items(), key=lambda x: -x[1])) or "none"
            print(f"  {iid[k]:<12}{sh['lines']:>6}  {sh['unlabelled']:>10}  "
                  f"{sh['unlabelled_q']:>8}  {sh['continuations']:>10}  "
                  f"{sh['numbered']:>8}  {sh['non_latin']:>9}  {labs}")
        print("  unlabelled: lines opening with none of the labels; ending ?: of those, "
              "ending with a\n  question mark; continuing: of those, further paragraphs "
              "of an answer (after a\n  labelled line, no question mark, no question "
              "number); numbered: lines opening\n  with a question number (IQ2.1, Q3, 4.); "
              "non-Latin: lines mostly in another script")
    if args.as_is:
        print("\n--as-is: each transcript is written as it stands; stage 0 reads its "
              "speakers")
    elif respondent is not None:
        print("\n--respondent-regex: a labelled answer opens a respondent turn, which "
              "runs on until a line\nmatching "
              + ("--researcher-regex" if researcher else "a question number")
              + "; everything else is the interviewer's")
    elif researcher is None:
        print("\nno --researcher-regex: each transcript is exported as one "
              "unattributed turn and role checks downstream will say 'unknown'"
              + (". The text carries speaker labels: --as-is keeps them for stage 0"
                 if census else ""))
    tallies: Dict[str, Dict[str, int]] = {k: {} for k in keys}
    scripted = (shared_lines([texts[k] for k in keys])
                if respondent is not None and len(keys) > 1 else set())
    turns_by = {k: ([("unknown", 0, len(texts[k]))] if args.as_is
                    else split_by_answers(texts[k], respondent, researcher or QCODE_RE,
                                          tallies[k], scripted) if respondent is not None
                    else split_turns(texts[k], researcher)) for k in keys}
    roled = (researcher is not None or respondent is not None) and not args.as_is
    drops = {k: (label_spans(texts[k], respondent)
                 if respondent is not None and not args.as_is else []) for k in keys}

    # Reference, built before anything is written, so a project with nothing
    # to import leaves nothing behind
    rows = []
    orphans = empty = trimmed = label_only = 0
    spans: Dict[str, List[Tuple[int, int]]] = {k: [] for k in keys}
    by_role = {"respondent": 0, "researcher": 0, "unknown": 0, "crosses": 0}
    for g in sorted(segments, key=lambda g: (iid[g.source], g.p0, g.p1)):
        if g.p1 <= g.p0:
            empty += 1
            continue
        if g.code is None:
            orphans += 1
            continue
        text = texts[g.source]
        # QualCoder's own copy, checked above against the offsets; for a
        # .qdpx, which stores none, the characters the positions select. An
        # answer label inside it is gone from the transcript written below,
        # so it goes from the quotation too, or the quotation would not be found.
        quote = g.stored if project.kind == "QualCoder" else text[g.p0:g.p1]
        if any(s < g.p1 and e > g.p0 for s, e in drops[g.source]):
            quote = without(text, g.p0, g.p1, drops[g.source])
            if not visible(quote):
                label_only += 1
                continue
            trimmed += 1
        role = role_of_span(turns_by[g.source], g.p0, g.p1)
        by_role[role] = by_role.get(role, 0) + 1
        spans[g.source].append((g.p0, g.p1))
        chain = g.chain
        rows.append({
            "interview_id": iid[g.source],
            "code": g.code,
            "code_root": chain[0] if chain else "",
            "code_path": " > ".join(chain),
            "label": " > ".join(chain + [g.code]) if chain else g.code,
            "quote": quote,
            "char_start": g.p0,
            "char_end": g.p1,
            "role": role,
            "coder": g.coder,
        })

    if not rows:
        sys.exit(f"no coded segment survives in the {len(keys)} source(s) kept: "
                 f"{orphans} name no code in the codebook, {empty} are empty. "
                 f"Nothing was written.")

    # Transcripts
    out_dir = Path(args.out_transcripts)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    for k in keys:
        if args.dry_run:
            continue
        body = (texts[k].replace("\r\n", "\n") if args.as_is else
                render(texts[k], turns_by[k], args.researcher_label,
                       args.respondent_label, drops[k]))
        (out_dir / f"{iid[k]}.txt").write_text(body, encoding="utf-8")
    print(f"\ntranscripts: {len(keys)} source(s) -> {out_dir}"
          f"{' (dry run, nothing written)' if args.dry_run else ''}")
    if roled:
        per = [sum(1 for r, _, _ in turns_by[k] if r == "researcher") for k in keys]
        print(f"  interviewer turns per transcript: min {min(per)}, max {max(per)}, "
              f"{sum(per)} in total")
    if respondent is not None and not args.as_is:
        print("  lines, by how they were placed:")
        for k in keys:
            t = tallies[k]
            print(f"    {iid[k]:<10} answer-labelled {t['labelled']:>3}, answer "
                  f"continued {t['continued']:>3}, interviewer {t['interviewer']:>3} "
                  f"({t['scripted']} of them end an answer only because they recur "
                  f"word for word in half the interviews or more)")
        n_labels = sum(len(drops[k]) for k in keys)
        print(f"  answer labels dropped from the speech: {n_labels} "
              f"('{args.respondent_label}:' names the speaker in their place)")
        # A label with nothing after it, before the next question: a question
        # left unanswered. Written as 'Respondent: IP3:' it would read to stage 0 as
        # an empty turn and a second speaker, so nothing is written for it.
        unanswered = {k: sum(1 for r, a, b in turns_by[k] if r == "respondent"
                             and not visible(without(texts[k], a, b, drops[k])))
                      for k in keys}
        if any(unanswered.values()):
            print(f"  answers that are a label and nothing else: "
                  f"{sum(unanswered.values())} ("
                  + ", ".join(f"{iid[k]} {n}" for k, n in unanswered.items() if n)
                  + ") — questions left unanswered; no turn is written for them")

    ref_path = Path(args.out_reference)
    if not args.dry_run:
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ref_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=REFERENCE_COLUMNS)
            w.writeheader()
            w.writerows(rows)
    print(f"\nreference: {len(rows)} segment(s) -> {ref_path}"
          f"{' (dry run, nothing written)' if args.dry_run else ''}")
    print(f"  distinct codes                   : "
          f"{len({r['code'] for r in rows})}")
    print(f"  distinct root categories         : "
          f"{len({r['code_root'] for r in rows if r['code_root']})}")
    print(f"  coder(s)                         : "
          f"{len({r['coder'] for r in rows})}")
    roots: Dict[str, int] = {}
    for r in rows:
        roots[r["code_root"] or "(no category)"] = roots.get(r["code_root"] or "(no category)", 0) + 1
    if roots:
        print("  root categories, by segments     : " + "; ".join(
            f"{name} {n}" for name, n in sorted(roots.items(), key=lambda x: (-x[1], x[0]))))
    per_source = [sum(1 for r in rows if r["interview_id"] == iid[k]) for k in keys]
    shares = [coded_share(texts[k], spans[k]) for k in keys]
    total = sum(len(texts[k]) for k in keys)
    covered = sum(coded_share(texts[k], spans[k]) * len(texts[k]) for k in keys)
    pooled = covered / total if total else 0.0
    if keys:
        print(f"  segments per interview           : min {min(per_source)}, "
              f"max {max(per_source)}")
        print(f"  text inside a coded segment      : {100 * pooled:.1f}% pooled, "
              f"{100 * min(shares):.1f}% to {100 * max(shares):.1f}% per interview "
              f"(speaker labels and questions included)")
    if project.kind == "REFI-QDA" and empty:
        print(f"  empty selections, dropped        : {empty}")
    if trimmed:
        print(f"  began on an answer label, trimmed: {trimmed} (the label is not in "
              f"the transcript written)")
    if label_only:
        print(f"  an answer label and nothing else : {label_only}, dropped")
    if orphans:
        print(f"\n  ! {orphans} coded segment(s) name a code that is no longer in the "
              f"codebook.\n    The passage was marked and the code was later deleted "
              f"without its\n    applications. They carry no code to compare, so they "
              f"are not in the\n    reference; they are not a fault in the import.")
    foreign = sum(1 for r in rows if non_latin(r["quote"]))
    if foreign:
        print(f"  mostly in a non-Latin script     : {foreign}")
    if roled:
        print(f"  wholly inside a respondent turn  : {by_role['respondent']}")
        print(f"  wholly inside an interviewer turn: {by_role['researcher']}")
        print(f"  crossing a turn boundary         : {by_role['crosses']}")
        if by_role["crosses"]:
            print(f"\n  ! a segment that crosses a turn boundary has no span within "
                  f"any one\n    turn, so it cannot enter a span-overlap comparison. "
                  f"The usable\n    reference is {len(rows) - by_role['crosses']} "
                  f"of {len(rows)} segment(s).")
    print()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Import a coded QDA project as a corpus and a human reference.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--qda", metavar="PATH",
                     help="a QualCoder project: the .qda folder, or the data.qda inside it")
    src.add_argument("--qdpx", metavar="FILE",
                     help="a REFI-QDA project (.qdpx), as ATLAS.ti, MAXQDA, NVivo and "
                          "QualCoder export it")
    ap.add_argument("--out-transcripts", required=True, metavar="DIR",
                    help="write the transcripts here, in the raw shape "
                         "prepare.py reads")
    ap.add_argument("--out-reference", required=True, metavar="FILE",
                    help="write the human coding here, as a reference CSV")
    ap.add_argument("--sources", metavar="RE",
                    help="import only the sources whose names match (e.g. the "
                         "interviews in a project that also holds survey answers)")
    ap.add_argument("--id-from", metavar="RE",
                    help="take each interview id from its source's name: the first "
                         "group of this pattern, or the whole match. Default: the "
                         "name's stem")
    ap.add_argument("--researcher-regex", metavar="RE",
                    help="a line matching this is the interviewer's. Without it "
                         "every transcript is one unattributed turn.")
    ap.add_argument("--respondent-regex", metavar="RE",
                    help="for transcripts that label answers, not questions: a line "
                         "matching this opens a respondent turn, which runs on over "
                         "the next paragraphs until a line matching --researcher-regex "
                         "(default: one opening with a question number)")
    ap.add_argument("--keep-script", metavar="SCRIPT",
                    help="drop every line mostly in another script than this one "
                         "(LATIN, CYRILLIC, GREEK, CJK...): for a bilingual transcript "
                         "whose coder coded one language. Kept segments are moved onto "
                         "the new text, character for character")
    ap.add_argument("--as-is", action="store_true",
                    help="write each transcript as it stands, speaker labels and "
                         "all, for stage 0 to read the speakers")
    ap.add_argument("--researcher-label", default=DEFAULT_RESEARCHER,
                    help=f"speaker label for interviewer turns "
                         f"(default {DEFAULT_RESEARCHER!r})")
    ap.add_argument("--respondent-label", default=DEFAULT_RESPONDENT,
                    help=f"speaker label for respondent turns "
                         f"(default {DEFAULT_RESPONDENT!r})")
    ap.add_argument("--offsets", choices=["as-stored", "lf"], default="as-stored",
                    help="--qdpx: count positions against the text as stored, or "
                         "with each CRLF as one character. The import prints how "
                         "well each fits")
    ap.add_argument("--end", choices=["exclusive", "inclusive"], default="exclusive",
                    help="--qdpx: whether a selection's end position is the "
                         "character after it (exclusive) or its last (inclusive)")
    ap.add_argument("--verify-against", metavar="DIR",
                    help="a folder of published .txt transcripts, compared against "
                         "the text the offsets actually address")
    ap.add_argument("--dry-run", action="store_true",
                    help="report and write nothing")
    args = ap.parse_args(argv)
    for flag in ("researcher_regex", "respondent_regex", "sources", "id_from"):
        try:
            re.compile(getattr(args, flag) or "")
        except re.error as e:
            sys.exit(f"--{flag.replace('_', '-')} is not a valid regular expression: {e}")
    if args.keep_script:
        args.keep_script = args.keep_script.upper()
    if args.qda and (args.offsets != "as-stored" or args.end != "exclusive"):
        sys.exit("--offsets and --end are for a .qdpx: a QualCoder project's offsets "
                 "are checked against its own stored selections")
    if args.as_is and (args.researcher_regex or args.respondent_regex):
        sys.exit("--as-is writes the text as it stands, so it has no use for "
                 "--researcher-regex or --respondent-regex: give one or the other")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
