#!/usr/bin/env python3
"""
compare.py — stage 2.5: put several models' codings of the SAME interviews
side by side, and against the human coding when the study has one.

    python3 compare.py coded_gpt4o coded_llama --transcripts data/transcripts_clean
    python3 compare.py coded_* --reference            # use the study's declared reference
    python3 compare.py coded_* --reference other.csv  # or point at another file
    python3 compare.py coded_* --csv compare.csv --json compare.json
    python3 compare.py coded_* --reference --per-interview scorecard.csv

    # Two configurations, each run twice: is the difference bigger than the noise?
    python3 compare.py --arm plain=coded_p1,coded_p2 --arm hints=coded_h1,coded_h2
    python3 compare.py --arm plain=coded_p1,coded_p2 --arm hints=coded_h1,coded_h2 \
        --baseline plain --reference --arms-csv arms.csv

    # Before any model runs: which rendering of the corpus did the humans quote?
    python3 compare.py --reference-only \
        --transcripts data/transcripts_clean --transcripts data/transcripts_verbatim \
        --exclude '*_EN.txt'

    # ... and when much of it locates nowhere, why:
    python3 compare.py --reference-only --diagnose \
        --transcripts data/transcripts_clean --exclude '*_EN.txt'

WHY THIS EXISTS

Quotation verifiability — the share of a model's quotes this code could find in
the transcript inside a respondent turn — is the pipeline's headline number, and
on its own it is not a benchmark. It rewards silence. A model that emits three
findings and gets two verified scores 67%; a model that emits thirteen and gets
twelve scores 92%; and neither figure says that the first model ignored most of
the interview. Coverage and human agreement are what separate them, and both need
more than one run in front of you at once.

So this reports three things that a single run cannot:

  1. Yield and verifiability together, per model, from the run manifests — never
     one without the other.
  2. Where the models disagree: the per-code matrix, and whether a model is
     reading the interview or working down the guide.
  3. Agreement with the human coding, measured on CHARACTER SPANS rather than on
     code labels — so it works even when the humans coded in a different frame
     from the one the model was given. Two coders who quote overlapping passages
     found the same evidence, whatever they each called it.

     Led by a scorecard that keeps apart what recall and coverage mix together:
     how MUCH each side marked, WHERE the model's marking falls given that
     amount, how each side CUT the text, and whether the model's codes track the
     human's labels. On a reference that marks most of the speech, recall
     measures mostly the amount coded, and the scorecard is what says so.

With --arm it reports a fourth: whether the difference between two
configurations is larger than the difference between two runs of the SAME one.
One run of each cannot say, and a difference read off one run of one interview
is as likely to be noise as an effect.

With --arm and --reference it also reads each arm's replicates as a UNION: which
human segments every run finds, which only some do, and what taking the runs
together buys beside the text it adds.

WHAT IT DOES NOT DO

It does not decide which model is best. Verifiability, coverage and human
agreement disagree with each other often, and which one matters is the
researcher's judgement, not this script's.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter as _Counter
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import core as vc
import providers as pv

# A model quotation and a human quotation are treated as the same evidence when
# they overlap by at least this share of the SHORTER of the two spans. Anything
# lower matches a model's sentence against a human's whole paragraph on a shared
# clause; anything higher demands the two coders drew the same boundary, which
# human coders do not do with each other either.
DEFAULT_MIN_OVERLAP = 0.5

# Below this many characters, a "longest real prefix" is not evidence of anything:
# short phrases occur everywhere in a transcript by chance.
MIN_PREFIX_CHARS = vc.MIN_LITERAL_CHARS


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #

@dataclass
class Coded:
    """One model's coding of one interview, verified."""
    interview_id: str
    findings: List[dict]
    transcript: Optional[Path]
    turns: List[vc.Turn]
    # Both POSITIONAL: entry i is the verdict on, and the located span of,
    # findings[i]. Keyed by finding_id instead, a model that reused an id —
    # stage 2 reports it, but a comparison can be run on a folder stage 2 never
    # repaired — would have its second finding's verdict and span written over
    # the first's. One quotation would then be counted twice and the other not
    # at all, in verified%, recall, precision, coverage and alpha alike. An index
    # cannot collide. See verify_by_position.
    verif: List[Optional[vc.Verification]] = field(default_factory=list)
    hits: List[Optional[vc.QuoteHit]] = field(default_factory=list)
    # Records stage 2 would reject on shape alone — a missing or misspelled field,
    # a value outside its vocabulary, a unit that does not match its code. Counted
    # from the model's own file, before any repair.
    schema_error_records: int = 0
    records: int = 0
    # The stretches a gap round listed for this interview and what became of
    # each, from <id>.gaps.json beside the coding; None when there was no gap
    # round. Offsets only — see gap_stretches.
    gaps: Optional[List[dict]] = None


@dataclass
class Run:
    """One coded folder: a model, its manifest, and its codings."""
    name: str
    path: Path
    manifest: dict
    codings: Dict[str, Coded] = field(default_factory=dict)
    # Interviews coded on disk that are nonetheless in no table, by reason. The
    # provenance note must not put every such interview down to "carries no
    # finding": some are left out only because ANOTHER run in the comparison had
    # not coded them, and on a 12-of-19 comparison that would tell the reader
    # that seven finished codings were empty.
    no_finding: List[str] = field(default_factory=list)
    left_out: List[str] = field(default_factory=list)

    @property
    def model(self) -> str:
        return self.manifest.get("model") or "(model not recorded)"

    @property
    def provider(self) -> str:
        return self.manifest.get("provider") or ""

    @property
    def served_by(self) -> str:
        s = self.manifest.get("served_by")
        return ", ".join(s) if isinstance(s, list) else (s or "")

    @property
    def base_label(self) -> str:
        """What this run is called when nothing else in the comparison shares it.

        Not unique on its own: two folders can hold the same model id — a pinned
        and an unpinned batch, or two repeats of one profile — and that is
        exactly the comparison this file exists for. run_labels() disambiguates
        across the whole set; nothing should key output off this alone.
        """
        return self.model if self.manifest else self.name

    def attestation(self) -> dict:
        """Which of the codings on disk the manifest can account for.

        A coding can sit on disk with no manifest row naming the model, prompt or
        upstream host that produced it — a run killed part-way (a rate limit, a
        Ctrl-C) before its row was written, or a folder with its manifest lost.
        The folder then looks complete while some of its interviews have no
        provenance at all, and the folder-level 'served_by' reads as if it
        covered all of them.
        """
        rows = self.manifest.get("interviews")
        on_disk = {vc.base_id(Path(f).stem) for f in coded_files(self.path)}
        if not isinstance(rows, list) or not rows:
            # No manifest, or one with no per-interview rows. Not an error, and
            # not something to accuse anyone of.
            return {"rows": 0, "on_disk": len(on_disk), "attested": 0,
                    "unattested": [], "rows_without_file": [], "per_host": {},
                    "per_build": {}, "known": False}
        def _attests(r) -> bool:
            if not r.get("interview_id"):
                return False
            # A row with no `written` field is taken at its word.
            return "written" not in r or str(r.get("written") or "").endswith(".jsonl")

        ids = {r["interview_id"] for r in rows if _attests(r)}
        per_host: Dict[str, int] = {}
        # The model build each interview's endpoint named (code_interviews.served_build).
        # Only rows that name one count: a row that records no build says
        # nothing about it, and is not 'a different build'.
        per_build: Dict[str, int] = {}
        named = False
        for r in rows:
            if r.get("interview_id") not in on_disk or not _attests(r):
                continue
            builds = r.get("served_model")
            if isinstance(builds, list) and builds:
                key = " + ".join(sorted(str(b) for b in builds))
                per_build[key] = per_build.get(key, 0) + 1
            hosts = r.get("served_by")
            hosts = [h for h in (hosts if isinstance(hosts, list) else [hosts]) if h]
            # One key per INTERVIEW, not per host: an interview finished across a
            # continuation can carry two hosts, and counting it twice would make
            # the breakdown sum to more than the folder it claims to partition.
            named = named or bool(hosts)
            key = "+".join(sorted(hosts)) if hosts else "host not recorded"
            per_host[key] = per_host.get(key, 0) + 1
        unattested = sorted(on_disk - ids, key=vc.natural_key)
        # A provider that serves its own model has no upstream host to name, and
        # its rows carry none. Reporting that as unrecorded would read as a gap in
        # the record rather than a question that does not arise — so the breakdown
        # is offered only when some interview names a real host.
        if not named:
            per_host = {}
        elif unattested:
            per_host["no manifest row"] = len(unattested)
        return {"rows": len(rows), "on_disk": len(on_disk),
                "attested": len(ids & on_disk), "unattested": unattested,
                "rows_without_file": sorted(ids - on_disk, key=vc.natural_key),
                "per_host": per_host, "per_build": per_build, "known": True}

    def all_findings(self) -> List[dict]:
        return [f for c in self.codings.values() for f in c.findings]


def coded_files(folder, notes: Optional[List[str]] = None) -> List[str]:
    """The JSONL to read from a coded folder, one per interview.

    `<id>.repaired.jsonl` is preferred over `<id>.jsonl` when both exist: it is
    the same coding after stage 2 enforced the interview id and renumbered the
    finding ids, and reading the raw file instead would re-report defects the
    operator has already had repaired. Unless it is older than the model's file,
    when it repairs a coding since replaced. The choice is vc.pick_codings, the
    one stage 3 makes, so the comparison and the workbook read the same file for
    every interview. Why a repair was passed over is appended to `notes`.
    """
    p = Path(folder)
    if not p.is_dir():
        return vc.expand([str(folder)], skip_repaired=False)
    files, why = vc.pick_codings(str(f) for f in sorted(p.glob("*.jsonl"))
                                 if vc.is_coding_file(f))
    if notes is not None:
        notes += why
    return sorted(files, key=lambda f: vc.natural_key(vc.base_id(Path(f).stem)))


def schema_errors(path: Path) -> int:
    """Records in a coding that stage 2's shape checks reject, counted by line.

    Read from the model's ORIGINAL file even when a repaired one exists: the
    repair fixes ids and locators, and counting after it would credit the model
    with the repair. Quote verification is not run here — that is the verified
    column's job, and counting it twice would blur the two failures together.
    """
    import validate as val
    original = path.with_name(path.name.replace(".repaired.jsonl", ".jsonl"))
    try:
        _, _, errors, _, _, _ = val.check(original if original.exists() else path, None)
    except Exception:            # a coding too broken to check counts as one error
        return 1
    lines = {m.group(1) for e in errors for m in [re.match(r"line (\d+)", e)] if m}
    whole_file = any(not re.match(r"line \d+", e) for e in errors)
    return len(lines) + (1 if whole_file and not lines else 0)


def resolve_manifest_transcripts(manifest: dict, coded: Path):
    """Where the transcripts a run read actually are now. (path, how) or (None, why).

    Stage 1 records the folder as it was typed — `prepared_bologna`, relative to
    whatever the working directory happened to be. Testing that string against
    the CURRENT process's cwd works only while nobody moves anything and
    everybody runs from the project root. Once a corpus moves under
    verification/, that candidate stops resolving, `tdir` stays None, and every
    quotation in the benchmark is reported as UNCHECKED rather than as an error
    — so a published verified-% and recall could be recomputed from nothing,
    behind a note at the bottom of the output.

    The order is BESIDE THE CODED FOLDER FIRST, and that is the load-bearing part.
    Trying the bare string against the current working directory first looks more
    faithful to what was recorded, but it is the one candidate that can resolve to
    a DIFFERENT corpus of the same name — `prepared_bologna` exists both in the
    project root and under verification/ while a move is in progress, and picking
    the wrong one reports every quotation as fabricated. The corpus sitting beside
    the coding is the one that travelled with it. Where both are the same folder,
    which is the ordinary case, the order makes no difference at all.
    """
    raw = manifest.get("transcripts")
    if not raw:
        return None, "the run manifest does not say which transcripts were read"
    cand = Path(raw)
    if cand.is_absolute():
        tries = [(cand, "as recorded")]
    else:
        tries = [(coded.parent / cand, f"beside the coding, in {coded.parent}"),
                 (coded / cand, f"inside {coded}")]
        rec = manifest.get("transcripts_resolved")
        if rec:
            # Ahead of the cwd-relative string for the same reason: the run
            # itself resolved this one, so it names a folder rather than a name.
            # If the corpus has since moved it simply does not exist, and the
            # last candidate is tried.
            tries.append((Path(rec), "the absolute path the run recorded"))
        tries.append((cand, "as recorded, from this working directory"))
    rec = manifest.get("transcripts_resolved")
    for candidate, how in tries:
        if candidate.is_dir():
            return candidate, how
    return None, (f"{raw!r} is not a folder from here, beside {coded}, or inside it"
                  + (f" — nor is {rec!r}" if rec else ""))


def load_run(folder: str, transcripts: Optional[Path],
             transcript_cache: Dict[Path, Tuple[List[vc.Turn], str]],
             require_transcripts: bool = False) -> Run:
    path = Path(folder)
    manifest = {}
    mpath = path / "_run_manifest.json" if path.is_dir() else None
    if mpath and mpath.exists():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            print(f"  ! {mpath}: unreadable ({e}); model and cost unknown for this run",
                  file=sys.stderr)

    # The manifest records which transcripts the model actually read. Preferring
    # it over a command-line guess is what stops a comparison silently checking
    # one model's quotations against a different corpus and reporting the whole
    # run as fabricated.
    tdir = transcripts
    if tdir is None:
        tdir, how = resolve_manifest_transcripts(manifest, path)
        if tdir is not None and not how.startswith("as recorded"):
            print(f"  note: {path.name}: transcripts found {how}", file=sys.stderr)
        elif tdir is None and manifest.get("transcripts"):
            msg = (f"{path.name}: the transcripts this run read cannot be found — {how}")
            if require_transcripts:
                # Against a human reference, an unchecked quotation is not a
                # missing number: it silently recomputes precision and recall
                # over nothing. Refuse rather than note.
                sys.exit(f"{msg}\n\nPass --transcripts explicitly, or re-run stage 1 "
                         f"so the manifest records a path that resolves.")
            print(f"  ! {msg}", file=sys.stderr)

    run = Run(name=path.name or str(path), path=path, manifest=manifest)
    passed_over: List[str] = []
    files = coded_files(path if path.is_dir() else folder, passed_over)
    for note in passed_over:
        print(f"  ! {path.name}: {note}", file=sys.stderr)
    for f in files:
        records, _, errors, _, _ = vc.load(Path(f))
        if errors:
            print(f"  ! {f}: {len(errors)} unparseable line(s) skipped", file=sys.stderr)
        findings = vc.findings_of(records)
        if not findings:
            run.no_finding.append(vc.base_id(Path(f).stem))
            continue
        recased = canonical_codes(findings)
        if recased:
            print(f"  note: {Path(f).name}: {sum(recased.values())} finding code(s) "
                  f"matched to the guide ignoring case "
                  f"({', '.join(f'{k}×{v}' for k, v in sorted(recased.items()))})",
                  file=sys.stderr)
        # The FILE NAME is the interview, not the interview_id inside the records.
        # A model that invents an id — and they do — would otherwise be compared
        # against a transcript that does not exist, and every one of its
        # quotations reported as fabricated for a reason that is not its fault.
        iid = vc.base_id(Path(f).stem)
        claimed = {str(x.get("interview_id", "")) for x in findings}
        if claimed - {iid}:
            print(f"  ! {Path(f).name}: records claim interview_id "
                  f"{', '.join(sorted(claimed - {iid}))}; using the file name {iid!r}. "
                  f"Run validate.py to repair the records themselves.",
                  file=sys.stderr)
        tpath = vc.find_transcript(iid, tdir)
        if tpath is not None and tpath in transcript_cache:
            turns, _ = transcript_cache[tpath]
        elif tpath is not None:
            text = vc.read_transcript(tpath)
            turns = vc.parse_turns(text)
            transcript_cache[tpath] = (turns, text)
        else:
            turns = []
        c = Coded(iid, findings, tpath, turns)
        c.gaps = gap_stretches(Path(f).parent, iid)
        c.records = len(records)
        c.schema_error_records = schema_errors(Path(f))
        c.verif, c.hits = verify_by_position(findings, turns)
        # Two findings sharing an id are verified and compared as two findings
        # here (see Coded), so nothing below is recomputed from a collapsed key.
        # It is still reported: stage 3 and everything after it key findings by
        # that id, and would mix the two up in the documents they write.
        dup = [fid for fid, n in _Counter(
            str(x.get("finding_id", "")) for x in findings).items() if n > 1]
        if dup:
            print(f"  ! {Path(f).name}: {len(dup)} finding_id(s) used more than once "
                  f"({', '.join(d or '(empty)' for d in sorted(dup)[:5])}"
                  f"{'...' if len(dup) > 5 else ''}). "
                  f"Each finding is counted on its own here, but stage 3 keys "
                  f"findings by that id. Run validate.py.",
                  file=sys.stderr)
        run.codings[iid] = c
    return run


def canonical_codes(findings: List[dict]) -> Dict[str, int]:
    """Give a finding whose code differs from a guide code only in letter case
    or surrounding space that guide code, in place; return what was changed.

    gpt-oss writes Q3b and Q3c for the guide's Q3B and Q3C, 5 to 7 times per
    Bologna run. The code is unambiguous, but compared as written it is an
    undefined code: counted off the frame, and left out of every label figure.
    Only a match that is unique ignoring case is made, so a guide that used two
    codes differing only in case would keep both apart.
    """
    by_fold: Dict[str, List[str]] = {}
    for c in vc.SUBQ:
        by_fold.setdefault(str(c).casefold(), []).append(str(c))
    unique = {k: v[0] for k, v in by_fold.items() if len(v) == 1}
    known = set(map(str, vc.SUBQ))
    changed: Dict[str, int] = {}
    for f in findings:
        s = f.get("subq")
        if s is None or str(s) in known:
            continue
        c = unique.get(str(s).strip().casefold())
        if c is not None:
            key = f"{s}→{c}"
            changed[key] = changed.get(key, 0) + 1
            f["subq"] = c
    return changed


def verify_by_position(findings: List[dict], turns: List[vc.Turn]
                       ) -> Tuple[List[vc.Verification], List[Optional[vc.QuoteHit]]]:
    """Each finding's verdict and located span, in the order of `findings`.

    vc.verify_findings returns its verdicts keyed by finding_id, and it is the
    verifier: it is not changed to suit a comparison. vc.verify_in_order hands
    it copies of the findings whose ids are their POSITIONS, which cannot
    collide, and gives each verdict the finding's real id back afterwards —
    the same call stage 2 makes, so the two stages cannot disagree about which
    verdict belongs to which finding.
    """
    verif = vc.verify_in_order(findings, turns)
    hits = [vc.locate_quote(str(f.get("quote", "")), turns) if turns else None
            for f in findings]
    return verif, hits


# --------------------------------------------------------------------------- #
# Characterising a quotation that could not be verified
# --------------------------------------------------------------------------- #

def longest_real_prefix(quote: str, turns: List[vc.Turn]) -> int:
    """How many leading characters of an unverifiable quotation ARE in the
    transcript.

    The interesting failure mode is not a quotation invented whole. It is one
    that begins verbatim and then continues into text the respondent never said —
    a splice with no seam, which no reader can catch by eye and which this
    pipeline exists to catch mechanically. Reporting the prefix length separates
    the two: 0% is invention, 40% is a splice.

    Locatability is monotone in the prefix — if the first k characters occur in
    the transcript, so do the first k-1 — so this bisects rather than scanning.
    """
    if not turns or not quote:
        return 0
    lo, hi = 0, len(quote)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if vc.locate_quote(quote[:mid], turns) is not None:
            lo = mid
        else:
            hi = mid - 1
    # Trailing whitespace is not part of what the respondent said, and counting it
    # would put the seam one character to the right of where it is.
    lo = len(quote[:lo].rstrip())
    return lo if lo >= MIN_PREFIX_CHARS else 0


# A run shorter than this is not a piece of anything: fragments that short occur
# in any transcript by chance, and counting them would turn a paraphrase into a
# tidy-looking 'three-piece elision'.
# Markers a coder puts on a quotation that are not speech: an elision at the front,
# an opening quote, a bracketed cut. `recover_span` already forgives them at the END
# of a citation, because the prompt permits a trailing ellipsis. Whether the SAME
# forgiveness at the front would recover a reference is a question about the corpus,
# and it is measured here before anything is changed to act on the answer.
LEAD_MARKERS = " \t\u00a0\"'\u201c\u201d\u201e\u2018\u2019\u00ab\u00bb\u2026.,;:-\u2013\u2014([{)]}"

# Fewer unmatched characters than this at one end is punctuation, not an edit.
UNMATCHED_MIN = 3


def trim_to_locate(quote: str, turns: List[vc.Turn], max_words: int = 3
                   ) -> Optional[Tuple[int, int]]:
    """Fewest whole words that must come off the ENDS for the rest to locate verbatim.

    Returns (front, back), preferring the smallest total, or None if no trim of up
    to `max_words` at each end finds it. (0, 0) means the quotation is verbatim
    once the coder's markers are off.

    This asks a question the piecewise cover cannot: a quotation whose body is one
    unbroken run of transcript, with the coder's own words only at the edges, is a
    quotation that CAN be anchored — the span is real speech and the overlap metric
    can use it. One with alterations inside cannot be, whatever its word recall.
    """
    words = quote.strip(LEAD_MARKERS).split()
    n = len(words)
    for total in range(0, 2 * max_words + 1):
        for front in range(0, min(total, max_words) + 1):
            back = total - front
            if back > max_words or front + back >= n:
                continue
            cand = " ".join(words[front:n - back] if back else words[front:])
            if len(cand) < COVER_MIN_PIECE:
                continue
            if vc.locate_quote(cand, turns) is not None:
                return front, back
    return None


def quote_head_words(quote: str, head: int) -> List[str]:
    """The words of `quote` that lie before its first verbatim run."""
    return quote[:head].split()


COVER_MIN_PIECE = 12


def locate_reference_quote(quote: str, turns: List[vc.Turn]
                           ) -> Tuple[Optional[vc.QuoteHit], bool]:
    """Locate a HUMAN quotation: as written, and failing that without the coder's
    marks at its two ends. Returns (hit, marks_removed).

    A coder who pastes a quotation into a spreadsheet frames it: an opening
    quotation mark, a leading ellipsis for a sentence joined mid-way, a closing
    dash. None of that is speech, and the verifier looking for it in the
    transcript fails on the mark, not the words. Measured before acting on it
    (the "markers only" column of --reference-only --diagnose): on AI-ImpactSK's
    second wave, 209 of 391 quotations located once their edge marks were off and
    none as written, while every offset-built reference (Bologna, sa-sc) locates
    as written and never reaches the second try.

    Only LEAD_MARKERS come off — marks and whitespace, never a word — and the
    body must still be COVER_MIN_PIECE characters, so a short remnant cannot
    anchor anywhere by chance. Callers count marks_removed and report it. A
    MODEL's quotation never comes through here: the model is told to quote
    exactly, and its verifier stays strict.
    """
    if not (turns and quote):
        return None, False
    hit = vc.locate_quote(quote, turns)
    if hit is not None:
        return hit, False
    body = quote.strip(LEAD_MARKERS)
    if body and body != quote.strip() and len(body) >= COVER_MIN_PIECE:
        hit = vc.locate_quote(body, turns)
        if hit is not None:
            return hit, True
    return None, False


def reference_body(quote: str) -> Optional[str]:
    """The quotation without its edge marks, when that removes something and
    leaves enough to anchor; otherwise None."""
    body = (quote or "").strip(LEAD_MARKERS)
    if body and body != (quote or "").strip() and len(body) >= COVER_MIN_PIECE:
        return body
    return None

# Past this many pieces the quotation is not an edited passage of speech, and the
# exact number stops carrying information.
COVER_MAX_PIECES = 12


def _longest_prefix(quote: str, turns: List[vc.Turn]) -> int:
    """Characters of `quote`, from the start, that occur in the transcript. No floor."""
    lo, hi = 0, len(quote)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if vc.locate_quote(quote[:mid], turns) is not None:
            lo = mid
        else:
            hi = mid - 1
    return len(quote[:lo].rstrip())


@dataclass
class Cover:
    """What a piecewise cover of one quotation found, and where it fell short."""
    pieces: int        # verbatim runs of >= COVER_MIN_PIECE characters
    share: float       # of the quotation, how much those runs cover
    head: int          # characters before the first run — an altered OPENING
    tail: int          # characters after the last run — an altered ENDING
    inside: int        # characters between runs — material cut from the MIDDLE


# --------------------------------------------------------------------------- #
# Diagnosing a MODEL quotation that did not verify
#
# A quotation either locates exactly, inside a respondent turn, or it is not
# evidence. Nothing below changes that, and nothing below is consulted by the
# verifier: an edit distance as an acceptance rule would admit a quotation with
# one word changed, and one word — a negation — can reverse what was said.
#
# What it does is say WHY a quotation failed, because "0.6% unverified" means
# something different when those are punctuation slips than when they are
# passages joined across turns. The classes, in the order they are tested:
#
#   characters only   every word matches one passage in order; what differs is
#                     punctuation or characters the word normaliser ignores
#   spliced, marked   real passages joined, with an ellipsis where the cut is
#   spliced, seamless real passages joined with nothing marking the join
#   word edits        one passage, a few words substituted, added or left out
#   heavy rewrite     at least half the words align with one passage, and the
#                     rest do not: a paraphrase built on real speech
#   no close passage  nothing in the interview comes near it
#
# Distance is counted in WORDS, over folded words (vc.norm), by semi-global
# alignment: the quotation against its best-matching window of a turn, the
# window's ends free (Sellers 1980). Words, not characters, because the question
# is how much of what was said changed; a character distance ranks a changed
# ending of one long word above a swapped short word.
# --------------------------------------------------------------------------- #

DIAG_CLASSES = ("characters only", "spliced, marked", "spliced, seamless",
                "word edits", "heavy rewrite", "no close passage")
# CSV column per class, e.g. "unverified_spliced_seamless"
DIAG_COLUMNS = {k: "unverified_" + re.sub(r"[^a-z]+", "_", k).strip("_") for k in DIAG_CLASSES}
DIAG_EDIT_SHARE = 0.15        # up to this share of the quote's words changed = word edits
DIAG_REWRITE_SIMILARITY = 0.5 # at least this share aligning = a rewrite, not invention
DIAG_SPLICE_GAP = 20          # transcript characters skipped beyond what the quote shows
DIAG_SPLICE_COVER = 0.8       # verbatim runs must cover this much of the quote to be a splice
DIAG_TOP_TURNS = 3            # turns aligned in full, chosen by shared vocabulary


def align_words(quote: List[str], text: List[str]) -> Tuple[int, int, int, int]:
    """Best alignment of `quote` against any window of `text`, in words.

    Returns (distance, substituted, added, omitted): words of the quote that
    differ from the transcript's, words the quote has that the window does not,
    and words of the window the quote leaves out.
    """
    n = len(text)
    prev = [(0, 0, 0, 0)] * (n + 1)              # a window may start anywhere
    for i in range(1, len(quote) + 1):
        cur = [(i, 0, i, 0)] + [None] * n
        qi = quote[i - 1]
        for j in range(1, n + 1):
            d = prev[j - 1]
            if qi == text[j - 1]:
                best = d
            else:
                best = (d[0] + 1, d[1] + 1, d[2], d[3])
            u = prev[j]
            if u[0] + 1 < best[0]:
                best = (u[0] + 1, u[1], u[2] + 1, u[3])
            l = cur[j - 1]
            if l[0] + 1 < best[0]:
                best = (l[0] + 1, l[1], l[2], l[3] + 1)
            cur[j] = best
        prev = cur
    return min(prev)                              # ... and end anywhere


@dataclass
class Piece:
    """One verbatim run of a quotation, and where it sits in the transcript."""
    q_start: int
    q_end: int
    turn: int
    start: Optional[int]
    end: Optional[int]


def verbatim_pieces(quote: str, turns: List[vc.Turn]) -> List[Piece]:
    """The quotation covered left to right by its longest verbatim runs, located."""
    pieces: List[Piece] = []
    pos = 0
    while pos < len(quote) and len(pieces) < COVER_MAX_PIECES:
        rest = quote[pos:]
        if not rest.strip():
            break
        n = _longest_prefix(rest, turns)
        if n >= COVER_MIN_PIECE:
            hit = vc.locate_quote(rest[:n], turns)
            lead = len(rest) - len(rest.lstrip())
            if hit is not None:
                pieces.append(Piece(pos + lead, pos + n, hit.turn, hit.start, hit.end))
            pos += n
            continue
        head = rest.lstrip()
        cut = head.find(" ")
        if cut == -1:
            break
        pos = len(quote) - len(head) + cut + 1
    return pieces


def _splice(pieces: List[Piece]) -> Optional[str]:
    """'across turns' or 'within a turn' if consecutive pieces were joined from
    places that are not next to each other in the transcript; else None."""
    for a, b in zip(pieces, pieces[1:]):
        if a.turn != b.turn:
            return "across turns"
        if None in (a.end, b.start):
            continue
        t_gap, q_gap = b.start - a.end, b.q_start - a.q_end
        if t_gap < 0 or t_gap - q_gap >= DIAG_SPLICE_GAP:
            return "within a turn"
    return None


def diagnose_quote(quote: str, turns: List[vc.Turn]) -> dict:
    """Why a quotation that did not verify failed. A diagnosis, never evidence."""
    words = vc.norm(quote)
    searchable = [t for t in turns if t.role in ("respondent", "unknown")]
    out = {"diagnosis": "no close passage", "quote_words": len(words),
           "word_distance": None, "substituted": 0, "added": 0, "omitted": 0,
           "pieces": 0, "splice": None, "best_turn": None, "where": None,
           "ellipsis": "..." in quote or "\u2026" in quote}
    if not words or not searchable:
        return out

    vocab = set(words)
    ranked = sorted(searchable, key=lambda t: -len(vocab & set(vc.norm(t.text))))
    best, best_turn = None, None
    for t in ranked[:DIAG_TOP_TURNS]:
        a = align_words(words, vc.norm(t.text))
        if best is None or a < best:
            best, best_turn = a, t.number
    dist, sub, add, omit = best
    out.update(word_distance=dist, substituted=sub, added=add, omitted=omit,
               best_turn=best_turn)

    pieces = verbatim_pieces(quote, turns)
    covered = sum(p.q_end - p.q_start for p in pieces) / max(1, len(quote.strip()))
    splice = _splice(pieces) if len(pieces) >= 2 and covered >= DIAG_SPLICE_COVER else None
    out.update(pieces=len(pieces), splice=splice)

    n = len(words)
    if dist == 0:
        out["diagnosis"] = "characters only"
        # Where: stripping quotation marks, ellipses and dashes from the two ends
        # either makes it locate (the model framed a real passage) or it does not
        # (the difference is inside — a changed mark between words).
        edge = quote.strip(LEAD_MARKERS)
        out["splice"] = None
        out["where"] = ("at the edges" if edge and vc.locate_quote(edge, turns) is not None
                        else "inside")
    elif splice:
        out["diagnosis"] = "spliced, marked" if out["ellipsis"] else "spliced, seamless"
    elif dist < n and dist <= max(1, math.ceil(DIAG_EDIT_SHARE * n)):
        # dist < n: the allowance of one word is for a quotation with other words
        # beside it. A one-word 'quotation' whose word is not in the interview has
        # no passage to be an edit OF; it falls through to 'no close passage'.
        out["diagnosis"] = "word edits"
    elif 1 - dist / n >= DIAG_REWRITE_SIMILARITY:
        out["diagnosis"] = "heavy rewrite"
    return out


def cover_pieces(quote: str, turns: List[vc.Turn]) -> Cover:
    """Cover a quotation with as few verbatim runs of its own interview as possible.

    Returns (pieces, share of the quotation covered).

    Human coders quote the way qualitative researchers have always quoted: they
    drop a filler, cut an interviewer's backchannel out of the middle, and join
    what the respondent said either side of it. The result is not verbatim as a
    string and never can be, and it is not fabrication either — every piece of it
    is real speech from that interview, in order.

    Counting the pieces separates the two. Two or three long runs covering nearly
    all of it is an edited quotation; a dozen short ones covering half of it is a
    paraphrase that happens to reuse the interview's vocabulary. This measures the
    HUMAN reference, to decide what it can be compared against. It never runs on a
    model's quotation and never makes one admissible: a model that spliced two
    passages together is doing the one thing the prompt forbids it to do.
    """
    pos, pieces, covered = 0, 0, 0
    first_start, last_end = None, 0
    while pos < len(quote) and pieces < COVER_MAX_PIECES:
        rest = quote[pos:]
        if not rest.strip():
            break
        n = _longest_prefix(rest, turns)
        if n >= COVER_MIN_PIECE:
            pieces += 1
            if first_start is None:
                first_start = pos + len(rest) - len(rest.lstrip())
            covered += len(rest[:n].strip())
            pos += n
            last_end = pos
            continue
        head = rest.lstrip()
        cut = head.find(" ")
        if cut == -1:
            break
        pos = len(quote) - len(head) + cut + 1
    if first_start is None:
        return Cover(0, 0.0, len(quote), 0, 0)
    return Cover(pieces, covered / len(quote) if quote else 0.0,
                 first_start, len(quote.rstrip()) - last_end,
                 max(0, last_end - first_start - covered))


# --------------------------------------------------------------------------- #
# The human coding
# --------------------------------------------------------------------------- #

@dataclass
class RefSegment:
    ref_id: str            # the id as the reference file writes it, e.g. "F2_01"
    code: str              # the human's theme code, in the human's own frame
    label: str
    quote: str
    hit: Optional[vc.QuoteHit] = None
    # Optional. A grouping of the human's codes coarse enough to report on — a
    # root category of a code tree. Declared in reference.columns as "category".
    category: str = ""
    # Set only when `hit` is None: the segment is one contiguous stretch of the
    # transcript that runs across turns, cut exactly at the turn boundaries, one
    # part per turn it touches. See split_across_turns.
    parts: List[vc.QuoteHit] = field(default_factory=list)
    # True when the quotation located only once the coder's quotation marks,
    # ellipses or dashes at its ends were taken off. See locate_reference_quote.
    marks_removed: bool = False
    # True when `parts` are the verbatim runs of a quotation the coder edited,
    # not the turns of one that runs across them. See anchor_pieces.
    pieced: bool = False


def load_reference(ref, path: Optional[Path]) -> List[RefSegment]:
    """Read the human coding into segments. Nothing here knows what the columns
    are called — the study config says."""
    p = path or ref.path
    if not p.exists():
        sys.exit(f"reference file not found: {p}")
    col = ref.columns
    segs: List[RefSegment] = []
    with open(p, newline="", encoding=ref.encoding) as fh:
        rd = csv.DictReader(fh)
        missing = [v for k, v in col.items() if v and v not in (rd.fieldnames or [])]
        if missing:
            sys.exit(f"{p}: reference.columns names {missing}, which the file does not "
                     f"have. It has: {', '.join(rd.fieldnames or [])}")
        for row in rd:
            q = (row.get(col.get("quote", "")) or "").strip()
            segs.append(RefSegment(
                ref_id=(row.get(col["interview_id"]) or "").strip(),
                code=(row.get(col.get("code", "")) or "").strip(),
                label=(row.get(col.get("label", "")) or "").strip(),
                quote=q,
                category=(row.get(col.get("category", "")) or "").strip()))
    return segs


# --------------------------------------------------------------------------- #
# A human segment that runs across turns
#
# A coder working in a QDA tool selects text, not turns, and a selection that
# starts in the interviewer's question and runs on into the answer is ordinary
# practice. The verifier looks for a quotation inside ONE turn, so such a segment
# locates nowhere, and would fall out of every agreement figure without being
# counted. It is not a paraphrase and not a transcription error: every
# character of it is transcript, in order, with only a turn boundary inside.
#
# So it is looked for in the interview written out whole — every turn's text in
# order, one line each — by the same recover_span the verifier uses, under the
# same normalisation. Found there, the span is cut at the turn boundaries into
# exact per-turn parts with exact offsets: nothing is estimated, and a part is a
# substring of its turn by construction. The interview is written three ways,
# because a coder's selection may or may not carry the speaker labels between the
# turns: bare text; "Speaker: text"; and the numbered "[001] Speaker: text" that
# prepare writes. A label is never speech, so the parts are only ever the
# turns' own text.
#
# Refused, and left counted as unlocated, whenever that cannot be done exactly:
# a selection with anything else between two turns (an elision, a skipped
# backchannel, an edit), and one that occurs twice in the interview, where which
# occurrence the coder meant is not knowable. Nothing here makes a MODEL's
# quotation admissible: a model is told to quote inside one respondent turn.
# --------------------------------------------------------------------------- #

RENDER_STYLES = ("bare", "labelled", "numbered")


def _rendering(turns: List[vc.Turn], style: str):
    """The interview as one text, and where each turn's own text sits in it."""
    width = max(3, len(str(max((t.number for t in turns), default=0))))
    pieces: List[str] = []
    regions: List[Tuple[vc.Turn, int, int]] = []
    pos = 0
    for t in turns:
        head = ("" if style == "bare" else f"{t.speaker}: " if style == "labelled"
                else f"[{t.number:0{width}d}] {t.speaker}: ")
        pieces += [head, t.text, "\n"]
        regions.append((t, pos + len(head), pos + len(head) + len(t.text)))
        pos += len(head) + len(t.text) + 1
    text = "".join(pieces)
    norm, idx = vc.norm_map(text)
    return text, norm, idx, regions


def split_across_turns(quote: str, turns: List[vc.Turn],
                       cache: Optional[dict] = None) -> List[vc.QuoteHit]:
    """The exact per-turn parts of a quotation that runs across turns, or [].

    Every part is returned, whatever its role; the comparison keeps only the
    respondent parts. `cache` holds the renderings of one interview between
    calls, so a reference with many segments in one interview normalises its
    text once per style rather than once per segment.
    """
    if not quote or not turns:
        return []
    cache = {} if cache is None else cache
    for style in RENDER_STYLES:
        if style not in cache:
            cache[style] = _rendering(turns, style)
        text, norm, idx, regions = cache[style]
        span = vc.recover_span(quote, text, norm, idx)
        if span is None:
            continue
        a, b = span
        # A second occurrence starting after this one. The normalised text and
        # its index map are sliced together, so the offsets recover_span hands
        # back still point into `text`.
        k = bisect.bisect_left(idx, a)
        if vc.recover_span(quote, text, norm[k + 1:], idx[k + 1:]) is not None:
            return []
        parts = []
        for t, lo, hi in regions:
            x, y = max(a, lo), min(b, hi)
            if y <= x:
                continue
            piece = t.text[x - lo:y - lo]
            # The edge of a selection can take in a lone mark of the next turn;
            # that is no one's speech, and a part made of it would only add a
            # one-character 'segment' to the counts.
            if any(ch.isalnum() for ch in piece):
                parts.append(vc.QuoteHit(piece, t.number, t.speaker, t.role,
                                         start=x - lo, end=y - lo))
        return parts
    return []


# --------------------------------------------------------------------------- #
# A human quotation the coder edited
#
# A coder who types quotations into a spreadsheet edits them the way qualitative
# researchers always have: a filler dropped, a false start tidied, an
# interviewer's 'mhm' cut out of the middle and the two halves joined with an
# ellipsis, a word of their own at the opening. The result is not verbatim as
# one string and never will be. It locates nowhere — not as written, not without
# its edge marks, not across turns — and would fall out of every agreement
# figure as a gap in the reference. On a reference typed that way that is
# nearly half of it (AI-ImpactSK: 272 of 629 segments), and the text under those
# segments would be counted as text the coder had left unmarked.
#
# What such a quotation still says, exactly, is WHERE the coder was reading: its
# verbatim runs are transcript, character for character, in order. So it is
# anchored at those runs and at nothing else:
#
#   runs      verbatim_pieces — the quotation covered left to right by its
#             longest verbatim runs, each at least COVER_MIN_PIECE characters
#   enough    the runs placed must cover ANCHOR_MIN_COVER of the quotation, its
#             edge marks aside. Below that it is a paraphrase that reuses the
#             interview's words, and it stays unlocated
#   in order  as the transcript has them, each within ANCHOR_TURN_REACH turns of
#             the one before: an interviewer's turn may have been cut out between
#             two runs, an hour of interview may not. A run that cannot be placed
#             that way is left out and counts for nothing
#   unique    where the longest run occurs more than once, the placement covering
#             most of the quotation wins, then the most compact. A tie is
#             refused: which passage the coder meant is not knowable
#
# Two runs with no more transcript between them than the quotation itself has
# there, give or take DIAG_SPLICE_GAP characters — a dropped filler, a reworded
# word — are one passage, and are joined into one part. A real cut stays a cut:
# what the coder left out is not marked.
#
# The segment is still ONE segment, compared through its respondent parts, and
# every segment anchored this way is counted and printed. --exact-reference
# turns it off. The two thresholds are the ones a MODEL's unverified quotation
# was already diagnosed with — a splice is runs covering DIAG_SPLICE_COVER of
# it, joined across DIAG_SPLICE_GAP — so neither was chosen on a reference.
#
# None of this makes a model's quotation admissible. A model is told to quote
# one passage exactly, and a splice from a model is the failure this pipeline
# exists to catch. The reference is not evidence: it is where a person looked.
# --------------------------------------------------------------------------- #

ANCHOR_MIN_COVER = DIAG_SPLICE_COVER
ANCHOR_TURN_REACH = 2


def _occurrences(text: str, turns: List[vc.Turn]) -> List[Tuple[int, int, int]]:
    """Every place `text` occurs, as (position of the turn in `turns`, start,
    end), in transcript order. Respondent speech is preferred the way
    locate_quote prefers it: interviewer turns are used only for a run no other
    turn has."""
    found: Dict[bool, List[Tuple[int, int, int]]] = {True: [], False: []}
    for i, t in enumerate(turns):
        k = 0
        while True:
            span = vc.recover_span(text, t.text, t.norm[k:], t.idx_map[k:])
            if span is None:
                break
            found[t.role != "researcher"].append((i, span[0], span[1]))
            # Past every normalised character that maps to this start, so the
            # next search cannot hand the same occurrence back.
            k = bisect.bisect_right(t.idx_map, span[0])
    return found[True] or found[False]


def anchor_pieces(quote: str, turns: List[vc.Turn]) -> List[vc.QuoteHit]:
    """The parts of an EDITED human quotation — its verbatim runs, placed in
    order in the transcript — or [] when it cannot be anchored. See above."""
    body = (quote or "").strip(LEAD_MARKERS)
    if not turns or len(body) < COVER_MIN_PIECE:
        return []
    runs = verbatim_pieces(body, turns)
    size = [r.q_end - r.q_start for r in runs]
    need = ANCHOR_MIN_COVER * len(body)
    if sum(size) < need:
        return []
    places = [_occurrences(body[r.q_start:r.q_end], turns) for r in runs]
    lead = max(range(len(runs)), key=lambda k: (size[k], -k))
    # Where each turn begins if the interview is laid end to end: only to say
    # which of two placements is the more compact.
    begins, pos = [], 0
    for t in turns:
        begins.append(pos)
        pos += len(t.text) + 1

    best, best_key, tie = None, None, False
    for anchor in places[lead]:
        chain = {lead: anchor}
        prev = anchor
        for k in range(lead + 1, len(runs)):
            nxt = next((o for o in places[k]
                        if (o[0], o[1]) >= (prev[0], prev[2])
                        and o[0] - prev[0] <= ANCHOR_TURN_REACH), None)
            if nxt is not None:
                chain[k] = prev = nxt
        nxt = anchor
        for k in range(lead - 1, -1, -1):
            prv = next((o for o in reversed(places[k])
                        if (o[0], o[2]) <= (nxt[0], nxt[1])
                        and nxt[0] - o[0] <= ANCHOR_TURN_REACH), None)
            if prv is not None:
                chain[k] = nxt = prv
        first, last = chain[min(chain)], chain[max(chain)]
        key = (sum(size[k] for k in chain),
               -(begins[last[0]] + last[2] - begins[first[0]] - first[1]))
        if best_key is None or key > best_key:
            best, best_key, tie = chain, key, False
        elif key == best_key and chain != best:
            tie = True
    if best is None or tie or best_key[0] < need:
        return []

    parts: List[List[int]] = []        # [turn position, start, end, end in the quotation]
    for k in sorted(best):
        i, a, b = best[k]
        last = parts[-1] if parts else None
        if (last is not None and last[0] == i and a >= last[2]
                and (a - last[2]) - (runs[k].q_start - last[3]) < DIAG_SPLICE_GAP):
            last[2], last[3] = b, runs[k].q_end
        else:
            parts.append([i, a, b, runs[k].q_end])
    return [vc.QuoteHit(turns[i].text[a:b], turns[i].number, turns[i].speaker,
                        turns[i].role, start=a, end=b) for i, a, b, _ in parts]


def locate_reference(quote: str, turns: List[vc.Turn], cache: Optional[dict] = None,
                     pieces: bool = True
                     ) -> Tuple[Optional[vc.QuoteHit], List[vc.QuoteHit], bool, bool]:
    """One human quotation, located every way the reference is allowed:
    (hit, parts, marks_removed, pieced).

    As written; without the coder's marks at its ends; across turns, cut at
    their boundaries; and last, unless `pieces` is False, as an edited quotation
    anchored at its verbatim runs. `hit` is set only by the first two, `parts`
    only by the others.
    """
    hit, marks = locate_reference_quote(quote, turns)
    parts: List[vc.QuoteHit] = []
    pieced = False
    if hit is None and turns and quote:
        parts = split_across_turns(quote, turns, cache)
        body = reference_body(quote) if not parts else None
        if body:
            parts = split_across_turns(body, turns, cache)
            marks = bool(parts)
        if not parts and pieces:
            parts = anchor_pieces(quote, turns)
            pieced = bool(parts)
    return hit, parts, marks, pieced


def locate_segments(group: List[RefSegment], turns: List[vc.Turn],
                    pieces: bool = True) -> None:
    """Locate one interview's human quotations with the verifier the models are
    held to — the reference gets no free pass — cut the ones that run across
    turns into their exact parts, and anchor the edited ones at their verbatim
    runs (unless `pieces` is False). Sets `hit` or `parts` on each segment."""
    cache: dict = {}
    for s in group:
        s.hit, s.parts, s.marks_removed, s.pieced = locate_reference(
            s.quote, turns, cache, pieces)


def segment_overlap(seg: RefSegment, parts: List[vc.QuoteHit], h: vc.QuoteHit) -> float:
    """How far one human segment and one model quotation are the same evidence:
    the share of the shorter the two have in common.

    A segment with one span, or split across turns, is tested part by part. An edited quotation is tested whole: its runs can be a dozen
    characters each, and a model quotation that takes in one of them has not
    quoted 'the shorter span' of anything. So the characters in common are
    summed over its parts and set against the shorter of the two in full.
    """
    if not seg.pieced:
        return max(overlap_ratio(p, h) for p in parts)
    n = sum(p.overlaps(h) for p in parts)
    if not n:
        return 0.0
    return n / (min(sum(len(p) for p in parts), len(h)) or 1)


def _id_key(s: str) -> str:
    """An interview id with its separators normalised away.

    A corpus and its human coding are made by different people in different
    tools, and they never agree on the punctuation: the same interview is
    'F2.01' in the coding spreadsheet and 'F2_01_clean' in the filename. Folding
    every run of non-alphanumerics to one '_' makes the two joinable without
    making 'F2_1' and 'F2_15' joinable, which is the join that must not happen.

    "Alphanumeric" means str.isalnum(), NOT [0-9a-z]. A character class would
    delete every non-ASCII letter, so 'Ф2_01' and 'Ц2_01' would both reduce to
    '2_01' and one interview's human coding would be attached to another's
    findings — a wrong answer that looks exactly like a result.
    """
    out, gap = [], False
    for ch in s.strip().casefold():
        if ch.isalnum():
            if gap and out:
                out.append("_")
            out.append(ch)
            gap = False
        else:
            gap = True
    return "".join(out)


def map_ids(ref_ids, coded_ids) -> Dict[str, str]:
    """Tie 'F2.01' in the reference to 'F2_01_clean' in the coding.

    Anchored at a token boundary in both directions, and never one-to-many:
    'F2_1' is a prefix of 'F2_15', and a loose test would hand one interview's
    human coding to another interview's model output — which is not a smaller
    error than no comparison at all, it is a wrong one that looks like a result.
    """
    keyed = [(c, _id_key(c)) for c in coded_ids]
    out: Dict[str, str] = {}
    for r in sorted(set(ref_ids)):
        rk = _id_key(r)
        if not rk:
            continue
        exact = [c for c, ck in keyed if ck == rk]
        cands = exact or [
            c for c, ck in keyed
            if (ck.startswith(rk) and ck[len(rk):][:1] == "_")
            or (rk.startswith(ck) and rk[len(ck):][:1] == "_")]
        if len(cands) == 1:
            out[r] = cands[0]
        elif cands:
            print(f"  ! reference id {r!r} matches {len(cands)} codings "
                  f"({', '.join(cands[:4])}). Refusing to guess.", file=sys.stderr)
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def overlap_ratio(a: vc.QuoteHit, b: vc.QuoteHit) -> float:
    n = a.overlaps(b)
    if not n:
        return 0.0
    shorter = min(len(a), len(b)) or 1
    return n / shorter


# --------------------------------------------------------------------------- #
# Span coverage
#
# Recall and precision above ask a yes/no question per segment at a threshold,
# and the threshold is measured against the SHORTER span. A 60-character model
# quotation lying inside a 900-character human segment overlaps it 100%, so it
# counts as a match while covering a fifteenth of what the coder marked. That is
# the right test of "did the model point at the same passage", and the wrong one
# of "did the model take in what the coder took in". Coverage answers the second,
# in characters, with no threshold at all.
#
# Everything is a UNION. A coder applying three codes to one passage marks that
# text once, not three times, and a model quoting overlapping passages under two
# questions has quoted those characters once. Summing spans instead would let
# either side inflate the other's score by repeating itself.
# --------------------------------------------------------------------------- #

COVERAGE_BUCKETS = ("0", "1-24", "25-49", "50-74", "75-99", "100")


def _merge(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Half-open spans merged into a sorted, disjoint list. The same union the
    density measure in core takes, so the two can never disagree about
    how much text a set of quotations covers."""
    return vc.merge_spans(spans)


def _chars(spans: List[Tuple[int, int]]) -> int:
    return sum(b - a for a, b in spans)


def _common(xs: List[Tuple[int, int]], ys: List[Tuple[int, int]]) -> int:
    """Characters shared by two merged span lists."""
    i = j = n = 0
    while i < len(xs) and j < len(ys):
        lo, hi = max(xs[i][0], ys[j][0]), min(xs[i][1], ys[j][1])
        if hi > lo:
            n += hi - lo
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return n


def _coverage_bucket(share: float) -> str:
    if share <= 0:
        return "0"
    if share >= 1:
        return "100"
    pct = 100 * share
    return "1-24" if pct < 25 else "25-49" if pct < 50 else "50-74" if pct < 75 else "75-99"


def _by_turn(hits) -> Dict[int, List[Tuple[int, int]]]:
    out: Dict[int, List[Tuple[int, int]]] = {}
    for h in hits:
        out.setdefault(h.turn, []).append((h.start, h.end))
    return {t: _merge(v) for t, v in out.items()}


def span_coverage(human_hits: List[vc.QuoteHit],
                  model_hits: List[vc.QuoteHit]) -> dict:
    """How much of the human-marked text a model quoted, and the reverse.

    One interview's worth of located spans. Offsets are per turn, so text is only
    ever compared within a turn. A hit without offsets cannot be measured and is
    counted aside rather than guessed at.
    """
    usable_h = [h for h in human_hits if h.start is not None and h.end is not None]
    usable_m = [h for h in model_hits if h.start is not None and h.end is not None]
    hum, mod = _by_turn(usable_h), _by_turn(usable_m)

    hum_chars = sum(_chars(v) for v in hum.values())
    mod_chars = sum(_chars(v) for v in mod.values())
    shared = sum(_common(v, mod.get(t, [])) for t, v in hum.items())

    buckets = {b: 0 for b in COVERAGE_BUCKETS}
    shares: List[float] = []
    for h in usable_h:
        own = h.end - h.start
        if own <= 0:
            continue
        share = _common([(h.start, h.end)], mod.get(h.turn, [])) / own
        shares.append(share)
        buckets[_coverage_bucket(share)] += 1

    return {"human_chars": hum_chars, "model_chars": mod_chars, "shared_chars": shared,
            "segment_shares": shares, "buckets": buckets,
            "human_lengths": [h.end - h.start for h in usable_h],
            "model_lengths": [h.end - h.start for h in usable_m],
            "unmeasured": (len(human_hits) - len(usable_h)) + (len(model_hits) - len(usable_m))}


def _median(xs: List[int]) -> Optional[float]:
    if not xs:
        return None
    ys = sorted(xs)
    m = len(ys) // 2
    return float(ys[m]) if len(ys) % 2 else (ys[m - 1] + ys[m]) / 2


# --------------------------------------------------------------------------- #
# Chance-corrected agreement: Krippendorff's alpha over characters
#
# Coverage is not chance-corrected. A model that quoted every word the respondent
# said would cover 100% of the human-marked text, and so would a coder who marked
# everything. Alpha corrects for that: it compares the disagreement observed with
# the disagreement expected if the same amounts of marking were scattered at
# random over the same text.
#
# WHAT IS COMPUTED HERE. Every character of RESPONDENT speech is a unit; each
# coder gives it 1 (inside some segment they marked) or 0. The coefficient is
# Krippendorff's alpha, nominal, two coders, no missing values, over those units.
# Interviewer turns are not in the continuum: nobody can mark them, so including
# them would add guaranteed agreement and inflate alpha for free.
#
# WHAT IS NOT. This is not the 2016 unitizing coefficient |uα (Krippendorff,
# Mathet, Bouvry & Widlöcher, Quality & Quantity 50), whose expected disagreement
# is computed from the lengths of units and gaps rather than from characters as
# independent units. The two can differ. The reference software's manual states
# that for units of length 1 with no missing data its unitizing coefficients
# equal plain alpha, which is the sense in which this is its character-level
# analogue — not a substitute. For a citable |uα, write the spans with
# --ualpha-csv and run them through that software (Mathet's uAlpha.jar).
# --------------------------------------------------------------------------- #

def nominal_alpha(pairs: Dict[Tuple[str, str], int]) -> Optional[float]:
    """Krippendorff's alpha, nominal, two coders, no missing values.

    `pairs` counts units by the (coder A, coder B) values they received. Built as a
    coincidence matrix, so it is the textbook computation rather than a shortcut.
    None when there is no variation at all, where alpha is undefined.
    """
    o: Dict[Tuple[str, str], float] = {}
    for (a, b), n in pairs.items():
        o[(a, b)] = o.get((a, b), 0) + n
        o[(b, a)] = o.get((b, a), 0) + n
    values = sorted({v for k in o for v in k})
    n_v = {v: sum(o.get((v, w), 0) for w in values) for v in values}
    n = sum(n_v.values())
    if n < 2:
        return None
    d_o = sum(c for (a, b), c in o.items() if a != b) / n
    d_e = sum(n_v[a] * n_v[b] for a in values for b in values if a != b) / (n * (n - 1))
    if d_e == 0:
        return None
    return 1 - d_o / d_e


def char_alpha(continuum: int, human: int, model: int, shared: float) -> Optional[float]:
    """nominal_alpha over a continuum of `continuum` characters, of which `human`
    are marked by the coder, `model` by the model, and `shared` by both.

    `shared` may be fractional. The scorecard asks what alpha WOULD be at the
    overlap independence predicts, human * model / continuum, which is rarely a
    whole number of characters. With the two amounts fixed, alpha is linear in
    the shared count, so alpha at the expected overlap is exactly the expected
    alpha, not an approximation of it.
    """
    both = shared
    only_h, only_m = human - shared, model - shared
    neither = continuum - human - model + shared
    # A fractional count carries rounding error of its own; a cell that is
    # negative by less than that is an empty cell, not an inconsistency.
    if min(both, only_h, only_m, neither) < -1e-9:
        raise ValueError("inconsistent character counts for alpha")
    return nominal_alpha({("1", "1"): max(0, both), ("1", "0"): max(0, only_h),
                          ("0", "1"): max(0, only_m), ("0", "0"): max(0, neither)})


def _round(x: Optional[float], nd: int) -> Optional[float]:
    return None if x is None else round(x, nd)


def _category_alpha(continuum: int, acc: Dict[str, int], codes: List[str]) -> dict:
    """One category's agreement figures from its pooled character counts."""
    h, m, sh = acc["h"], acc["m"], acc["s"]
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {
        "codes": list(codes),
        "human_chars": h, "model_chars": m, "shared_chars": sh,
        "human_pct_of_speech": pct(h, continuum),
        "model_pct_of_speech": pct(m, continuum),
        "coverage_pct": pct(sh, h),
        "precision_pct": pct(sh, m),
        # A category mapped to no code has nothing on the model side to agree with.
        # That is a statement about the guide, and alpha for it would only restate
        # the category's size, so it is not computed.
        "alpha": _round(char_alpha(continuum, h, m, sh), 3) if codes and continuum else None,
    }


def respondent_offsets(turns: List[vc.Turn]) -> Tuple[Dict[int, int], int]:
    """Each respondent turn's start within a continuum of respondent speech only,
    and that continuum's length."""
    starts, pos = {}, 0
    for t in turns:
        if t.role == "respondent":
            starts[t.number] = pos
            pos += len(t.text)
    return starts, pos


# --------------------------------------------------------------------------- #
# The scorecard: how much, where, how cut, and what about
#
# Recall, precision and text coverage all rise with the AMOUNT of text a side
# marks, whatever it marks. On the Bologna benchmark the human coder marked 87.7%
# of the respondent's speech and Gemini 58.6%. Measured on merged human units,
# Gemini's recall was 75.3%, and the same spans placed at random scored 74.8%
# (95% of random placements between 72.1% and 77.7%). The figure that read as
# agreement was the amount. Alpha does correct for chance, but it mixes the two
# as well: when the amounts differ its chance value is not 0 (-0.11 at those
# shares) and its ceiling is not 1 (0.258 — no placement of 58.6% of the text
# can agree better with a coder who marked 87.7% of it).
#
# So the scorecard reports four things separately, per interview and pooled:
#
#   how much   each side's share of the respondent's speech, and the difference
#   where      given those amounts, whether the model marks what the human
#              marked: Yule's Q, specificity, and alpha beside its own chance
#              value and ceiling at the amounts observed
#   how cut    how many separate passages per 1,000 characters, how long, how
#              often a code is returned to, how much text carries two codes
#   content    whether the model's code for a passage tracks the human's label
#              for it: adjusted mutual information, against a permutation null
#
# Everything is over the same continuum alpha uses: respondent speech only, each
# side's marking a union per turn.
# --------------------------------------------------------------------------- #

# A segment counts for the content measure when model quotations cover at least
# this share of its characters. Below it, the model's label describes some other
# passage that happens to touch this one.
CONTENT_MIN_COVER = 0.5
AMI_PERMUTATIONS = 200
BOOTSTRAP_RESAMPLES = 1000

# The per-interview scorecard, in the order --per-interview writes it. The header
# of that file is this list; append to it, never reorder it.
SCORECARD_FIELDS = [
    "interview_id",
    # the reference in this interview
    "human_segments", "human_segments_split_across_turns",
    "human_segments_interviewer_turn", "human_segments_unlocated",
    # how much
    "respondent_chars", "human_chars", "model_chars", "shared_chars",
    "human_only_chars", "model_only_chars", "neither_chars",
    "human_share", "model_share", "density_error",
    # where
    "odds_ratio", "log_or", "q", "specificity",
    "alpha", "alpha_null", "alpha_max", "alpha_norm",
    # how cut
    "human_units", "model_passages", "human_units_per_1k", "model_passages_per_1k",
    "median_human_segment_chars", "median_model_quote_chars",
    "human_items", "human_recurrence_share", "model_items", "model_recurrence_share",
    "human_multi_coded_share", "model_multi_coded_share",
    # where, again: specificity less its value at random placement
    "specificity_above_chance",
    # the reference, again: edited quotations anchored at their verbatim runs
    "human_segments_edited",
]

# The derived figures, which are averaged over interviews. Counts are not.
_FIGURES = ["human_share", "model_share", "density_error",
            "odds_ratio", "log_or", "q", "specificity",
            "alpha", "alpha_null", "alpha_max", "alpha_norm",
            "human_units_per_1k", "model_passages_per_1k",
            "median_human_segment_chars", "median_model_quote_chars",
            "human_recurrence_share", "model_recurrence_share",
            "human_multi_coded_share", "model_multi_coded_share",
            "specificity_above_chance"]


def where_figures(n: int, h: int, m: int, s: float) -> dict:
    """Placement, given the amounts: n respondent characters, h marked by the
    human, m by the model, s by both.

    The 2x2 table over characters is a = both, b = human only, c = model only,
    d = neither. The odds ratio adds 0.5 to every cell, so one empty cell does
    not make it infinite. Q, the odds ratio and specificity are None when a
    margin is empty — a side that marked nothing, or everything, has placed
    nothing, and there is no placement to score.

    alpha_norm puts the observed alpha between its chance value at these amounts
    (alpha_null, the overlap independence gives) and its ceiling (alpha_max, the
    most overlap the amounts allow). Alpha is linear in the overlap, so it is
    also where the observed overlap sits between those two overlaps.

    specificity_above_chance is specificity less what the model's amount placed
    at random would score: 1 - m/n, the share of ANY text it leaves unmarked.
    0 is random placement at these amounts. It is (s - hm/n) / (n - h), the
    overlap beyond chance over the text the human left unmarked — and alpha_norm
    is that same excess over the most the amounts allow, min(h, m) - hm/n. So
    specificity_above_chance = alpha_norm * (min(h, m) - hm/n) / (n - h), which
    is alpha_norm * m/n whenever the model marks less than the human. Neither is
    free of the amounts: at a fixed alpha_norm the first grows with m, and while
    m < h alpha_norm is the chance-corrected share of the model's text inside the
    human's — its purity — which any addition less pure than what was already
    marked lowers, however far above chance. Q is the figure that is not moved
    by the amounts: the odds ratio is unchanged by scaling either side's marking.
    """
    a, b, c, d = s, h - s, m - s, n - h - m + s
    out = {"odds_ratio": None, "log_or": None, "q": None, "specificity": None,
           "specificity_above_chance": None,
           "alpha": None, "alpha_null": None, "alpha_max": None, "alpha_norm": None}
    if n <= 0:
        return out
    if 0 < h < n and 0 < m < n:
        odds = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
        out.update(odds_ratio=odds, log_or=math.log(odds),
                   q=(odds - 1) / (odds + 1), specificity=d / (n - h),
                   specificity_above_chance=d / (n - h) - (n - m) / n)
    alpha = char_alpha(n, h, m, s)
    null = char_alpha(n, h, m, h * m / n)
    top = char_alpha(n, h, m, min(h, m))
    out.update(alpha=alpha, alpha_null=null, alpha_max=top)
    if None not in (alpha, null, top) and top - null > 1e-12:
        out["alpha_norm"] = (alpha - null) / (top - null)
    return out


def _multi_coded(spans: List[Tuple[str, int, int, int]]) -> Tuple[int, int]:
    """(characters under two or more DISTINCT codes, characters under any code),
    from (code, turn, start, end). One code applied twice to a passage is one
    code: each code's own spans are merged before they are counted."""
    by_turn: Dict[int, Dict[str, List[Tuple[int, int]]]] = {}
    for code, turn, a, b in spans:
        if code:
            by_turn.setdefault(turn, {}).setdefault(code, []).append((a, b))
    multi = covered = 0
    for codes in by_turn.values():
        # Ends sort before starts at one position: half-open spans that only
        # touch share no character.
        events = sorted((x, step) for sp in codes.values() for a, b in vc.merge_spans(sp)
                        for x, step in ((a, 1), (b, -1)))
        depth, prev = 0, None
        for x, step in events:
            if depth and prev is not None:
                covered += x - prev
                if depth >= 2:
                    multi += x - prev
            depth += step
            prev = x
    return multi, covered


def _recurrence(items: List[Tuple[Tuple[int, int], str]]) -> Tuple[int, int]:
    """(items whose code an EARLIER item already used, items with a code), walking
    the items in transcript order. An item with no code is not an item here.

    The share this gives does not in fact depend on the order: each code's first
    use is its only use that is not a return, so it is 1 - distinct codes / items.
    Walking in order keeps the definition the one the report states, and makes
    it the same computation if a per-item flag is ever wanted.
    """
    seen, again, n = set(), 0, 0
    for _, code in sorted(items, key=lambda it: it[0]):
        if not code:
            continue
        n += 1
        again += code in seen
        seen.add(code)
    return again, n


def interview_counts(turns: List[vc.Turn],
                     human: List[Tuple["RefSegment", List[vc.QuoteHit]]],
                     model_hits: List[Tuple[dict, vc.QuoteHit]]) -> dict:
    """The raw counts one interview contributes to the scorecard.

    `human` is each comparable segment with its respondent parts, `model_hits`
    each model finding located in a respondent turn. Counts, not ratios, so that
    pooling is a sum and every pooled ratio is computed once from the sums.
    """
    starts, n = respondent_offsets(turns)
    usable = lambda p: p.start is not None and p.end is not None and p.turn in starts
    h_parts = [(seg, p) for seg, parts in human for p in parts if usable(p)]
    m_hits = [(f, h) for f, h in model_hits if usable(h)]
    hu = _by_turn([p for _, p in h_parts])
    mo = _by_turn([h for _, h in m_hits])
    h_lengths = [sum(p.end - p.start for p in parts if usable(p)) for _, parts in human]
    h_multi, h_coded = _multi_coded([(seg.code, p.turn, p.start, p.end) for seg, p in h_parts])
    m_multi, m_coded = _multi_coded([(str(f.get("subq", "")), h.turn, h.start, h.end)
                                     for f, h in m_hits])
    # A segment split across turns is one item, placed where it begins.
    h_again, h_items = _recurrence(
        [(min((p.turn, p.start) for p in parts if usable(p)), seg.code)
         for seg, parts in human if any(usable(p) for p in parts)])
    m_again, m_items = _recurrence([((h.turn, h.start), str(f.get("subq", "")))
                                    for f, h in m_hits])
    return {
        "respondent_chars": n,
        "human_chars": sum(_chars(v) for v in hu.values()),
        "model_chars": sum(_chars(v) for v in mo.values()),
        "shared_chars": sum(_common(v, mo.get(t, [])) for t, v in hu.items()),
        "human_units": sum(len(v) for v in hu.values()),
        "model_passages": sum(len(v) for v in mo.values()),
        "human_lengths": [x for x in h_lengths if x > 0],
        "model_lengths": [h.end - h.start for _, h in m_hits],
        "human_items": h_items, "human_recurring": h_again,
        "model_items": m_items, "model_recurring": m_again,
        "human_multi_chars": h_multi, "human_coded_chars": h_coded,
        "model_multi_chars": m_multi, "model_coded_chars": m_coded,
    }


def _sum_counts(raws: List[dict]) -> dict:
    """Pool raw counts: numbers add, length lists concatenate."""
    out: dict = {}
    for r in raws:
        for k, v in r.items():
            if isinstance(v, list):
                out.setdefault(k, []).extend(v)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
    return out


def card_figures(raw: dict) -> dict:
    """Every derived figure of the scorecard, from one interview's raw counts or
    from their sum."""
    n, h = raw.get("respondent_chars", 0), raw.get("human_chars", 0)
    m, s = raw.get("model_chars", 0), raw.get("shared_chars", 0)
    per = lambda a, b: a / b if b else None
    out = {
        "human_only_chars": h - s, "model_only_chars": m - s,
        "neither_chars": n - h - m + s,
        "human_share": per(h, n), "model_share": per(m, n),
        "density_error": per(m - h, n),
        "human_units_per_1k": per(1000 * raw.get("human_units", 0), n),
        "model_passages_per_1k": per(1000 * raw.get("model_passages", 0), n),
        "median_human_segment_chars": _median(raw.get("human_lengths") or []),
        "median_model_quote_chars": _median(raw.get("model_lengths") or []),
        "human_recurrence_share": per(raw.get("human_recurring", 0), raw.get("human_items", 0)),
        "model_recurrence_share": per(raw.get("model_recurring", 0), raw.get("model_items", 0)),
        "human_multi_coded_share": per(raw.get("human_multi_chars", 0),
                                       raw.get("human_coded_chars", 0)),
        "model_multi_coded_share": per(raw.get("model_multi_chars", 0),
                                       raw.get("model_coded_chars", 0)),
    }
    out.update(where_figures(n, h, m, s))
    return out


def _percentile(xs: List[float], pct: float) -> Optional[float]:
    """Linear interpolation between closest ranks: the usual definition."""
    ys = sorted(xs)
    if not ys:
        return None
    k = (len(ys) - 1) * pct / 100
    lo, hi = math.floor(k), math.ceil(k)
    return ys[lo] + (ys[hi] - ys[lo]) * (k - lo)


def bootstrap_ci(raws: List[dict], reps: int = BOOTSTRAP_RESAMPLES,
                 seed: int = 0) -> Dict[str, Optional[List[float]]]:
    """95% intervals for pooled Q and pooled density error, resampling INTERVIEWS.

    The interview is the unit that was sampled; its characters were not.
    Resampling characters would treat the hundred characters of one sentence as
    a hundred independent observations and report an interval far narrower than
    the evidence supports. Each resample draws as many interviews as there are,
    with replacement, and recomputes the pooled cells from their counts. None
    with fewer than two interviews, where there is nothing to resample.
    """
    out: Dict[str, Optional[List[float]]] = {"q": None, "density_error": None}
    if len(raws) < 2:
        return out
    rng = random.Random(seed)
    qs: List[float] = []
    des: List[float] = []
    k = len(raws)
    for _ in range(reps):
        n = h = m = s = 0
        for _ in range(k):
            r = raws[rng.randrange(k)]
            n += r["respondent_chars"]
            h += r["human_chars"]
            m += r["model_chars"]
            s += r["shared_chars"]
        if n:
            des.append((m - h) / n)
        q = where_figures(n, h, m, s)["q"]
        if q is not None:
            qs.append(q)
    for key, vals in (("q", qs), ("density_error", des)):
        if vals:
            out[key] = [_percentile(vals, 2.5), _percentile(vals, 97.5)]
    return out


# -- content: adjusted mutual information ------------------------------------ #

def _entropy(counts, n: int) -> float:
    return -sum((c / n) * math.log(c / n) for c in counts if c)


def _mutual_info(xs: List[str], ys: List[str]) -> float:
    n = len(xs)
    a, b = _Counter(xs), _Counter(ys)
    return sum((nij / n) * math.log(n * nij / (a[x] * b[y]))
               for (x, y), nij in _Counter(zip(xs, ys)).items())


def _expected_mutual_info(a: List[int], b: List[int], n: int) -> float:
    """E[MI] over every labelling with these marginals, the hypergeometric model
    (Vinh, Epps & Bailey 2010, JMLR 11, eq. 24a), in log-gamma to stay finite."""
    lg = math.lgamma
    emi = 0.0
    for ai in a:
        for bj in b:
            base = lg(ai + 1) + lg(bj + 1) + lg(n - ai + 1) + lg(n - bj + 1) - lg(n + 1)
            for nij in range(max(1, ai + bj - n), min(ai, bj) + 1):
                log_p = (base - lg(nij + 1) - lg(ai - nij + 1) - lg(bj - nij + 1)
                         - lg(n - ai - bj + nij + 1))
                emi += (nij / n) * math.log(n * nij / (ai * bj)) * math.exp(log_p)
    return emi


def _ami_terms(xs: List[str], ys: List[str]) -> Optional[Tuple[float, float]]:
    """(expected MI, arithmetic mean of the two entropies) — everything in AMI
    that depends only on the marginals, which a permutation leaves unchanged."""
    n = len(xs)
    a, b = _Counter(xs), _Counter(ys)
    if n < 2 or len(a) < 2 or len(b) < 2:
        return None
    return (_expected_mutual_info(list(a.values()), list(b.values()), n),
            (_entropy(a.values(), n) + _entropy(b.values(), n)) / 2)


def _ami_from(mi: float, terms: Tuple[float, float]) -> Optional[float]:
    emi, mean_h = terms
    den = mean_h - emi
    return None if abs(den) <= 1e-12 else (mi - emi) / den


def adjusted_mutual_info(xs: List[str], ys: List[str]) -> Optional[float]:
    """Adjusted mutual information, arithmetic-mean normalisation: 1 when the two
    labellings partition the items identically, 0 on average when they are
    unrelated. None when either side uses fewer than two labels, where there is
    no partition to agree with."""
    terms = _ami_terms(xs, ys)
    return None if terms is None else _ami_from(_mutual_info(xs, ys), terms)


def ami_with_null(rows: List[Tuple[str, str, str]], permutations: int = AMI_PERMUTATIONS,
                  seed: int = 0) -> dict:
    """AMI between the human label and the model code over (interview, human
    label, model label) rows, and what shuffling reaches.

    The null shuffles the model's labels among the segments of each INTERVIEW,
    never across interviews. An interview about one subject uses a few codes on
    both sides, and a shuffle across the corpus would credit the model with
    agreement for knowing which interview it was reading. What survives the
    within-interview shuffle is agreement about which passage is about what.
    """
    xs = [r[1] for r in rows]
    ys = [r[2] for r in rows]
    out = {"segments": len(rows), "human_labels": len(set(xs)), "model_labels": len(set(ys)),
           "ami": None, "null_mean": None, "null_p975": None, "permutations": 0}
    terms = _ami_terms(xs, ys)
    if terms is None:
        return out
    ami = _ami_from(_mutual_info(xs, ys), terms)
    if ami is None:
        return out
    groups: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r[0], []).append(i)
    rng = random.Random(seed)
    null: List[float] = []
    for _ in range(permutations):
        shuffled = list(ys)
        for idx in groups.values():
            labels = [ys[i] for i in idx]
            rng.shuffle(labels)
            for i, lab in zip(idx, labels):
                shuffled[i] = lab
        v = _ami_from(_mutual_info(xs, shuffled), terms)
        if v is not None:
            null.append(v)
    out.update(ami=ami, permutations=len(null),
               null_mean=sum(null) / len(null) if null else None,
               null_p975=_percentile(null, 97.5))
    return out


def _model_label(parts: List[vc.QuoteHit], model_hits: List[Tuple[dict, vc.QuoteHit]],
                 model_spans: Dict[int, List[Tuple[int, int]]]) -> Optional[str]:
    """The code of the model finding that covers most of a human segment, when
    model quotations together cover at least CONTENT_MIN_COVER of it."""
    usable = [p for p in parts if p.start is not None and p.end is not None]
    own = sum(p.end - p.start for p in usable)
    if own <= 0:
        return None
    covered = sum(_common([(p.start, p.end)], model_spans.get(p.turn, [])) for p in usable)
    if covered / own < CONTENT_MIN_COVER:
        return None
    best, best_n = None, 0
    for f, h in model_hits:
        if h.start is None or h.end is None:
            continue
        got = sum(_common([(p.start, p.end)], [(h.start, h.end)])
                  for p in usable if p.turn == h.turn)
        if got > best_n:         # ties go to the earlier finding
            best, best_n = str(f.get("subq", "")), got
    return best


def _round_card(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def build_scorecard(raws: List[dict], content: List[Tuple[str, str, str, str]],
                    has_categories: bool, has_codes: bool) -> dict:
    """Pooled (counts summed over interviews, then every ratio computed once),
    averaged over interviews, and per interview.

    `raws` are interview_counts() with the interview's id and reference tally
    added; `content` is (interview, human code, human category, model label) for
    every human segment the model covered enough of to have a label for it.
    """
    per_iv = []
    for r in raws:
        merged = {**r, **card_figures(r)}
        per_iv.append({k: merged.get(k) for k in SCORECARD_FIELDS})

    pooled_raw = _sum_counts([{k: v for k, v in r.items() if k != "interview_id"}
                              for r in raws])
    pooled = {k: pooled_raw.get(k, 0) for k in SCORECARD_FIELDS[1:] if k not in _FIGURES}
    pooled.update(card_figures(pooled_raw))
    ci = bootstrap_ci(raws)
    pooled["q_ci"] = [round(x, 4) for x in ci["q"]] if ci["q"] else None
    pooled["density_error_ci"] = ([round(x, 4) for x in ci["density_error"]]
                                  if ci["density_error"] else None)
    # Root is the human's category, fine the human's code: the category is the
    # label when there is one, and both are reported when the reference has both.
    pooled["content"] = {
        "root": ami_with_null([(i, cat, lab) for i, _, cat, lab in content if cat])
        if has_categories else None,
        "fine": ami_with_null([(i, code, lab) for i, code, _, lab in content if code])
        if has_codes else None,
    }
    for side in ("root", "fine"):
        if pooled["content"][side]:
            pooled["content"][side] = _round_card(pooled["content"][side])
    # Whether the reference HAS labels, apart from whether any got compared: an
    # empty content block means two different things, and one message saying
    # "the reference carries neither a code nor a category" would be wrong for
    # the case where every segment simply failed to locate.
    pooled["content_labels"] = bool(has_categories or has_codes)

    mean: dict = {"interviews": len(per_iv)}
    undefined: Dict[str, int] = {}
    for k in _FIGURES:
        vals = [r[k] for r in per_iv if r.get(k) is not None]
        mean[k] = sum(vals) / len(vals) if vals else None
        if len(vals) < len(per_iv):
            undefined[k] = len(per_iv) - len(vals)
    errs = [abs(r["density_error"]) for r in per_iv if r.get("density_error") is not None]
    mean["mean_abs_density_error"] = sum(errs) / len(errs) if errs else None
    # How many interviews each mean leaves out because the figure is undefined
    # there — a mean of Q over the interviews where it exists is not a mean over
    # the corpus, and should not be read as one.
    mean["undefined"] = undefined
    return {"pooled": _round_card(pooled), "mean_over_interviews": _round_card(mean),
            "per_interview": [_round_card(r) for r in per_iv]}


def per_code_heads(labels: List[str], width: int = 18) -> Tuple[List[str], List[str]]:
    """Column heads for the per-code table, and the key that names them.

    One column per run, so a head is all that says which run a column is.
    Labels that fit are used as they are. Otherwise every column is numbered
    and the full labels are printed beneath: shortening them from either end
    cut what tells two runs apart — eight columns could read 'who
    [gemma-whole-]' four times and 'w80 [gemma-w8000-]' four times — and
    no rule for shortening can promise to keep a difference it does not know
    the position of.
    """
    if all(len(l) <= width for l in labels) and len(set(labels)) == len(labels):
        return list(labels), []
    heads = [f"#{i}" for i in range(1, len(labels) + 1)]
    return heads, [f"{h}  {l}" for h, l in zip(heads, labels)]


def folder_usage(run: Run):
    """What the codings in this folder cost, at the rate they were priced at.

    NOT the manifest's top-level `tokens`, which is cumulative SPEND on the
    folder: re-coding an interview with --force leaves one coding but keeps both
    attempts in the total, so a folder that was ever recoded priced at up to
    twice its peers with nothing on screen to say why. The rows carry their own
    tokens, so the cost of what is actually here can be summed from them.

    Falls back to the total when any row carries no tokens — there the total is
    the only record those interviews have.
    """
    tok = run.manifest.get("tokens") or {}
    rows = run.manifest.get("interviews")
    rows = rows if isinstance(rows, list) else []
    if rows and all(isinstance(r.get("tokens"), dict) for r in rows):
        def _sum(k):
            vals = [r["tokens"].get(k) for r in rows]
            return None if all(v is None for v in vals) else sum(v or 0 for v in vals)
        return pv.Usage(prompt=_sum("prompt"), output=_sum("output")), True
    return pv.Usage(prompt=tok.get("prompt"), output=tok.get("output")), False


def _cost(run: Run, usage) -> str:
    """The run's cost at the rate it was priced at when it ran, if it recorded one."""
    if not run.provider:
        return ""
    pr = run.manifest.get("price_per_mtok") or {}
    if pr.get("input") is not None and pr.get("output") is not None \
            and pv.price_of(run.provider, run.model) is None:
        pv.PRICE_BOOK.setdefault(run.provider, {})[run.model] = (pr["input"], pr["output"])
    return pv.cost_line(run.provider, run.model, usage)


def run_labels(runs: List[Run]) -> List[str]:
    """Name each run so that no two share a label, keyed by folder.

    The model id alone is right for the usual comparison — one folder per
    model — and wrong for two others this file supports: a pinned-host batch
    against an unpinned one, and repeats of a single profile for reproducibility.
    Both put one model id in several folders, and the tables would then carry
    two rows under the same name with nothing to say which was which.

    A model held by exactly one folder keeps its bare id. Only a collision adds
    the folder that breaks it, and the common prefix comes off so the tag is the
    part that differs.
    """
    by_base: Dict[str, List[int]] = {}
    for i, r in enumerate(runs):
        by_base.setdefault(r.base_label, []).append(i)
    out: List[str] = [""] * len(runs)
    for base, group in by_base.items():
        if len(group) == 1:
            out[group[0]] = base
            continue
        # The folder is what differs, so the common part of it carries no
        # information. Two folders of the SAME basename reached by different
        # paths are why the path is the fallback, not the name.
        names = [runs[i].name for i in group]
        cut = len(os.path.commonprefix(names)) if len(set(names)) > 1 else 0
        for i in group:
            out[i] = f"{base} [{runs[i].name[cut:] or runs[i].name}]"
    # Indexed, so two runs can never share an entry and silently read as one.
    seen: Dict[str, int] = {}
    for i, lab in enumerate(out):
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            out[i] = f"{lab} ({seen[lab]})"
    return out


def has_quotation(quote) -> bool:
    """Whether a finding's quote has anything in it that could be speech: one
    letter or digit. '', '…' and '-' are not quotations that failed to verify.
    They are findings that quote nothing, and the two are different failures.
    The verifier's own test (vc.has_words), so the two cannot disagree."""
    return vc.has_words(quote)


# What a model writes in the quote field to record that a code was NOT
# discussed. Gemma did this 10 times on AI-ImpactSK with the word "unspecified":
# the finding quotes nothing the respondent said, exactly as an empty quote
# does, but it would be counted as a misquotation and diagnosed as one. Matched on
# the whole quote, after its punctuation, and only for a quote that failed
# verification: a respondent who answered "none" is quoted, and verifies.
PLACEHOLDER_QUOTES = frozenset({
    "unspecified", "not specified", "unmentioned", "not mentioned",
    "not discussed", "not applicable", "n/a", "na", "none", "null", "nothing",
})


def is_placeholder(quote) -> bool:
    """Whether a quote is only a word recording absence (PLACEHOLDER_QUOTES)."""
    q = re.sub(r"[^\w/ ]+", " ", str(quote or "")).casefold()
    return " ".join(q.split()) in PLACEHOLDER_QUOTES


def run_stats(run: Run, codes: List[str]) -> dict:
    n_find = n_ok = n_interviewer = n_notfound = n_notrans = n_loc_bad = 0
    no_quote: Dict[str, int] = {}
    per_code: Dict[str, int] = {c: 0 for c in codes}
    off_frame: Dict[str, int] = {}
    fabrications = []
    for c in run.codings.values():
        for i, f in enumerate(c.findings):
            n_find += 1
            code = str(f.get("subq", ""))
            if code in per_code:
                per_code[code] += 1
            else:
                off_frame[code] = off_frame.get(code, 0) + 1
            v = c.verif[i] if i < len(c.verif) else None
            if v is None:
                continue
            if v.ok:
                n_ok += 1
            elif v.status == "interviewer_turn":
                n_interviewer += 1
            elif v.status == "no_transcript":
                n_notrans += 1
            elif not has_quotation(f.get("quote")) or is_placeholder(f.get("quote")):
                # Nothing to look for, so nothing to diagnose: counted by code,
                # beside 'not found' and never inside it. A placeholder word is
                # the same case in letters.
                no_quote[code] = no_quote.get(code, 0) + 1
            else:
                n_notfound += 1
                q = str(f.get("quote", ""))
                pre = longest_real_prefix(q, c.turns)
                fabrications.append({
                    "interview_id": c.interview_id,
                    "finding_id": f.get("finding_id"),
                    "subq": code,
                    "chars": len(q),
                    "real_prefix": pre,
                    "real_prefix_pct": round(100 * pre / len(q), 1) if q else 0.0,
                    "folding_hint": v.folding_hint,
                    **diagnose_quote(q, c.turns),
                })
            if v.loc_ok is False:
                n_loc_bad += 1

    checked = n_find - n_notrans
    covered = [c for c in codes if per_code[c]]
    usage, per_row = folder_usage(run)
    att = run.attestation()
    return {
        "run": run.name,
        # Unique where the basename is not: two folders of one model can share a
        # basename when they sit in different parent directories, and that is the
        # comparison a pinned batch against an unpinned one produces.
        "key": str(run.path),
        "model": run.model,
        # Overwritten in main() once every run is known: only there can a
        # collision between two folders of one model be seen.
        "label": run.base_label,
        "provider": run.provider,
        "served_by": run.served_by,
        # How much of the folder the manifest can actually account for. Printed
        # beside served_by, because a host list that covers half the batch and
        # one that covers all of it look identical otherwise.
        "attested": att["attested"],
        "coded_on_disk": att["on_disk"],
        "unattested": att["unattested"],
        "rows_without_file": att["rows_without_file"],
        "per_host": att["per_host"],
        "per_build": att["per_build"],
        "provenance_known": att["known"],
        "interviews": len(run.codings),
        "no_finding": sorted(run.no_finding, key=vc.natural_key),
        "left_out": sorted(run.left_out, key=vc.natural_key),
        "findings": n_find,
        "records": sum(c.records for c in run.codings.values()),
        "schema_error_records": sum(c.schema_error_records for c in run.codings.values()),
        "per_interview": round(n_find / len(run.codings), 1) if run.codings else 0.0,
        "checked": checked,
        "verified": n_ok,
        "verified_pct": round(100 * n_ok / checked, 1) if checked else None,
        "interviewer_turn": n_interviewer,
        # Quotations that were looked for and are not in the transcript. A finding
        # with no quotation at all is in no_quotation, not here.
        "not_found": n_notfound,
        "no_quotation": sum(no_quote.values()),
        "no_quotation_by_code": dict(sorted(no_quote.items(), key=lambda kv: (-kv[1], kv[0]))),
        "no_transcript": n_notrans,
        "locator_errors": n_loc_bad,
        "codes_covered": len(covered),
        "codes_total": len(codes),
        "max_per_code": max(per_code.values()) if per_code else 0,
        "off_frame_codes": off_frame,
        "per_code": per_code,
        "tokens_in": usage.prompt,
        "tokens_out": usage.output,
        "cost": _cost(run, usage),
        # False means the figure is cumulative spend on the folder, retries and
        # all, not the cost of the codings in it.
        "cost_is_per_coding": per_row,
        "determinism": run.manifest.get("determinism_basis") or "",
        "study_id": run.manifest.get("study_id"),
        "prompt_sha256": run.manifest.get("prompt_sha256"),
        "fabrications": fabrications,
        "unverified_by_diagnosis": {k: sum(1 for f in fabrications if f["diagnosis"] == k)
                                    for k in DIAG_CLASSES},
    }


def _comparable(segs: List[RefSegment]
                ) -> Tuple[List[Tuple[RefSegment, List[vc.QuoteHit]]], dict]:
    """Sort one interview's human segments by whether a model could match them.

    Returns each comparable segment with its RESPONDENT parts — its one located
    span, or the respondent parts of a segment split across turns, which is
    still one segment — and a tally of the two kinds that cannot be compared:

      unlocated         located nowhere, even across turns or through its
                        verbatim runs. Counted with its quotation's length,
                        the only size it has.
      interviewer turn  located, but only in interviewer speech. A model's
                        quotation is evidence only inside a respondent turn, so
                        no model can ever match one of these, and keeping them
                        in recall charged every model for obeying the prompt.
    """
    usable: List[Tuple[RefSegment, List[vc.QuoteHit]]] = []
    tally = {"unlocated": 0, "unlocated_chars": 0, "interviewer_turn": 0,
             "interviewer_hits": [], "split": 0, "edited": 0, "quote_chars": 0}
    for s in segs:
        tally["quote_chars"] += len(s.quote)
        parts = [s.hit] if s.hit is not None else list(s.parts)
        if not parts:
            tally["unlocated"] += 1
            tally["unlocated_chars"] += len(s.quote)
            continue
        # Turns come from parse_turns, whose roles are respondent or researcher,
        # so anything that is not a respondent part is the interviewer's.
        resp = [p for p in parts if p.role == "respondent"]
        if not resp:
            tally["interviewer_turn"] += 1
            tally["interviewer_hits"] += parts
            continue
        tally["split"] += s.hit is None and not s.pieced
        tally["edited"] += s.pieced
        usable.append((s, resp))
    return usable, tally


# --------------------------------------------------------------------------- #
# The gap round against the reference: were its dismissals selective?
#
# A gap round lists the stretches of respondent speech no first-round quote
# covers and asks the model to code each or dismiss it as not substantive. It
# is not judged by the coverage it adds — any round that codes more adds some —
# but by WHICH stretches it dismisses: a selective round dismisses what the
# human coder also left unmarked, and codes what the coder marked. Stage 1
# writes the stretches to <id>.gaps.json as offsets, so the human's marking of
# each can be measured here, where the reference is located.
# --------------------------------------------------------------------------- #

GAP_ANSWERS = ("coded", "dismissed", "unanswered")


def gap_stretches(folder: Path, interview_id: str) -> Optional[List[dict]]:
    """The stretches a gap round listed for this interview, from the
    <id>.gaps.json stage 1 wrote beside its coding, or None when there is none.

    A sidecar naming another interview is not this one's, and is left out with
    a note rather than measured against the wrong reference.
    """
    path = Path(folder) / f"{interview_id}.gaps.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"  ! {path}: unreadable ({e}); this interview's gap round is left out of "
              f"the gap-round table", file=sys.stderr)
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("gaps"), list):
        return None
    if doc.get("interview_id") not in (None, interview_id):
        print(f"  ! {path} describes {doc.get('interview_id')!r}, not {interview_id!r}; "
              f"left out of the gap-round table", file=sys.stderr)
        return None
    return [g for g in doc["gaps"] if isinstance(g, dict)]


def gap_selectivity_row(interview_id: str, gaps: List[dict], turns: List[vc.Turn],
                        human: Dict[int, List[Tuple[int, int]]]) -> dict:
    """One interview's gap round against the human coding: for each answer, the
    stretches it was given to, their characters, and the characters of them the
    human marked. `human` is the human's merged respondent spans by turn.

    Counts and offsets only. A stretch whose offsets do not fit this
    transcript's respondent turn, or whose answer is not one stage 1 writes, is
    counted as `unread` rather than measured: the sidecar was written
    against another rendering of the transcript, and its offsets point at other
    words here.
    """
    length = {t.number: len(t.text) for t in turns if t.role == "respondent"}
    row: dict = {"interview_id": interview_id, "unread": 0}
    for a in GAP_ANSWERS:
        row[a] = {"stretches": 0, "chars": 0, "human_chars": 0}
    for g in gaps:
        answer, turn, lo, hi = g.get("answer"), g.get("turn"), g.get("start"), g.get("end")
        fits = (answer in GAP_ANSWERS and all(isinstance(x, int) for x in (turn, lo, hi))
                and turn in length and 0 <= lo < hi <= length[turn])
        if not fits:
            row["unread"] += 1
            continue
        e = row[answer]
        e["stretches"] += 1
        e["chars"] += hi - lo
        e["human_chars"] += _common([(lo, hi)], human.get(turn, []))
    return row


def _gap_shares(rows: List[dict]) -> Tuple[Optional[float], Optional[float]]:
    """(human-marked share of the coded stretches, of the dismissed ones), pooled
    over these interviews' characters."""
    out = []
    for a in ("coded", "dismissed"):
        chars = sum(r[a]["chars"] for r in rows)
        out.append(sum(r[a]["human_chars"] for r in rows) / chars if chars else None)
    return out[0], out[1]


def gap_selectivity(rows: List[dict], reps: int = BOOTSTRAP_RESAMPLES,
                    seed: int = 0) -> Optional[dict]:
    """The gap round over every interview that had one: per answer, stretches,
    characters, human-marked characters and their share; the same for every
    stretch listed; and the selectivity — the coded stretches' human-marked
    share minus the dismissed ones' — with its 95% interval from resampling
    INTERVIEWS, for the reason bootstrap_ci gives. None with no gap round.
    """
    if not rows:
        return None
    share = lambda e: e["human_chars"] / e["chars"] if e["chars"] else None
    by_answer = {}
    for a in GAP_ANSWERS:
        e = {k: sum(r[a][k] for r in rows) for k in ("stretches", "chars", "human_chars")}
        by_answer[a] = {**e, "human_share": share(e)}
    listed = {k: sum(by_answer[a][k] for a in GAP_ANSWERS)
              for k in ("stretches", "chars", "human_chars")}
    listed["human_share"] = share(listed)
    coded, dismissed = _gap_shares(rows)
    diff = None if coded is None or dismissed is None else coded - dismissed
    ci = None
    if diff is not None and len(rows) >= 2:
        rng = random.Random(seed)
        k = len(rows)
        draws = []
        for _ in range(reps):
            c, d = _gap_shares([rows[rng.randrange(k)] for _ in range(k)])
            if c is not None and d is not None:
                draws.append(c - d)
        if draws:
            ci = [_percentile(draws, 2.5), _percentile(draws, 97.5)]
    return {"interviews": len(rows), "by_answer": by_answer, "listed": listed,
            "coded_minus_dismissed": diff, "ci": ci,
            "unread": sum(r["unread"] for r in rows), "per_interview": rows}


def reference_stats(run: Run, segs_by_iid: Dict[str, List[RefSegment]],
                    min_overlap: float, same_frame: bool,
                    category_map: Optional[Dict[str, List[str]]] = None,
                    outside: Optional[List[str]] = None) -> dict:
    """Agreement between one run and the human coding, on character spans.

    `outside` names the codes the human did not code at all (the study's
    reference.outside_reference). The model's findings under them are set aside
    before anything is compared, and counted: the human never looked at that
    part, so what the model marks there is neither a hit nor a miss.

    Recall is over human segments this code could itself locate in the transcript.
    A human quotation that does not verify is not evidence the model missed
    something — it is a gap in the reference, and counting it against the model
    would import the reference's own transcription errors into every model's
    score. The same holds for a human segment that locates only in an
    interviewer turn, which no model is allowed to quote. Both are left out of
    every denominator here and counted instead (see _comparable), so the size
    of the gap is on the page rather than silently subtracted.

    A human segment that runs across turns and was cut exactly at the turn
    boundaries (locate_segments) is compared through its respondent parts, and
    counted once: it matches when a model quotation matches any of its parts,
    and its coverage is of all its parts together. An edited quotation anchored
    at its verbatim runs (anchor_pieces) is one segment in the same way, matched
    on all its parts taken together (segment_overlap).
    """
    hum_total = hum_matched = 0
    mod_total = mod_matched = 0
    set_aside = 0
    out_codes = set(outside or [])
    code_agree = code_pairs = 0
    confusion: Dict[Tuple[str, str], int] = {}
    shared_iids = [i for i in run.codings if i in segs_by_iid]
    cov_h = cov_m = cov_shared = unmeasured = 0
    cov_buckets = {b: 0 for b in COVERAGE_BUCKETS}
    cov_shares: List[float] = []
    len_h: List[int] = []
    len_m: List[int] = []
    # alpha: pooled over one continuum of every compared interview's respondent speech
    a_len = a_h = a_m = a_shared = 0
    units: List[Tuple[str, int, int]] = []
    # per human category: segments, matched, chars, covered, and which model codes
    cats: Dict[str, dict] = {}
    # per mapped category: characters marked by the human under that category, by
    # the model under the codes declared to answer it, and by both
    cat_map = category_map or {}
    cat_alpha = {k: {"h": 0, "m": 0, "s": 0} for k in cat_map}
    seen_categories: set = set()
    seen_codes = False
    # the reference itself, over the compared interviews
    ref_tally = {"unlocated": 0, "unlocated_chars": 0, "interviewer_turn": 0,
                 "interviewer_chars": 0, "split": 0, "edited": 0, "quote_chars": 0}
    # the scorecard: raw counts per interview, and (interview, human code, human
    # category, model label) for every segment the model covered enough of
    card_raws: List[dict] = []
    content: List[Tuple[str, str, str, str]] = []
    # the same labels keyed by (interview, the segment's position in the reference),
    # so arms can be compared on the segments EVERY run labelled — see ARM_CONTENT
    content_labels: List[Tuple[str, int, str, str, str]] = []
    # the gap round, where the folder had one: the human's marking of each stretch
    gap_rows: List[dict] = []
    # every comparable segment, found or not: (interview, position in the
    # reference, matched, the matching finding's code) — see union_stability
    segment_matches: List[Tuple[str, int, bool, str]] = []

    for iid in shared_iids:
        c = run.codings[iid]
        # Positional: findings[i] and hits[i] belong together (see Coded).
        model_hits = [(f, h) for f, h in zip(c.findings, c.hits)
                      if h is not None and h.role == "respondent"]
        if out_codes:
            kept = [(f, h) for f, h in model_hits if str(f.get("subq", "")) not in out_codes]
            set_aside += len(model_hits) - len(kept)
            model_hits = kept
        human, tally = _comparable(segs_by_iid[iid])
        for k in ("unlocated", "unlocated_chars", "interviewer_turn", "split", "edited",
                  "quote_chars"):
            ref_tally[k] += tally[k]
        ref_tally["interviewer_chars"] += sum(
            _chars(v) for v in _by_turn([h for h in tally["interviewer_hits"]
                                         if h.start is not None]).values()) + sum(
            len(h) for h in tally["interviewer_hits"] if h.start is None)
        model_turn_spans = _by_turn([h for _, h in model_hits if h.start is not None])
        position = {id(seg): k for k, seg in enumerate(segs_by_iid[iid])}

        for s, parts in human:
            hum_total += 1
            best, best_r = None, 0.0
            for f, h in model_hits:
                r = segment_overlap(s, parts, h)
                if r > best_r:
                    best, best_r = f, r
            found = best_r >= min_overlap
            segment_matches.append((iid, position[id(s)], found,
                                    str(best.get("subq", "")) if found else ""))
            if found:
                hum_matched += 1
                if same_frame:
                    code_pairs += 1
                    mcode = str(best.get("subq", ""))
                    if mcode == s.code:
                        code_agree += 1
                    confusion[(s.code, mcode)] = confusion.get((s.code, mcode), 0) + 1

        all_parts = [p for _, parts in human for p in parts]
        for f, h in model_hits:
            mod_total += 1
            if any(segment_overlap(s, parts, h) >= min_overlap for s, parts in human):
                mod_matched += 1

        cov = span_coverage(all_parts, [h for _, h in model_hits])
        cov_h += cov["human_chars"]
        cov_m += cov["model_chars"]
        cov_shared += cov["shared_chars"]
        unmeasured += cov["unmeasured"]
        len_m += cov["model_lengths"]
        # Per SEGMENT rather than per located part, which span_coverage cannot
        # tell apart: a segment split across turns is one segment, and its share
        # is of all its parts together. For a segment with one part this is
        # exactly span_coverage's own figure.
        for s, parts in human:
            usable = [p for p in parts if p.start is not None and p.end is not None]
            if not usable:
                continue
            own = sum(p.end - p.start for p in usable)
            len_h.append(own)
            if own <= 0:
                continue
            got = sum(_common([(p.start, p.end)], model_turn_spans.get(p.turn, []))
                      for p in usable)
            cov_shares.append(got / own)
            cov_buckets[_coverage_bucket(got / own)] += 1

        # -- alpha, over respondent speech only ------------------------------
        starts, length = respondent_offsets(c.turns)
        h_resp = [p for p in all_parts if p.start is not None and p.turn in starts]
        m_resp = [h for _, h in model_hits if h.start is not None and h.turn in starts]
        hu, mo = _by_turn(h_resp), _by_turn(m_resp)
        if c.gaps is not None:
            gap_rows.append(gap_selectivity_row(iid, c.gaps, c.turns, hu))
        a_h += sum(_chars(v) for v in hu.values())
        a_m += sum(_chars(v) for v in mo.values())
        a_shared += sum(_common(v, mo.get(t, [])) for t, v in hu.items())
        for who, spans in (("human", hu), ("model", mo)):
            for t, merged in sorted(spans.items()):
                units += [(who, a_len + starts[t] + a, a_len + starts[t] + b)
                          for a, b in merged]
        # -- alpha within each declared category, on the same continuum ----------
        for s, _ in human:
            if s.category:
                seen_categories.add(s.category)
            seen_codes = seen_codes or bool(s.code)
        for cat, codes in cat_map.items():
            want = set(codes)
            hu_k = _by_turn([p for s, parts in human if s.category == cat for p in parts
                             if p.start is not None and p.turn in starts])
            mo_k = _by_turn([h for f, h in model_hits if str(f.get("subq", "")) in want
                             and h.start is not None and h.turn in starts])
            acc = cat_alpha[cat]
            acc["h"] += sum(_chars(v) for v in hu_k.values())
            acc["m"] += sum(_chars(v) for v in mo_k.values())
            acc["s"] += sum(_common(v, mo_k.get(t, [])) for t, v in hu_k.items())

        a_len += length

        # -- the scorecard ------------------------------------------------------
        raw = interview_counts(c.turns, human, model_hits)
        raw.update(interview_id=iid, human_segments=len(human),
                   human_segments_split_across_turns=tally["split"],
                   human_segments_edited=tally["edited"],
                   human_segments_interviewer_turn=tally["interviewer_turn"],
                   human_segments_unlocated=tally["unlocated"])
        card_raws.append(raw)
        for s, parts in human:
            label = _model_label(parts, model_hits, model_turn_spans)
            if label is not None:
                content.append((iid, s.code, s.category, label))
                content_labels.append((iid, position[id(s)], s.code, s.category, label))

        # -- by human category -------------------------------------------------
        # Within one category a passage counts once, however many of its codes
        # were applied to it; across categories the same passage counts in each.
        here: Dict[str, List[vc.QuoteHit]] = {}
        for s, parts in human:
            if not s.category:
                continue
            e = cats.setdefault(s.category, {"segments": 0, "matched": 0, "chars": 0,
                                             "covered": 0, "under": {}})
            e["segments"] += 1
            if any(segment_overlap(s, parts, h) >= min_overlap for _, h in model_hits):
                e["matched"] += 1
            here.setdefault(s.category, []).extend(p for p in parts if p.start is not None)
        for key, hits in here.items():
            e = cats[key]
            for turn, merged in _by_turn(hits).items():
                e["chars"] += _chars(merged)
                e["covered"] += _common(merged, model_turn_spans.get(turn, []))
                for f, h in model_hits:
                    if h.turn == turn and h.start is not None:
                        n = _common(merged, [(h.start, h.end)])
                        if n:
                            code = str(f.get("subq", ""))
                            e["under"][code] = e["under"].get(code, 0) + n

    return {
        "interviews_compared": len(shared_iids),
        "human_segments": hum_total,
        "human_matched": hum_matched,
        "recall_pct": round(100 * hum_matched / hum_total, 1) if hum_total else None,
        "model_findings": mod_total,
        "model_matched": mod_matched,
        # Findings under codes the human did not code (reference.outside_reference),
        # in no figure here.
        "model_findings_outside_reference": set_aside,
        "outside_reference_codes": sorted(out_codes, key=str),
        "precision_pct": round(100 * mod_matched / mod_total, 1) if mod_total else None,
        "code_pairs": code_pairs,
        "code_agree": code_agree,
        "code_agree_pct": round(100 * code_agree / code_pairs, 1) if code_pairs else None,
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
        # The human segments left out of every figure here, and why. See _comparable.
        # A split segment IS in the figures, through its respondent parts.
        "human_segments_split_across_turns": ref_tally["split"],
        # Edited quotations anchored at their verbatim runs (anchor_pieces). In the
        # figures too, and also one segment each.
        "human_segments_edited": ref_tally["edited"],
        "human_segments_interviewer_turn": ref_tally["interviewer_turn"],
        "human_interviewer_turn_chars": ref_tally["interviewer_chars"],
        "human_segments_unlocated": ref_tally["unlocated"],
        "human_unlocated_quote_chars": ref_tally["unlocated_chars"],
        # Of the characters the human quoted in these interviews, measured on the
        # quotations as the reference writes them — the only length a segment
        # that located nowhere has.
        "human_unlocated_chars_pct": (round(100 * ref_tally["unlocated_chars"]
                                            / ref_tally["quote_chars"], 1)
                                      if ref_tally["quote_chars"] else None),
        # Threshold-free, in characters. See span_coverage.
        "human_text_chars": cov_h,
        "model_text_chars": cov_m,
        "shared_text_chars": cov_shared,
        "text_coverage_pct": round(100 * cov_shared / cov_h, 1) if cov_h else None,
        "text_precision_pct": round(100 * cov_shared / cov_m, 1) if cov_m else None,
        "mean_segment_coverage_pct": (round(100 * sum(cov_shares) / len(cov_shares), 1)
                                      if cov_shares else None),
        "segment_coverage": cov_buckets,
        "median_human_segment_chars": _median(len_h),
        "median_model_quote_chars": _median(len_m),
        "spans_without_offsets": unmeasured,
        # Chance-corrected. See nominal_alpha / char_alpha for exactly what it is.
        "alpha_continuum_chars": a_len,
        "alpha_human_chars": a_h,
        "alpha_model_chars": a_m,
        "alpha_shared_chars": a_shared,
        # What marking the same AMOUNT of text at random would score. A coder who
        # marked most of what the respondent said makes high precision cheap.
        "chance_precision_pct": round(100 * a_h / a_len, 1) if a_len else None,
        "chance_coverage_pct": round(100 * a_m / a_len, 1) if a_len else None,
        "alpha_chars": _round(char_alpha(a_len, a_h, a_m, a_shared) if a_len else None, 3),
        "ualpha_units": units,
        # Per labelled segment: (interview, position in the reference, human code,
        # human category, model code). For --arm; kept out of --json like the units.
        "content_labels": content_labels,
        # Per comparable segment, found or not. For the union of an arm's
        # replicates; kept out of --json the same way.
        "segment_matches": segment_matches,
        "alpha_by_category": {
            cat: _category_alpha(a_len, acc, cat_map[cat]) for cat, acc in cat_alpha.items()},
        "unmapped_categories": sorted(seen_categories - set(cat_map)) if cat_map else [],
        "mapped_categories_not_in_reference": sorted(set(cat_map) - seen_categories),
        "by_category": {
            k: {"segments": e["segments"], "matched": e["matched"],
                "recall_pct": round(100 * e["matched"] / e["segments"], 1),
                "chars": e["chars"], "covered": e["covered"],
                "coverage_pct": (round(100 * e["covered"] / e["chars"], 1)
                                 if e["chars"] else None),
                # characters of this category's text quoted under each model code;
                # one passage quoted under two codes counts under both
                "quoted_under": dict(sorted(e["under"].items(), key=lambda kv: -kv[1]))}
            for k, e in sorted(cats.items())},
        # How much, where, how cut, and what about — see the scorecard section.
        "scorecard": build_scorecard(card_raws, content, bool(seen_categories), seen_codes),
        # Whether the gap round dismissed what the human left unmarked; None
        # when the folder had no gap round. See gap_selectivity.
        "gap_round": gap_selectivity(gap_rows),
    }


# --------------------------------------------------------------------------- #
# Which transcripts did the human coders quote?
# --------------------------------------------------------------------------- #

def transcript_turns(folder: Path, match: List[str], exclude: List[str]
                     ) -> Dict[str, List[vc.Turn]]:
    """Every transcript in `folder`, as turns, keyed by file stem.

    A prepared transcript parses into its numbered turns, so a hit carries a role.
    A raw one does not parse at all, and is searched as one undivided block of
    role 'unknown' — which is all the question 'is this passage in this file'
    needs, and does not require guessing who is speaking.
    """
    out: Dict[str, List[vc.Turn]] = {}
    files = sorted((p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in vc.TRANSCRIPT_EXTS),
                   key=lambda p: vc.natural_key(p.name))
    if match:
        files = [p for p in files if any(fnmatch(p.name, g) for g in match)]
    if exclude:
        files = [p for p in files if not any(fnmatch(p.name, g) for g in exclude)]
    for p in files:
        text = vc.read_transcript(p)
        turns = vc.parse_turns(text)
        if not turns:
            whole = vc.Turn(0, "(whole file)", "unknown", text)
            whole.index()
            turns = [whole]
        out[p.stem] = turns
    return out


def _prefix_bucket(prefix: int, quote: str) -> str:
    if prefix == 0:
        return "none"
    share = prefix / max(1, len(quote))
    return "90%+" if share >= 0.9 else "50-90%" if share >= 0.5 else "<50%"


# --------------------------------------------------------------------------- #
# Diagnosing a reference that does not locate
#
# A low located share does not explain itself. Four different corpora produce
# one, and they call for four different decisions:
#
#   the ids are joined wrongly     the quotation is verbatim in ANOTHER file
#   the published transcripts were
#     edited after the coding      not located anywhere, but nearly every word
#                                  of it IS in its own interview
#   the coders quoted paraphrase,
#     translation or field notes   not located, and few of its words are there
#   the rendering they quoted is
#     not published at all         the same, and uniform across the corpus
#
# A search across the other transcripts settles the first. Word recall — what
# share of a quotation's words occur anywhere in its own interview — separates
# the rest: it is near 1.0 for text reworded from this interview and low for text
# that came from somewhere else. It is a diagnosis, never evidence: word recall
# cannot verify a quotation and nothing computed here reaches a finding.
#
# Counts only. Ids and tallies leave this code; quotation text does not.
# --------------------------------------------------------------------------- #

def _group_of(ref_id: str) -> str:
    """The leading component of a reference id: 'F2.15' -> 'F2', 'PL_1' -> 'PL'.

    Waves, sites and rounds are usually written into the id, and a failure lying
    entirely inside one of them is a different fact from one spread evenly over
    the corpus. An id with no such component groups with everything else.
    """
    parts = [p for p in re.split(r"[^0-9A-Za-z]+", ref_id) if p]
    if len(parts) >= 2:
        return parts[0]
    m = re.match(r"[^\W\d_]+", ref_id, re.UNICODE)
    return m.group(0) if m else (ref_id or "?")


def _tail_number(s: str) -> Optional[int]:
    """The last run of digits in an id — the interview number in every scheme seen."""
    nums = re.findall(r"\d+", s)
    return int(nums[-1]) if nums else None


def _recall_bucket(share: float) -> str:
    return ("90%+" if share >= 0.9 else "75-90%" if share >= 0.75
            else "50-75%" if share >= 0.5 else "<50%")


def diagnose_unlocated(records: List[Tuple["RefSegment", Optional[str],
                                           Optional[vc.QuoteHit]]],
                       turns_by: Dict[str, List[vc.Turn]]) -> dict:
    """Why the quotations that did not locate did not locate. Counts only."""
    by_group: Dict[str, list] = {}
    for rec in records:
        by_group.setdefault(_group_of(rec[0].ref_id), []).append(rec)
    # Grouping that gives one group per interview says nothing a per-interview
    # table does not already say, so it collapses rather than printing 58 rows.
    if len(by_group) > 12 or len(by_group) >= len(records):
        by_group = {"all": list(records)}

    words: Dict[str, set] = {}

    def vocabulary(stem: str) -> set:
        if stem not in words:
            words[stem] = set(vc.norm(" ".join(t.text for t in turns_by[stem])))
        return words[stem]

    groups, offsets = [], {}
    for name in sorted(by_group, key=vc.natural_key):
        rows = by_group[name]
        located = sum(1 for _, _, hit in rows if hit is not None)
        unlocated = [(s, iid) for s, iid, hit in rows
                     if hit is None and s.quote and iid in turns_by]
        elsewhere = 0
        recall: Dict[str, int] = {}
        pieces: Dict[str, int] = {}
        covered: Dict[str, int] = {}
        trims: Dict[str, int] = {}
        unmatched: Dict[str, int] = {}
        head_words: Dict[str, int] = {}
        for seg, iid in unlocated:
            other = next((stem for stem, turns in turns_by.items()
                          if stem != iid and vc.locate_quote(seg.quote, turns)), None)
            if other is not None:
                elsewhere += 1
                a, b = _tail_number(seg.ref_id), _tail_number(other)
                key = f"{b - a:+d}" if (a is not None and b is not None) else "other"
                offsets[key] = offsets.get(key, 0) + 1
                continue
            tokens = vc.norm(seg.quote)
            if not tokens:
                continue
            share = sum(1 for t in tokens if t in vocabulary(iid)) / len(tokens)
            bucket = _recall_bucket(share)
            recall[bucket] = recall.get(bucket, 0) + 1
            cut_at = trim_to_locate(seg.quote, turns_by[iid])
            key = ("not within 3 words" if cut_at is None
                   else "markers only" if cut_at == (0, 0)
                   else f"{cut_at[0]} front" if not cut_at[1]
                   else f"{cut_at[1]} end" if not cut_at[0]
                   else f"{cut_at[0]} front + {cut_at[1]} end")
            trims[key] = trims.get(key, 0) + 1
            cov = cover_pieces(seg.quote, turns_by[iid])
            n = cov.pieces
            key = ("0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3
                   else "4-6" if n <= 6 else f"{COVER_MAX_PIECES}+"
                   if n >= COVER_MAX_PIECES else "7-11")
            pieces[key] = pieces.get(key, 0) + 1
            covered[_recall_bucket(cov.share)] = covered.get(_recall_bucket(cov.share), 0) + 1
            # WHERE the quotation's own unmatched characters are. Note what this is
            # NOT: a clean elision — the coder cutting the interviewer out and
            # joining the two halves — leaves no unmatched characters at all, since
            # what went missing is on the TRANSCRIPT side. That shows up as two
            # pieces above. These three count text the coder WROTE that the
            # respondent did not say, at the opening, at the ending, or mid-quote.
            for where, size in (("front", cov.head), ("inside", cov.inside),
                                ("end", cov.tail)):
                if size >= UNMATCHED_MIN:
                    unmatched[where] = unmatched.get(where, 0) + 1
            if cov.head >= UNMATCHED_MIN and cov.pieces:
                w = len(quote_head_words(seg.quote, cov.head))
                k = "1 word" if w <= 1 else "2-3 words" if w <= 3 else "4+ words"
                head_words[k] = head_words.get(k, 0) + 1
        groups.append({"group": name, "segments": len(rows), "located": located,
                       "unlocated": len(unlocated), "found_in_another_interview": elsewhere,
                       "word_recall": recall, "cover_pieces": pieces,
                       "covered_by_verbatim_runs": covered,
                       "locates_after_trimming": trims,
                       "unmatched_where": unmatched, "altered_opening_words": head_words})
    return {"groups": groups, "id_offsets": offsets}


def reference_locatability(segs: List[RefSegment], folders: List[Path],
                           match: List[str], exclude: List[str],
                           diagnose: bool = False) -> dict:
    """Locate every human quotation in each transcript folder, and compare.

    A published corpus often ships more than one rendering of each interview — a
    verbatim transcription and a cleaned one — and the human coders quoted from
    exactly one of them. Benchmarking models on the other caps recall for a reason
    that has nothing to do with any model: a quotation containing a filler word the
    cleaning removed can never be matched by anyone. This is the check that says
    which rendering the reference belongs to, before a single API call is made.

    Counts only. No quotation text is printed or written, so the output can be
    shared without sharing the interviews.
    """
    ref_ids = sorted({s.ref_id for s in segs if s.ref_id}, key=vc.natural_key)
    variants = []
    found_by: List[List[bool]] = []
    for folder in folders:
        turns_by = transcript_turns(folder, match, exclude)
        id_map = map_ids(ref_ids, list(turns_by))
        roles: Dict[str, int] = {}
        prefixes: Dict[str, int] = {}
        per_iv: Dict[str, List[int]] = {}
        found = []
        records = []
        located = no_transcript = after_marks = across = edited = 0
        caches: Dict[str, dict] = {}
        for s in segs:
            iid = id_map.get(s.ref_id)
            turns = turns_by.get(iid, []) if iid else []
            hit, parts, marks, pieced = locate_reference(
                s.quote, turns, caches.setdefault(iid or "", {}))
            after_marks += 1 if hit is not None and marks else 0
            # Not in `located`, which is of quotations found as ONE passage: these
            # are compared through their parts, and counted beside it.
            across += 1 if parts and not pieced else 0
            edited += 1 if pieced else 0
            found.append(hit is not None if turns else None)
            records.append((s, iid, hit))
            if not turns:
                no_transcript += 1
            if iid:
                tally = per_iv.setdefault(iid, [0, 0])
                tally[0] += 1
            if hit is not None:
                located += 1
                per_iv[iid][1] += 1
                key = "redacted" if hit.redacted else hit.role
                roles[key] = roles.get(key, 0) + 1
            elif turns and s.quote:
                b = _prefix_bucket(longest_real_prefix(s.quote, turns), s.quote)
                prefixes[b] = prefixes.get(b, 0) + 1
        found_by.append(found)
        worst = sorted(per_iv.items(), key=lambda kv: (kv[1][1] / kv[1][0], kv[0]))
        variants.append({
            "folder": str(folder),
            "transcripts": len(turns_by),
            "parsed_into_turns": sum(1 for t in turns_by.values()
                                     if not (len(t) == 1 and t[0].number == 0)),
            "reference_ids": len(ref_ids),
            "ids_joined": len(id_map),
            "unjoined_ids": [r for r in ref_ids if r not in id_map],
            "segments": len(segs),
            "no_transcript": no_transcript,
            "empty_quotes": sum(1 for s in segs if not s.quote),
            "located": located,
            "located_pct": round(100 * located / len(segs), 1) if segs else None,
            "located_after_marks": after_marks,
            "split_across_turns": across,
            "anchored_at_runs": edited,
            "located_by_role": roles,
            "unlocated_by_real_prefix": prefixes,
            "lowest_interviews": [{"id": k, "segments": n, "located": f}
                                  for k, (n, f) in worst[:8] if f < n],
            "diagnosis": diagnose_unlocated(records, turns_by) if diagnose else None,
        })

    cross = None
    if len(folders) > 1:
        patterns: Dict[str, int] = {}
        for i in range(len(segs)):
            inside = [Path(v["folder"]).name for v, f in zip(variants, found_by) if f[i]]
            if all(f[i] is None for f in found_by):
                k = "no transcript in any folder"
            elif len(inside) == len(folders):
                k = "all"
            elif not inside:
                k = "none"
            else:
                k = "only " + " + ".join(inside)
            patterns[k] = patterns.get(k, 0) + 1
        cross = patterns
    return {"variants": variants, "cross": cross}


def print_locatability(result: dict, label: str) -> None:
    variants = result["variants"]
    print(f"\n=== Where the human quotations are: {label} ===\n")
    rows = []
    for v in variants:
        r = v["located_by_role"]
        rows.append([Path(v["folder"]).name + ("" if v["parsed_into_turns"] else " (raw)"),
                     v["transcripts"], f"{v['ids_joined']}/{v['reference_ids']}",
                     v["segments"], v["located"], f"{v['located_pct']}%",
                     r.get("respondent", "-") if v["parsed_into_turns"] else "-",
                     r.get("researcher", "-") if v["parsed_into_turns"] else "-",
                     r.get("redacted", 0)])
    print(_table(rows, ["transcripts", "files", "ids", "segments", "located", "%",
                        "respondent", "interviewer", "redacted"]))

    for v in variants:
        if v.get("located_after_marks"):
            print(f"\n  {Path(v['folder']).name}: {v['located_after_marks']} of the "
                  f"{v['located']} located only once the coder's marks at the ends — "
                  f"quotation marks, ellipses, dashes — were taken off. The words are "
                  f"the transcript's; the marks were the coder's.")
    for v in variants:
        across, edited = v.get("split_across_turns") or 0, v.get("anchored_at_runs") or 0
        if across or edited:
            rest = v["segments"] - v["located"] - across - edited
            print(f"\n  {Path(v['folder']).name}: of the {v['segments'] - v['located']} "
                  f"not located as one passage, {across} run across turns and are cut "
                  f"exactly at the boundaries, and {edited} are edited quotations "
                  f"anchored at their verbatim runs (at least "
                  f"{int(ANCHOR_MIN_COVER * 100)}% of each, in order). {rest} stay "
                  f"unlocated. A comparison uses all three kinds; the tables below "
                  f"describe every quotation that did not locate as one passage.")
    for v in variants:
        if v["unjoined_ids"]:
            print(f"\n  ! {Path(v['folder']).name}: {len(v['unjoined_ids'])} reference "
                  f"id(s) matched no transcript file: {', '.join(v['unjoined_ids'][:8])}"
                  f"{' …' if len(v['unjoined_ids']) > 8 else ''}. If a folder holds a "
                  f"translation beside each original, the id is ambiguous and refused — "
                  f"narrow it with --match or --exclude.")
        if v["empty_quotes"]:
            print(f"  ! {v['empty_quotes']} reference segment(s) have no quotation at all")
        if v["no_transcript"]:
            print(f"  ! {v['no_transcript']} segment(s) had no transcript to search in "
                  f"{Path(v['folder']).name}; they count in 'segments' but cannot be located")

    print("\nUnlocated quotations, by how much of the start IS in the file "
          "(none = paraphrase, translation or another source; 90%+ = an edit near the end):")
    order = ["none", "<50%", "50-90%", "90%+"]
    print(_table([[Path(v["folder"]).name] + [v["unlocated_by_real_prefix"].get(b, 0) for b in order]
                  for v in variants], ["transcripts"] + order))

    if result["cross"]:
        print("\nPer quotation, across folders:")
        for k, n in sorted(result["cross"].items(), key=lambda kv: -kv[1]):
            print(f"  {k:40s} {n:5d}")
        only = {k: n for k, n in result["cross"].items() if k.startswith("only ")}
        top = max(v["located"] for v in variants)
        best = [Path(v["folder"]).name for v in variants if v["located"] == top]
        print()
        if not only:
            print("  No quotation is found in one folder and not another: at the level "
                  "of these quotations the renderings are indistinguishable.")
        else:
            print(f"  Decisive are the quotations found in some folders and not others "
                  f"({sum(only.values())}). Most located: {' = '.join(best)} "
                  f"({top} of {variants[0]['segments']}). Benchmark the models on "
                  f"the rendering the reference was quoted from, or its recall ceiling "
                  f"is the other folder's located share, not 100%.")

    for v in variants:
        if v["lowest_interviews"]:
            worst = ", ".join(f"{w['id']} {w['located']}/{w['segments']}"
                              for w in v["lowest_interviews"])
            print(f"\n  lowest in {Path(v['folder']).name}: {worst}")

    for v in variants:
        if v.get("diagnosis"):
            print_diagnosis(v["diagnosis"], Path(v["folder"]).name)


def print_diagnosis(diag: dict, folder: str) -> None:
    """Why the unlocated quotations did not locate. Counts and ids only."""
    buckets = ["<50%", "50-75%", "75-90%", "90%+"]
    rows = []
    for g in diag["groups"]:
        pct = f"{100 * g['located'] / g['segments']:.1f}%" if g["segments"] else "-"
        rows.append([g["group"], g["segments"], g["located"], pct, g["unlocated"],
                     g["found_in_another_interview"]]
                    + [g["word_recall"].get(b, 0) for b in buckets])
    print(f"\n  Diagnosis of the unlocated quotations in {folder} — of the words in each "
          f"one, how many occur anywhere in its own interview:")
    print("  " + _table(rows, ["group", "segments", "located", "%", "unlocated",
                               "in another iv"] + buckets).replace("\n", "\n  "))

    keys = ["markers only", "1 front", "2 front", "3 front", "1 end", "2 end", "3 end",
            "1 front + 1 end", "not within 3 words"]
    extra = sorted({k for g in diag["groups"] for k in g["locates_after_trimming"]}
                   - set(keys))
    keys = keys[:-1] + extra + keys[-1:]
    rows = [[g["group"]] + [g["locates_after_trimming"].get(k, 0) for k in keys]
            for g in diag["groups"]]
    print("\n  ... and how few whole words have to come off the ENDS before the rest "
          "locates verbatim:")
    print("  " + _table(rows, ["group"] + keys).replace("\n", "\n  "))
    print("\n  A quotation that locates once its edges are trimmed is one whose BODY is "
          "unbroken transcript: the coder framed a real passage, and the passage can be "
          "anchored and compared. Nothing here is applied to a model's quotation.")
    order = ["0", "1", "2-3", "4-6", "7-11", f"{COVER_MAX_PIECES}+"]
    share = ["90%+", "75-90%", "50-75%", "<50%"]
    rows = [[g["group"]] + [g["cover_pieces"].get(k, 0) for k in order]
            + [g["covered_by_verbatim_runs"].get(k, 0) for k in share]
            for g in diag["groups"]]
    print("\n  ... and how few verbatim runs of that interview it takes to cover each "
          "one (pieces), and how much of it they cover:")
    print("  " + _table(rows, ["group"] + [f"{k} piece" if k in ("0", "1") else k for k in order]
                        + [f"covers {k}" for k in share]).replace("\n", "\n  "))
    where = ["front", "inside", "end"]
    rows = [[g["group"]] + [g["unmatched_where"].get(k, 0) for k in where]
            + [g["altered_opening_words"].get(k, 0)
               for k in ("1 word", "2-3 words", "4+ words")]
            for g in diag["groups"]]
    print("\n  ... and WHERE the quotation's own text sits outside those runs — words "
          "the coder wrote that the respondent did not say:")
    print("  " + _table(rows, ["group", "opening", "mid-quote", "ending",
                               "opening is 1 word", "2-3 words", "4+ words"]
                        ).replace("\n", "\n  "))
    print("\n  A clean elision leaves NOTHING outside the runs — the material it drops "
          "is on the transcript side, and it shows up as 2+ pieces above, not here.")

    print("\n  Two or three long runs covering nearly all of it is an EDITED quotation — "
          "a filler dropped, an interviewer's backchannel cut out of the middle — which is "
          "ordinary qualitative practice and not fabrication. A dozen short runs covering "
          "half of it is a paraphrase that reuses the interview's vocabulary.")

    off = diag["id_offsets"]
    if off:
        pretty = ", ".join(f"{k} x {n}" for k, n in
                           sorted(off.items(), key=lambda kv: -kv[1]))
        print(f"\n  ! quotations located in a DIFFERENT interview than the reference "
              f"names them in: {sum(off.values())} (id offset: {pretty}). A single "
              f"repeated offset means the join is wrong, not the coding — fix the id "
              f"mapping before reading anything else here.")
    print("\n  Read it as: high word recall and not located = the same interview, "
          "reworded or edited after the coding. Low word recall = the quotations "
          "came from text that is not in this corpus at all — a paraphrase column, "
          "a translation, or an unpublished rendering. Word recall is a diagnosis "
          "and never evidence: it cannot verify a quotation.")


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #

def _table(rows: List[List[str]], head: List[str]) -> str:
    cols = list(zip(*([head] + rows))) if rows else [[h] for h in head]
    w = [max(len(str(x)) for x in col) for col in cols]
    def line(vals):
        return "  ".join(str(v).ljust(w[i]) if i == 0 else str(v).rjust(w[i])
                         for i, v in enumerate(vals))
    out = [line(head), "  ".join("-" * x for x in w)]
    out += [line(r) for r in rows]
    return "\n".join(out)


def print_reference_notes(stats: List[dict], refs: Dict[str, dict]) -> None:
    """The human segments no figure below includes, and why. Printed once when
    every run was compared on the same interviews, as it usually is; per run
    when --all-interviews gave them different ones."""
    by_run = []
    for s in stats:
        r = refs.get(s["key"]) or {}
        lines = []
        n = r.get("human_segments_interviewer_turn") or 0
        if n:
            lines.append(f"{n} human segment{'' if n == 1 else 's'} "
                         f"({r.get('human_interviewer_turn_chars', 0):,} characters) lie "
                         f"in interviewer turns: the reference codes interviewer speech, "
                         f"which the model is forbidden to quote. Left out of every "
                         f"figure below.")
        n = r.get("human_segments_unlocated") or 0
        if n:
            # The share is None when no compared segment carries any quotation
            # text at all — a reference of code-only rows — and printing it would
            # put 'None%' on the page.
            pct = r.get("human_unlocated_chars_pct")
            share = (" " if pct is None
                     else f", {pct}% of the characters the human quoted, ")
            lines.append(f"{n} human segment{'' if n == 1 else 's'}"
                         f"{share}did not locate in the transcript, even across "
                         f"turns or through {'its' if n == 1 else 'their'} verbatim "
                         f"runs, and {'is' if n == 1 else 'are'} in none of the figures "
                         f"below — a gap in the reference, not a model's miss. "
                         f"python3 compare.py --reference-only --diagnose "
                         f"--transcripts FOLDER says why.")
        n = r.get("model_findings_outside_reference") or 0
        if n:
            codes = r.get("outside_reference_codes") or []
            lines.append(f"{n} model finding{'' if n == 1 else 's'} under "
                         f"{', '.join(codes)} — the part of the guide the human did not "
                         f"code (reference.outside_reference) — "
                         f"{'is' if n == 1 else 'are'} set aside: neither a hit nor a "
                         f"miss, and in none of the figures below.")
        by_run.append((s["label"], lines))
    if len({tuple(lines) for _, lines in by_run}) <= 1:
        for line in (by_run[0][1] if by_run else []):
            print(f"  ! {line}")
        return
    for label, lines in by_run:
        for line in lines:
            print(f"  ! {label}: {line}")


def _num(x: Optional[float], nd: int = 3) -> str:
    return "undefined" if x is None else f"{x:.{nd}f}"


def _pct_of(x: Optional[float]) -> str:
    return "undefined" if x is None else f"{100 * x:.1f}%"


def _points(x: Optional[float], signed: bool = True) -> str:
    return "undefined" if x is None else f"{100 * x:{'+' if signed else ''}.1f} points"


def print_scorecard(stats: List[dict], refs: Dict[str, dict],
                    same_frame: bool = False) -> None:
    """How much, where, how cut and what about, per run with a reference.

    `same_frame`: the human coded in the guide's own codes. Only then is how
    often a code is used again comparable between the two sides.

    Printed before the diagnostics on purpose: recall and coverage read as
    agreement and measure mostly the amount coded, and a reader who stops at the
    first table should have seen these.
    """
    shown = False
    for s in stats:
        card = (refs.get(s["key"]) or {}).get("scorecard")
        if not card or not card["pooled"].get("respondent_chars"):
            continue
        shown = True
        p, mean = card["pooled"], card["mean_over_interviews"]
        n_iv = mean.get("interviews", 0)
        undef = mean.get("undefined") or {}
        print(f"\n=== scorecard: {s['label']} ===\n")

        print("  how much — the share of the respondent's speech each side marked\n")
        ci = p.get("density_error_ci")
        rows = [["pooled", _pct_of(p["human_share"]), _pct_of(p["model_share"]),
                 _points(p["density_error"])
                 + (f" (95% CI {100 * ci[0]:+.1f} to {100 * ci[1]:+.1f})" if ci else "")],
                [f"mean over {n_iv} interview{'' if n_iv == 1 else 's'}",
                 _pct_of(mean["human_share"]), _pct_of(mean["model_share"]),
                 "|model - human| " + _points(mean["mean_abs_density_error"],
                                              signed=False)]]
        print("  " + _table(rows, ["", "human", "model", "model - human"]).replace("\n", "\n  "))

        print("\n  where — given those amounts, whether the model marks what the human marked\n")
        q_ci = p.get("q_ci")
        with_undef = lambda k, nd=3: _num(mean.get(k), nd) + (
            f" ({undef[k]} undefined)" if undef.get(k) else "")
        rows = [["Yule's Q", _num(p["q"]),
                 f"{_num(q_ci[0])} to {_num(q_ci[1])}" if q_ci else "—", with_undef("q")],
                ["specificity", _num(p["specificity"]), "", with_undef("specificity")],
                ["  above chance", _num(p.get("specificity_above_chance")), "",
                 with_undef("specificity_above_chance")],
                ["α chars", _num(p["alpha"]), "", with_undef("alpha")],
                ["  at chance", _num(p["alpha_null"]), "", with_undef("alpha_null")],
                ["  ceiling", _num(p["alpha_max"]), "", with_undef("alpha_max")],
                ["  normalised", _num(p["alpha_norm"]), "", with_undef("alpha_norm")]]
        print("  " + _table(rows, ["", "pooled", "95% CI", "mean over interviews"]
                            ).replace("\n", "\n  "))

        print("\n  content — whether the model's code for a passage tracks the human's "
              "label for it\n")
        rows = []
        for side, name in (("root", "by category"), ("fine", "by code")):
            c = (p.get("content") or {}).get(side)
            if not c:
                continue
            rows.append([name, _num(c["ami"]), _num(c["null_mean"]), _num(c["null_p975"]),
                         c["segments"], f"{c['human_labels']} x {c['model_labels']}"])
        if rows:
            print("  " + _table(rows, ["human label", "AMI", "chance", "chance 97.5%",
                                       "segments", "labels"]).replace("\n", "\n  "))
        elif p.get("content_labels"):
            print("  (the reference has codes, but no human segment is covered by a model "
                  "quotation,\n   so there is nothing to compare them on — see how many "
                  "human quotations located, above)")
        else:
            print("  (the reference carries neither a code nor a category to compare)")

        print("\n  how cut\n")
        rows = [["separate passages per 1,000 chars", _num(p["human_units_per_1k"], 2),
                 _num(p["model_passages_per_1k"], 2)],
                ["median length, chars", _num(p["median_human_segment_chars"], 0),
                 _num(p["median_model_quote_chars"], 0)],
                ["coded text under 2+ codes", _num(p["human_multi_coded_share"], 2),
                 _num(p["model_multi_coded_share"], 2)]]
        # The reuse share is 1 - distinct codes / items, so it is fixed by how
        # many codes each side has to choose from. A grounded-theory coder with
        # 259 codes and a model with 10 cannot be compared on it: on the Bologna
        # benchmark it read 0.32 against 0.66, as though the model returned to
        # points far more than the coder did, when it measured only the size of
        # the two frames. Shown when the frames are the same; always in the JSON.
        if same_frame:
            rows.insert(2, ["items whose code was used before",
                            _num(p["human_recurrence_share"], 2),
                            _num(p["model_recurrence_share"], 2)])
        print("  " + _table(rows, ["", "human", "model"]).replace("\n", "\n  "))
    if not shown:
        return
    print("\n  Q            — Yule's Q on the characters' 2x2 table (both / human only /"
          "\n                 model only / neither, 0.5 added to each cell). 0 is"
          "\n                 independence at the amounts observed, 1 is either side's"
          "\n                 marking lying wholly inside the other's. The odds ratio"
          "\n                 is unchanged by scaling either side's marking, so Q does"
          "\n                 not move because a side marks more, and it is the figure"
          "\n                 to compare placement on between runs that coded different"
          "\n                 amounts. The interval resamples interviews, not characters."
          "\n  specificity  — of the text the human left unmarked, the share the model"
          "\n                 left unmarked too. It falls whenever the model marks more,"
          "\n                 wherever it marks; 'above chance' subtracts what the same"
          "\n                 amount placed at random scores (1 - the model's share), so"
          "\n                 0 is random placement. Its ceiling is the model's share"
          "\n                 while the model marks less than the human, so at the same"
          "\n                 quality of placement it grows with the amount: read it"
          "\n                 beside the amount, never alone."
          "\n  α at chance  — alpha if the same amounts were placed independently of each"
          "\n                 other: below 0 whenever the amounts differ. The ceiling is"
          "\n                 the most any placement of these amounts can score, and"
          "\n                 'normalised' puts the observed alpha between the two:"
          "\n                 0 = chance, 1 = the best the amounts allow. While the"
          "\n                 model marks less than the human it is the purity of the"
          "\n                 model's marking — the chance-corrected share of it inside"
          "\n                 the human's — and falls whenever added text is less pure"
          "\n                 than what was already marked, even text well above chance."
          "\n  AMI          — adjusted mutual information between the human's label for a"
          "\n                 segment and the code of the model finding covering most of"
          "\n                 it, over the segments model quotations cover "
          f"{int(100 * CONTENT_MIN_COVER)}% of"
          "\n                 or more. 0 = chance, 1 = the same partition. 'chance' is"
          "\n                 the mean over the model's labels shuffled within each"
          f"\n                 interview, {AMI_PERMUTATIONS} times; a value above its "
          "97.5% is not"
          "\n                 explained by which codes each interview happened to use."
          "\n  how cut      — passages are marked text merged per turn; '2+ codes' is the"
          "\n                 share of coded text carrying two or more distinct codes."
          + ("\n                 'used before' is the share of segments (human) or located"
             "\n                 findings (model) whose code an earlier one in the same"
             "\n                 interview already used."
             if same_frame else
             "\n                 How often a code is used again is not shown: with the"
             "\n                 human coding in its own frame it counts the size of each"
             "\n                 side's code list, not how often a point recurs.")
          + "\n  undefined    — the figure does not exist for these counts: Q with a side"
          "\n                 that marked nothing or everything, AMI with one label."
          "\n  Per interview: --per-interview FILE.csv.")


def print_coverage(stats: List[dict], refs: Dict[str, dict]) -> None:
    """The threshold-free companion to recall and precision."""
    if not any((refs.get(s["key"]) or {}).get("human_text_chars") for s in stats):
        return
    print("\n=== how much of the human-marked text the model quoted (no threshold) ===\n")
    head = ["model", "human text", "covered", "%", "chance", "model text", "inside human",
            "%", "chance", "per segment %", "median chars human/model", "α chars"]
    rows = []
    for s in stats:
        r = refs.get(s["key"]) or {}
        dash = lambda k: "—" if r.get(k) is None else r[k]
        mh, mm = r.get("median_human_segment_chars"), r.get("median_model_quote_chars")
        # Beside each share, what the same amount marked at random would reach:
        # the model's share of the speech for 'covered', the human's for 'inside'.
        rows.append([s["label"], f"{r.get('human_text_chars', 0):,}",
                     f"{r.get('shared_text_chars', 0):,}", dash("text_coverage_pct"),
                     dash("chance_coverage_pct"),
                     f"{r.get('model_text_chars', 0):,}",
                     f"{r.get('shared_text_chars', 0):,}", dash("text_precision_pct"),
                     dash("chance_precision_pct"),
                     dash("mean_segment_coverage_pct"),
                     "—" if mh is None or mm is None else f"{mh:.0f} / {mm:.0f}",
                     dash("alpha_chars")])
    print(_table(rows, head))

    print("\n  human segments by the share of their characters the model quoted:\n")
    head = ["model"] + [f"{b}%" for b in COVERAGE_BUCKETS]
    rows = [[s["label"]] + [((refs.get(s["key"]) or {}).get("segment_coverage") or {}).get(b, 0)
                            for b in COVERAGE_BUCKETS] for s in stats]
    print(_table(rows, head))

    print("\n  covered      — characters of human-marked text that fall inside some model"
          "\n                 quotation. Each passage counts once however many codes it"
          "\n                 carries or findings quote it."
          "\n  inside human — characters the model quoted that the coder also marked."
          "\n  chance       — the same share for the same amount marked at random: the"
          "\n                 model's share of the speech beside 'covered', the human's"
          "\n                 beside 'inside human'."
          "\n  per segment  — the average human segment's covered share. It weights a"
          "\n                 short segment like a long one; 'covered' weights by length."
          "\n  A high recall beside a low coverage means the model points at the right"
          "\n  passages but quotes a fragment of each — the shorter-span overlap test"
          "\n  cannot see that, and this table is what can.")
    # The legend must not say that 0 is what random marking of the same amounts
    # gives. That holds only when both sides mark the SAME amount. At 87.7% of the
    # speech against 58.6% — the Bologna human and Gemini — random marking scores
    # -0.11 and no placement at all can score above 0.258, so a 0.1 there is not
    # 'barely above chance'.
    print("  α chars      — Krippendorff's alpha, nominal, with every character of"
          "\n                 respondent speech as a unit marked or not by each side."
          "\n                 1 is perfect agreement. 0 is what random marking scores"
          "\n                 ONLY when both sides mark the same amount. When the amounts"
          "\n                 differ, random marking scores less (alpha_null, below 0)"
          "\n                 and no placement can score more than alpha_max; the"
          "\n                 scorecard prints both, and alpha_norm, which places the"
          "\n                 observed alpha between them. It is the character-level"
          "\n                 analogue of the unitizing |uα, not |uα itself; for that,"
          "\n                 pass --ualpha-csv and run the reference software.")
    print("\n  against chance — what marking the same amount of text at random would score:\n")
    head = ["model", "respondent text", "human marked", "%", "model quoted", "%",
            "inside human", "chance", "covered", "chance", "α chars"]
    rows = []
    for s in stats:
        r = refs.get(s["key"]) or {}
        if not r.get("alpha_continuum_chars"):
            continue
        n = r["alpha_continuum_chars"]
        obs_p = round(100 * r["alpha_shared_chars"] / r["alpha_model_chars"], 1) \
            if r["alpha_model_chars"] else None
        obs_c = round(100 * r["alpha_shared_chars"] / r["alpha_human_chars"], 1) \
            if r["alpha_human_chars"] else None
        rows.append([s["label"], f"{n:,}", f"{r['alpha_human_chars']:,}",
                     round(100 * r["alpha_human_chars"] / n, 1),
                     f"{r['alpha_model_chars']:,}", round(100 * r["alpha_model_chars"] / n, 1),
                     "—" if obs_p is None else obs_p, r["chance_precision_pct"],
                     "—" if obs_c is None else obs_c, r["chance_coverage_pct"],
                     "—" if r.get("alpha_chars") is None else r["alpha_chars"]])
    print(_table(rows, head))
    swamped = [s["label"] for s in stats
               if ((refs.get(s["key"]) or {}).get("chance_precision_pct") or 0) >= 70]
    if swamped:
        print("\n  ! the human coder marked most of the respondent's speech. At that rate a"
              "\n    model quoting at random lands inside human-marked text most of the time,"
              "\n    so high precision and coverage here are cheap, and the scorecard — Q"
              "\n    and alpha_norm, which price that in — is what to report. Span"
              "\n    agreement against a reference this dense says little about WHICH"
              "\n    passages matter; agreement within each category, where the marked"
              "\n    share is small, says more.")
    print_categories(stats, refs)
    print_category_alpha(stats, refs)
    lost = sum((refs.get(s["key"]) or {}).get("spans_without_offsets", 0) for s in stats)
    if lost:
        print(f"\n  ! {lost} located span(s) carried no character offsets and are not in "
              f"these figures.")


def print_gap_round(stats: List[dict], refs: Dict[str, dict]) -> None:
    """For every folder that had a gap round: did it dismiss what the human left
    unmarked, and code what the human marked?"""
    shown = [(s, (refs.get(s["key"]) or {}).get("gap_round")) for s in stats]
    shown = [(s, g) for s, g in shown if g]
    if not shown:
        return
    print("\n=== gap round — did it dismiss what the human left unmarked? ===\n")
    head = ["model", "answer", "stretches", "chars", "human marked", "%"]
    rows = []
    for s, g in shown:
        for i, (name, e) in enumerate([(a, g["by_answer"][a]) for a in GAP_ANSWERS]
                                      + [("all listed", g["listed"])]):
            rows.append([s["label"] if i == 0 else "", name, e["stretches"],
                         f"{e['chars']:,}", f"{e['human_chars']:,}",
                         "—" if e["human_share"] is None else f"{100 * e['human_share']:.1f}"])
    print(_table(rows, head))
    print()
    for s, g in shown:
        d, ci = g["coded_minus_dismissed"], g["ci"]
        line = (f"  {s['label']}: coded - dismissed "
                + ("— (the round coded nothing, or dismissed nothing)" if d is None else
                   f"{100 * d:+.1f} points"
                   + (f" (95% CI {100 * ci[0]:+.1f} to {100 * ci[1]:+.1f})" if ci else ""))
                + f", over {g['interviews']} interview{'' if g['interviews'] == 1 else 's'}")
        print(line)
        if g["unread"]:
            print(f"    ! {g['unread']} stretch(es) did not fit this transcript's turns and "
                  f"are in no row: the gap round read another rendering of it")
    print("\n  Each stretch is respondent speech no first-round quote covered, listed for"
          "\n  the model to code or dismiss (<id>.gaps.json). 'human marked' is how much of"
          "\n  it the reference marks. A selective round dismisses what the coder left"
          "\n  unmarked: coded - dismissed above zero, its interval clear of it. Near"
          "\n  zero, the dismissals were blind to what the coder marked, whatever the"
          "\n  coverage the round added. 'all listed' is the base rate, over every"
          "\n  stretch the round was given; 'unanswered' stretches are in neither side."
          "\n  The interval resamples interviews.")


def print_categories(stats: List[dict], refs: Dict[str, dict]) -> None:
    """Coverage broken down by the human coder's own categories."""
    if not any((refs.get(s["key"]) or {}).get("by_category") for s in stats):
        print("\n  (no reference.columns.category declared, so no breakdown by the "
              "human's categories)")
        return
    for s in stats:
        cats = (refs.get(s["key"]) or {}).get("by_category") or {}
        if not cats:
            continue
        print(f"\n=== by the human coder's category: {s['label']} ===\n")
        head = ["category", "segments", "recall", "%", "text", "covered", "%",
                "quoted mostly under"]
        rows = []
        for name, e in sorted(cats.items(), key=lambda kv: (kv[1]["coverage_pct"] or 0)):
            under = e["quoted_under"]
            tot = sum(under.values())
            top = ", ".join(f"{c} {round(100 * n / tot)}%" for c, n in list(under.items())[:3]) \
                if tot else "—"
            rows.append([name, e["segments"], f"{e['matched']}/{e['segments']}",
                         e["recall_pct"], f"{e['chars']:,}", f"{e['covered']:,}",
                         "—" if e["coverage_pct"] is None else e["coverage_pct"], top])
        print(_table(rows, head))
    print("\n  Sorted by coverage, lowest first: the categories at the top are where the"
          "\n  model's misses are. 'quoted mostly under' is the share of that category's"
          "\n  covered text by the model code it was quoted under — a crosswalk from the"
          "\n  human's frame to the guide the model coded against. A category the guide"
          "\n  never asks about will sit at the top with no dominant code; that is the"
          "\n  frame, not the model.")


def print_category_alpha(stats: List[dict], refs: Dict[str, dict]) -> None:
    """Alpha per human category, against the codes the study config maps to it."""
    if not any((refs.get(s["key"]) or {}).get("alpha_by_category") for s in stats):
        return
    ref = vc.STUDY.reference
    why = getattr(ref, "category_rationale", {}) or {}
    for s in stats:
        r = refs.get(s["key"]) or {}
        cats = r.get("alpha_by_category") or {}
        if not cats:
            continue
        print(f"\n=== agreement within each category, by declared mapping: {s['label']} ===\n")
        head = ["category", "model codes", "human %", "model %", "covered %",
                "precision %", "chance", "α"]
        rows = []
        order = sorted(cats.items(), key=lambda kv: (kv[1]["alpha"] is None,
                                                     -(kv[1]["alpha"] or 0)))
        for name, e in order:
            dash = lambda v: "—" if v is None else v
            rows.append([name, ", ".join(e["codes"]) or "(none in guide)",
                         dash(e["human_pct_of_speech"]), dash(e["model_pct_of_speech"]),
                         dash(e["coverage_pct"]), dash(e["precision_pct"]),
                         dash(e["human_pct_of_speech"]), dash(e["alpha"])])
        print(_table(rows, head))
        print("\n  human % / model % — share of all respondent speech each side marked for"
              "\n                      this category; 'chance' is the precision random"
              "\n                      marking of that amount would get."
              "\n  α                 — character-level Krippendorff's alpha on the same"
              "\n                      continuum as above, restricted to this category's"
              "\n                      text on the human side and its mapped codes on the"
              "\n                      model side.")
        print("\n  The mapping is DECLARED in the study config, not derived from these"
              "\n  results; a mapping read off the crosswalk table would make these"
              "\n  figures circular. Its rationale, as declared:")
        for name, _ in order:
            if why.get(name):
                print(f"    - {name}: {why[name]}")
        if r.get("unmapped_categories"):
            print(f"\n  ! categories in the reference with no entry in category_map, so no "
                  f"alpha: {', '.join(r['unmapped_categories'])}")
        if r.get("mapped_categories_not_in_reference"):
            print(f"  ! category_map names categories no located human segment carries: "
                  f"{', '.join(r['mapped_categories_not_in_reference'])}")


def write_ualpha_csv(target: Path, stats: List[dict], refs: Dict[str, dict]) -> List[Path]:
    """Spans in the reference software's 'unitizing format' (its manual, s.8.1):

        length=N,0,0,0
        coder,value,begin,end

    One continuum of respondent speech per run, both coders valued 1. Units within
    one coder are already merged, because that software refuses overlapping units.
    """
    out = []
    many = len(stats) > 1
    # Two folders of one model can share a basename, and the second export would
    # then silently overwrite the first.
    seen: Dict[str, int] = {}
    for s in stats:
        r = refs.get(s["key"]) or {}
        if not r.get("alpha_continuum_chars"):
            continue
        slug = s["run"]
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}_{seen[slug]}"
        path = (target.with_name(f"{target.stem}_{slug}{target.suffix or '.csv'}")
                if many else target)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([f"length={r['alpha_continuum_chars']}", 0, 0, 0])
            for who, a, b in sorted(r["ualpha_units"]):
                w.writerow([who, 1, a, b])
        out.append(path)
    return out


# The run's folder and label lead, then the scorecard in its fixed order. Every
# run shares the header, so the rows of several runs stack into one table.
PER_INTERVIEW_COLUMNS = ["run", "label"] + SCORECARD_FIELDS


def write_per_interview_csv(target: Path, stats: List[dict], refs: Dict[str, dict]) -> int:
    """One row per (run, interview) with every per-interview scorecard figure.

    Counts and figures only — no quotation, no transcript text — so the file can
    be shared without sharing the interviews. Returns the number of rows.
    """
    rows = 0
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(PER_INTERVIEW_COLUMNS)
        for s in stats:
            card = (refs.get(s["key"]) or {}).get("scorecard") or {}
            for iv in card.get("per_interview") or []:
                w.writerow([s["run"], s["label"]] + [iv.get(k) for k in SCORECARD_FIELDS])
                rows += 1
    return rows


def print_report(stats: List[dict], refs: Dict[str, dict], codes: List[str],
                 labels: Dict[str, str], ref_meta: Optional[dict],
                 min_overlap: float) -> None:
    print("\n=== yield and verifiability ===\n")
    head = ["model", "iv", "find", "/iv", "verified", "%", "int.turn",
            "not found", "no quote", "loc err", "codes", "schema err"]
    rows = []
    for s in stats:
        rows.append([
            s["label"], s["interviews"], s["findings"], s["per_interview"],
            f"{s['verified']}/{s['checked']}",
            "—" if s["verified_pct"] is None else f"{s['verified_pct']}",
            s["interviewer_turn"], s["not_found"], s.get("no_quotation", 0),
            s["locator_errors"],
            f"{s['codes_covered']}/{s['codes_total']}",
            f"{s.get('schema_error_records', 0)}/{s.get('records', 0)}",
        ])
    print(_table(rows, head))
    print("\n  schema err — records stage 2 rejects on shape alone (a missing or misspelled"
          "\n               field, a value outside its vocabulary, a code in the wrong"
          "\n               field), counted from the model's own file before repair.")
    print("\n  not found  — a quotation that was looked for and is not in the transcript."
          "\n  no quote   — a finding whose quote is empty, only marks, or only a word"
          "\n               recording absence ('unspecified', 'n/a'): nothing to"
          "\n               look for. It is not evidence, and it counts against verified%"
          "\n               like any other finding that is not.")
    print("\n  verified% is of findings checked against a transcript. It is a "
          "\n  measure of faithfulness, not of coverage: read it beside find/iv "
          "\n  and codes, never alone.")
    for s in stats:
        n = s.get("no_quotation", 0)
        if not n:
            continue
        by = s.get("no_quotation_by_code") or {}
        under = ", ".join(f"{c or '(no code)'}×{k}" for c, k in list(by.items())[:8])
        quoting = s["checked"] - n
        print(f"\n  ! {s['label']}: {n} finding{'' if n == 1 else 's'} quote"
              f"{'s' if n == 1 else ''} nothing at all ({under}"
              f"{', …' if len(by) > 8 else ''}). Of the {quoting} that do quote, "
              + ("—" if not quoting else f"{100 * s['verified'] / quoting:.1f}%")
              + " verified. A finding with no quotation usually records that a code "
                "was NOT discussed, which the prompt forbids: silence is no finding.")
    blind = [s for s in stats if s["no_transcript"]]
    if blind:
        print("\n  !! no transcript was found for some interviews, so their quotations "
              "were\n     not checked at all — a blank verified column is not a good "
              "score:")
        for s in blind:
            print(f"       {s['label']}: {s['no_transcript']} of {s['findings']} "
                  f"finding(s) unchecked")
        print("     Pass --transcripts, or re-run stage 1 so the manifest records it.")

    for s in stats:
        if s["off_frame_codes"]:
            bad = ", ".join(f"{k!r}×{v}" for k, v in sorted(s["off_frame_codes"].items()))
            print(f"\n  ! {s['label']}: {sum(s['off_frame_codes'].values())} finding(s) "
                  f"carry a code the guide does not define: {bad}")

    print("\n=== findings per code ===\n")
    width = max(len(c) for c in codes) if codes else 4
    head, key = per_code_heads([s["label"] for s in stats])
    head = ["code".ljust(width)] + head
    if ref_meta and ref_meta.get("same_frame"):
        head.append("human")
    rows = []
    for c in codes:
        row = [c.ljust(width)] + [s["per_code"].get(c, 0) or "·" for s in stats]
        if ref_meta and ref_meta.get("same_frame"):
            row.append(ref_meta["per_code"].get(c, 0) or "·")
        rows.append(row)
    print(_table(rows, head))
    if key:
        print()
        for line in key:
            print(f"  {line}")
    for s in stats:
        if s["max_per_code"] == 1 and s["findings"] >= len(codes) // 2:
            print(f"\n  ! {s['label']} never emitted more than one finding for any one "
                  f"code, over {s['findings']} findings. The prompt permits several. "
                  f"A respondent who said three distinct things about one question "
                  f"was recorded as having said one.")

    if refs:
        print("\n=== agreement with the human coding ===\n")
        if ref_meta:
            print(f"  reference: {ref_meta['label']}")
            n_iv = ref_meta["interviews"]
            print(f"  {ref_meta['segments']} human segments across {n_iv} "
                  f"interview{'' if n_iv == 1 else 's'}; "
                  f"{ref_meta['located']} ({ref_meta['located_pct']}%) of their "
                  f"quotations located in the transcripts by this same verifier.")
            marks = ref_meta.get("located_after_marks") or 0
            if marks:
                print(f"  {marks} of them located only once the coder's quotation marks, "
                      f"ellipses or dashes at the ends were taken off — the words are the "
                      f"transcript's, the marks were the coder's.")
            split = ref_meta.get("split_across_turns") or 0
            if split:
                print(f"  {split} more run{'s' if split == 1 else ''} across turns and "
                      f"{'was' if split == 1 else 'were'} cut exactly at the turn "
                      f"boundaries; the respondent parts of each are compared as one "
                      f"segment.")
            edited = ref_meta.get("anchored_at_runs") or 0
            if edited:
                one = edited == 1
                print(f"  {edited} more {'is an edited quotation' if one else 'are edited quotations'}"
                      f" — a filler dropped, a passage cut from the middle, a word of "
                      f"the coder's own at the opening — anchored at "
                      f"{'its' if one else 'their'} verbatim runs, which cover at least "
                      f"{int(ANCHOR_MIN_COVER * 100)}% of {'it' if one else 'each'}. Only "
                      f"those runs count as marked, and each segment counts once. "
                      f"--exact-reference leaves them unlocated.")
            if ref_meta.get("exact_reference"):
                print("  --exact-reference: an edited human quotation is not anchored at "
                      "its verbatim runs. It counts as unlocated.")
        print_reference_notes(stats, refs)
        if ref_meta:
            print(f"  frame: {'SAME as the coding guide — code agreement computable' if ref_meta['same_frame'] else 'DIFFERENT from the coding guide — spans compared, codes not'}")
            print(f"  a model quotation and a human quotation count as the same "
                  f"evidence at {int(min_overlap * 100)}% overlap of the shorter span.")

        print_scorecard(stats, refs, bool(ref_meta and ref_meta.get("same_frame")))

        print("\n=== diagnostics — these rise with the amount of text coded ===\n")
        print("  Every figure in this block goes up when a side marks MORE text, whatever"
              "\n  it marks, so none of them says on its own whether the model marks the"
              "\n  right passages. Each is shown beside its chance value — what marking the"
              "\n  same amount at random would score — where one can be computed. The"
              "\n  scorecard above is what separates the amount from the placement.\n")
        head = ["model", "iv", "recall", "%", "precision", "%"]
        if ref_meta and ref_meta.get("same_frame"):
            head += ["code agree", "%"]
        rows = []
        for s in stats:
            r = refs.get(s["key"]) or {}
            row = [s["label"], r.get("interviews_compared", 0),
                   f"{r.get('human_matched', 0)}/{r.get('human_segments', 0)}",
                   "—" if r.get("recall_pct") is None else r["recall_pct"],
                   f"{r.get('model_matched', 0)}/{r.get('model_findings', 0)}",
                   "—" if r.get("precision_pct") is None else r["precision_pct"]]
            if ref_meta and ref_meta.get("same_frame"):
                row += [f"{r.get('code_agree', 0)}/{r.get('code_pairs', 0)}",
                        "—" if r.get("code_agree_pct") is None else r["code_agree_pct"]]
            rows.append(row)
        print(_table(rows, head))
        print("\n  recall    — human segments a model also quoted"
              "\n  precision — model findings that quote a passage a human also marked."
              "\n              Low precision is not necessarily error: it is also what "
              "\n              a model finds that the humans passed over."
              "\n  Neither has a closed-form chance value: both depend on the lengths and"
              "\n  positions of the spans as well as on their amount. A model that quotes"
              "\n  more earns more recall wherever it quotes, and a reference that marks"
              "\n  most of the speech hands precision to almost any quotation.")
        print_coverage(stats, refs)
        print_gap_round(stats, refs)

    fab = [(s, f) for s in stats for f in s["fabrications"]]
    if fab:
        print("\n=== quotations that could not be verified ===\n")
        head = ["model", "interview", "code", "chars", "real prefix", "%",
                "diagnosis", "words", "changed", "sub/add/omit", "pieces"]
        rows = [[s["label"], f["interview_id"], f["subq"], f["chars"],
                 f["real_prefix"], f["real_prefix_pct"], f.get("diagnosis", "—")
                 + (f" ({f['splice']})" if f.get("splice") else "")
                 + (f" ({f['where']})" if f.get("where") else ""),
                 f.get("quote_words", "—"),
                 "—" if f.get("word_distance") is None else f["word_distance"],
                 f"{f.get('substituted', 0)}/{f.get('added', 0)}/{f.get('omitted', 0)}",
                 f.get("pieces", "—")] for s, f in fab]
        print(_table(rows, head))

        print("\n  by diagnosis:\n")
        head = ["model"] + list(DIAG_CLASSES)
        rows = [[s["label"]] + [s.get("unverified_by_diagnosis", {}).get(k, 0)
                                for k in DIAG_CLASSES] for s in stats if s["fabrications"]]
        print(_table(rows, head))
        print("\n  changed      — words of the quotation that differ from its closest passage,"
              "\n                 by word alignment against the best window of a turn"
              "\n  sub/add/omit — words substituted, added by the quote, left out of it"
              "\n  pieces       — verbatim runs the quotation breaks into, in order"
              "\n  characters only   every word matches one passage; punctuation differs"
              "\n  spliced           real passages joined — marked with an ellipsis, or not"
              f"\n  word edits        one passage, at most {int(DIAG_EDIT_SHARE * 100)}% of words changed"
              f"\n  heavy rewrite     at least {int(DIAG_REWRITE_SIMILARITY * 100)}% of words align with one passage"
              "\n  no close passage  nothing in the interview comes near it"
              "\n  A diagnosis never makes a quotation admissible. It says what kind of"
              "\n  failure the unverified figure is made of — a changed word can reverse"
              "\n  a meaning, so 'word edits' is not 'nearly verified'.")
        # Not inferred from the real prefix alone: a quotation with one word
        # changed half-way through begins with real speech too, so a prefix test
        # would call it a splice. The alignment above tells them apart, so the
        # caption reports it.
        seamless = [f for _, f in fab if f.get("diagnosis") == "spliced, seamless"]
        if seamless:
            print(f"\n  {len(seamless)} of {len(fab)} join real passages with nothing "
                  f"marking the join — a splice with no seam, invisible on the page.")
        hinted = [f for _, f in fab if f["folding_hint"]]
        if hinted:
            print(f"  {len(hinted)} would match if this script's marks were folded: "
                  f"a folding decision, not a model failure.")

    print("\n=== provenance ===\n")
    for s in stats:
        print(f"  {s['label']}")
        # Per interview when the rows carry a host, because that is the only form
        # that can show a batch served at two precisions. The folder-level list
        # cannot: it says which hosts appeared, never how many interviews each one
        # coded, so one interview from a second host reads the same as ten.
        hosts = s.get("per_host") or {}
        if hosts:
            shown = ", ".join(f"{h} {n}" for h, n in
                              sorted(hosts.items(), key=lambda kv: (-kv[1], kv[0])))
            print(f"    served by   {shown}"
                  + (f"  (of {s['coded_on_disk']} coded interviews)"
                     if len(hosts) > 1 else ""))
        else:
            print(f"    served by   {s['served_by'] or '(not recorded)'}"
                  + ("  (batch-level list; which interview came from which host "
                     "was not recorded)" if s['served_by'] else ""))
        builds = s.get("per_build") or {}
        if builds:
            shown = ", ".join(f"{b} {n}" for b, n in
                              sorted(builds.items(), key=lambda kv: (-kv[1], kv[0])))
            print(f"    model build {shown}")
        if s.get("unattested"):
            n = len(s["unattested"])
            ids = ", ".join(s["unattested"][:6]) + (", ..." if n > 6 else "")
            print(f"    ATTESTED    {s['attested']} of {s['coded_on_disk']} coded "
                  f"interviews. {n} have no row in the manifest, so nothing records "
                  f"the model, prompt or host that produced them: {ids}")
        elif s.get("provenance_known"):
            print(f"    attested    all {s['coded_on_disk']} coded interviews")
        else:
            print("    attested    not recorded per interview in this folder")
        if s["coded_on_disk"] != s["interviews"]:
            why = []
            if s.get("left_out"):
                why.append(f"{len(s['left_out'])} left out because not every run in this "
                           f"comparison coded them")
            if s.get("no_finding"):
                why.append(f"{len(s['no_finding'])} carry no finding")
            print(f"    note        the table above counts {s['interviews']} interview(s) of "
                  f"the {s['coded_on_disk']} coded in this folder"
                  + (f": {'; '.join(why)}" if why else ""))
        if s.get("rows_without_file"):
            n = len(s["rows_without_file"])
            print(f"    note        {n} manifest row(s) name no coding on disk "
                  f"(an interview the run could not finish): "
                  f"{', '.join(s['rows_without_file'][:6])}")
        print(f"    tokens/cost {s['cost'] or '(no manifest)'}"
              + ("" if s.get("cost_is_per_coding") else
                 "   (folder total; these rows carry no per-interview tokens, so it "
                 "cannot be attributed per interview and counts any re-code)"))
        print(f"    determinism {s['determinism'] or '(not recorded)'}")


def check_comparable(stats: List[dict]) -> None:
    """Refuse to let a prompt difference be read as a model difference."""
    studies = {s["study_id"] for s in stats if s["study_id"]}
    prompts = {s["prompt_sha256"] for s in stats if s["prompt_sha256"]}
    if len(studies) > 1:
        print(f"\n  !! these runs used DIFFERENT studies ({', '.join(sorted(studies))}). "
              f"The codes do not mean the same thing across the table.", file=sys.stderr)
    if len(prompts) > 1:
        print(f"\n  !! these runs used DIFFERENT prompts ({len(prompts)} distinct "
              f"SHA-256). Any difference below is a prompt difference as much as a "
              f"model difference.", file=sys.stderr)
    # Per requested model: runs of two different models are expected to name
    # two builds, and saying so would bury the case that matters — one model id
    # answered by two builds, which moves the measurement by itself.
    builds: Dict[str, set] = {}
    for s in stats:
        for key in s.get("per_build") or {}:
            builds.setdefault(s["model"], set()).update(key.split(" + "))
    for model, named in sorted(builds.items()):
        if len(named) > 1:
            print(f"\n  !! {model} was answered by DIFFERENT builds across these runs "
                  f"({', '.join(sorted(named))}). A build change behind one model id "
                  f"moves the measurement by itself; the provenance block shows which "
                  f"run each came from.", file=sys.stderr)
    for s in stats:
        if s.get("unattested"):
            print(f"\n  !! {s['label']}: {len(s['unattested'])} of "
                  f"{s['coded_on_disk']} coded interview(s) have no manifest row, so "
                  f"the study and prompt checks above do not cover them, and the host "
                  f"shown for this run does not account for them: "
                  f"{', '.join(s['unattested'])}", file=sys.stderr)
    noman = [s["run"] for s in stats if s["study_id"] is None]
    if noman:
        print(f"\n  ! no manifest for {', '.join(noman)}; the study and prompt behind "
              f"those codings cannot be checked against the others.", file=sys.stderr)
    # The codes are read against the study loaded RIGHT NOW, not the one the runs
    # were made under. Two studies can use the same code ids for different
    # questions — an interview protocol's "A1" and a codebook's "A1" — so a
    # mismatch here silently relabels every finding and prints a per-code matrix
    # that looks entirely normal.
    if studies and vc.STUDY.id not in studies:
        print(f"\n  !! these runs were coded under {', '.join(sorted(studies))}, but the "
              f"codes below are being read against {vc.STUDY.id!r}. Set "
              f"STUDY_CONFIG to the study the runs used, or the per-code table is "
              f"mislabelled.", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Arms: replicates of one configuration, compared interview by interview
#
# Every other table in this file compares FOLDERS, and a folder is one run. Run
# the same model on the same prompt twice and the two folders differ. Replicates
# of one model and prompt were measured to differ, per interview, by an SD of 9
# to 13 points of coding density. At that noise one interview can show only an
# effect above about 34 points, and nineteen interviews one above about 8 — and
# a conclusion drawn from one run on one interview cannot say whether a
# difference was bigger than the difference between two runs of the same thing.
#
# So --arm names a CONFIGURATION and the folders that are replicates of it. Each
# interview's figure is averaged over the arm's replicates first, and an arm is
# set against the baseline interview by interview, so how hard or how long an
# interview is cancels out of the difference. How far the replicates of one arm
# land apart on one interview is the noise floor. A difference is printed beside
# the smallest one this many interviews could detect at that noise, and is
# called larger than the noise only when it is.
#
# Nothing here reads text. Every figure is one the per-folder report already
# computes — the scorecard's, when there is a reference — taken per interview.
# --------------------------------------------------------------------------- #

# The figures arms are compared on: (key, name in the table, how it prints, needs
# a reference). The first four need nothing but the coding. The rest are the
# scorecard's and need --reference. A key is the scorecard's own wherever it has
# one, so an arm's figure can be traced to the --per-interview column it came
# from.
ARM_METRICS = [
    ("model_share", "share of speech coded, %", "points", False),
    ("model_passages_per_1k", "passages per 1,000 chars", "rate", False),
    ("median_model_quote_chars", "median quote, chars", "count", False),
    ("findings", "findings per interview", "count", False),
    ("density_error", "density error, points", "points", True),
    ("q", "Yule's Q", "coef", True),
    ("specificity", "specificity", "coef", True),
    ("specificity_above_chance", "specificity above chance", "coef", True),
    ("alpha", "α chars", "coef", True),
    ("alpha_norm", "α normalised", "coef", True),
]

# Figures computed ONCE from the characters summed over the interviews, beside
# the per-interview means above: (key, name, kind, where_figures key). Q and
# specificity rest on the text the human left unmarked, and where the human
# marks most of the speech that is a few hundred characters per interview — one
# interview's Q then swings by most of its range between two runs, and its mean
# over interviews with it. Summed first, those characters make one table that
# holds still. The key is what --arms-csv writes in its metric column.
ARM_POOLED = [
    ("q_pooled", "Yule's Q, pooled", "coef", "q"),
    ("specificity_above_chance_pooled", "specificity above chance, pooled", "coef",
     "specificity_above_chance"),
]
_POOLED_KEYS = {k for k, *_ in ARM_POOLED}

# AMI between the human's label and the model's code, over only the human
# segments that EVERY folder of every arm labelled: (key, name, kind, which human
# label). The scorecard's AMI is over whatever each run covered enough of, and a
# run that codes more reaches segments the others skipped — the harder ones — so
# its AMI would be taken over a different and harder set, and fall for that alone.
ARM_CONTENT = [
    ("ami_category_shared", "AMI by category, shared segments", "coef", "category"),
    ("ami_code_shared", "AMI by code, shared segments", "coef", "code"),
]
_CONTENT_KEYS = {k for k, *_ in ARM_CONTENT}
# Figures with one value per run, not one per interview: no replicate SD, σ, MDE
# or sign test, and a verdict from the interval alone.
_ONE_PER_RUN = _POOLED_KEYS | _CONTENT_KEYS
# The 2x2 table's margins and overlap, per interview, as the scorecard counts them.
_CELLS = ("respondent_chars", "human_chars", "model_chars", "shared_chars")

# 1.96 + 0.84: a two-sided test at the 5% level, with 80% power.
NOISE_Z = 2.8

# A paired difference within this of zero is a tie for the sign test. Averaging
# the same replicate values in another order can leave float rounding behind,
# and rounding is not a direction.
SIGN_TIE = 1e-9

VERDICT_EXCEEDS = "exceeds noise"
VERDICT_WITHIN = "within noise"
VERDICT_SPREAD = "varies by interview"
# A shared-segment AMI row between a gap round and the coding it was run on
# (arm_parents): a comparison of a coding with itself, not a result.
VERDICT_INHERITED = "inherited"
NO_NOISE_FLOOR = "noise floor unknown — run each arm at least twice"

# The --arms-csv header, in this order. Append to it, never reorder it.
ARMS_CSV_COLUMNS = ["arm", "baseline", "metric", "n", "mean_diff", "ci_lo", "ci_hi",
                    "sign_p", "sigma", "mde", "verdict"]


def parse_arms(args: argparse.Namespace) -> Tuple[List[Tuple[str, List[str]]], Optional[str]]:
    """The --arm options as [(label, [folder, ...])] and the baseline's label, or
    ([], None) when no --arm was given. Raises ValueError with the message to
    exit on.

    Positional folders and --arm do not mix. An arm's folders are pooled per
    interview — each is taken to be the same measurement made again — while a
    positional folder is a run of its own. Pooled, it would quietly become some
    arm's replicate; kept apart, one run would be set against replicate means as
    if the two were the same kind of figure. Neither is what the command line
    says, so it is refused rather than guessed.
    """
    specs = list(getattr(args, "arm", None) or [])
    baseline = getattr(args, "baseline", None)
    if not specs:
        if baseline is not None or getattr(args, "arms_csv", None) is not None:
            raise ValueError("--baseline and --arms-csv compare arms; give each arm as "
                             "--arm LABEL=FOLDER[,FOLDER...]")
        return [], None
    if getattr(args, "folders", None):
        raise ValueError(
            f"coded folders go either positionally or in --arm, not both "
            f"({' '.join(args.folders)} given positionally). An arm's folders are "
            f"pooled per interview as replicates of one configuration, and a "
            f"positional folder is a run of its own. Put it in an arm — "
            f"--arm NAME={args.folders[0]} — or drop --arm.")
    if getattr(args, "reference_only", False):
        raise ValueError("--reference-only reads no codings; drop --arm or drop "
                         "--reference-only")
    if getattr(args, "all_interviews", False):
        raise ValueError("--all-interviews cannot be used with --arm: arms are compared "
                         "interview by interview, so only an interview coded in every "
                         "folder of every arm can be compared at all")
    arms: List[Tuple[str, List[str]]] = []
    where: Dict[Path, str] = {}
    for spec in specs:
        label, sep, rest = spec.partition("=")
        label = label.strip()
        folders = [f.strip() for f in rest.split(",") if f.strip()]
        if not sep or not label or not folders:
            raise ValueError(f"--arm {spec!r}: write it as LABEL=FOLDER[,FOLDER...], "
                             f"e.g. --arm plain=coded_run1,coded_run2")
        earlier = next((fs for a, fs in arms if a == label), None)
        if earlier is not None:
            raise ValueError(f"--arm {label!r} is given twice. The replicates of one arm "
                             f"go in one --arm, separated by commas: "
                             f"--arm {label}={','.join(earlier + folders)}")
        for f in folders:
            key = Path(f).resolve()
            if key in where:
                both = (f"twice in arm {label!r}" if where[key] == label
                        else f"in arm {where[key]!r} and in arm {label!r}")
                raise ValueError(f"{f} is given {both}. A folder is one run: it can be "
                                 f"one replicate of one arm, and counting it twice would "
                                 f"invent a replicate that agrees with itself perfectly.")
            where[key] = label
        arms.append((label, folders))
    labels = [a for a, _ in arms]
    if baseline is None:
        baseline = labels[0]
    elif baseline not in labels:
        raise ValueError(f"--baseline {baseline!r} names no arm; the arms are "
                         f"{', '.join(labels)}")
    return arms, baseline


def load_arms(arms: List[Tuple[str, List[str]]], transcripts: Optional[Path],
              cache: Dict[Path, Tuple[List[vc.Turn], str]],
              require_transcripts: bool) -> List[Tuple[str, List[Run]]]:
    """Each arm's folders, loaded exactly as a positional folder is.

    A folder with no coding in it is refused, not dropped. Dropped, it would
    leave its arm one replicate short with nothing on the page to say so, and an
    arm run twice would be reported as run once.
    """
    out = []
    for label, folders in arms:
        runs = [load_run(f, transcripts, cache, require_transcripts) for f in folders]
        empty = [f for f, r in zip(folders, runs) if not r.codings]
        if empty:
            sys.exit(f"arm {label}: no codings found in {' '.join(empty)}. Every folder "
                     f"of an arm is a replicate of the others; drop it from --arm, or "
                     f"run it first.")
        out.append((label, runs))
    return out


def arm_labels(arm_runs: List[Tuple[str, List[Run]]]) -> List[str]:
    """One label per folder, arm first: `plain [coded_p1]`.

    The arm is what the comparison is about, and replicates of one arm hold one
    model id by design, so run_labels would name them by folder alone. Indexed,
    like run_labels, so two folders of one basename never read as one.
    """
    out = [f"{label} [{r.name}]" for label, runs in arm_runs for r in runs]
    seen: Dict[str, int] = {}
    for i, lab in enumerate(out):
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            out[i] = f"{lab} ({seen[lab]})"
    return out


def common_interviews(coded: Dict[str, set], on_disk: Optional[Dict[str, set]] = None
                      ) -> dict:
    """The interviews every folder of every arm coded, and why each other one is out.

    `coded` maps a folder's label to the interviews it holds a coding with at
    least one finding for — what load_run keeps. `on_disk` maps it to every
    coding file in the folder, which is how a coding with NO finding is told
    apart from no coding at all: load_run leaves the first out of every table,
    and an interview left out because one replicate found nothing in it is a
    different gap from one a replicate never reached.
    """
    on_disk = on_disk or {}
    every = sorted(set().union(*coded.values()), key=vc.natural_key) if coded else []
    shared = set.intersection(*(set(v) for v in coded.values())) if coded else set()
    no_coding: Dict[str, List[str]] = {}
    no_finding: Dict[str, List[str]] = {}
    for label, ids in coded.items():
        gone = [i for i in every if i not in ids]
        empty = [i for i in gone if i in on_disk.get(label, set())]
        absent = [i for i in gone if i not in on_disk.get(label, set())]
        if absent:
            no_coding[label] = absent
        if empty:
            no_finding[label] = empty
    return {"interviews": [i for i in every if i in shared],
            "left_out": [i for i in every if i not in shared],
            "no_coding": no_coding, "no_finding": no_finding}


def restrict_arms(arm_runs: List[Tuple[str, List[Run]]], labels: List[str]) -> dict:
    """Keep, in every folder, only the interviews every folder of every arm coded,
    and return common_interviews()'s account of the rest, keyed by `labels`."""
    runs = [r for _, rs in arm_runs for r in rs]
    coded = {lab: set(r.codings) for lab, r in zip(labels, runs)}
    on_disk = {lab: ({vc.base_id(Path(f).stem) for f in coded_files(r.path)}
                     if r.path.is_dir() else set())
               for lab, r in zip(labels, runs)}
    common = common_interviews(coded, on_disk)
    keep = set(common["interviews"])
    for r in runs:
        for iid in [i for i in r.codings if i not in keep]:
            r.codings.pop(iid)
            r.left_out.append(iid)
    return common


def print_arm_interviews(common: dict) -> None:
    n, out = len(common["interviews"]), common["left_out"]
    print(f"\n  arms compared on the {n} interview(s) coded in every folder of every arm"
          + (f"; left out: {', '.join(out)}" if out else ""))
    for label, ids in common["no_coding"].items():
        print(f"    {label} has no coding for {', '.join(ids)}")
    for label, ids in common["no_finding"].items():
        print(f"    {label} coded {', '.join(ids)} but found nothing, and a coding with "
              f"no finding is in no table")


def _manifest_values(manifest: dict, key: str) -> List[str]:
    """Every value a manifest records for `key`: the folder's own, and each
    interview row's. A folder resumed after its prompt changed holds two prompts,
    and the folder-level hash names only the last."""
    vals = {manifest.get(key)}
    rows = manifest.get("interviews")
    if isinstance(rows, list):
        vals |= {r.get(key) for r in rows if isinstance(r, dict)}
    return sorted(str(v) for v in vals if v)


_ARM_PROVENANCE = (("model", "model"), ("prompt_sha256", "prompt"),
                   ("study_config_sha256", "study config"))


def arm_manifest_warnings(label: str, runs: List[Run]) -> List[str]:
    """Whether an arm's folders are, as far as their manifests say, one
    configuration run again.

    A warning, not a refusal. Replicates of a model that changed under its id,
    or of a prompt edited between two runs, are still worth comparing — but the
    spread between them is then configuration as well as noise, and the noise
    floor below is higher than the model's own by however much that is.
    """
    out = []
    bare = [r.name for r in runs if not r.manifest]
    if bare and len(runs) > 1:
        out.append(f"arm {label}: no run manifest in {', '.join(bare)}, so nothing "
                   f"shows {'it is a replicate' if len(bare) == 1 else 'they are replicates'} "
                   f"of the rest of the arm")
    for key, what in _ARM_PROVENANCE:
        per = [(r.name, _manifest_values(r.manifest, key)) for r in runs if r.manifest]
        if len({v for _, vs in per for v in vs}) < 2:
            continue
        short = (lambda v: v) if key == "model" else (lambda v: v[:12])
        detail = "; ".join(f"{name} {', '.join(short(v) for v in vs) or 'not recorded'}"
                           for name, vs in per)
        out.append(f"arm {label}: its folders were not all coded under one {what} "
                   f"({detail}). They are compared as replicates all the same, so the "
                   f"replicate SD counts that difference as noise.")
    return out


def _arm_provenance(runs: List[Run], key: str) -> str:
    vals = sorted({v for r in runs for v in _manifest_values(r.manifest, key)})
    if not vals:
        return "(not recorded)"
    if len(vals) > 1:
        return f"({len(vals)} different)"
    return vals[0] if key == "model" else vals[0][:12]


def folder_metrics(run: Run, ref: Optional[dict]) -> Dict[str, Dict[str, Optional[float]]]:
    """{metric: {interview: value}} for one folder, over ARM_METRICS.

    The reference-free figures are the scorecard's own arithmetic — interview_counts
    and card_figures with no human side — over the hits load_run located, so an
    arm's share of speech is the figure the scorecard prints for the same run.
    vc.respondent_coverage computes the same union, and would locate every
    quotation a second time to do it. With a reference, the rest are read from
    that run's per-interview scorecard; an interview the reference does not
    cover has none of them.
    """
    rows = {r["interview_id"]: r
            for r in (((ref or {}).get("scorecard") or {}).get("per_interview") or [])}
    out: Dict[str, Dict[str, Optional[float]]] = {k: {} for k, *_ in ARM_METRICS}
    for iid, c in run.codings.items():
        model_hits = [(f, h) for f, h in zip(c.findings, c.hits)
                      if h is not None and h.role == "respondent"]
        fig = card_figures(interview_counts(c.turns, [], model_hits))
        row = rows.get(iid)
        for key, _, _, needs_reference in ARM_METRICS:
            if key == "findings":
                out[key][iid] = float(len(c.findings))
            elif not needs_reference:
                out[key][iid] = fig[key]
            else:
                out[key][iid] = None if row is None else row.get(key)
    return out


def pooled_sd(variances) -> Optional[float]:
    """The pooled replicate SD: the root of the mean per-interview variance. None
    with no interview that has a variance, which takes two replicates."""
    vs = list(variances)
    return math.sqrt(sum(vs) / len(vs)) if vs else None


def replicate_stats(values: Dict[str, List[Optional[float]]]) -> dict:
    """One arm, one figure: {interview: [value in each replicate]} summarised.

    An interview counts only where the figure exists in EVERY replicate. Averaging
    over the replicates where it happens to exist would compare an interview's
    mean of three runs with another's single run, and its variance with a
    variance that does not exist. Each variance is the sample variance between
    that interview's replicates (n - 1 in the denominator), so the pooled SD is
    the SD of one run about its configuration's mean on that interview.
    """
    means: Dict[str, float] = {}
    sds: Dict[str, float] = {}
    variances: List[float] = []
    for iid, vs in values.items():
        if not vs or any(v is None for v in vs):
            continue
        m = sum(vs) / len(vs)
        means[iid] = m
        if len(vs) >= 2:
            var = sum((v - m) ** 2 for v in vs) / (len(vs) - 1)
            variances.append(var)
            sds[iid] = math.sqrt(var)
    return {"replicates": max((len(v) for v in values.values()), default=0),
            "n": len(means), "undefined": len(values) - len(means),
            "mean": sum(means.values()) / len(means) if means else None,
            "sd": pooled_sd(variances), "means": means, "sd_by_interview": sds}


def combined_sigma(sds: List[Optional[float]]) -> Optional[float]:
    """The replicate noise of a comparison: the root mean square of the arms'
    pooled SDs, over the arms that have one. An arm run once has no SD and adds
    none, rather than a zero that would pretend it was perfectly repeatable."""
    have = [s for s in sds if s is not None]
    return math.sqrt(sum(s * s for s in have) / len(have)) if have else None


def sign_test(diffs: List[float]) -> Optional[float]:
    """Exact two-sided sign test, ties dropped: the probability of a split at
    least this lopsided between interviews above and below zero, if each were a
    coin toss. None when every difference is a tie, where there is no split.

    It asks about the direction only. Eight interviews all higher by a hair give
    p = 0.0078 however small the hair is, which is why it is printed beside the
    size of the difference and never instead of it.
    """
    up = sum(1 for d in diffs if d > SIGN_TIE)
    down = sum(1 for d in diffs if d < -SIGN_TIE)
    n = up + down
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(up, down) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def mean_ci(xs: List[float], reps: int = BOOTSTRAP_RESAMPLES,
            seed: int = 0) -> Optional[List[float]]:
    """95% percentile interval for the mean of `xs`, resampling its entries — here
    INTERVIEWS, for the reason bootstrap_ci gives. random.Random(seed), so the
    same differences always give the same interval. None with fewer than two."""
    if len(xs) < 2:
        return None
    rng = random.Random(seed)
    k = len(xs)
    means = [sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(reps)]
    return [_percentile(means, 2.5), _percentile(means, 97.5)]


def noise_verdict(mean_diff: Optional[float], sigma: Optional[float],
                  n: int, ci: Optional[List[float]] = None
                  ) -> Tuple[Optional[float], Optional[str]]:
    """(minimum detectable effect, verdict) for a mean difference over n interviews.

    The MDE is NOISE_Z * sigma / sqrt(n): the smallest true difference a design
    of n interviews finds 80% of the time at the 5% level, when sigma / sqrt(n)
    is the standard error of the mean difference. That holds for two arms of two
    replicates each: one interview's difference of two means of two runs has
    variance sigma^2/2 + sigma^2/2. More replicates make the rule conservative;
    an arm run once beside one run twice makes it somewhat optimistic, and it is
    printed as the rule it is, not as a test. No verdict without a sigma — an arm
    run once has no noise floor to measure against — or without an interview.

    The MDE sees only the replicate noise, which is one interview's runs
    scattering about their mean. It does not see interviews disagreeing with
    each other about the effect, and they can: a window that lifts the long
    interviews and lowers the short ones has a mean difference well above any
    replicate noise and no direction a new set of interviews would keep. `ci`,
    the interval from resampling interviews, sees exactly that. A difference
    above the MDE whose interval takes in zero is VERDICT_SPREAD, not
    VERDICT_EXCEEDS. With no interval — one interview — the MDE rules alone.
    """
    if sigma is None or mean_diff is None or n <= 0:
        return None, None
    mde = NOISE_Z * sigma / math.sqrt(n)
    if abs(mean_diff) <= mde:
        return mde, VERDICT_WITHIN
    if ci is not None and ci[0] <= 0 <= ci[1]:
        return mde, VERDICT_SPREAD
    return mde, VERDICT_EXCEEDS


def paired_comparison(base: dict, other: dict, reps: int = BOOTSTRAP_RESAMPLES,
                      seed: int = 0) -> dict:
    """One arm against the baseline on one figure, from two replicate_stats().

    Paired over the interviews where both arms have the figure: each difference
    is the arm's replicate mean minus the baseline's on the SAME interview.
    """
    iids = [i for i in base["means"] if i in other["means"]]
    diffs = [other["means"][i] - base["means"][i] for i in iids]
    n = len(diffs)
    mean_diff = sum(diffs) / n if n else None
    sigma = combined_sigma([base["sd"], other["sd"]])
    ci = mean_ci(diffs, reps, seed)
    mde, verdict = noise_verdict(mean_diff, sigma, n, ci)
    return {"n": n, "mean_diff": mean_diff, "ci": ci,
            "sign_p": sign_test(diffs),
            "above": sum(1 for d in diffs if d > SIGN_TIE),
            "below": sum(1 for d in diffs if d < -SIGN_TIE),
            "sigma": sigma, "mde": mde, "verdict": verdict,
            "differences": dict(zip(iids, diffs))}


def compare_arms(values: Dict[str, Dict[str, Dict[str, List[Optional[float]]]]],
                 baseline: str, metrics: List[str]) -> dict:
    """{arm: {metric: {interview: [value per replicate]}}} -> every arm's summary,
    and every other arm paired against the baseline. Arms keep their order."""
    per_arm = {arm: {m: replicate_stats(vals.get(m) or {}) for m in metrics}
               for arm, vals in values.items()}
    pairs = {arm: {m: paired_comparison(per_arm[baseline][m], per_arm[arm][m])
                   for m in metrics}
             for arm in values if arm != baseline}
    return {"baseline": baseline, "metrics": list(metrics), "per_arm": per_arm,
            "pairs": pairs}


def folder_cells(run: Run, ref: Optional[dict]) -> Dict[str, Tuple[float, ...]]:
    """{interview: (respondent, human, model, shared characters)} for one folder,
    read from its per-interview scorecard. Empty without a reference."""
    rows = ((ref or {}).get("scorecard") or {}).get("per_interview") or []
    return {r["interview_id"]: tuple(float(r.get(k) or 0) for k in _CELLS)
            for r in rows if r.get("interview_id") in run.codings}


def arm_cells(per_folder: List[Dict[str, Tuple[float, ...]]],
              interviews: List[str]) -> Dict[str, Tuple[float, ...]]:
    """An arm's cells per interview: the mean over its replicates, on the
    interviews where every replicate has them, as replicate_stats takes a figure
    only where every replicate has it. Means rather than sums keep the table at
    one run's scale, so the 0.5 that Q adds to each cell weighs what it weighs
    in one run."""
    out: Dict[str, Tuple[float, ...]] = {}
    for iid in interviews:
        got = [pf.get(iid) for pf in per_folder]
        if got and all(g is not None for g in got):
            out[iid] = tuple(sum(xs) / len(got) for xs in zip(*got))
    return out


def pooled_figures(cells: List[Tuple[float, ...]]) -> Dict[str, Optional[float]]:
    """ARM_POOLED's figures from these interviews' cells, summed first."""
    n, h, m, s = (sum(c[i] for c in cells) for i in range(len(_CELLS)))
    w = where_figures(n, h, m, s)
    return {key: w[src] for key, _, _, src in ARM_POOLED}


def pooled_comparison(base: Dict[str, Tuple[float, ...]],
                      other: Dict[str, Tuple[float, ...]],
                      reps: int = BOOTSTRAP_RESAMPLES, seed: int = 0,
                      figures=pooled_figures) -> Dict[str, dict]:
    """ARM_POOLED for one arm against the baseline, in paired_comparison's shape.
    `figures` reads the figures off a list of cells; union_report passes its own.

    Over the interviews both arms have cells for. The interval resamples those
    INTERVIEWS, drawing the same ones for both arms — paired, as the
    per-interview differences are — and recomputes both pooled figures from each
    draw. There is no replicate SD of a pooled figure, which is one number per
    run rather than one per interview, so no σ, MDE or sign test either: the
    verdict is the interval's alone. It already carries the replicate noise —
    each interview's cells are its runs averaged, and how far those land from
    the arm's effect on that interview is part of the scatter resampling sees.
    """
    iids = [i for i in base if i in other]
    k = len(iids)
    b = figures([base[i] for i in iids])
    a = figures([other[i] for i in iids])
    draws: Dict[str, List[float]] = {key: [] for key in b}
    if k >= 2:
        rng = random.Random(seed)
        for _ in range(reps):
            pick = [iids[rng.randrange(k)] for _ in range(k)]
            fb = figures([base[i] for i in pick])
            fa = figures([other[i] for i in pick])
            for key, vals in draws.items():
                if fa[key] is not None and fb[key] is not None:
                    vals.append(fa[key] - fb[key])
    out = {}
    for key, vals in draws.items():
        diff = None if a[key] is None or b[key] is None else a[key] - b[key]
        ci = [_percentile(vals, 2.5), _percentile(vals, 97.5)] if vals else None
        out[key] = _run_level_pair(k, diff, ci)
    return out


def compare_pooled(cells: Dict[str, Dict[str, Tuple[float, ...]]], baseline: str) -> dict:
    """{arm: {interview: cells}} -> each arm's pooled figures, in replicate_stats'
    shape with no SD, and every other arm paired against the baseline."""
    per_arm = {arm: {key: {"mean": v, "sd": None, "n": len(c)}
                     for key, v in pooled_figures(list(c.values())).items()}
               for arm, c in cells.items()}
    pairs = {arm: pooled_comparison(cells[baseline], c)
             for arm, c in cells.items() if arm != baseline}
    return {"per_arm": per_arm, "pairs": pairs}


def folder_labels(ref: Optional[dict]) -> Dict[Tuple[str, int], Tuple[str, str, str]]:
    """{(interview, segment): (human code, human category, model code)} for the
    human segments one folder's quotations cover enough of to label."""
    return {(iid, k): (code, cat, lab)
            for iid, k, code, cat, lab in ((ref or {}).get("content_labels") or [])}


def _content_ami(labels: Dict[Tuple[str, int], Tuple[str, str, str]],
                 keys: List[Tuple[str, int]], side: str) -> Optional[float]:
    """AMI between the human's code or category and the model's code, over `keys`
    — each segment as often as it is listed — leaving out segments with no human
    label on that side."""
    i = 1 if side == "category" else 0
    rows = [labels[k] for k in keys if labels[k][i]]
    return adjusted_mutual_info([r[i] for r in rows], [r[2] for r in rows])


def _mean_or_none(xs: List[Optional[float]]) -> Optional[float]:
    return None if not xs or any(x is None for x in xs) else sum(xs) / len(xs)


def _run_level_pair(n: int, diff: Optional[float], ci: Optional[List[float]]) -> dict:
    """A comparison of one-per-run figures, in paired_comparison's shape: no sign
    test, σ or MDE, and the verdict the interval's alone."""
    verdict = (None if diff is None or ci is None else
               VERDICT_WITHIN if ci[0] <= 0 <= ci[1] else VERDICT_EXCEEDS)
    return {"n": n, "mean_diff": diff, "ci": ci, "sign_p": None, "above": None,
            "below": None, "sigma": None, "mde": None, "verdict": verdict,
            "differences": {}}


def compare_content(labels: Dict[str, List[Dict[Tuple[str, int], Tuple[str, str, str]]]],
                    baseline: str, reps: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> dict:
    """ARM_CONTENT: {arm: [folder_labels() per replicate]} -> each arm's AMI on the
    shared segments (the mean of its replicates'), each other arm against the
    baseline, and how many segments were shared.

    Shared means labelled in every folder of every arm, so every arm is scored on
    one set of segments. The interval resamples INTERVIEWS — each drawn
    interview brings all its shared segments — and recomputes every folder's AMI
    from the draw, the same draw for every arm.
    """
    every = [d for ds in labels.values() for d in ds]
    keys = set(every[0]) if every else set()
    for d in every[1:]:
        keys &= set(d)
    keys = sorted(keys, key=lambda k: (vc.natural_key(k[0]), k[1]))
    by_iv: Dict[str, List[Tuple[str, int]]] = {}
    for k in keys:
        by_iv.setdefault(k[0], []).append(k)
    ivs = list(by_iv)

    def values(pick):
        return {arm: {key: _mean_or_none([_content_ami(d, pick, side) for d in ds])
                      for key, _, _, side in ARM_CONTENT}
                for arm, ds in labels.items()}

    obs = values(keys)
    draws = {arm: {key: [] for key, *_ in ARM_CONTENT} for arm in labels if arm != baseline}
    if len(ivs) >= 2 and draws:
        rng = random.Random(seed)
        for _ in range(reps):
            v = values([k for _ in ivs for k in by_iv[ivs[rng.randrange(len(ivs))]]])
            for arm, figs in draws.items():
                for key, got in figs.items():
                    if v[arm][key] is not None and v[baseline][key] is not None:
                        got.append(v[arm][key] - v[baseline][key])
    pairs = {}
    for arm, figs in draws.items():
        pairs[arm] = {}
        for key, got in figs.items():
            a, b = obs[arm][key], obs[baseline][key]
            ci = [_percentile(got, 2.5), _percentile(got, 97.5)] if got else None
            pairs[arm][key] = _run_level_pair(len(ivs), None if a is None or b is None
                                              else a - b, ci)
    shared = {"segments": len(keys), "interviews": len(ivs),
              "with_category": sum(1 for k in keys if every[0][k][1]),
              "with_code": sum(1 for k in keys if every[0][k][0])}
    return {"per_arm": {arm: {key: {"mean": v, "sd": None, "n": len(keys)}
                              for key, v in figs.items()} for arm, figs in obs.items()},
            "pairs": pairs, "shared": shared}


def _names_folder(recorded, run: Run) -> bool:
    """Does a folder path a manifest recorded name this run's folder?

    Recorded as typed, relative to wherever stage 1 was run. Resolved against
    the working directory first; failing that, its last two parts are matched,
    which is what survives running the comparison from somewhere else.
    """
    if not recorded:
        return False
    rec = Path(str(recorded))
    here = run.path.resolve()
    return rec.resolve() == here or rec.parts[-2:] == here.parts[-2:]


def arm_parents(arm_runs: List[Tuple[str, List[Run]]]) -> Dict[str, str]:
    """{arm: the arm its folders are gap rounds of} — every folder of the one
    derived (manifest `derived_from`, written by --fill-gaps-only) from a
    folder of the other.

    A gap round keeps its first round's findings and quotes only stretches no
    first-round quote covered. On a segment the first round already labelled,
    the finding covering most of it is still the first round's, so a gap arm's
    shared-segment labels are its parent's own.
    """
    out = {}
    for label, runs in arm_runs:
        for other, parents in arm_runs:
            if other != label and runs and all(
                    any(_names_folder((r.manifest.get("derived_from") or {}).get("folder"), o)
                        for o in parents) for r in runs):
                out[label] = other
                break
    return out


def arms_report(arm_runs: List[Tuple[str, List[Run]]], refs: Dict[str, dict],
                common: dict, baseline: str, with_reference: bool) -> dict:
    """Everything --arm prints and writes: who is in each arm, which interviews,
    and compare_arms() over them — with a reference, then ARM_POOLED and
    ARM_CONTENT as well, appended to the same metrics so the table and
    --arms-csv carry them."""
    metrics = [k for k, _, _, needs_reference in ARM_METRICS
               if with_reference or not needs_reference]
    values: Dict[str, Dict[str, Dict[str, List[Optional[float]]]]] = {}
    for label, runs in arm_runs:
        per_folder = [folder_metrics(r, refs.get(str(r.path))) for r in runs]
        values[label] = {m: {i: [pf[m].get(i) for pf in per_folder]
                             for i in common["interviews"]} for m in metrics}
    out = compare_arms(values, baseline, metrics)
    if with_reference:
        pooled = compare_pooled(
            {label: arm_cells([folder_cells(r, refs.get(str(r.path))) for r in runs],
                              common["interviews"])
             for label, runs in arm_runs}, baseline)
        out["metrics"] += [k for k, *_ in ARM_POOLED]
        for arm, figs in pooled["per_arm"].items():
            out["per_arm"][arm].update(figs)
        for arm, figs in pooled["pairs"].items():
            out["pairs"][arm].update(figs)
        content = compare_content(
            {label: [folder_labels(refs.get(str(r.path))) for r in runs]
             for label, runs in arm_runs}, baseline)
        # A row only where some arm has the figure: a reference without
        # categories has no AMI by category to compare.
        keep = [k for k, *_ in ARM_CONTENT
                if any(figs[k]["mean"] is not None for figs in content["per_arm"].values())]
        out["metrics"] += keep
        for arm, figs in content["per_arm"].items():
            out["per_arm"][arm].update({k: figs[k] for k in keep})
        for arm, figs in content["pairs"].items():
            out["pairs"][arm].update({k: figs[k] for k in keep})
        out["content_shared"] = content["shared"] if keep else None
        # A gap arm against the coding it was run on compares that coding with
        # itself on these rows: its +0.000 with a zero-width interval is the
        # design, and a verdict would present it as a finding.
        parents = arm_parents(arm_runs)
        out["parents"] = parents
        for arm in out["pairs"]:
            if parents.get(arm) == baseline or parents.get(baseline) == arm:
                for k in keep:
                    out["pairs"][arm][k]["verdict"] = VERDICT_INHERITED
    out.update(
        arms=[{"label": label, "folders": [str(r.path) for r in runs],
               "names": [r.name for r in runs], "replicates": len(runs),
               "model": _arm_provenance(runs, "model"),
               "prompt_sha256": _arm_provenance(runs, "prompt_sha256")}
              for label, runs in arm_runs],
        interviews=common["interviews"], left_out=common["left_out"],
        no_coding=common["no_coding"], no_finding=common["no_finding"])
    return out


def _arm_num(kind: str, x: Optional[float], signed: bool = False) -> str:
    """A figure as ARM_METRICS says it prints. Shares and their differences are in
    percentage points, so the two read in one unit."""
    if x is None:
        return "—"
    if kind == "points":
        x, nd = 100 * x, 1
    else:
        nd = {"coef": 3, "rate": 2}.get(kind, 1)
    return f"{x:{'+' if signed else ''}.{nd}f}"


def _p_value(p: Optional[float]) -> str:
    if p is None:
        return "—"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def print_arms(result: dict) -> None:
    """The arms, each arm's replicate noise, and each arm against the baseline."""
    names = {k: (name, kind) for k, name, kind, _ in ARM_METRICS + ARM_POOLED + ARM_CONTENT}
    base = result["baseline"]
    arms = result["arms"]
    reps = {a["label"]: a["replicates"] for a in arms}
    n_iv = len(result["interviews"])
    print("\n=== arms — replicates of one configuration, compared interview by "
          "interview ===\n")
    rows = [[a["label"] + (" (baseline)" if a["label"] == base else ""), a["replicates"],
             a["model"], a["prompt_sha256"], ", ".join(a["names"])] for a in arms]
    print("  " + _table(rows, ["arm", "replicates", "model", "prompt", "folders"]
                        ).replace("\n", "\n  "))
    print(f"\n  over the {n_iv} interview{'' if n_iv == 1 else 's'} coded in every "
          f"folder of every arm")
    sh = result.get("content_shared")
    if sh:
        print(f"  AMI rows: over the {sh['segments']} human segment(s) in "
              f"{sh['interviews']} interview(s) that every folder of every arm\n"
              f"  quoted enough of to label ({sh['with_category']} with a category, "
              f"{sh['with_code']} with a code)")
    print()

    print("  per arm — the mean over interviews of each interview's replicate mean, and"
          "\n  the replicate SD: how far apart runs of one configuration land on one"
          "\n  interview\n")
    head = ["metric"]
    for a in arms:
        head += [a["label"], "rep. SD"]
    rows = []
    for m in result["metrics"]:
        name, kind = names[m]
        row = [name]
        for a in arms:
            st = result["per_arm"][a["label"]][m]
            row += [_arm_num(kind, st["mean"]), _arm_num(kind, st["sd"])]
        rows.append(row)
    print("  " + _table(rows, head).replace("\n", "\n  "))

    if not result["pairs"]:
        print("\n  One arm: nothing to compare it with. Its replicate SD is the noise any"
              "\n  comparison against it will have to clear.")
    short = []
    for arm, by_metric in result["pairs"].items():
        print(f"\n  {arm} - {base}, paired interview by interview "
              f"({reps[arm]} replicate{'' if reps[arm] == 1 else 's'} against "
              f"{reps[base]})\n")
        rows = []
        for m in result["metrics"]:
            name, kind = names[m]
            r = by_metric[m]
            ci = r["ci"]
            rows.append([name, r["n"], _arm_num(kind, r["mean_diff"], True),
                         (f"{_arm_num(kind, ci[0], True)} to {_arm_num(kind, ci[1], True)}"
                          if ci else "—"),
                         "—" if r["above"] is None else f"{r['above']}/{r['below']}",
                         _p_value(r["sign_p"]),
                         _arm_num(kind, r["sigma"]), _arm_num(kind, r["mde"]),
                         r["verdict"] or "—"])
            if r["n"] < n_iv:
                short.append(name)
        print("  " + _table(rows, ["metric", "n", "difference", "95% CI", "+/-", "sign p",
                                   "σ", "MDE", "verdict"]).replace("\n", "\n  "))
        if reps[arm] < 2 and reps[base] < 2:
            print(f"\n  ! {NO_NOISE_FLOOR}")
        else:
            blind = [names[m][0] for m in result["metrics"]
                     if by_metric[m]["sigma"] is None and m not in _ONE_PER_RUN]
            if blind:
                print(f"\n  ! no noise floor for {', '.join(blind)}: no interview has the "
                      f"figure in every replicate of an arm run twice")
    if short:
        print(f"\n  n is below {n_iv} where a figure is undefined on some interview in some"
              "\n  folder — Q or α where a side marked nothing or everything, a median with"
              "\n  no quotation, anything against the reference on an interview it does"
              "\n  not cover. Those interviews are left out of that figure only.")
    parents = result.get("parents") or {}
    if any(m in _CONTENT_KEYS for m in result["metrics"]) and parents:
        for arm, parent in sorted(parents.items()):
            print(f"\n  ! {arm} is a gap round of {parent}: on the segments every folder "
                  f"labelled, its\n    labels are {parent}'s own, so its AMI rows repeat "
                  f"{parent}'s. Its own labels are on\n    the segments only it reached, "
                  f"which the scorecard's AMI includes.")
    print("\n  rep. SD     — the pooled replicate SD: the root of the mean, over interviews,"
          "\n                of the variance between one arm's replicates on one interview."
          "\n                It is how far two runs of the same model and prompt land"
          "\n                apart on the same interview: the noise, not the model."
          "\n  difference  — the arm's replicate mean minus the baseline's on the same"
          "\n                interview, averaged over interviews. Each interview is its"
          "\n                own control. Shares and their differences are in points."
          f"\n  95% CI      — resampling interviews, {BOOTSTRAP_RESAMPLES} times."
          "\n  +/- sign p  — interviews where the arm came out above / below the baseline,"
          "\n                and the exact two-sided sign test on that split, ties dropped."
          "\n                It asks about the direction only, never the size."
          "\n  σ           — the comparison's replicate noise: the root mean square of the"
          "\n                replicate SDs of the arms that were run at least twice."
          f"\n  MDE         — {NOISE_Z} σ / √n, the minimum detectable effect of this design:"
          "\n                the smallest true difference n interviews show 80% of the time"
          "\n                at the 5% level. Only more interviews lower it; more replicates"
          "\n                make σ better known, not smaller."
          f"\n  verdict     — '{VERDICT_EXCEEDS}' when the difference is larger than the MDE"
          "\n                AND its 95% CI leaves out zero."
          f"\n                '{VERDICT_SPREAD}' when it is larger than the MDE but the"
          "\n                CI takes in zero: more than two runs of one configuration"
          "\n                differ by, but not consistent across interviews — another"
          "\n                set of them could average zero. Read the +/- split and"
          "\n                the CI."
          f"\n                '{VERDICT_WITHIN}' is a difference replicate noise alone could"
          "\n                produce: not evidence of no effect, but a design too small to"
          "\n                tell an effect of that size from none.")
    if any(m in _POOLED_KEYS for m in result["metrics"]):
        print("  above chance — specificity less its value for the same amount placed"
              "\n                 at random, 1 - the model's share: 0 is random placement."
              "\n                 Its ceiling is the model's share while the model marks"
              "\n                 less than the human, so an arm that codes more can raise"
              "\n                 it with placement no better: read it beside the share."
              "\n                 α normalised is the same excess over its own ceiling —"
              "\n                 the purity of what the model marked — and falls when"
              "\n                 added text is less pure than the first. Placement is"
              "\n                 compared on Q, which the amounts do not move."
              "\n  pooled       — computed once from the characters summed over interviews,"
              "\n                 not averaged per interview. Q and specificity rest on the"
              "\n                 text the human left unmarked, which is little per"
              "\n                 interview when the human marks most of the speech, so"
              "\n                 the per-interview figures swing; the pooled ones do not."
              "\n                 The CI resamples interviews, the same draw for both arms."
              "\n                 A pooled figure has no replicate SD, so no σ or MDE: its"
              f"\n                 verdict is the CI's alone — '{VERDICT_EXCEEDS}' when it"
              "\n                 leaves out zero — and the CI already carries the"
              "\n                 replicate noise, since each interview's difference"
              "\n                 contains it.")
    if any(m in _CONTENT_KEYS for m in result["metrics"]):
        print("  shared       — AMI between the human's label for a segment and the code"
              "\n                 of the model finding covering most of it, over only the"
              "\n                 segments every folder of every arm labelled, each"
              "\n                 arm's the mean of its replicates. The scorecard's AMI is"
              "\n                 over whatever each run covered, and an arm that codes"
              "\n                 more reaches the segments the others skipped, so it is"
              "\n                 scored on a different, harder set. Like the pooled"
              "\n                 rows: one value per run, a CI resampling interviews the"
              "\n                 same way for every arm, and the CI's verdict. 0 is"
              "\n                 chance, 1 the same partition.")
    if any(r.get("verdict") == VERDICT_INHERITED
           for by_metric in result["pairs"].values() for r in by_metric.values()):
        print(f"  {VERDICT_INHERITED:<12} — the verdict on a shared AMI row between a gap round"
              "\n                 and the coding it was run on: the one compares that"
              "\n                 coding with itself there, and its zero is the design.")


def write_arms_csv(target: Path, result: dict) -> int:
    """One row per (arm, metric) against the baseline, under ARMS_CSV_COLUMNS.
    Figures, never text, like --per-interview. Shares are fractions, as there.
    An empty verdict is no verdict: no noise floor to judge against. A pooled
    metric (ARM_POOLED) has no sign test, σ or MDE, and those cells are empty.
    Returns the number of rows."""
    rnd = lambda x: None if x is None else round(x, 4)
    rows = 0
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(ARMS_CSV_COLUMNS)
        for arm, by_metric in result["pairs"].items():
            for m in result["metrics"]:
                r = by_metric[m]
                ci = r["ci"] or [None, None]
                w.writerow([arm, result["baseline"], m, r["n"], rnd(r["mean_diff"]),
                            rnd(ci[0]), rnd(ci[1]), r["sign_p"], rnd(r["sigma"]),
                            rnd(r["mde"]), r["verdict"] or ""])
                rows += 1
    return rows


# --------------------------------------------------------------------------- #
# The union of an arm's replicates
#
# Everything above averages an arm's replicates: each is the same measurement
# made again. Read as a UNION they are one coding made in several passes, and a
# human segment is found when any pass quotes it. Two things come out of that
# reading which the averages cannot give:
#
#   stability  whether the segments one run misses are the segments every run
#              misses. Misses that repeat are the frame's or the prompt's, and
#              another run will not find them; misses that do not are sampling,
#              and another run finds some.
#   the union  what a second whole coding buys, beside what it costs. It can
#              only add text, so recall, coverage and the share coded can only
#              rise: it is an amount knob, like a gap round, and is read the
#              same way — on Q, which the amounts do not move.
#
# A union has no replicates of its own, so it has no replicate SD and no noise
# verdict. Its differences from one run carry an interval over interviews only.
# --------------------------------------------------------------------------- #

# The figures a union is set beside one run on: (key, name in the table, how it
# prints). The first and the last three are one value per run; the middle four
# are read off the interviews' cells, as ARM_POOLED's are.
UNION_FIGURES = [
    ("recall", "recall, %", "points"),
    ("text_coverage", "human-marked text also marked, %", "points"),
    ("model_share", "share of speech coded, %", "points"),
    ("q_pooled", "Yule's Q, pooled", "coef"),
    ("specificity_above_chance_pooled", "specificity above chance, pooled", "coef"),
    ("code_agreement", "same code as the human, %", "points"),
    ("ami_category", "AMI by category", "coef"),
    ("ami_code", "AMI by code", "coef"),
]


def _same_turns(a: List[vc.Turn], b: List[vc.Turn]) -> bool:
    return a is b or (len(a) == len(b) and all(
        (x.number, x.role, x.text) == (y.number, y.role, y.text) for x, y in zip(a, b)))


def union_run(label: str, runs: List[Run]) -> Tuple[Optional[Run], List[str]]:
    """An arm's replicates as ONE coding: per interview, every replicate's
    findings with their located spans, in replicate order. Returns (run, []),
    or (None, the interviews that stop it).

    A located span is a turn number and two offsets into that turn. Pooled, the
    spans of two replicates mean the same characters only when both were
    verified against the same turns, so an interview whose replicates read
    different transcripts refuses the union for the whole arm: a union over the
    rest would be of other interviews than the arm's own figures.
    """
    shared = [i for i in runs[0].codings if all(i in r.codings for r in runs[1:])]
    differ = [i for i in shared
              if not all(_same_turns(runs[0].codings[i].turns, r.codings[i].turns)
                         for r in runs[1:])]
    if differ:
        return None, differ
    name = f"{label} (union)"
    out = Run(name=name, path=Path(name), manifest={})
    for i in shared:
        parts = [r.codings[i] for r in runs]
        out.codings[i] = Coded(i, [f for c in parts for f in c.findings],
                               parts[0].transcript, parts[0].turns,
                               verif=[v for c in parts for v in c.verif],
                               hits=[h for c in parts for h in c.hits])
    return out, []


def union_stability(per_replicate: List[List[Tuple[str, int, bool, str]]],
                    reps: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> dict:
    """How an arm's replicates agree about WHICH human segments they find, from
    each replicate's reference_stats()['segment_matches'].

    found_by[j] is the number of segments exactly j replicates found, so
    found_by[0] is what every run missed and found_by[-1] what every run found.
    The union's recall is set between the two values the single runs' recalls
    allow: the highest of them, if the runs had missed the same segments, and
    1 - the product of their miss rates, if each had missed independently of
    the others. `misses_shared` is the share of one run's misses that every run
    makes: 1 is misses that are wholly systematic.

    `same_code` counts, among the segments every replicate found, those where
    every replicate's matching finding carries one code — the model's agreement
    with itself about a passage it found each time, in whatever frame the human
    coded. The gain's interval resamples INTERVIEWS, for the reason
    bootstrap_ci gives.
    """
    k = len(per_replicate)
    maps = [{(iid, pos): (bool(hit), code) for iid, pos, hit, code in rows}
            for rows in per_replicate]
    keys = set(maps[0]) if maps else set()
    for m in maps[1:]:
        keys &= set(m)
    n = len(keys)
    found_by = [0] * (k + 1)
    same_code = 0
    # per interview: segments, found by any replicate, found summed over replicates
    by_iv: Dict[str, List[int]] = {}
    for key in sorted(keys, key=lambda x: (vc.natural_key(x[0]), x[1])):
        got = [m[key] for m in maps]
        j = sum(1 for hit, _ in got if hit)
        found_by[j] += 1
        if j == k and len({code for _, code in got}) == 1:
            same_code += 1
        e = by_iv.setdefault(key[0], [0, 0, 0])
        e[0] += 1
        e[1] += j > 0
        e[2] += j
    out = {"replicates": k, "segments": n, "interviews": len(by_iv), "found_by": found_by,
           "found_by_every": found_by[k] if k else 0, "same_code": same_code,
           "recalls": [], "recall_one_run": None, "recall_union": None,
           "recall_if_same_misses": None, "recall_if_independent": None,
           "misses_shared": None, "gain": None, "gain_ci": None}
    if not n or not k:
        return out
    recalls = [sum(1 for key in keys if m[key][0]) / n for m in maps]
    one = sum(recalls) / k

    def gain(rows: List[List[int]]) -> Optional[float]:
        tot = sum(r[0] for r in rows)
        return (sum(r[1] for r in rows) - sum(r[2] for r in rows) / k) / tot if tot else None

    rows = list(by_iv.values())
    ci = None
    if len(rows) >= 2:
        rng = random.Random(seed)
        draws = [g for g in (gain([rows[rng.randrange(len(rows))] for _ in rows])
                             for _ in range(reps)) if g is not None]
        if draws:
            ci = [_percentile(draws, 2.5), _percentile(draws, 97.5)]
    out.update(recalls=recalls, recall_one_run=one, recall_union=1 - found_by[0] / n,
               recall_if_same_misses=max(recalls),
               recall_if_independent=1 - math.prod(1 - r for r in recalls),
               misses_shared=found_by[0] / (n * (1 - one)) if one < 1 else None,
               gain=gain(rows), gain_ci=ci)
    return out


def union_cell_figures(cells: List[Tuple[float, ...]]) -> Dict[str, Optional[float]]:
    """UNION_FIGURES' character figures from these interviews' cells, summed
    first: the share of the speech the model marked, the share of the human's
    marked text it also marked, and ARM_POOLED's two."""
    n, h, m, s = (sum(c[i] for c in cells) for i in range(len(_CELLS)))
    return {"text_coverage": s / h if h else None, "model_share": m / n if n else None,
            **pooled_figures(cells)}


def _union_label_figures(ref: dict) -> Dict[str, Optional[float]]:
    """UNION_FIGURES' label figures from one reference_stats(): the share of
    matched segments given the human's own code, where the frames are one, and
    the scorecard's AMI on each side."""
    content = (((ref.get("scorecard") or {}).get("pooled") or {}).get("content") or {})
    pairs = ref.get("code_pairs") or 0
    return {"code_agreement": ref.get("code_agree", 0) / pairs if pairs else None,
            "ami_category": (content.get("root") or {}).get("ami"),
            "ami_code": (content.get("fine") or {}).get("ami")}


def union_report(arm_runs: List[Tuple[str, List[Run]]], refs: Dict[str, dict],
                 segs_by_iid: Dict[str, List[RefSegment]], min_overlap: float,
                 same_frame: bool, category_map: Optional[Dict[str, List[str]]] = None,
                 outside: Optional[List[str]] = None) -> dict:
    """Every arm as one run and, where it has replicates, as their union.

    `one_run` is the arm at one run's scale, as the arms table has it: the
    character figures from its replicates' cells averaged per interview, the
    rest the mean of its replicates' own. `union` is reference_stats() over
    union_run() — the same arithmetic as any folder's, on the pooled findings —
    so a segment's code there is the code of the finding that overlaps it most,
    whichever replicate made it. `difference` is union minus one run, paired by
    interview where the figure comes from cells; recall's is
    union_stability()'s gain. The label figures have no interval: each is one
    value per run, taken over whatever that reading covered.
    """
    arms: Dict[str, dict] = {}
    for label, runs in arm_runs:
        own = [refs.get(str(r.path)) or {} for r in runs]
        interviews = sorted(set.intersection(*(set(r.codings) for r in runs)),
                            key=vc.natural_key)
        one_cells = arm_cells([folder_cells(r, ref) for r, ref in zip(runs, own)], interviews)
        labels = [_union_label_figures(ref) for ref in own]
        stability = union_stability([ref.get("segment_matches") or [] for ref in own])
        one = {"recall": stability["recall_one_run"],
               **union_cell_figures(list(one_cells.values())),
               **{key: _mean_or_none([lab[key] for lab in labels]) for key in labels[0]}}
        entry = {"replicates": len(runs), "folders": [r.name for r in runs],
                 "interviews": len(one_cells), "one_run": one, "union": None,
                 "difference": None, "stability": None, "transcripts_differ": []}
        arms[label] = entry
        if len(runs) < 2:
            continue
        merged, differ = union_run(label, runs)
        if merged is None:
            entry["transcripts_differ"] = differ
            continue
        ref = reference_stats(merged, segs_by_iid, min_overlap, same_frame,
                              category_map, outside)
        cells = folder_cells(merged, ref)
        entry["stability"] = stability
        entry["union"] = {"recall": stability["recall_union"],
                          **union_cell_figures(list(cells.values())),
                          **_union_label_figures(ref)}
        entry["difference"] = {
            "recall": {"mean_diff": stability["gain"], "ci": stability["gain_ci"]},
            **{key: {"mean_diff": r["mean_diff"], "ci": r["ci"]}
               for key, r in pooled_comparison(one_cells, cells,
                                               figures=union_cell_figures).items()}}
    return {"min_overlap": min_overlap, "arms": arms, "parents": arm_parents(arm_runs)}


def _found_by_names(k: int) -> List[str]:
    """What found_by[j] is called, from every replicate down to none."""
    if k == 2:
        return ["both runs", "one run", "neither"]
    return [f"all {k} runs"] + [f"{j} of {k}" for j in range(k - 1, 0, -1)] + ["none"]


def print_union(result: dict) -> None:
    """Each arm's replicates read as a union: which segments they agree on
    finding, and the union beside one run."""
    arms = result["arms"]
    have = {a: e for a, e in arms.items() if e["union"] is not None}
    if not have and not any(e["transcripts_differ"] for e in arms.values()):
        return
    print("\n=== the union of replicates — a human segment is found when ANY run of "
          "the arm quotes it ===")
    for label, e in arms.items():
        if e["transcripts_differ"]:
            ids = e["transcripts_differ"]
            print(f"\n  ! {label}: its replicates were checked against different transcripts "
                  f"in {len(ids)} interview(s) ({', '.join(ids[:6])}"
                  f"{'...' if len(ids) > 6 else ''}), so their spans cannot be pooled. "
                  f"No union for this arm.")
    if not have:
        return
    pct = lambda x: "—" if x is None else f"{100 * x:.1f}%"
    for label, e in have.items():
        st, k = e["stability"], e["replicates"]
        n = st["segments"]
        print(f"\n  {label}: {k} replicates, {n} human segment(s) in "
              f"{st['interviews']} interview(s)\n")
        rows = [[name, st["found_by"][j], pct(st["found_by"][j] / n if n else None)]
                for name, j in zip(_found_by_names(k), range(k, -1, -1))]
        print("  " + _table(rows, ["found by", "segments", "share"]).replace("\n", "\n  "))
        if not n:
            continue
        ci = st["gain_ci"]
        print(f"\n  recall of one run     {pct(st['recall_one_run'])}   "
              f"({', '.join(pct(r) for r in st['recalls'])})")
        print(f"  recall of the union   {pct(st['recall_union'])}   "
              f"({_arm_num('points', st['gain'], True)} points"
              + (f", 95% CI {_arm_num('points', ci[0], True)} to "
                 f"{_arm_num('points', ci[1], True)}" if ci else "") + ")")
        print(f"  bounds                {pct(st['recall_if_same_misses'])} had the runs missed "
              f"the same segments,\n                        "
              f"{pct(st['recall_if_independent'])} had each missed independently")
        if st["misses_shared"] is not None:
            print(f"  of the segments one run misses, {pct(st['misses_shared'])} are missed "
                  f"by every run")
        if st["found_by_every"]:
            print(f"  one code in every run on {st['same_code']} of the "
                  f"{st['found_by_every']} segment(s) every run found "
                  f"({pct(st['same_code'] / st['found_by_every'])})")

    names = {key: (name, kind) for key, name, kind in UNION_FIGURES}
    shown = [key for key, *_ in UNION_FIGURES
             if any(e[side] and e[side].get(key) is not None
                    for e in arms.values() for side in ("one_run", "union"))]
    print("\n  one run and the union, pooled over interviews\n")
    head = ["figure"]
    for label, e in arms.items():
        head += [label] + ([f"union of {e['replicates']}"] if e["union"] else [])
    rows = []
    for key in shown:
        name, kind = names[key]
        row = [name]
        for e in arms.values():
            row.append(_arm_num(kind, e["one_run"].get(key)))
            if e["union"]:
                row.append(_arm_num(kind, e["union"].get(key)))
        rows.append(row)
    print("  " + _table(rows, head).replace("\n", "\n  "))
    for label, e in have.items():
        print(f"\n  {label}: the union - one run, paired interview by interview\n")
        rows = []
        for key in shown:
            d = e["difference"].get(key)
            if d is None:
                continue
            name, kind = names[key]
            ci = d["ci"]
            rows.append([name, _arm_num(kind, d["mean_diff"], True),
                         (f"{_arm_num(kind, ci[0], True)} to {_arm_num(kind, ci[1], True)}"
                          if ci else "—")])
        print("  " + _table(rows, ["figure", "difference", "95% CI"]).replace("\n", "\n  "))
    for arm, parent in sorted((result.get("parents") or {}).items()):
        if parent in have:
            print(f"\n  ! {arm} is a gap round of {parent}: one run of {arm} and the union "
                  f"of {parent} are two\n    ways of going over an interview a second "
                  f"time. Read the two columns side by side.")
    print(f"\n  found by    — how many of the arm's runs quoted the segment, at the span"
          f"\n                overlap of {result['min_overlap']} every recall here uses."
          "\n  the union   — every run's findings taken together as one coding. It can"
          "\n                only add text: recall, the text also marked and the share"
          "\n                coded cannot fall, and rise for any added text, wherever"
          "\n                it lies. Whether the added text is the human's is read on"
          "\n                Q, which the amounts do not move."
          "\n  bounds      — the union's recall lies between the best single run's, when"
          "\n                the runs miss the same segments, and 1 - the product of"
          "\n                their miss rates, when each misses independently. Near"
          "\n                the first, the misses are the frame's or the prompt's and"
          "\n                another run will not find them."
          "\n  one code    — the model's agreement with itself on a segment it found in"
          "\n                every run: the code of the finding overlapping it most."
          "\n  one run     — the arm at one run's scale, as in the arms table: cells"
          "\n                averaged over its replicates per interview, the label"
          "\n                figures the mean of its replicates'."
          f"\n  95% CI      — resampling interviews, {BOOTSTRAP_RESAMPLES} times, the same"
          "\n                draw for both readings. A union has no replicates of its"
          "\n                own, so there is no replicate SD, MDE or verdict. The label"
          "\n                figures have no interval: each is over the segments that"
          "\n                reading covered, and the union covers more, and harder,"
          "\n                ones.")


# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """The command line. Separate from main() so that what it documents — the
    --per-interview header above all — can be checked without running anything."""
    ap = argparse.ArgumentParser(
        description="Compare several models' codings of the same interviews.")
    ap.add_argument("folders", nargs="*", help="coded folders, one per model")
    ap.add_argument("--transcripts", type=Path, action="append", default=[],
                    help="transcript folder (default: each run's own manifest). "
                         "With --reference-only, repeat it to compare renderings")
    ap.add_argument("--diagnose", action="store_true",
                    help="--reference-only: also say WHY the quotations that did not "
                         "locate did not — whether each is verbatim in another "
                         "interview (a wrong id join), or reworded from its own "
                         "(an edit after the coding), or made of words that are not "
                         "in that interview at all (another source entirely)")
    ap.add_argument("--reference-only", action="store_true",
                    help="no codings: locate the human quotations in each --transcripts "
                         "folder and report which rendering they were quoted from. "
                         "Prints counts only")
    ap.add_argument("--match", action="append", default=[], metavar="GLOB",
                    help="--reference-only: only transcript files matching this glob")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="--reference-only: skip transcript files matching this glob, "
                         "e.g. the translations shipped beside the originals")
    ap.add_argument("--reference", nargs="?", const="", metavar="FILE",
                    help="compare against human coding: bare flag uses the study's "
                         "declared reference, or give a CSV")
    ap.add_argument("--exact-reference", action="store_true",
                    help="with --reference: do not anchor an EDITED human quotation — "
                         "a filler dropped, a passage cut from the middle — at its "
                         "verbatim runs. It then counts as unlocated, and the text "
                         "under it as text the coder left unmarked. Report the "
                         "comparison both ways when the reference has many")
    ap.add_argument("--min-overlap", type=float, default=DEFAULT_MIN_OVERLAP,
                    help=f"span overlap counting as the same evidence "
                         f"(default {DEFAULT_MIN_OVERLAP})")
    ap.add_argument("--csv", type=Path, help="write one row per run")
    ap.add_argument("--json", type=Path, help="write the full comparison")
    ap.add_argument("--all-interviews", action="store_true",
                    help="with several runs, count each over every interview IT coded, "
                         "instead of only the interviews all runs coded")
    ap.add_argument("--ualpha-csv", type=Path, metavar="FILE",
                    help="with --reference: write the human and model spans in the "
                         "'unitizing format' of Krippendorff & Mathet's reference "
                         "software (uAlpha.jar), one file per run, so the published "
                         "|uα can be computed by the implementation its authors wrote")
    ap.add_argument("--per-interview", type=Path, metavar="FILE.csv",
                    help="with --reference: write the scorecard one row per (run, "
                         "interview), so a pooled figure can be traced to the "
                         "interviews that make it. Columns, in this order, which "
                         "later versions only ever append to: "
                         + ", ".join(PER_INTERVIEW_COLUMNS) + ". Shares are "
                         "fractions of that interview's respondent speech; an "
                         "empty cell is a figure undefined there (Q when one side "
                         "marked nothing or everything, a median with no items)")
    ap.add_argument("--arm", action="append", default=[],
                    metavar="LABEL=FOLDER[,FOLDER...]",
                    help="one configuration and its replicates: coded folders of the "
                         "same model under the same prompt, pooled per interview. "
                         "Repeat for each arm. Every arm is set against --baseline "
                         "interview by interview, beside the run-to-run noise its "
                         "replicates show. Replaces the positional folders; the two "
                         "do not mix")
    ap.add_argument("--baseline", metavar="LABEL",
                    help="with --arm: the arm the others are compared against "
                         "(default: the first --arm)")
    ap.add_argument("--arms-csv", type=Path, metavar="FILE",
                    help="with --arm: write one row per (arm, metric) against the "
                         "baseline. Columns, in this order: "
                         + ", ".join(ARMS_CSV_COLUMNS) + ". Shares are fractions; an "
                         "empty verdict is no noise floor to judge against")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    # After parsing, so --help still works with no study selected.
    vc.refuse_scaffold("compare codings")

    if not 0 < args.min_overlap <= 1:
        sys.exit("--min-overlap must be greater than 0 and at most 1")

    if args.ualpha_csv and args.reference is None:
        sys.exit("--ualpha-csv writes human and model spans side by side; it needs --reference")
    if args.per_interview and args.reference is None:
        sys.exit("--per-interview writes the scorecard against the human coding; "
                 "it needs --reference")
    try:
        arms, baseline = parse_arms(args)
    except ValueError as e:
        sys.exit(str(e))

    if args.reference_only:
        if args.folders:
            sys.exit("--reference-only reads no codings; drop the coded folders "
                     "or drop --reference-only")
        if not args.transcripts:
            sys.exit("--reference-only needs at least one --transcripts folder")
        for t in args.transcripts:
            if not t.is_dir():
                sys.exit(f"not a folder: {t}")
        ref = vc.STUDY.reference
        if ref is None:
            sys.exit(f"study {vc.STUDY.id!r} declares no reference coding; add a "
                     f"\"reference\" block to its study.json")
        segs = load_reference(ref, Path(args.reference) if args.reference else None)
        result = reference_locatability(segs, args.transcripts, args.match,
                                       args.exclude, args.diagnose)
        print_locatability(result, ref.label or str(ref.path))
        if args.csv:
            cols = ["folder", "transcripts", "ids_joined", "reference_ids", "segments",
                    "located", "located_pct"]
            with open(args.csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                for v in result["variants"]:
                    w.writerow([v[c] for c in cols])
            print(f"\nlocatability -> {args.csv}")
        if args.json:
            args.json.write_text(json.dumps({"study": vc.STUDY.id, "reference": str(ref.path),
                                             **result}, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
            print(f"detail       -> {args.json}")
        return

    if not args.folders and not arms:
        sys.exit("give one or more coded folders, or --reference-only")
    if args.diagnose:
        sys.exit("--diagnose explains a HUMAN reference that does not locate; "
                 "it belongs with --reference-only")
    if len(args.transcripts) > 1:
        sys.exit("--transcripts may be given more than once only with --reference-only")
    tdir = args.transcripts[0] if args.transcripts else None

    cache: Dict[Path, Tuple[List[vc.Turn], str]] = {}
    if arms:
        arm_runs = load_arms(arms, tdir, cache, args.reference is not None)
        runs = [r for _, rs in arm_runs for r in rs]
    else:
        runs = [load_run(f, tdir, cache, args.reference is not None)
               for f in args.folders]
        runs = [r for r in runs if r.codings]
        if not runs:
            sys.exit("no codings found in: " + " ".join(args.folders))

    codes = list(vc.SUBQ)
    labels = {c: vc.SUBQ_LABEL.get(c, "") for c in codes}
    if arms:
        # Before the positional intersection below, which then finds every run
        # on the same interviews and has nothing to say.
        folder_labels = arm_labels(arm_runs)
        common = restrict_arms(arm_runs, folder_labels)
        print_arm_interviews(common)
        if not common["interviews"]:
            sys.exit("no interview is coded in every folder of every arm, so there is "
                     "nothing to pair. Code the same interviews in each replicate.")
    # Models are compared on the interviews EVERY run coded. Each run's totals
    # over its own set made a model that failed an interview look better or worse
    # on a different denominator, and the table gave no sign which.
    shared = set.intersection(*(set(r.codings) for r in runs)) if len(runs) > 1 else set(runs[0].codings)
    if len(runs) > 1:
        every = sorted(set().union(*(set(r.codings) for r in runs)), key=vc.natural_key)
        if len(shared) != len(every):
            only = [i for i in every if i not in shared]
            missing = {r.name: [i for i in every if i not in r.codings] for r in runs}
            missing = {k: v for k, v in missing.items() if v}
            if args.all_interviews:
                print(f"  ! --all-interviews: {len(only)} interview(s) not coded by every "
                      f"run are counted in each run's own totals, so the runs are NOT on "
                      f"the same interviews: {', '.join(only[:6])}", file=sys.stderr)
            else:
                for r in runs:
                    for i in only:
                        if r.codings.pop(i, None) is not None:
                            r.left_out.append(i)
                print(f"\n  compared on the {len(shared)} interview(s) every run coded; left "
                      f"out: {', '.join(only)}")
                for name, ids in missing.items():
                    print(f"    {name} has no coding for {', '.join(ids)}")
                print("  (--all-interviews counts each run over its own set instead)")
    stats = [run_stats(r, codes) for r in runs]
    # Zipped, not looked up by name: stats and runs are built in one order, and
    # the folder basename two runs can share is not a key.
    for st, lab in zip(stats, folder_labels if arms else run_labels(runs)):
        st["label"] = lab
    check_comparable(stats)
    for label, rs in (arm_runs if arms else []):
        for w in arm_manifest_warnings(label, rs):
            print(f"\n  !! {w}", file=sys.stderr)

    refs: Dict[str, dict] = {}
    ref_meta = None
    ref_reading = None           # what reference_stats was called with, for the union
    if args.reference is not None:
        ref = vc.STUDY.reference
        if ref is None and not args.reference:
            sys.exit(f"study {vc.STUDY.id!r} declares no reference coding. Add a "
                     f"\"reference\" block to its study.json, or pass --reference FILE.")
        if ref is None:
            sys.exit("--reference FILE needs the study config to say which columns to "
                     "read: add a \"reference\" block with a \"columns\" map.")
        segs = load_reference(ref, Path(args.reference) if args.reference else None)

        coded_ids = sorted({i for r in runs for i in r.codings}, key=vc.natural_key)
        id_map = map_ids((s.ref_id for s in segs), coded_ids)
        by_iid: Dict[str, List[RefSegment]] = {}
        for s in segs:
            iid = id_map.get(s.ref_id)
            if iid:
                by_iid.setdefault(iid, []).append(s)

        # Locate every human quotation with the same machinery the models are held
        # to. The reference gets no free pass.
        for iid, group in by_iid.items():
            turns = next((r.codings[iid].turns for r in runs if iid in r.codings), [])
            locate_segments(group, turns, not args.exact_reference)
        every = [s for group in by_iid.values() for s in group]
        total = len(every)
        located = sum(1 for s in every if s.hit is not None)
        split = sum(1 for s in every if s.hit is None and s.parts and not s.pieced)
        edited = sum(1 for s in every if s.pieced)
        after_marks = sum(1 for s in every if s.marks_removed and (s.hit or s.parts))

        ref_codes = {s.code for s in segs if s.code}
        same_frame = bool(ref_codes) and ref_codes <= set(codes)
        if ref.frame and ((ref.frame == "study") != same_frame):
            print(f"\n  !! this study's config asserts reference.frame = {ref.frame!r}, "
                  f"but the file's codes {'are' if same_frame else 'are not'} the "
                  f"guide's codes. Believing the config here would compare labels "
                  f"that do not mean the same thing.", file=sys.stderr)

        per_code: Dict[str, int] = {}
        for iid, group in by_iid.items():
            for s in group:
                per_code[s.code] = per_code.get(s.code, 0) + 1
        ref_meta = {
            "label": ref.label,
            "path": str(ref.path),
            "segments": total,
            "interviews": len(by_iid),
            "located": located,
            "located_pct": round(100 * located / total, 1) if total else None,
            # Not in `located`: these did not locate as one quotation. They run
            # across turns and were cut exactly at the boundaries; see
            # split_across_turns.
            "split_across_turns": split,
            # Nor are these: edited quotations, anchored at their verbatim runs;
            # see anchor_pieces. None when --exact-reference turned that off.
            "anchored_at_runs": edited,
            "exact_reference": bool(args.exact_reference),
            "located_after_marks": after_marks,
            "same_frame": same_frame,
            "per_code": per_code,
            "unmatched_ids": sorted({s.ref_id for s in segs} - set(id_map)),
        }
        ref_reading = (by_iid, args.min_overlap, same_frame,
                       getattr(ref, "category_map", None), getattr(ref, "outside", None))
        for r in runs:
            refs[str(r.path)] = reference_stats(r, *ref_reading)

    print_report(stats, refs, codes, labels, ref_meta, args.min_overlap)

    # Last, after every folder's own report: it is the answer the arms were run
    # for, and the per-folder tables above are one run each.
    arms_result = union_result = None
    if arms:
        arms_result = arms_report(arm_runs, refs, common, baseline,
                                  args.reference is not None)
        print_arms(arms_result)
        if ref_reading is not None:
            union_result = union_report(arm_runs, refs, *ref_reading)
            print_union(union_result)

    if args.csv:
        cols = ["run", "label", "model", "provider", "served_by",
                # How much of the folder the manifest accounts for. A verified%
                # read out of this file is only as good as its provenance, and
                # the two now travel together.
                "coded_on_disk", "attested", "interviews", "findings",
                "per_interview", "checked", "verified", "verified_pct",
                "interviewer_turn", "not_found", "locator_errors", "codes_covered",
                "codes_total", "max_per_code", "records", "schema_error_records",
                "tokens_in", "tokens_out",
                "determinism", "study_id", "prompt_sha256"] + list(DIAG_COLUMNS.values()) \
            + ["no_quotation"]      # split out of not_found; see run_stats
        # Lists do not belong in a cell; the count is in 'attested' and the ids
        # are on the console and in --json.
        rcols = ["human_segments", "human_matched", "recall_pct", "model_findings",
                 "model_matched", "precision_pct", "code_pairs", "code_agree",
                 "code_agree_pct", "human_text_chars", "model_text_chars",
                 "shared_text_chars", "text_coverage_pct", "text_precision_pct",
                 "mean_segment_coverage_pct", "median_human_segment_chars",
                 "median_model_quote_chars", "alpha_continuum_chars", "alpha_chars"]
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols + (rcols if refs else []))
            for s in stats:
                r = refs.get(s["key"]) or {}
                by_diag = {DIAG_COLUMNS[k]: n for k, n in
                           (s.get("unverified_by_diagnosis") or {}).items()}
                w.writerow([by_diag.get(c, 0) if c in by_diag or c in DIAG_COLUMNS.values()
                            else s.get(c) for c in cols] +
                           ([r.get(c) for c in rcols] if refs else []))
        print(f"\ncomparison -> {args.csv}")

    if args.ualpha_csv and refs:
        for path in write_ualpha_csv(args.ualpha_csv, stats, refs):
            print(f"uAlpha input -> {path}")

    if args.per_interview and refs:
        n = write_per_interview_csv(args.per_interview, stats, refs)
        print(f"per interview -> {args.per_interview} ({n} row{'' if n == 1 else 's'})")

    if args.arms_csv and arms_result:
        n = write_arms_csv(args.arms_csv, arms_result)
        print(f"arms -> {args.arms_csv} ({n} row{'' if n == 1 else 's'})")

    if args.json:
        args.json.write_text(json.dumps({
            "study": vc.STUDY.id,
            "codes": codes,
            "min_overlap": args.min_overlap,
            "runs": stats,
            "reference": ref_meta,
            "agreement": {k: {kk: vv for kk, vv in v.items()
                              if kk not in ("ualpha_units", "content_labels",
                                            "segment_matches")}
                          for k, v in refs.items()},
            **({"arms": arms_result} if arms_result else {}),
            **({"union": union_result} if union_result else {}),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"detail     -> {args.json}")


if __name__ == "__main__":
    main()
