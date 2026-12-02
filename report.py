#!/usr/bin/env python3
"""
report.py — build readable reports from coded interviews.

Stage 3. Reads the JSONL produced by code_interviews.py, re-verifies every quote against
the prepared transcript, and writes:

  * ONE Word (.docx) report per interview, laid out as
        interview_id (title)
          Profile
          Unit
            Sub-question  (code + label, with its coverage)
              Finding
              Quote — verbatim, in the original language
              Quote (English)
              Coding — claim type, stance, level, time frames, groups, flags
          Notes for the research team

  * ONE cross-interview Excel (.xlsx) workbook with five sheets:
        Findings        one row per finding, every schema field, plus verification
        Coverage        interviews x sub-questions, full / partial / none
        Run integrity   what this workbook is worth before a number is read out
                        of it: the verification tally, schema errors, duplicate
                        finding ids, whether unverified material was admitted,
                        and — for each categorical axis — whether it carries any
                        information or is a constant column
        Profiles        one row per interview
        Validation      per-interview quality counts

A finding whose quote was never checked against a transcript is NOT counted as
evidence anywhere in this workbook. That is the same rule stage 4 applies, so
the two deliverables agree: otherwise one unresolved transcript would give a
Coverage sheet painted green and a Results section that was empty.
--allow-unchecked admits such findings deliberately, and the workbook then says
so on its face.

Anti-hallucination, enforced in code rather than requested in the prompt
------------------------------------------------------------------------
The model's own reproduction of a quote is never what reaches the page:

1. Every `quote` is searched for in the prepared transcript. The text written into
   the report is the EXACT substring copied out of your source file by this script.
2. A quote that cannot be found is not presented as evidence. Its finding is
   marked "⚠ QUOTE NOT IN TRANSCRIPT" and the model's text is shown struck out of
   the evidence role, so it can be inspected but not mistaken for a source.
3. A quote found only in an interviewer turn is marked "⚠ INTERVIEWER TURN".
   Prompt rule 5 says the interviewer's words are never data; this is where that
   rule is actually enforced.
4. `quote_loc` in the report is the turn the quote was really found in, not the
   locator the model wrote.

Without --transcripts none of that can run, and the report says so on its face
rather than looking equally trustworthy.

Which file is read
------------------
Given a folder or a wildcard, stage 2's `<id>.repaired.jsonl` is read in place of
the model's `<id>.jsonl`, as stage 2.5 reads it: the finding a model left without
its `subq` is then in its sub-question's sheet, and two findings that shared an id
are two findings, each with its own verdict. A repaired file OLDER than the
model's is a repair of a coding that has been replaced, and the model's file is read
instead, with a note (vc.pick_codings). A file named on its own is read as named.
The manifest records which file each interview came from.

Install
-------
    pip install python-docx openpyxl

Usage
-----
    python report.py ./coded --transcripts ./transcripts --out ./reports
    python report.py ./coded/PL_1.jsonl --transcripts ./transcripts
"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

import core as vc
from core import LOCALE as L, SUBQ, SUBQ_LABEL, UNIT_TITLE, FIELDS, cov_for

# Named for the study, so two studies' workbooks cannot be mistaken for each
# other and stage 4 cannot be pointed at the wrong one by habit.
SUMMARY_FILENAME = f"{vc.STUDY.id}_summary_table.xlsx"

# The generation timestamp is the only non-deterministic thing these documents
# contain, and it is enough to defeat a byte-for-byte comparison of two runs.
# --now pins it so a refactor can be proved to have changed nothing.
GENERATED_AT: Optional[str] = None


def _generated_at() -> str:
    return GENERATED_AT if GENERATED_AT is not None else f"{datetime.now():%Y-%m-%d %H:%M}"

GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT_GREY = RGBColor(0x99, 0x99, 0x99)
WARN_RED = RGBColor(0xC0, 0x00, 0x00)
QUOTE_BLUE = RGBColor(0x1F, 0x38, 0x64)


# --------------------------------------------------------------------------- #
# Loading one coded interview together with its transcript
# --------------------------------------------------------------------------- #

class Interview:
    def __init__(self, path: Path, transcript_dir: Optional[Path],
                 allow_unchecked: bool = False):
        self.path = path
        # Same name and same meaning as synthesize's flag: an unverified
        # finding may be reported, but only because someone asked for it, and the
        # documents say on their face that nothing was checked.
        self.allow_unchecked = allow_unchecked
        self.records, _, self.errors, self.warnings, _ = vc.load(path)
        self.profile = vc.profile_of(self.records)
        self.findings = vc.findings_of(self.records)
        self.notes = vc.notes_of(self.records)
        # The FILE NAME is the interview, not the interview_id inside the records.
        # Stage 1 names the file after the transcript it read; the field is the
        # model's claim about it, and models invent ids — one invented 'SK-01' for
        # a file called F2_04_clean.jsonl with the real id six lines above. Trusting
        # the record would send stage 3 looking for a transcript that does not exist,
        # so every quotation would come back unverifiable and the report would say
        # the coding had no evidence. Stages 2 and 2.5 take the file name too.
        # base_id strips every `.repaired`: stage 2 run on its own output writes
        # `<id>.repaired.repaired.jsonl`, and stage 3 reads the newest repair.
        self.id = vc.base_id(path.stem)
        claimed = {str(r.get("interview_id")) for _, r in self.records
                   if r.get("interview_id")}
        if claimed - {self.id}:
            self.warnings.append(
                f"records claim interview_id {', '.join(sorted(claimed - {self.id}))}; "
                f"the file name {self.id!r} is used instead. Run validate.py to "
                f"repair the records themselves.")
        self.country = self.profile.get("country") or "unspecified"

        self.transcript_path = vc.find_transcript(self.id, transcript_dir)
        self.turns: List[vc.Turn] = []
        self.transcript_problem = ""
        if self.transcript_path:
            self.turns = vc.parse_turns(vc.read_transcript(self.transcript_path))
            if not self.turns:
                # Found a file, but it carries no [001] markers — almost always a raw
                # transcript. Saying "no transcript" here would send you looking for a
                # missing file instead of at the folder you actually pointed to.
                self.transcript_problem = (
                    f"{self.transcript_path.name} carries no [001] Speaker: turn markers — "
                    f"it looks like a RAW transcript. Point --transcripts at the folder "
                    f"prepare.py wrote to.")
        elif transcript_dir:
            self.transcript_problem = (
                f"no transcript matching {self.id!r} found in {transcript_dir}")
        self.verif = vc.verify_findings(self.findings, self.turns)
        # verify_findings returns a dict KEYED BY finding_id, so two findings
        # sharing an id collapse to one verification — and the survivor's verdict
        # is then read for both. A fabricated quote under a duplicated id is
        # reported as verified, and the Word report prints the OTHER finding's
        # verbatim text beside it. The verifier itself is the method and is left
        # exactly as it is; the duplication is caught here, where it belongs, and
        # neither finding is admitted on evidence that may not be its own.
        self.duplicate_ids = {fid for fid, n in Counter(
            str(f.get("finding_id", "")) for f in self.findings).items() if n > 1}

    def by_subq(self, sq: str) -> List[dict]:
        return [f for f in self.findings if f.get("subq") == sq]

    def admissible(self, f: dict) -> bool:
        """A finding counts as evidence only if its quote survived verification.

        `no_transcript` is excluded here, as stage 4 excludes it
        (synthesize.load_findings). If the two deliverables built from the same
        workbook disagreed, one unresolved transcript would give a Coverage
        sheet painted green and a Results section that was empty, with nothing in
        either saying why. Evidence that was never checked is not evidence.

        --allow-unchecked admits it deliberately, under the same name and the
        same meaning as in stage 4, and the workbook then carries a banner saying
        what was admitted unverified.
        """
        fid = str(f.get("finding_id", ""))
        if fid in self.duplicate_ids:
            return False
        v = self.verif.get(fid)
        if v is None or v.ok:
            return True
        return self.allow_unchecked and v.status == "no_transcript"

    def verified_by_subq(self, sq: str) -> List[dict]:
        return [f for f in self.by_subq(sq) if self.admissible(f)]

    def coverage(self, sq: str) -> str:
        """Coverage is computed from admissible findings only. A sub-question whose
        only finding rests on a quote that is not in the transcript has no evidence
        behind it, and counting it as covered would overstate the corpus."""
        return cov_for(len(self.verified_by_subq(sq)))

    def counts(self) -> Dict[str, int]:
        st = Counter(v.status for v in self.verif.values())
        return {
            "findings": len(self.findings),
            "notes": len(self.notes),
            "verified": st["verified"] + st["verified_redacted"],
            "redacted": st["verified_redacted"],
            "not_found": st["not_found"],
            "interviewer_turn": st["interviewer_turn"],
            "unchecked": st["no_transcript"],
            # Findings whose id is shared with another. Counted separately
            # because the verdict beside them may belong to the other one.
            "duplicate_id": sum(1 for f in self.findings
                                if str(f.get("finding_id", "")) in self.duplicate_ids),
            # Diagnostic, never admissibility: of the quotes not found, how many
            # would have matched if this script's marks were folded. On a Latin
            # corpus it is always zero. On Cyrillic or Arabic it separates "the
            # model wrote something that is not in the transcript" from "the
            # matcher is being conservative about this script" — two facts that
            # look identical in the output and mean opposite things about a model.
            "folding_hint": sum(1 for v in self.verif.values() if v.folding_hint),
            "subq_covered": sum(1 for sq in SUBQ if self.verified_by_subq(sq)),
        }


# --------------------------------------------------------------------------- #
# Word report
# --------------------------------------------------------------------------- #

def make_document() -> Document:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    return doc


def _small(paragraph, text: str, colour=GREY, italic=True, size=9):
    r = paragraph.add_run(text)
    r.italic = italic
    r.font.size = Pt(size)
    r.font.color.rgb = colour
    return r


def _fmt_list(v) -> str:
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else "—"
    return str(v) if v not in (None, "") else "—"


def build_profile_section(doc, iv: Interview) -> None:
    p = iv.profile
    if not p:
        _small(doc.add_paragraph(), L.t("report.profile.missing"), WARN_RED)
        return
    doc.add_heading(L.t("report.profile.heading"), level=1)
    # Vocabulary values ('unspecified', 'not_in_transcript') are data and stay as
    # they are; only the labels around them are translated.
    rows = [
        (L.t("report.profile.interview"), f"{iv.id}  ({p.get('interview_id_source', 'unspecified')})"),
        (L.t("report.profile.country"), p.get("country", "unspecified")),
        (L.t("report.profile.transcript_lang"), p.get("transcript_lang", "unspecified")),
        (L.t("report.profile.position"), p.get("position_description", "—")),
        (L.t("report.profile.years"), str(p.get("years_experience")) if p.get("years_experience") is not None else L.t("report.profile.not_stated")),
        (L.t("report.profile.work_share", topic=vc.STUDY.topic), p.get("work_share_stated", "—")),
        (L.t("report.profile.consent_recording"), p.get("consent_recording", "not_in_transcript")),
        (L.t("report.profile.consent_quotation"), p.get("consent_quotation", "not_in_transcript")),
        (L.t("report.profile.quality"), p.get("transcript_quality", "—")),
        (L.t("report.profile.settings_derivation"), p.get("settings_derivation", "—")),
    ]
    for label, value in rows:
        para = doc.add_paragraph()
        para.add_run(f"{label}: ").bold = True
        para.add_run(str(value))
    uncertain = p.get("settings_uncertain") or []
    if uncertain:
        para = doc.add_paragraph()
        r = para.add_run(L.t("report.profile.unsure", items=_fmt_list(uncertain)))
        r.bold = True
        r.font.color.rgb = WARN_RED


def build_finding_block(doc, f: dict, v: Optional[vc.Verification], n: int) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.space_before = Pt(10)
    para.add_run(f"{n}. ").bold = True
    para.add_run(f.get("finding", "")).bold = True
    if f.get("is_solution"):
        _small(para, L.t("report.finding.solution"), QUOTE_BLUE, size=9)

    status = v.status if v else "no_transcript"
    if status == "not_found":
        w = doc.add_paragraph()
        r = w.add_run(L.t("report.finding.not_found"))
        r.bold = True
        r.font.color.rgb = WARN_RED
    elif status == "interviewer_turn":
        w = doc.add_paragraph()
        r = w.add_run(L.t("report.finding.interviewer_turn", turn=v.turn, speaker=repr(v.speaker)))
        r.bold = True
        r.font.color.rgb = WARN_RED

    quote_text = v.verbatim if (v and v.turn is not None) else str(f.get("quote", ""))
    qp = doc.add_paragraph()
    qp.paragraph_format.left_indent = Inches(0.4)
    qr = qp.add_run(quote_text)
    qr.italic = True
    qr.font.color.rgb = QUOTE_BLUE if v and v.ok else WARN_RED
    if status == "verified_redacted":
        _small(qp, L.t("report.finding.redacted"), LIGHT_GREY, size=8)

    en = str(f.get("quote_en", "")).strip()
    if en and en != quote_text:
        ep = doc.add_paragraph()
        ep.paragraph_format.left_indent = Inches(0.4)
        _small(ep, en, GREY, italic=True, size=10)

    # A locator on an unlocatable quote was invented; showing it would make the
    # fabrication look checkable, which is exactly what the prompt warns against.
    loc = (L.t("report.loc.turn", turn=f"{v.turn:03d}") if (v and v.turn is not None)
           else (L.t("report.loc.not_located") if (v and v.status == "not_found")
                 else str(f.get("quote_loc", "unspecified"))))
    meta = doc.add_paragraph()
    meta.paragraph_format.left_indent = Inches(0.4)
    bits = [
        f.get("finding_id", ""),
        loc,
        f"{L.t('report.meta.claim')}: {f.get('claim_type', '—')}",
        f"{L.t('report.meta.stance')}: {f.get('stance', '—')}",
        f"{L.t('report.meta.level')}: {f.get('level_referred', '—')}",
        f"{L.t('report.meta.time')}: {_fmt_list(f.get('time_frames'))}",
        f"{L.t('report.meta.groups')}: {_fmt_list(f.get('groups'))}",
    ]
    for key in ("actors", "programmes_laws", "figures"):
        if f.get(key):
            bits.append(f"{L.t('report.meta.' + key)}: {_fmt_list(f.get(key))}")
    if f.get("flags"):
        bits.append(f"{L.t('report.meta.flags')}: {_fmt_list(f.get('flags'))}")
    _small(meta, "  |  ".join(bits), LIGHT_GREY, size=8)


def build_interview_doc(iv: Interview) -> Document:
    doc = make_document()
    doc.add_heading(iv.id, level=0)

    meta = doc.add_paragraph()
    src = iv.transcript_path.name if iv.transcript_path else L.t("report.transcript.not_provided")
    _small(meta, L.t("report.header", coded=iv.path.name, transcript=src,
                     generated=_generated_at()))

    c = iv.counts()
    legend = doc.add_paragraph()
    if iv.turns:
        _small(legend,
               L.t("report.legend.checked", findings=c["findings"], verified=c["verified"],
                   interviewer_turn=c["interviewer_turn"], not_found=c["not_found"]),
               LIGHT_GREY)
    else:
        _small(legend, L.t("report.legend.unchecked"), WARN_RED)

    build_profile_section(doc, iv)

    for unit in vc.GUIDE.sections:
        if vc.GUIDE.renders_sections:
            doc.add_heading(UNIT_TITLE[unit], level=1)
        # codes_in() is precomputed from explicit parentage. startswith() would
        # double-count whenever one section id is a prefix of another.
        for sq in vc.GUIDE.codes_in(unit):
            doc.add_heading(f"{sq} — {SUBQ_LABEL[sq]}", level=2)
            found = iv.by_subq(sq)
            n_ok = len(iv.verified_by_subq(sq))
            cp = doc.add_paragraph()
            n_out = len(found) - n_ok
            _small(cp, L.t("report.coverage", level=cov_for(n_ok),
                           findings=L.n("report.coverage.findings", n_ok),
                           excluded=L.t("report.coverage.excluded", n=n_out) if n_out else ""))
            if not found:
                na = doc.add_paragraph()
                _small(na, L.t("report.not_raised"), GREY)
                continue
            for n, f in enumerate(found, 1):
                build_finding_block(doc, f, iv.verif.get(str(f.get("finding_id", ""))), n)

    if iv.notes:
        doc.add_page_break()
        doc.add_heading(L.t("report.notes.heading"), level=1)
        lead = doc.add_paragraph()
        _small(lead, L.t("report.notes.lead", sections=L.word(len(vc.GUIDE.sections))))
        for note in iv.notes:
            para = doc.add_paragraph()
            para.paragraph_format.space_before = Pt(8)
            para.add_run(f"[{note.get('note_type', 'other')} · {note.get('subq', 'general')}] ").bold = True
            para.add_run(str(note.get("note", "")))
            nq = str(note.get("quote", "")).strip()
            if nq:
                qp = doc.add_paragraph()
                qp.paragraph_format.left_indent = Inches(0.4)
                _small(qp, nq, QUOTE_BLUE, size=10)
                nen = str(note.get("quote_en", "")).strip()
                if nen and nen != nq:
                    ep = doc.add_paragraph()
                    ep.paragraph_format.left_indent = Inches(0.4)
                    _small(ep, nen, GREY, size=9)

    if iv.errors or iv.warnings:
        doc.add_page_break()
        doc.add_heading(L.t("report.integrity.heading"), level=1)
        for e in iv.errors:
            p = doc.add_paragraph()
            r = p.add_run(L.t("report.integrity.error", msg=e))
            r.font.color.rgb = WARN_RED
            r.font.size = Pt(9)
        for w in iv.warnings:
            _small(doc.add_paragraph(), L.t("report.integrity.warn", msg=w))

    return doc


# --------------------------------------------------------------------------- #
# Excel workbook
# --------------------------------------------------------------------------- #

HEADER_FILL = PatternFill("solid", fgColor="4472C4")
BAD_FILL = PatternFill("solid", fgColor="F4B7B7")
WARN_FILL = PatternFill("solid", fgColor="FCE4D6")
OK_FILL = PatternFill("solid", fgColor="E2EFDA")
NONE_FILL = PatternFill("solid", fgColor="F2F2F2")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
BASE_FONT = Font(name="Arial", size=10)
QUOTE_FONT = Font(name="Arial", size=9, italic=True, color="1F3864")
GREY_FONT = Font(name="Arial", size=10, color="808080", italic=True)
TOP_WRAP = Alignment(wrap_text=True, vertical="top")
HDR_ALIGN = Alignment(wrap_text=True, vertical="center", horizontal="center")
CENTRE = Alignment(vertical="center", horizontal="center")
THIN = Border(top=Side(style="thin", color="BFBFBF"))


def _style_header(ws, ncols: int, widths=None, height=44) -> None:
    for col in range(1, ncols + 1):
        cell = ws.cell(row=1, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HDR_ALIGN
    ws.freeze_panes = "B2"
    ws.row_dimensions[1].height = height
    for col in range(1, ncols + 1):
        letter = get_column_letter(col)
        ws.column_dimensions[letter].width = (widths or {}).get(col, 18)


# The workbook is the schema's finding fields, minus the two it drops, with each
# derived column inserted at a named anchor. Stating the LAYOUT rather than a
# second copy of the list means the two cannot drift: selfcheck asserts exactly
# this relation, and a reorder — which a set comparison would miss — fails.
DROPPED_COLS = ("schema", "record_type")
DERIVED_AFTER = [
    ("subq_label",        "subq"),       # human-readable, for reading the sheet
    ("verification",      "quote_loc"),  # human-readable, localisable
    ("verification_code", "verification"),  # MACHINE channel — see below
    ("turn",              "verification_code"),   # numeric locator
]


def _finding_cols():
    cols = [f for f in FIELDS["finding"] if f not in DROPPED_COLS]
    for name, after in DERIVED_AFTER:
        cols.insert(cols.index(after) + 1, name)
    return cols


FINDING_COLS = _finding_cols()

# `verification` is display text: English, em dash, and localisable later.
# `verification_code` carries the raw status token beside it. Stage 4 decides
# admissibility from the token, not the DISPLAY text: string-matching translated
# text would make every study silently reject its entire corpus.
VERIF_TEXT = {k: L.t(f"verification.{k}") for k in
              ("verified", "verified_redacted", "interviewer_turn",
               "not_found", "no_transcript")}


def sheet_findings(wb, interviews: List[Interview]) -> None:
    ws = wb.active
    ws.title = "Findings"
    ws.append(FINDING_COLS)
    for iv in interviews:
        for f in iv.findings:
            v = iv.verif.get(str(f.get("finding_id", "")))
            quote = v.verbatim if (v and v.turn is not None) else f.get("quote", "")
            loc = (f"turn {v.turn:03d}" if (v and v.turn is not None)
                   else ("not located" if (v and v.status == "not_found")
                         else f.get("quote_loc", "")))
            row = {
                "interview_id": iv.id, "country": iv.country,
                "finding_id": f.get("finding_id", ""), "unit": f.get("unit", ""),
                "subq": f.get("subq", ""), "subq_label": SUBQ_LABEL.get(f.get("subq", ""), ""),
                "finding": f.get("finding", ""), "quote": quote,
                "quote_en": f.get("quote_en", ""), "quote_loc": loc,
                "verification": VERIF_TEXT.get(v.status if v else "no_transcript", ""),
                "verification_code": (v.status if v else "no_transcript"),
                "turn": (v.turn if (v and v.turn is not None) else ""),
                "is_solution": f.get("is_solution", ""),
            }
            for c in ("claim_type", "stance", "level_referred", "time_frames", "groups",
                      "actors", "programmes_laws", "figures", "flags"):
                val = f.get(c, "")
                row[c] = " | ".join(map(str, val)) if isinstance(val, list) else val
            ws.append([row.get(c, "") for c in FINDING_COLS])

            r = ws.max_row
            for col in range(1, len(FINDING_COLS) + 1):
                ws.cell(r, col).font = BASE_FONT
                ws.cell(r, col).alignment = TOP_WRAP
            for col in (FINDING_COLS.index("quote") + 1, FINDING_COLS.index("quote_en") + 1):
                ws.cell(r, col).font = QUOTE_FONT
            vcol = FINDING_COLS.index("verification") + 1
            status = v.status if v else "no_transcript"
            if status in ("verified", "verified_redacted"):
                ws.cell(r, vcol).fill = OK_FILL
            elif status == "no_transcript":
                ws.cell(r, vcol).fill = WARN_FILL
            else:
                for col in range(1, len(FINDING_COLS) + 1):
                    ws.cell(r, col).fill = BAD_FILL

    widths = {FINDING_COLS.index("finding") + 1: 52, FINDING_COLS.index("quote") + 1: 60,
              FINDING_COLS.index("quote_en") + 1: 60, FINDING_COLS.index("subq_label") + 1: 40,
              FINDING_COLS.index("verification") + 1: 28}
    _style_header(ws, len(FINDING_COLS), widths)
    ws.auto_filter.ref = ws.dimensions


# The highest coverage level this study defines — whatever it is called. Read
# once so the sheet's colour and its words cannot disagree.
_TOP_COVERAGE = vc.cov_for(10 ** 6)


def sheet_coverage(wb, interviews: List[Interview]) -> None:
    ws = wb.create_sheet("Coverage")
    ws.append(["Interview"] + [f"{sq}\n{SUBQ_LABEL[sq]}" for sq in SUBQ] + ["Sub-questions covered"])
    for iv in interviews:
        row = [iv.id]
        for sq in SUBQ:
            n = len(iv.verified_by_subq(sq))
            row.append(f"{cov_for(n)} ({n})")
        row.append(f"{sum(1 for sq in SUBQ if iv.verified_by_subq(sq))} of {len(SUBQ)}")
        ws.append(row)
        r = ws.max_row
        ws.cell(r, 1).font = Font(name="Arial", size=10, bold=True)
        for j, sq in enumerate(SUBQ, start=2):
            cell = ws.cell(r, j)
            cell.font = BASE_FONT
            cell.alignment = CENTRE
            n = len(iv.verified_by_subq(sq))
            # The colour follows the STUDY's coverage rule. A frozen "n >= 3"
            # contradicted the cell beside it for any study that configured
            # different cuts — the sheet said 'partial' in words and painted it
            # green, and the reader has no way to know which one is the rule.
            level = vc.cov_for(n)
            cell.fill = (NONE_FILL if not n
                         else OK_FILL if level == _TOP_COVERAGE else WARN_FILL)
        ws.cell(r, len(SUBQ) + 2).alignment = CENTRE
        ws.cell(r, len(SUBQ) + 2).font = BASE_FONT

    ws.append([])
    ws.append(["Interviews raising this"] +
              [sum(1 for iv in interviews if iv.verified_by_subq(sq)) for sq in SUBQ] +
              [f"of {len(interviews)}"])
    for col in range(1, len(SUBQ) + 3):
        ws.cell(ws.max_row, col).font = Font(name="Arial", size=10, bold=True)
        ws.cell(ws.max_row, col).border = THIN
        ws.cell(ws.max_row, col).alignment = CENTRE

    widths = {1: 22, len(SUBQ) + 2: 20}
    for col in range(2, len(SUBQ) + 2):
        widths[col] = 14
    _style_header(ws, len(SUBQ) + 2, widths, height=70)


AXES = ("groups", "time_frames", "level_referred")


def axis_state(field: str, interviews: List["Interview"]) -> tuple:
    """(headline, detail) for one categorical axis of the record schema.

    The four vocabularies a study must declare are what every count in the paper
    is broken down by, and nothing in the pipeline checks that they carry
    information. A study config filled in with a single `unspecified` validates,
    codes, reports and synthesizes without one error, and produces a workbook
    whose group, time-frame and level columns hold the same value in every row —
    present, populated and meaningless. A reader cannot tell that column from a
    measured one.

    So it is stated here, on its own sheet: what the study declared, and what
    actually appears in the data. Two values are reported separately because they
    fail differently — a vocabulary declared with one value is a design decision
    recorded wrongly; a vocabulary with eight declared values of which one appears
    is a coding outcome, and possibly a real finding about the corpus.
    """
    # Membership, not `a or b`: an empty vocabulary is falsy, and `[]` is the
    # answer that means "this study has no such axis" — the one case this sheet
    # exists to report. Conflating it with "absent from the schema" would hide
    # exactly the distinction being drawn.
    if field in vc.LIST_VOCAB:
        declared = sorted(vc.LIST_VOCAB[field])
    elif field in vc.VOCAB:
        declared = sorted(vc.VOCAB[field])
    else:
        return "not in this record schema", ""
    seen = set()
    for iv in interviews:
        for f in iv.findings:
            v = f.get(field)
            for one in (v if isinstance(v, list) else [v]):
                if one not in (None, ""):
                    seen.add(str(one))
    # A value the model invented is not evidence that the axis is in use. Three
    # spellings of a group that is not in the vocabulary would otherwise read as
    # "3 of 8 declared values used" — a healthier line than a real constant.
    off = sorted(seen - set(declared))
    seen &= set(declared)
    if field in getattr(vc.STUDY, "axes_not_in_use", ()):
        # The researcher said this study has no such axis. The vocabulary still
        # reads ["unspecified"] because the record field is mandatory, so without
        # the declaration this column is indistinguishable from one nobody
        # thought about.
        return "not in use", "declared absent in the study settings"
    if not declared:
        return "not in use", "declared absent in the study config"
    if len(declared) == 1:
        return ("CONSTANT — one value declared",
                f"every row reads {declared[0]!r}; this column is not a measurement")
    tail = (f"; {len(off)} value(s) outside the vocabulary: {', '.join(off[:8])}"
            if off else "")
    if len(seen) <= 1:
        only = next(iter(seen), "(nothing)")
        return (f"CONSTANT in the data — {len(declared)} declared, {len(seen)} used",
                f"every finding reads {only!r}; declared: {', '.join(declared)}{tail}")
    if off:
        return (f"{len(seen)} of {len(declared)} declared values used, "
                f"{len(off)} OFF-VOCABULARY",
                ", ".join(sorted(seen)) + tail)
    return (f"{len(seen)} of {len(declared)} declared values used",
            ", ".join(sorted(seen)))


def sheet_run_integrity(wb, interviews: List[Interview],
                        left_incomplete: Optional[List[str]] = None) -> None:
    """What this workbook is worth, before anyone reads a number out of it.

    Everything here is computed elsewhere in the workbook, scattered: the
    verification tally across the Validation sheet's columns, the schema errors in
    a column headed with a count, the axes nowhere at all. Collected onto one sheet it answers
    the question a reader of the Excel actually has — how much of this was
    checked, and against what.
    """
    ws = wb.create_sheet("Run integrity")
    ws.append(["Run integrity", ""])

    tot = Counter()
    for iv in interviews:
        tot.update(iv.counts())
    errors = sum(len(iv.errors) for iv in interviews)
    unchecked = tot["unchecked"]
    admitted = any(iv.allow_unchecked for iv in interviews)

    def row(label, value, detail="", fill=None):
        ws.append([label, value, detail])
        r = ws.max_row
        for col in (1, 2, 3):
            ws.cell(r, col).font = BASE_FONT
            ws.cell(r, col).alignment = Alignment(vertical="center", wrap_text=True)
        if fill:
            ws.cell(r, 1).fill = fill

    def head(title):
        ws.append([])
        ws.append([title])
        ws.cell(ws.max_row, 1).font = Font(name="Arial", size=10, bold=True)

    if left_incomplete:
        row("INTERVIEWS LEFT OUT", len(left_incomplete),
            f"Not in this workbook: {', '.join(left_incomplete)}. Their coding did not "
            f"finish (a call failed), so only a .jsonl.incomplete file exists for each. "
            f"Every count here is over the {len(interviews)} interview(s) that finished, "
            f"not the whole corpus. Re-run stage 1 for them with --only, then this stage.",
            BAD_FILL)
    if unchecked and admitted:
        row("UNVERIFIED MATERIAL ADMITTED", unchecked,
            "--allow-unchecked was given, so findings whose quotes were never "
            "checked against any transcript are counted as evidence in this "
            "workbook. They are not evidence. Re-run with --transcripts.",
            BAD_FILL)
    elif unchecked:
        row("Excluded: never checked", unchecked,
            "no transcript was found for these findings, so they are not counted "
            "as evidence anywhere in this workbook. Point --transcripts at the "
            "folder prepare.py wrote to.", WARN_FILL)

    head("Quotation verification")
    row("Interviews", len(interviews))
    row("Findings", tot["findings"])
    row("Verified", tot["verified"], "the quote was located in a respondent turn")
    row("of which redacted", tot["redacted"])
    row("Not in the transcript", tot["not_found"],
        "the characters are not in the source", BAD_FILL if tot["not_found"] else None)
    row("From an interviewer turn", tot["interviewer_turn"],
        "located, but in the interviewer's words",
        BAD_FILL if tot["interviewer_turn"] else None)
    row("Never checked", unchecked, "no transcript resolved for the interview")
    row("Schema errors", errors, "records stage 2 rejected",
        BAD_FILL if errors else None)
    dup = tot["duplicate_id"]
    row("Duplicate finding ids", dup,
        "two findings share one id, so a verdict may belong to the other one; "
        "neither is counted as evidence", BAD_FILL if dup else None)
    row("Unverified material admitted", "yes" if admitted else "no",
        "--allow-unchecked", BAD_FILL if admitted else None)

    head("Axes in use")
    ws.append(["", "", "what every count in the paper is broken down by"])
    ws.cell(ws.max_row, 3).font = Font(name="Arial", size=9, italic=True, color="666666")
    for field in AXES:
        state, detail = axis_state(field, interviews)
        row(field, state, detail,
            WARN_FILL if state.startswith("CONSTANT") else None)

    head("Provenance")
    row("Study", vc.STUDY.id)
    row("Study config sha256", vc.STUDY.sha256)
    row("Codes", len(SUBQ))
    row("Coverage rule", vc.STUDY.describe_coverage_rule())
    row("Generated", _generated_at())

    _style_header(ws, 3, {1: 30, 2: 28, 3: 72}, height=20)
    ws.freeze_panes = "A2"


def sheet_profiles(wb, interviews: List[Interview]) -> None:
    ws = wb.create_sheet("Profiles")
    cols = FIELDS["profile"][2:]      # drop schema and record_type
    ws.append([c.replace("_", " ") for c in cols])
    for iv in interviews:
        p = iv.profile
        ws.append([" | ".join(map(str, p.get(c, []))) if isinstance(p.get(c), list)
                   else p.get(c, "") for c in cols])
        for col in range(1, len(cols) + 1):
            ws.cell(ws.max_row, col).font = BASE_FONT
            ws.cell(ws.max_row, col).alignment = TOP_WRAP
    widths = {cols.index("position_description") + 1: 50,
              cols.index("transcript_quality") + 1: 50,
              cols.index("settings_derivation") + 1: 50,
              cols.index("work_share_stated") + 1: 30}
    _style_header(ws, len(cols), widths)


VALIDATION_COLS = ["Interview", "Transcript", "Findings", "Notes",
                   "Quotes verified", "Not in transcript", "Interviewer turn", "Unchecked",
                   "Sub-questions covered", "Schema errors", "Schema warnings"]


def sheet_validation(wb, interviews: List[Interview]) -> None:
    ws = wb.create_sheet("Validation")
    ws.append(VALIDATION_COLS)
    for iv in interviews:
        c = iv.counts()
        ws.append([iv.id,
                   iv.transcript_path.name if iv.transcript_path else "MISSING",
                   c["findings"], c["notes"], c["verified"], c["not_found"],
                   c["interviewer_turn"], c["unchecked"],
                   f"{c['subq_covered']} of {len(SUBQ)}", len(iv.errors), len(iv.warnings)])
        r = ws.max_row
        for col in range(1, len(VALIDATION_COLS) + 1):
            ws.cell(r, col).font = BASE_FONT
            ws.cell(r, col).alignment = CENTRE if col > 2 else Alignment(vertical="center")
        if c["not_found"] or c["interviewer_turn"] or iv.errors:
            ws.cell(r, 1).fill = BAD_FILL
        elif c["unchecked"]:
            ws.cell(r, 1).fill = WARN_FILL
        else:
            ws.cell(r, 1).fill = OK_FILL
    _style_header(ws, len(VALIDATION_COLS), {1: 22, 2: 26, 9: 20})


def write_manifest(interviews: List[Interview], out_path: Path,
                   left_incomplete: Optional[List[str]] = None) -> Path:
    """Record what produced this workbook, beside it.

    The `schema` on each record alone is too weak to identify a corpus: two workbooks
    coded under different guides look identical to a reader, and merging one into
    the other silently corrupts every denominator in the Results.
    """
    import json as _json
    st = vc.STUDY
    counts = Counter()
    for iv in interviews:
        for v in iv.verif.values():
            counts[v.status] += 1
    man = {
        "record_schema": st.record_schema,
        "config_version": st.config_version,
        "study_id": st.id,
        "study_config_sha256": st.sha256,
        "study_config_path": str(st.source) if st.source else None,
        "codes": list(vc.SUBQ),
        "code_count": len(vc.SUBQ),
        "sections": list(vc.GUIDE.sections),
        "coverage_rule": st.describe_coverage_rule(),
        "interviews": [iv.id for iv in interviews],
        # Interviews coded only in part (<id>.jsonl.incomplete), and so in no
        # count here. Stage 4 reads this and says so in the Results document.
        "left_incomplete": list(left_incomplete or []),
        # Which file each interview was read from: stage 2's repair, or the
        # model's own. The two differ in exactly the findings stage 2 repaired.
        "coding_files": {iv.id: iv.path.name for iv in interviews},
        "verification_counts": dict(counts),
        # The language and script settings this corpus was verified under. Two
        # runs of the same coding through different fold policies produce
        # different verification rates, so a benchmark that does not record the
        # policy is comparing a model against a normaliser.
        "text_policy": {
            "fold_scripts": sorted(st.text.fold_scripts),
            "fold_overrides": st.text.fold_overrides,
            "tokenizer": st.text.tokenizer,
            "locale": st.text.locale,
        },
        # Two runs of the same coded folder differ in every coverage number
        # depending on this flag, so provenance must record it.
        "allow_unchecked": bool(interviews and interviews[0].allow_unchecked),
        "duplicate_finding_ids": sorted(
            {fid for iv in interviews for fid in iv.duplicate_ids}),
        "would_match_under_aggressive_folding":
            sum(1 for iv in interviews for v in iv.verif.values() if v.folding_hint),
        "generated_at": _generated_at(),
    }
    path = out_path.with_name("_manifest.json")
    path.write_text(_json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def build_workbook(interviews: List[Interview], out_path: Path,
                   left_incomplete: Optional[List[str]] = None) -> None:
    wb = Workbook()
    sheet_findings(wb, interviews)
    sheet_coverage(wb, interviews)
    sheet_run_integrity(wb, interviews, left_incomplete)
    sheet_profiles(wb, interviews)
    sheet_validation(wb, interviews)
    wb.save(str(out_path))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run(files: List[str], transcripts: Optional[Path], out_dir: Path,
        expect: Optional[str] = None, allow_unchecked: bool = False,
        left_incomplete: Optional[List[str]] = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    interviews: List[Interview] = []

    for i, f in enumerate(files, 1):
        path = Path(f)
        iv = Interview(path, transcripts, allow_unchecked)
        interviews.append(iv)
        doc = build_interview_doc(iv)
        target = out_dir / f"{iv.id}_report.docx"
        doc.save(str(target))
        c = iv.counts()
        flag = ""
        if c["not_found"] or c["interviewer_turn"]:
            flag = f"  <-- {c['not_found']} unverifiable, {c['interviewer_turn']} interviewer-turn"
        elif c["unchecked"]:
            flag = "  <-- NOTHING CHECKED"
        print(f"[{i}/{len(files)}] {iv.id}: {c['findings']} findings, {c['notes']} notes, "
              f"{c['verified']} quotes verified -> {target.name}{flag}")
        if iv.transcript_problem:
            print(f"    ! {iv.transcript_problem}")

    repaired = [iv for iv in interviews if vc.base_id(iv.path.stem) != iv.path.stem]
    if repaired:
        print(f"\n{len(repaired)} of {len(interviews)} interview(s) read from stage 2's "
              f"repaired file: exact transcript text, restored codes and ids of their own "
              f"where the model's file lacked them")

    summary = out_dir / SUMMARY_FILENAME
    build_workbook(interviews, summary, left_incomplete)
    man = write_manifest(interviews, summary, left_incomplete)
    print(f"\nSummary workbook -> {summary}")
    print(f"Manifest         -> {man}  "
          f"(study {vc.STUDY.id}, config sha {vc.STUDY.sha256[:12]}, "
          f"{len(vc.SUBQ)} codes)")

    tot = Counter()
    for iv in interviews:
        tot.update(iv.counts())
    print(f"\n{len(interviews)} interviews | {tot['findings']} findings | "
          f"{tot['verified']} quotes verified | {tot['not_found']} not in transcript | "
          f"{tot['interviewer_turn']} from interviewer turns | {tot['unchecked']} unchecked")
    if tot["folding_hint"]:
        print(f"  ({tot['folding_hint']} of the not-found quotes would match if diacritic "
              f"folding were extended to every script. That is a folding decision, not a "
              f"model failure — see text.fold_scripts in the study config.)")
    if tot["not_found"] or tot["interviewer_turn"]:
        print("Findings marked in red are excluded from evidence. Inspect them before "
              "re-running the coding for those interviews.")
    if tot["duplicate_id"]:
        print(f"\n! {tot['duplicate_id']} finding(s) share a finding_id with another. "
              f"Quote verification is keyed by that id, so the verdict recorded for "
              f"one may belong to the other; none of them is counted as evidence. "
              f"Run validate.py to repair the records.")

    # The stage reports; it does not refuse. run_bologna_gemini.sh runs under
    # `set -e`, and a non-zero exit here would break a benchmark script that is
    # behaving correctly. The wrapper is what refuses — this is what it reads.
    if tot["unchecked"]:
        if allow_unchecked:
            print(f"\n! {tot['unchecked']} finding(s) were NEVER CHECKED against any "
                  f"transcript and --allow-unchecked counted them as evidence anyway. "
                  f"The 'Run integrity' sheet says so on its first row. Do not publish "
                  f"a number from this workbook without repeating the run with "
                  f"--transcripts.")
        else:
            print(f"\n! {tot['unchecked']} finding(s) were never checked against any "
                  f"transcript and are excluded from every count in this workbook — "
                  f"the same rule stage 4 applies. Point --transcripts at the folder "
                  f"prepare.py wrote to, or pass --allow-unchecked to include "
                  f"them and have the workbook say so.")

    if left_incomplete:
        print("\n" + vc.incomplete_warning(left_incomplete, len(interviews)))
        print("  The workbook's 'Run integrity' sheet says so on its first row.")
    for msg in vc.check_expected([iv.id for iv in interviews], expect):
        print(f"\n! {msg}\n  Every count in the Results section is 'n of {len(interviews)}'. "
              f"Fix the batch before synthesizing, or that denominator goes into the paper.")
    # The folder named here is the one stage 4 writes to with no --out, so the
    # printed command and the bare command cannot disagree — they did.
    if not vc.under_wrapper():
        print("\nnext: " + vc.next_command("synthesize.py",
                                           f"{out_dir}/{SUMMARY_FILENAME}", "--out", "./results"))


def main():
    ap = argparse.ArgumentParser(
        description="Word reports per interview and a cross-interview Excel workbook, "
                    "with every quote re-verified against the transcript.")
    ap.add_argument("files", nargs="+", help="coded .jsonl files, wildcards, or a folder")
    ap.add_argument("--transcripts", type=Path,
                    help="folder of prepared, turn-numbered transcripts; without it no "
                         "quote can be verified and the reports say so")
    ap.add_argument("--out", type=Path, default=Path("reports"), help="output folder")
    ap.add_argument("--expect", metavar="SPEC",
                    help="the interviews this batch should contain: a count (15), a list "
                         "(PL_1,PL_2), or a range (PL_1..PL_15). Warns if any is missing")
    ap.add_argument("--allow-unchecked", action="store_true",
                    help="count findings whose quotes were never checked against a "
                         "transcript as evidence. Same name and meaning as in "
                         "synthesize.py. The workbook says so on its face")
    ap.add_argument("--now", metavar="TIMESTAMP",
                    help="pin the 'Generated:' line to this literal text instead of the "
                         "clock, so two runs can be compared byte for byte")
    args = ap.parse_args()
    # After parsing, so --help still works with no study selected.
    vc.refuse_scaffold("build reports")

    global GENERATED_AT
    GENERATED_AT = args.now

    if not args.transcripts:
        print("WARNING: no --transcripts given. Quotes will be reproduced as the model "
              "wrote them, unchecked against any source.\n")
    files, notes = vc.pick_codings(vc.expand(args.files, skip_repaired=False))
    for note in notes:
        print(f"  ! {note}")
    run(files, args.transcripts, args.out,
        vc.expand_id_range(args.expect) if args.expect else None,
        args.allow_unchecked, vc.incomplete_codings(args.files))


if __name__ == "__main__":
    main()
