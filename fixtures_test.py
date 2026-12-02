#!/usr/bin/env python3
"""
fixtures_test.py — regression tests over the synthetic corpus in fixtures/.

Everything in fixtures/ is invented. No interview material is involved, so this
is the only end-to-end coverage that can live in the repository: .gitignore
correctly excludes every real transcript, coding, report and workbook, which
means CI would otherwise have nothing at all to run against.

The fixtures encode, as tests, each parsing and verification failure the
pipeline guards against:

  transcripts_in/OWN_01.txt   speaker label on its own line
  transcripts_in/INL_02.txt   label inline at the head of the speech
  transcripts_in/TS_03.txt    inline label carrying an elapsed timestamp,
                              including times past the 100-minute mark, where a
                              two-digit minutes field would leave a stray digit
                              glued to the label and silently move respondent
                              speech into an interviewer turn
  coding/OWN_01.jsonl         one finding per verification status, plus the two
                              typography cases (dropped diacritics, and an
                              ellipsis written as three dots against a U+2026 in
                              the source) that must verify, and the two evidence
                              failures (fabricated, spliced across turns) that
                              must not

This calls library functions directly. It does not invoke any pipeline stage
over a directory and makes no network call.

    python3 fixtures_test.py
"""

import argparse
import collections
import contextlib
import csv
import io
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# A test suite has to run against a REAL study. An unset $STUDY_CONFIG
# resolves to the template config, which every coding stage refuses to run under
# — correctly — so a bare `python3 fixtures_test.py` would fail for a reason that
# has nothing to do with what it is testing. Name one here, before the first
# import that loads a study at module scope. setdefault, so --all-studies and an
# explicit environment both still win.
os.environ.setdefault("STUDY_CONFIG",
                      str(Path(__file__).resolve().parent / "studies" / "example" / "study.json"))

import core as vc
import study as st
import normalize_guide as ng
import providers as pv
import code_interviews as r1
import report as rep
import synthesize as syn
from prepare import prepare_one, choose_id_source, is_label_line, label_prefix

# A model config may name environment variables in its base_url — the Vertex AI
# config does, which is the only reason it can be committed without carrying
# somebody's GCP project id. These tests are about the SHAPE of the configs, not
# about the reader's environment, so any variable a shipped config names is given
# an obvious placeholder here. setdefault, so a real value is never overwritten.
#
# That the configs REFUSE to load when the variables are genuinely unset, and say
# which ones, is asserted in selfcheck.py, which unsets them deliberately.
# Every child process must load the SAME study this process did. An unset
# STUDY_CONFIG resolves to the template config, which the coding stages
# refuse to run under — correctly, and it would make a subprocess test fail for
# a reason that has nothing to do with what it is testing.
CHILD_ENV = {**os.environ, "STUDY_CONFIG": str(vc.STUDY.source)}

# --all-studies runs this suite under the template config too. The coding
# stages refuse to run under it by design, so the two tests that drive a
# stage assert the REFUSAL there rather than skipping.
SCAFFOLD = vc.STUDY.id == st.SCAFFOLD_ID

for _cfg in sorted(pv.PROFILE_DIR.glob("*.json")):
    try:
        _url = json.loads(_cfg.read_text(encoding="utf-8")).get("base_url") or ""
    except (json.JSONDecodeError, OSError):
        continue
    for _name in re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", str(_url)):
        os.environ.setdefault(_name, f"placeholder-{_name.lower()}")

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"

# finding_id -> the status verification must return. The comment on each is the
# reason it is here; changing an expectation should require justifying it.
EXPECTED_STATUS = {
    "OWN_01-1a-01": "verified",           # plain exact quote
    "OWN_01-1a-02": "verified",           # model dropped every diacritic
    "OWN_01-1a-03": "verified",           # '...' in the quote vs U+2026 in the source
    "OWN_01-3a-01": "verified_redacted",  # [bracketed] anonymisation matched as a gap
    "OWN_01-3a-02": "interviewer_turn",   # the interviewer's own question
    "OWN_01-4a-01": "not_found",          # fabricated
    "OWN_01-3b-01": "not_found",          # spliced across turns 004 and 006
}

EXPECTED_TURNS = {"OWN_01": 8, "INL_02": 8, "TS_03": 6}


class Check:
    def __init__(self):
        self.failed = []

    def __call__(self, name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            for line in str(detail).splitlines():
                print(f"          {line}")
            self.failed.append(name)
        return ok

    ok = __call__

    def eq(self, name, got, want):
        return self(name, got == want, f"got {got!r}, want {want!r}")


def test_stage0(chk):
    """Stage 0 turns each raw shape into the committed numbered golden."""
    print("stage 0 — all three label shapes")
    for src in sorted((FIX / "transcripts_in").glob("*.txt")):
        rendered, respondent, rep = prepare_one(src, None, None)
        chk(f"{src.name}: respondent identified as {src.stem!r}",
            respondent == src.stem, f"got {respondent!r}")
        chk(f"{src.name}: {EXPECTED_TURNS[src.stem]} turns",
            rep["turns"] == EXPECTED_TURNS[src.stem], f"got {rep['turns']}")
        chk(f"{src.name}: exactly two speakers, evenly split",
            len(rep["speakers"]) == 2 and len(set(rep["speakers"].values())) == 1,
            dict(rep["speakers"]))
        # INL_02's interviewer is a person's name ('Robert'), which no list of
        # role words will ever cover. Nothing but the respondent's code shape
        # separates the two — and the DEFAULT code shape is this project's own
        # convention, which an all-caps interviewer label matches just as well.
        # So the honest verdict is a warning until a study declares what its
        # respondent codes look like. Asserted here because a reassuring note
        # would let an interviewer label take the respondent role with the run
        # reporting nothing to attend to.
        settled = (vc.STUDY.text.id_pattern_declared
                   and vc.STUDY.text.id_pattern.match(respondent))
        if src.stem == "INL_02" and not settled:
            chk(f"{src.name}: warns while the study has not declared its code shape",
                bool(rep.get("warning")), rep)
        else:
            chk(f"{src.name}: no warning",
                not rep.get("warning"), rep.get("warning"))
        golden = FIX / "transcripts_num" / f"{respondent}.txt"
        chk(f"{src.name}: matches the committed numbered golden",
            golden.exists() and golden.read_text(encoding="utf-8") == rendered + "\n",
            "regenerate fixtures/transcripts_num/ only if the change is intended")


def test_draft_refusal(chk):
    """A draft config is refused by every stage. That is an answer for the person
    running it, so it must read as one: the reason and what to do, no traceback.
    And it is refused only once everything else in it has been checked, so a draft
    with a mistake in it is told the mistake first."""
    import subprocess
    import tempfile
    cfg = json.loads(Path(vc.STUDY.source).read_text(encoding="utf-8"))
    cfg.pop("reference", None)
    cfg["review_status"] = "draft"
    with tempfile.TemporaryDirectory() as tmp:
        draft = Path(tmp) / "study.json"
        draft.write_text(json.dumps(cfg), encoding="utf-8")
        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", tmp, "--dry-run"], capture_output=True, text=True,
                           env={**CHILD_ENV, "STUDY_CONFIG": str(draft)})
        out = r.stderr + r.stdout
        chk.ok("a stage under a draft config stops, says why and what to set, "
               "without a traceback",
               r.returncode != 0 and "still marked 'draft'" in out
               and '"review_status": "reviewed"' in out and "Traceback" not in out,
               out[:400])
        some_code = next(iter(vc.GUIDE.codes))
        cfg["reference"] = {"path": "unused.csv", "columns": {
            "interview_id": "i", "quote": "q", "category": "c"},
            "category_map": {"some category": [some_code, "NOT_A_CODE_OF_THIS_STUDY"]}}
        draft.write_text(json.dumps(cfg), encoding="utf-8")
        try:
            st.load_study(draft)
            said = ""
        except st.ConfigError as e:
            said = str(e)
        chk.ok("a draft with a mistake in it is told the mistake, not that it is a draft",
               "NOT_A_CODE_OF_THIS_STUDY" in said and "draft" not in said, said[:300])


def test_input_filters(chk):
    """A published corpus ships translations beside the originals. Coding both
    turns one interview into two respondents in every later count, and n doubles
    with nobody told."""
    import subprocess
    src = FIX / "transcripts_in"
    if SCAFFOLD:
        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", str(src), "--dry-run"],
                           capture_output=True, text=True, env=CHILD_ENV)
        chk.ok("stage 0 refuses to run under the template study, naming it",
               r.returncode != 0 and "TEMPLATE config" in (r.stderr + r.stdout),
               (r.stderr + r.stdout)[:300])
        return
    def n_prepared(*flags):
        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", str(src), "--dry-run", *flags],
                           capture_output=True, text=True, env=CHILD_ENV)
        m = re.search(r"^(\d+) transcript\(s\) prepared", r.stdout, re.M)
        return int(m.group(1)) if m else -1
    total = n_prepared()
    chk.ok("stage 0 reads the whole folder by default", total >= 3, total)
    chk.eq("--match selects", n_prepared("--match", "OWN_*"), 1)
    chk.eq("--exclude skips", n_prepared("--exclude", "OWN_*"), total - 1)
    chk.eq("--exclude is applied after --match",
           n_prepared("--match", "*.txt", "--exclude", "OWN_*"), total - 1)
    r = subprocess.run([sys.executable, str(HERE / "prepare.py"), "--in", str(src),
                        "--dry-run", "--match", "nothing-matches-this-*"],
                       capture_output=True, text=True, env=CHILD_ENV)
    chk.ok("a filter that matches nothing fails loudly, never silently codes zero",
           r.returncode != 0 and "no transcripts found" in (r.stderr + r.stdout),
           r.stderr or r.stdout)


def test_labels(chk):
    """No stray digit may survive on a label — the 100-minute regression."""
    print("\nstage 0 — timestamps never leak into a speaker label")
    turns = vc.parse_turns(vc.read_transcript(FIX / "transcripts_num" / "TS_03.txt"))
    speakers = {t.speaker for t in turns}
    chk("TS_03 speakers are exactly Researcher and TS_03", speakers == {"Researcher", "TS_03"},
        sorted(speakers))
    # Respondent codes legitimately end in digits (TS_03, PL_15, CZ12). The
    # failure signature is different: a digit left behind after WHITESPACE,
    # as in 'Researcher  1', where a two-digit minutes field consumed only part
    # of '101:11'. Nothing else about a real label looks like that.
    strays = [s for s in speakers if re.search(r"\s\d+$", s)]
    chk("no label carries a stray digit left over from a timestamp",
        not strays, sorted(strays))
    chk("no turn body begins with a timestamp remnant",
        not [t.number for t in turns if t.text[:3].strip(": ").isdigit()],
        [t.number for t in turns if t.text[:3].strip(": ").isdigit()])


def test_front_matter_and_ids(chk):
    print("\nfront matter, and where interview ids come from")
    import prepare as pr

    header = ("Study — anonymised transcript\n"
              "ID: X_07\nWave: 2\nSector: manufacturing\n"
              "Anonymisation: names replaced\n"
              "\u2015\u2015\u2015\u2015\u2015\u2015\u2015\u2015\n"
              "Interviewer: Good morning, shall we begin?\n"
              "Respondent: Yes, of course.\n"
              "Interviewer: Tell me about the project.\n"
              "Respondent: It started two years ago.\n")
    head, body = pr.split_front_matter(header.splitlines())
    chk.eq("a metadata block above a horizontal rule is separated from the dialogue",
           len([h for h in head if h.strip()]), 5)
    chk.ok("and the dialogue below the rule is kept whole",
           len(body) == 4 and body[0].startswith("Interviewer:"), body)

    # 'ID: X_07' has exactly the shape of 'Respondent: Yes'. Without the split it
    # becomes a one-turn speaker whose text is then quotable as respondent speech.
    labels = [pr.label_prefix(l) for l in header.splitlines()[:5]]
    chk.ok("every front-matter line WOULD otherwise parse as a speaker turn",
           sum(1 for l in labels if l) >= 4, labels)

    no_rule = "\n".join(["Interviewer: One.", "Respondent: Two."])
    chk.eq("a file with no rule keeps all of its lines",
           pr.split_front_matter(no_rule.splitlines())[0], [])
    deep = ["Interviewer: x"] * (pr.FRONT_MATTER_MAX_LINES + 3) + ["-----", "Respondent: y"]
    chk.eq("a rule far down the file is a scene break, not a header terminator",
           pr.split_front_matter(deep)[0], [])

    # A rare second speaker must never be absorbed into the open turn.
    inline = ["Interviewer: One question.", "Respondent: One answer, at some length.",
              "Second interviewer: A follow-up.", "Respondent: Another answer entirely."]
    src = pr.to_own_lines(inline)
    speakers = pr.detect_speakers(src, min_turns=2)
    turns, minor = pr.split_turns(src, speakers)
    chk.eq("a label seen too rarely to be a speaker is still given its own turn",
           minor, ["Second interviewer"])
    absorbed = [t for lab, t in turns if lab == "Respondent"]
    chk.ok("and its words are NOT inside a respondent turn — the one error the "
           "whole method exists to prevent",
           not any("follow-up" in t for t in absorbed), absorbed)

    # ...but a short unpunctuated reply is speech, not a label.
    src = pr.to_own_lines(["Interviewer: Do you agree?", "Respondent: Áno",
                           "Interviewer: And why?", "Respondent: Because it works"])
    turns, minor = pr.split_turns(src, pr.detect_speakers(src, min_turns=2))
    chk.eq("a capitalised one-word reply is speech, not a speaker label", minor, [])
    chk.ok("and it stays in the respondent's turn",
           any("Áno" in t for lab, t in turns if lab == "Respondent"), turns)

    # What follows a label on its own line is speech, whatever it looks like. A
    # one-word answer that IS the other speaker's label — asked for one's role —
    # was read as that speaker: an empty turn opened, the answer's own turn was
    # left empty and dropped, and nothing said so.
    role = ["Interviewer: What is your role?", "Respondent: Interviewer",
            "Interviewer: And before that?", "Respondent: Developer, for years."]
    src, speech = pr.to_own_lines_marked(role)
    speakers = pr.detect_speakers(src, min_turns=2, speech=speech)
    turns, minor = pr.split_turns(src, speakers, speech)
    chk.eq("an answer that is the other speaker's label stays the respondent's answer",
           turns, [("Interviewer", "What is your role?"), ("Respondent", "Interviewer"),
                   ("Interviewer", "And before that?"),
                   ("Respondent", "Developer, for years.")])
    tally = {}
    old_turns, _ = pr.split_turns(src, speakers, tally=tally)
    chk.ok("... which, read as a label, is counted when a turn does",
           [lab for lab, _ in old_turns].count("Respondent") == 1 and tally["empty"] == 2,
           (old_turns, tally))
    yes = [x for i in (1, 2, 3) for x in (f"Interviewer: Question {i}?", "Respondent: Yes")]
    src, speech = pr.to_own_lines_marked(yes)
    chk.eq("three identical short answers are not a speaker",
           sorted(pr.detect_speakers(src, speech=speech)), ["Interviewer", "Respondent"])
    src, speech = pr.to_own_lines_marked(
        ["Interviewer: Why?", "Respondent: There are three reasons:",
         "Interviewer: Go on.", "Respondent: Cost, time and people."])
    turns, minor = pr.split_turns(src, pr.detect_speakers(src, min_turns=2, speech=speech),
                                  speech)
    chk.ok("an answer ending in a colon is speech, not a new speaker",
           minor == [] and ("Respondent", "There are three reasons:") in turns, (minor, turns))
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        f = Path(td) / "T1.txt"
        f.write_text("Interviewer: One?\n\nRespondent: Yes, one.\n\nInterviewer: Two?\n\n"
                     "Respondent: \ufeff\n\nInterviewer: Three?\n\nRespondent: Three.\n",
                     encoding="utf-8")
        _, _, rep = pr.prepare_one(f, None, None)
    chk.ok("a turn with a label and no visible speech is dropped, and the note says so",
           rep.get("speakers", {}).get("Respondent") == 2
           and "1 turn(s) had a speaker label and no speech" in rep.get("note", ""), rep)

    # Roles claimed by the labels, checked against the speech itself.
    swapped = [("Respondent", "And what happened next?")] * 12 + \
              [("Interviewer", "We deployed it over three months, and it went well.")] * 12
    chk.ok("a 'respondent' who asks most of the questions is flagged",
           "ask a question" in pr.role_sanity(swapped, "Respondent"),
           pr.role_sanity(swapped, "Respondent"))
    normal = [("Interviewer", "And what happened next?")] * 12 + \
             [("Respondent", "We deployed it over three months, and it went well.")] * 12
    chk.eq("a normal interview is not flagged", pr.role_sanity(normal, "Respondent"), "")
    chk.eq("and a handful of turns is never judged at all — the ratios are noise",
           pr.role_sanity(swapped[:6], "Respondent"), "")

    # Ids: a role word is never an identifier, at any batch size.
    use, note = pr.choose_id_source(["Respondent"], ["F2_01_clean"])
    chk.ok("a lone generic respondent label is NOT used as the interview id",
           use is False, f"use_label={use}")
    chk.ok("and the reason is stated", "role" in note.lower(), note)
    use_many, _ = pr.choose_id_source(["Respondent"] * 3, ["a", "b", "c"])
    chk.eq("one file and many files agree about where the id comes from",
           use, use_many)
    chk.ok("a real respondent code IS used as the interview id",
           pr.choose_id_source(["PL_1", "PL_2"], ["a", "b"])[0] is True)
    try:
        pr.choose_id_source(["Respondent"], ["a"], id_from="label")
        chk.ok("--id-from label is refused when the label is a role", False)
    except ValueError as e:
        chk.ok("--id-from label is refused when the label is a role",
               "ROLE" in str(e), str(e)[:120])


def test_role_labels(chk):
    """Transcripts that name BOTH parties by role, not by code.

    Two things go wrong here, and both are silent. Choosing the respondent by who
    speaks the most picks the INTERVIEWER whenever they read out a long guide —
    admitting their words as evidence. And every file in such a batch carries the
    same respondent label, so naming outputs after it would make each interview
    overwrite the last.
    """
    print("\nstage 0 — role-word labels ('Anketár' / 'Respondent')")
    files = sorted((FIX / "role_labels").glob("*.txt"))
    chk("fixture batch has more than one file", len(files) > 1, len(files))

    labels, stems = [], []
    for f in files:
        _, resp, rep = prepare_one(f, None, None)
        labels.append(resp)
        stems.append(f.stem)
        chk(f"{f.name}: the RESPONDENT is chosen, not the interviewer",
            resp == "Respondent", f"picked {resp!r}")
        chk(f"{f.name}: interviewer recognised despite not being a project code",
            "Anketár" in rep["speakers"] and rep["speakers"].get("Anketár", 0) > 0,
            dict(rep["speakers"]))
        chk(f"{f.name}: no warning — the roles are settled, not guessed",
            not rep.get("warning"), rep.get("warning"))

    use_label, note = choose_id_source(labels, stems, "auto")
    chk("identical labels are NOT used as interview ids", not use_label)
    chk("the fallback is explained rather than silent", bool(note), repr(note))

    try:
        choose_id_source(labels, stems, "label")
        chk("--id-from label refuses a colliding batch", False, "it did not raise")
    except ValueError as e:
        # Either reason is a correct refusal: these labels are role words AND they
        # collide. The role check fires first because it holds at any batch size.
        chk("--id-from label refuses a colliding batch",
            "not unique" in str(e) or "ROLE" in str(e), str(e)[:140])

    # The usual convention must be untouched: unique code labels stay the ids.
    code_labels = [f.stem for f in sorted((FIX / "transcripts_in").glob("*.txt"))]
    use_label, _ = choose_id_source(code_labels, [f"{s}_raw" for s in code_labels], "auto")
    chk("unique code-shaped labels are still used as ids", use_label)


def test_verification(chk):
    """Every verification status, on quotes whose outcome is known by construction."""
    print("\nverification — one finding per status")
    turns = vc.parse_turns(vc.read_transcript(FIX / "transcripts_num" / "OWN_01.txt"))
    recs = [json.loads(l) for l in (FIX / "coding" / "OWN_01.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    findings = [r for r in recs if r.get("record_type") == "finding"]
    chk("fixture covers every expected finding",
        {f["finding_id"] for f in findings} == set(EXPECTED_STATUS),
        f"fixture: {sorted(f['finding_id'] for f in findings)}")

    verif = vc.verify_findings(findings, turns)
    for fid, want in EXPECTED_STATUS.items():
        got = verif[fid].status
        chk(f"{fid} -> {want}", got == want, f"got {got!r}")

    print("\nverification — what reaches the page is the transcript's own text")
    v = verif["OWN_01-1a-02"]          # the model wrote this one without diacritics
    src = (FIX / "transcripts_num" / "OWN_01.txt").read_text(encoding="utf-8")
    chk("an accent-free quote is recovered WITH the source's accents",
        "Zmieniło" in v.verbatim, repr(v.verbatim[:60]))
    chk("the recovered text is a real substring of the transcript",
        v.verbatim in src)
    chk("a redacted quote keeps its brackets rather than being un-redacted",
        "[a district]" in verif["OWN_01-3a-01"].verbatim,
        repr(verif["OWN_01-3a-01"].verbatim[:80]))
    turn = vc.Turn(1, "R", "respondent",
                   "We moved to Brno in 2019 and the office there grew quickly after that.")
    turn.index()
    hit = vc.locate_quote("We moved to [a city] in 2019 and the office there grew quickly", [turn])
    chk("a placeholder with a word in it is a gap", hit is not None and hit.redacted)
    chk("a bracketed elision is not a gap: it joins what was not said together",
        all(vc.locate_quote(f"We moved to Brno {e} the office there grew quickly after that.",
                            [turn]) is None for e in ("[...]", "[…]")))
    chk("an inadmissible finding is never marked ok",
        not any(verif[f].ok for f in ("OWN_01-3a-02", "OWN_01-4a-01", "OWN_01-3b-01")))
    chk("locators point at the turn the quote was actually found in",
        verif["OWN_01-3a-01"].turn == 6 and verif["OWN_01-1a-01"].turn == 4,
        f"3a-01 turn {verif['OWN_01-3a-01'].turn}, 1a-01 turn {verif['OWN_01-1a-01'].turn}")


def test_stage3_contract(chk):
    """The stage 3 -> stage 4 channel, on a workbook built from the fixtures.

    Admissibility is not decided by string-matching English DISPLAY text in a
    spreadsheet cell: translating that text — which localising the reports does —
    would make stage 4 reject every finding in the corpus and report the whole
    thing as unverifiable. The machine column exists so that cannot happen.
    """
    import tempfile, contextlib, io as _io
    from openpyxl import load_workbook
    print("\nstage 3 -> stage 4 — the admissibility channel")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        iv = rep.Interview(FIX / "coding" / "OWN_01.jsonl", FIX / "transcripts_num")
        book = td / "summary_table.xlsx"
        rep.build_workbook([iv], book)
        man = rep.write_manifest([iv], book)

        base, _, excl, _, _ = syn.load_findings(book, allow_unchecked=False)
        chk("stage 4 admits exactly the verified findings",
            len(base) == 4, f"{len(base)} admitted")
        chk("the three inadmissible statuses are excluded and counted",
            dict(excl) == {"interviewer_turn": 1, "not_found": 2}, dict(excl))

        # An interview that produced NO admissible finding must still be in the
        # corpus roster. Built from the Findings sheet alone it has no rows, so it
        # leaves the roster silently and every "n of TOTAL" in the Results section
        # is computed against a denominator that is quietly too small — including
        # the silent-count, whose whole job is to say how many did not raise a
        # theme. Simulated by adding a Validation row for an interview with no
        # findings, which is exactly what stage 3 writes for one.
        quiet = td / "with_silent.xlsx"
        wbq = load_workbook(book)
        wbq["Validation"].append(["QUIET_09", "yes", 0, 0, 0, 0, 0, 0, "0", 0, 0])
        wbq.save(quiet)
        _, ivs, _, _, _ = syn.load_findings(quiet, allow_unchecked=False)
        chk("an interview with no admissible finding stays in the denominator",
            "QUIET_09" in ivs, ivs)

        wb = load_workbook(book); ws = wb["Findings"]
        hdr = [c.value for c in ws[1]]
        chk("the workbook carries a machine verification column",
            "verification_code" in hdr)
        chk("and a numeric turn column", "turn" in hdr)

        vcol = hdr.index("verification") + 1
        for r in range(2, ws.max_row + 1):
            val = ws.cell(r, vcol).value
            if val:
                ws.cell(r, vcol).value = "PŘELOŽENO " + val
        loc = td / "localised.xlsx"; wb.save(loc)
        got, _, _, _, _ = syn.load_findings(loc, allow_unchecked=False)
        chk("translating the DISPLAY column does not change admissibility",
            len(got) == len(base), f"{len(got)} vs {len(base)}")

        wb2 = load_workbook(book); ws2 = wb2["Findings"]
        h2 = [c.value for c in ws2[1]]
        ws2.delete_cols(h2.index("verification_code") + 1)
        nocode = td / "nocode.xlsx"; wb2.save(nocode)
        try:
            syn.load_findings(nocode, allow_unchecked=False)
            refused = ""
        except ValueError as e:
            refused = str(e)
        chk("a workbook without the machine column is refused, naming it",
            "verification_code" in refused, refused)

        import json as _json
        m = _json.loads(man.read_text(encoding="utf-8"))
        chk("the manifest identifies the study that produced the workbook",
            m["study_id"] == vc.STUDY.id and len(m["study_config_sha256"]) == 64)
        chk("the manifest records the coding frame, not just its size",
            m["codes"] == list(vc.SUBQ) and m["code_count"] == len(vc.SUBQ))


def test_derivations(chk):
    """No parent is ever inferred from how a code is spelled."""
    print("\nguide — parentage is data, not spelling")
    chk("codes_in() partitions the codes exactly once",
        sorted(c for s in vc.GUIDE.sections for c in vc.GUIDE.codes_in(s)) == sorted(vc.SUBQ))
    chk("section_of() answers for every code",
        all(vc.GUIDE.section_of(c) in vc.UNIT_TITLE for c in vc.SUBQ))
    # A guide whose section ids would defeat startswith()/[:1] must still work.
    from study import Study, canonical_bytes
    cfg = {"study": {"id": "prefix-probe"},
           "guide": {"shape": "sections_with_questions", "sections": [
               {"id": "S1", "title": "one", "questions": [{"id": "S1a", "label": "x"}]},
               {"id": "S2", "title": "ten", "questions": [{"id": "S2a", "label": "y"}]}]},
           "vocabularies": {"country": ["XX"], "transcript_lang": ["en"],
                            "time_frames": ["current", "unspecified"],
                            "groups": ["all", "unspecified"]}}
    g = Study(cfg, None, canonical_bytes(cfg)).guide
    chk("a two-character section id still resolves its codes",
        g.codes_in("S1") == ["S1a"] and g.section_of("S2a") == "S2",
        f"{g.codes_in('S1')} / {g.section_of('S2a')}")


# --------------------------------------------------------------------------- #
# Language and script
#
# Inline rather than in fixtures/: every string here is a sentence somebody
# invented at a keyboard, and putting them in the test that asserts on them keeps
# the claim and the evidence in one place. They are the committable corpus for
# everything the Latin fixtures cannot reach.
# --------------------------------------------------------------------------- #

RU_SRC = "Мой дом большой и красивый, я живу здесь уже долго."
RU_FLAT = "Мои дом большои и красивыи, я живу здесь уже долго."   # й written as и
TR_SRC = "İstanbul ve İzmir arasında sık sık yolculuk yapıyorum."
JA_SRC = "がっこうへいくのがすきです。まいにちあるいていきます。"
JA_KA = "かっこうへいくのがすきです。まいにちあるいていきます。"   # dakuten dropped
AR_SRC = "أنا أعمل في هذا المجال منذ عشر سنوات تقريبا."
AR_FLAT = "انا اعمل في هذا المجال منذ عشر سنوات تقريبا."          # hamza flattened


def _find(needle, source):
    n, im = vc.norm_map(source)
    return vc.recover_verbatim(needle, source, n, im)


def test_scripts(chk):
    print("\nscript — folding is gated, and the gate only ever tightens")

    # Latin: the behaviour this pipeline has always had, unchanged.
    chk("a Czech quote still verifies with every accent dropped",
        _find("mesto je krasne a lide jsou mili",
              "Město je krásné a lidé jsou milí tady") is not None)

    # Turkish. İ lowercases to TWO characters, so a fold with a length guard would
    # bail out and leave a capital İ standing in a lowercased string.
    chk("Turkish İ folds to i rather than surviving as a capital",
        vc._fold("İ") == "i" and vc._fold("ı") == "i")
    chk("a Turkish quote verifies with the dots normalised",
        _find("istanbul ve izmir arasinda sik sik yolculuk yapiyorum", TR_SRC) is not None)
    chk("and what comes back is the source's own spelling, not the model's",
        _find("istanbul ve izmir arasinda sik sik yolculuk yapiyorum", TR_SRC)
        == "İstanbul ve İzmir arasında sık sık yolculuk yapıyorum")

    # Cyrillic. й and и are different letters; ё and е are different letters.
    # Folding them would let a quotation verify against a passage that says
    # something else, so by default they do not fold.
    chk("Cyrillic й is NOT folded to и by default",
        _find(RU_FLAT, RU_SRC) is None)
    chk("but a study may switch its script on, and then it is",
        (lambda: _run_folded({"LATIN", "CYRILLIC"}, RU_FLAT, RU_SRC))() == RU_SRC)

    # Arabic. Same argument: أ إ آ are not ا with decoration.
    chk("Arabic hamza forms are NOT folded onto bare alef",
        _find(AR_FLAT, AR_SRC) is None)
    chk("and the failure is LABELLED as a folding decision, not a model failure",
        vc.would_match_folded(AR_FLAT, [vc.Turn(1, "R", "respondent", AR_SRC)]))

    # Japanese. The dakuten is a script mark that changes the consonant; it sits
    # in a block of its own precisely so a Latin-oriented fold cannot reach it.
    chk("Japanese dakuten is preserved — が does not match か",
        _find(JA_KA, JA_SRC) is None)
    chk("an identical Japanese quote still verifies",
        _find(JA_SRC, JA_SRC) == JA_SRC)

    print("\nscript — parsing a transcript that is not written in Latin")
    chk("a caseless speaker label is recognised (isupper() is False for all of them)",
        all(is_label_line(x) for x in ("聞き手", "回答者", "الباحث", "मुख्य")))
    chk("lowercase Latin prose is still rejected as a label",
        not is_label_line("to znamena ze") and not is_label_line("no wiec tak"))
    chk("a fullwidth colon opens a turn",
        label_prefix("聞き手：この分野には何年ぐらい携わっていますか。")
        == ("聞き手", "この分野には何年ぐらい携わっていますか。"))
    chk("a fullwidth-colon turn parses back out of a prepared transcript",
        [(t.number, t.speaker, t.role) for t in
         vc.parse_turns("# respondent: 回答者\n[001] 聞き手：おはようございます。\n"
                        "[002] 回答者：はい、よろしくお願いします。")]
        == [(1, "聞き手", "researcher"), (2, "回答者", "respondent")])

    print("\nscript — the tokenizer behind the `contains` warning")
    chk("the prefix cut sees past a Slavic case ending",
        vc.contains("nowa procedura wizowa", "procedury"))
    chk("a Japanese sentence is one token to the prefix cut, so it matches nothing",
        not vc.contains(JA_SRC, "がっこう"))
    chk("the char tokenizer, which such a study would declare, finds it",
        _with_tokenizer("char", lambda: vc.contains(JA_SRC, "がっこう")))
    chk("switching the tokenizer cannot touch the verbatim guarantee",
        _with_tokenizer("char", lambda: _find(JA_SRC, JA_SRC)) == JA_SRC)

    print("\nscript — the 1:1 invariant, over random text in every script above")
    alphabet = ("abcdež ěé\u0301\u0308…...„“—–\u200b ıİłđøАБйёاأآإ がか。．：:「」\t\n"
                "ﬁß½ĄĆĘŁŃÓŚŹŻáéíóöőúüű中文한국어हिन्दी")
    random.seed(20260908)
    bad = []
    for _ in range(20000):
        probe = "".join(random.choice(alphabet) for _ in range(random.randint(0, 40)))
        n, im = vc.norm_map(probe)
        if len(n) != len(im) or any(im[i] >= im[i + 1] for i in range(len(im) - 1)) \
                or any(not 0 <= i < len(probe) for i in im):
            bad.append(probe)
            break
    chk("20,000 random mixed-script strings keep one index per normalised character",
        not bad, f"first counterexample: {bad[0]!r}" if bad else "")

    # The assertion worth having regardless of this project: a fold that emitted
    # two characters for one would shift every later index and hand back the
    # wrong substring of the transcript, still looking verbatim.
    vc._FOLD_CACHE.clear()
    vc._NO_DECOMPOSITION["\u00fe"] = "th"
    try:
        vc.norm_map("a \u00fe b")
        caught = False
    except RuntimeError:
        caught = True
    finally:
        del vc._NO_DECOMPOSITION["\u00fe"]
        vc._FOLD_CACHE.clear()
    chk("a fold that is not 1:1 is refused where the index map is built", caught)


def _run_folded(scripts, needle, source):
    with vc.folding_scripts(frozenset(scripts)):
        n, im = vc.norm_map(source)
        return vc.recover_verbatim(needle, source, n, im)


def _with_tokenizer(name, fn):
    keep = vc.TOKENIZER
    vc.TOKENIZER = name
    try:
        return fn()
    finally:
        vc.TOKENIZER = keep


def _encodable(text: str, enc: str) -> bool:
    """Can `text` be written in `enc` at all? A codec that cannot carry the probe
    proves nothing about the ladder, so it is skipped rather than failed."""
    try:
        text.encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def test_encoding(chk):
    """A ladder ending in latin-1 would never raise, so none may."""
    print("\nencoding — a transcript is decoded or refused, never guessed")
    body = "Město je krásné — řekl.\n"
    for name, data in (
            ("plain UTF-8", body.encode("utf-8")),
            ("UTF-8 with a BOM", b"\xef\xbb\xbf" + body.encode("utf-8")),
            ("UTF-16 LE with a BOM", body.encode("utf-16")),
            ("UTF-16 BE with a BOM", b"\xfe\xff" + body.encode("utf-16-be")),
            ("UTF-32 with a BOM", body.encode("utf-32"))):
        chk(f"{name} round-trips",
            vc.decode_text(data, Path("probe.txt")) == body)
    # Which codec, and whether there is one at all, is study data. A study that
    # declares none must refuse the bytes rather than fall back on a codec that
    # never raises — that is the same failure the ladder was built to end, and it
    # has to be asserted for a study that declares no fallback, not only for one
    # that does.
    probe = body.replace("—", "-")
    legacy = [e for e in vc.STUDY.text.legacy_encodings if _encodable(probe, e)]
    if legacy:
        chk(f"a declared legacy codec ({legacy[0]}) is used, and announced",
            vc.decode_text(probe.encode(legacy[0]), Path("probe.txt")) == probe)
    else:
        try:
            vc.decode_text(probe.encode("cp1250"), Path("probe.txt"))
            refused = False
        except SystemExit:
            refused = True
        chk("a study declaring no legacy codec refuses rather than guessing", refused)
    try:
        vc.decode_text(b"ok \x81\xff\xfe stray bytes", Path("broken.txt"))
        refused = False
    except SystemExit:
        refused = True
    chk("bytes that decode as nothing are refused, not read with replacements", refused)


# --------------------------------------------------------------------------- #
# Output language
# --------------------------------------------------------------------------- #

def _doc_text(doc):
    return "\n".join(par.text for par in doc.paragraphs)


def _results_doc(locale_id):
    """Build a whole Results document from invented findings, in one locale.

    Nothing here reaches the network and no transcript is involved: stage 4 with
    key=None renders the document structure without calling the model, which is
    the path a dry run uses.
    """
    import locale_packs as lp
    from collections import Counter
    keep = (syn.L, rep.L, syn.SYNTHESIS_INSTRUCTION, rep.GENERATED_AT)
    # The document carries a "Generated:" timestamp to the minute. Two documents
    # built either side of a minute boundary differ in a number that has nothing
    # to do with the locale, which failed the "every number is identical" check
    # roughly once in sixty runs for no reason anyone could reproduce.
    rep.GENERATED_AT = "2026-01-01 00:00"
    pack = lp.load(locale_id)
    # A pack swapped in by hand must carry the same defaults the module-level one
    # gets from the study, or every message naming the study's sections raises.
    pack.defaults = dict(vc.LOCALE.defaults)
    syn.L = rep.L = pack
    try:
        interviews = ["XX_1", "XX_2", "XX_3"]
        sq = vc.SUBQ[0]
        findings = [{"interview_id": i, "subq": sq, "finding": f"finding from {i}",
                     "quote": "cituji doslova", "quote_en": "quoted verbatim",
                     "quote_loc": "turn 004", "is_solution": "false",
                     "finding_id": f"{i}-{sq}-01", "stance": "mixed",
                     "claim_type": "experience", "level_referred": "national",
                     "flags": ""} for i in interviews]
        synth = {c: syn.synthesize_subq(None, c, findings, interviews) for c in vc.SUBQ}
        return syn.build_results_doc(interviews, findings, synth, Counter(),
                                     "test-model", Path("book.xlsx"), 0,
                                     {"site": syn.L.country("PL"),
                                      "language": syn.L.language("pl")})
    finally:
        syn.L, rep.L, syn.SYNTHESIS_INSTRUCTION, rep.GENERATED_AT = keep


def test_locales(chk):
    print("\noutput language — the same document, written twice")
    en = _doc_text(_results_doc("en"))
    cs = _doc_text(_results_doc("cs"))

    chk("the English document reads as it always did",
        "This synthesis draws on 3 expert interviews conducted in Poland" in en, en[:180])
    chk("the Czech document is Czech, not English with accents",
        "Tato syntéza vychází z 3 expertních rozhovorů vedených v Polsku" in cs, cs[:180])
    # Not "no ' in ' anywhere": a study title is a proper name and is not
    # translated, so "...Artificial Intelligence in Slovak Enterprises" is correct
    # Czech output. The claim is about the COUNTRY phrase, so test that.
    chk("Czech takes its own preposition per country — 'v Polsku', not 'in Poland'",
        "v Polsku" in cs and "in Poland" not in cs)

    # The point of the whole exercise: the words changed and the numbers did not.
    en_n = re.findall(r"\d+", en)
    cs_n = re.findall(r"\d+", cs)
    chk("every number in the document is identical in both languages",
        en_n == cs_n, f"en {en_n[:14]}\ncs {cs_n[:14]}")
    chk("and the two documents really are different text",
        en != cs and len(cs) > 500)

    print("\noutput language — what translation is NOT allowed to touch")
    chk("the coverage rule is generated from the same cuts in both",
        vc.STUDY.describe_coverage_rule() in en and vc.STUDY.describe_coverage_rule() in cs)
    chk("interview ids are not translated", all(i in cs for i in ("XX_1", "XX_2", "XX_3")))
    chk("the workbook contract is untouched by the locale",
        "verification_code" in rep.FINDING_COLS and "verification" in rep.FINDING_COLS)


# --------------------------------------------------------------------------- #
# Stage -1: the guide document -> a study config
# --------------------------------------------------------------------------- #

GUIDE_DOC = """Interview guide — Water management in small municipalities

Section 1. Current situation
1.1 How long have you worked on water management in your municipality?
1.2 What are the main problems you face today?

Section 2. Coordination
2.1 Who do you coordinate with when a drought is declared?
2.2 Is there anything the regional office does that gets in the way?
"""

# What a model returns. Note the last as_asked: a fluent, plausible paraphrase of
# question 2.2 that is not in the document. This is the failure the stage exists
# to catch, and it is the same failure as a spliced quotation — a wording the
# model produced rather than copied.
GUIDE_PROPOSAL = {
    "shape": "sections_with_questions",
    "title": "Water management in small municipalities",
    "domain_statement": "expert interviews with municipal water officers",
    "topic": "water management",
    "sections": [
        {"title": "Current situation", "questions": [
            {"label": "Length of experience", "definition": "Years worked on water management.",
             "as_asked": "How long have you worked on water management in your municipality?"},
            {"label": "Main problems today", "definition": "Problems the respondent names now.",
             "as_asked": "What are the main problems you face today?"}]},
        {"title": "Coordination", "questions": [
            {"label": "Drought coordination partners", "definition": "Bodies coordinated with.",
             "as_asked": "Who do you coordinate with when a drought is declared?"},
            {"label": "Regional office obstacles", "definition": "Obstacles from the region.",
             "as_asked": "Does the regional office ever create obstacles for you?"}]}],
    "suggested_groups": ["municipal officers", "regional officers", "unspecified"],
}


def _draft(proposal=None, doc=GUIDE_DOC, **kw):
    opts = dict(study_id="water", country="CZ", lang="cs", locale="cs",
                fold_scripts=["LATIN"], tokenizer="prefix")
    opts.update(kw)
    return ng.build_draft(proposal or GUIDE_PROPOSAL, ng.GuideSource(doc), **opts)


def test_stage_minus_one(chk):
    print("\nstage -1 — as_asked is to the guide what quote is to the transcript")
    guide, prov = ng.normalize(GUIDE_PROPOSAL, ng.GuideSource(GUIDE_DOC))
    qs = [q for s in guide["sections"] for q in s["questions"]]

    chk("a paraphrased question wording is caught, not stored as if checked",
        prov["as_asked_unverified_codes"] == ["2b"], prov["as_asked_unverified_codes"])
    chk("three of four wordings were located in the document",
        (prov["as_asked_verified"], prov["as_asked_unverified"]) == (3, 1))
    chk("what is stored for a located wording is the DOCUMENT's text, not the model's",
        all(q["as_asked"] in GUIDE_DOC for q in qs if q["id"] != "2b"))
    chk("the unlocated wording is kept, so a person can judge it",
        [q for q in qs if q["id"] == "2b"][0]["as_asked"].startswith("Does the regional"))
    chk("definitions are never claimed to be verified",
        prov["definitions_verified"] is False and "unverified" in prov["note"].lower()
        or "not verified" in prov["note"])

    print("\nstage -1 — ids are assigned by counting, never by the model")
    chk("the model schema has no id field anywhere to put one in",
        "id" not in json.dumps(ng.RESPONSE_SCHEMA["properties"]["sections"]))
    chk("ids come out ordered and stable", [q["id"] for q in qs] == ["1a", "1b", "2a", "2b"])
    # Ten or more sections is where unpadded numbering breaks: '1' is a prefix of
    # '10', and study._build_guide refuses that outright because anything grouping
    # by prefix would double-count.
    ids = ng.section_ids(12)
    chk("twelve sections get collision-free ids", ids[0] == "01" and ids[-1] == "12")
    chk("no section id is a prefix of another",
        not [(a, b) for a in ids for b in ids if a != b and b.startswith(a)])
    chk("which unpadded numbering would NOT have managed",
        any(a != b and b.startswith(a)
            for a in map(str, range(1, 13)) for b in map(str, range(1, 13))))

    print("\nstage -1 — a draft cannot code a corpus until somebody reads it")
    d = _draft()
    chk("the draft is marked as a draft", d["review_status"] == ng.DRAFT_STATUS)
    chk("load_study REFUSES it in that state", _refuses_draft(d))
    d2 = dict(d, review_status="reviewed 2026-09-08")
    s = st.Study(d2, None, st.canonical_bytes(d2))
    chk("and accepts it once the status is changed",
        len(s.guide) == 4 and s.guide.section_of("2b") == "2")
    chk("the model's vocabulary proposals stay out of the vocabularies",
        d["vocabularies"]["groups"] == ["unspecified"]
        and "municipal officers" in d["_suggestions"]["groups"])
    chk("and _suggestions is invisible to the loader",
        not hasattr(s, "suggestions") and "_suggestions" not in st._strip_comments(d2))

    print("\nstage -1 — an oral guide says so instead of pretending")
    p = _draft(doc=None)["_provenance"]
    chk("with no source document nothing is reported as verified",
        (p["as_asked_source"], p["as_asked_verified"]) == ("none", 0))
    chk("and the note says outright that nothing was checked",
        "NO as_asked wording has been checked" in p["note"])

    print("\nstage -1 — all three guide shapes normalise")
    for shape, nsec, nq, want in (("sections_with_questions", 12, 2, 24),
                                  ("questions_only", 1, 14, 14),
                                  ("sections_only", 3, 1, 3)):
        prop = {"shape": shape, "title": "T", "sections": [
            {"title": f"S{i}", "questions": [
                {"label": f"q{i}{j}", "definition": "d", "as_asked": f"Question {i}.{j} text?"}
                for j in range(nq)]} for i in range(nsec)]}
        doc = "\n".join(f"Question {i}.{j} text?" for i in range(nsec) for j in range(nq))
        d = dict(_draft(prop, doc), review_status="reviewed")
        g = st.Study(d, None, st.canonical_bytes(d)).guide
        chk(f"{shape}: {want} codes, each with exactly one parent",
            len(g) == want and all(g.section_of(c) in g.sections for c in g.codes),
            f"{len(g)} codes")


def test_stage_minus_one_cli(chk):
    """The three guards that stop a draft becoming a config by accident."""
    import tempfile
    print("\nstage -1 — the output cannot be anything but a draft")
    d = Path(tempfile.mkdtemp())
    prop = d / "proposal.json"
    prop.write_text(json.dumps(GUIDE_PROPOSAL), encoding="utf-8")
    src = d / "guide.txt"
    src.write_text(GUIDE_DOC, encoding="utf-8")
    base = ["--in", str(src), "--from-json", str(prop), "--study-id", "water"]

    def run(out, extra=()):
        buf, keep = io.StringIO(), sys.stdout
        sys.stdout = buf                      # the CLI's own report is not the test
        try:
            return ng.main(base + ["--out", str(out)] + list(extra))
        except SystemExit as e:
            return e.code
        finally:
            sys.stdout = keep

    chk("writing straight to study.json is refused",
        run(d / "study.json") == 2)
    chk("so is any other name that is not a draft",
        run(d / "mystudy.json") == 2)
    out = d / "study.draft.json"
    chk("a .draft.json name is accepted", run(out) == 0 and out.exists())
    chk("and an existing draft is not overwritten silently", run(out) == 1)
    chk("--force is the way to say you meant it", run(out, ["--force"]) == 0)
    buf, keep = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        refused = ng.check(out) == 1
    finally:
        sys.stdout = keep
    chk("--check reports a draft as refused, rather than reading it", refused)


def _refuses_draft(cfg):
    import tempfile
    f = Path(tempfile.mkdtemp()) / "study.draft.json"
    f.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    try:
        st.load_study(f)
        return False
    except st.ConfigError:
        return True


# --------------------------------------------------------------------------- #
# The provider layer, exercised without a network
# --------------------------------------------------------------------------- #

class _Scripted:
    """A provider that returns a prepared list of responses and records requests.

    Enough to test the pipeline half of the provider split — continuation,
    token accounting, routing capture — with nothing sent anywhere.
    """

    def __init__(self, name, responses, caps):
        self.name, self.model, self.base_url = name, "stub", "stub://"
        self._responses, self._caps = list(responses), caps
        self.seen = []

    def capabilities(self):
        return self._caps

    def generate(self, req, on_retry=None):
        self.seen.append(req)
        return self._responses.pop(0)


def _args(**kw):
    import argparse
    a = argparse.Namespace(prompt=None, max_tokens=8192, thinking_budget=0,
                           max_continuations=6, seed=None, top_p=1, temperature=0)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


OPENAI_CAPS = pv.Capabilities("prompted", True, True, False, False, "seeded")
GEMINI_CAPS = pv.Capabilities("schema", True, False, True, True, "budgeted_reasoning")

REC = '{"record_type": "finding", "finding_id": "OWN_01-1a-%02d"}'


def test_providers(chk):
    # -- what the two endpoints call a truncated response -------------------
    g = pv.GeminiNative("m")
    o = pv.OpenAICompatible("m")
    chk.eq("Gemini MAX_TOKENS normalises to 'length'",
           pv.GEMINI_FINISH.get("MAX_TOKENS"), "length")
    chk.eq("OpenAI-compatible 'length' normalises to 'length'",
           pv.OPENAI_FINISH.get("length"), "length")
    chk.ok("the two raw tokens for truncation are NOT the same string, which is why "
           "continuation must key off the normalised one",
           "MAX_TOKENS" != "length")

    # -- continuation fires on a truncated OpenAI-compatible response --------
    src = FIX / "transcripts_num" / "OWN_01.txt"
    responses = [
        pv.GenResponse(REC % 1, "length", "length", pv.Usage(11, 22), {}, "none", "Fireworks"),
        pv.GenResponse(REC % 2, "stop", "stop", pv.Usage(13, 24), {}, "none", "Fireworks"),
    ]
    prov = _Scripted("openrouter", responses, OPENAI_CAPS)
    lines, t_in, t_out, served, outcome = r1.code_one(src, "OWN_01", "PL", "PROMPT",
                                                      _args(), prov)
    chk.eq("a truncated OpenAI-compatible response is continued, not accepted as final",
           len(prov.seen), 2)
    chk.eq("both rounds' records are kept", len(lines), 2)
    chk.eq("token counts add across rounds", (t_in, t_out), (24, 46))
    chk.eq("the upstream host that served the run is captured", served, {"Fireworks"})
    chk.ok("the continuation turn names the record to resume after",
           "OWN_01-1a-01" in prov.seen[1].messages[-1].content)

    # -- a provider that reports nothing must not produce a free-looking run --
    prov = _Scripted("vllm", [pv.GenResponse(REC % 1, "stop", "stop", pv.Usage())],
                     OPENAI_CAPS)
    _, t_in, t_out, _, _ = r1.code_one(src, "OWN_01", "PL", "PROMPT", _args(), prov)
    chk.ok("unreported token counts stay None rather than becoming zero",
           t_in is None and t_out is None)
    chk.ok("and the cost line says so instead of printing a total",
           "cannot be computed" in pv.cost_line("vllm", "stub", pv.Usage(t_in, t_out)))

    # -- no reasoning budget is invented for a provider that has none --------
    prov = _Scripted("openrouter", [pv.GenResponse("", "stop", "stop", pv.Usage())],
                     OPENAI_CAPS)
    r1.code_one(src, "OWN_01", "PL", "PROMPT", _args(thinking_budget=40960, seed=7), prov)
    chk.ok("a thinking budget is NOT sent to a provider without one",
           prov.seen[0].reasoning is None)
    chk.eq("a seed is sent where the provider accepts one", prov.seen[0].seed, 7)

    # -- request bodies ------------------------------------------------------
    body = o.build_body(pv.GenRequest([pv.Msg("user", "U")], top_p=None))
    chk.ok("top_p is omitted entirely when suppressed — Anthropic rejects it "
           "alongside temperature", "top_p" not in body and body["temperature"] == 0)
    chk.ok("top_p is sent when it is set",
           o.build_body(pv.GenRequest([pv.Msg("user", "U")]))["top_p"] == 1)
    chk.ok("the Gemini body still carries topP, so existing corpora reproduce",
           g.build_body(pv.GenRequest([pv.Msg("user", "U")]))["generationConfig"]["topP"] == 1)
    # Some current models accept no sampling parameters at all. Sending one is
    # not free: it is dropped upstream and the manifest then records a control
    # the run never had.
    no_t = o.build_body(pv.GenRequest([pv.Msg("user", "U")], temperature=None))
    chk.ok("temperature is omitted entirely when suppressed",
           "temperature" not in no_t and no_t["top_p"] == 1)
    gno_t = g.build_body(pv.GenRequest([pv.Msg("user", "U")], temperature=None))
    chk.ok("... on the Gemini path too",
           "temperature" not in gno_t["generationConfig"])
    # The serialisation gate: suppressing nothing must still serialise exactly
    # as the default body.
    chk.eq("the default Gemini generationConfig is unchanged",
           json.dumps(g.build_body(pv.GenRequest(
               [pv.Msg("user", "U")], max_output_tokens=8192))["generationConfig"]),
           json.dumps({"temperature": 0, "topP": 1, "maxOutputTokens": 8192}))

    # -- an absent finish reason is not "complete" ---------------------------
    # Reading a missing finish_reason as "stop" is the one failure nothing
    # downstream can see: continuation never fires and the interview's tail is
    # simply gone, with a written file and nothing in the log.
    class _NoFinish:
        def __init__(self, out): self.out = out
        def __call__(self, *a, **kw):
            return {"choices": [{"message": {"content": "{}"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": self.out}}
    real_post = pv._post
    try:
        pv._post = _NoFinish(50)
        r = pv.OpenAICompatible("m").generate(pv.GenRequest([pv.Msg("user", "U")]))
        chk.eq("an absent finish_reason normalises to 'unknown', never 'stop'",
               r.finish, "unknown")
    finally:
        pv._post = real_post

    chk.eq("a stated finish reason is still normalised as before",
           pv.OPENAI_FINISH.get("length"), "length")

    # -- pricing never bills one model at another's rate ----------------------
    chk.eq("a release-channel suffix prices as the model it names",
           pv.price_of("gemini", "gemini-3.1-pro-preview"),
           pv.price_of("gemini", "gemini-3.1-pro"))
    chk.ok("a capability suffix does NOT inherit the parent's price",
           pv.price_of("gemini", "gemini-3.1-pro-flash-lite") is None,
           "prefix matching would bill a lite model at pro rates")
    chk.ok("an unknown model has no price rather than a neighbour's",
           pv.price_of("gemini", "gemini-99-imaginary") is None)

    # -- a config key nothing reads is an error, not a no-op -----------------
    import json as _json, tempfile as _tf
    base = _json.loads((HERE / "studies" / "example" / "study.json").read_text(encoding="utf-8"))
    with _tf.TemporaryDirectory() as _td:
        bad = Path(_td) / "s.json"
        base["vocabularys"] = {}
        bad.write_text(_json.dumps(base), encoding="utf-8")
        try:
            st.load_study(bad)
            chk.ok("a misspelled config key is refused, never silently ignored", False,
                   "loaded a config with an unknown top-level key")
        except st.ConfigError as e:
            chk.ok("a misspelled config key is refused, never silently ignored",
                   "vocabularys" in str(e))
            chk.ok("... and the near-miss is named", "vocabularies" in str(e), str(e))
        base.pop("vocabularys")
        base["_note_to_self"] = "kept"
        bad.write_text(_json.dumps(base), encoding="utf-8")
        chk.ok("an underscore-prefixed key is still a comment",
               st.load_study(bad).id == "example")

    # (the run manifest is exercised behaviourally in test_manifest_provenance)

    # -- stage 4 is not tied to one vendor -----------------------------------
    # A researcher holding only an OpenRouter key could code a whole corpus and
    # then not write it up: the Results section was the one artefact that needed
    # a second vendor and an edit to synthesize.py.
    prov4, spec4 = syn.resolve_provider("openrouter-gpt-4o", None, None, None,
                                        "k", 300, False)
    chk.eq("stage 4 builds an OpenAI-compatible provider from a run profile",
           (spec4["provider"], spec4["model"]), ("openrouter", "openai/gpt-4o"))
    chk.ok("... and it is the shared transport, not a hand-rolled one",
           isinstance(prov4, pv.OpenAICompatible))
    _, spec4g = syn.resolve_provider(None, None, None, None, "k", 300, False)
    chk.eq("stage 4 still defaults to the Gemini model the corpora were written with",
           (spec4g["provider"], spec4g["model"]), ("gemini", syn.DEFAULT_MODEL))
    # Overriding the endpoint must drop the profile's key variable with it.
    _, spec4o = syn.resolve_provider("openrouter-gpt-4o", "gemini", None, None,
                                     "k", 300, False)
    chk.ok("--provider replaces the profile's api_key_env, never keeps it",
           "api_key_env" not in spec4o, spec4o)
    chk.ok("a dry run builds no provider and needs no key",
           syn.resolve_provider(None, None, None, None, None, 300, True)[0] is None)

    # -- profiles against a catalogue ---------------------------------------
    # The three ways a shipped profile goes stale are all silent at run time.
    real_cat, real_dir = pv.catalogue, pv.PROFILE_DIR
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "good.json").write_text(json.dumps({
            "provider": "openrouter", "model": "vendor/live", "max_tokens": 4096,
            "seed": 1}), encoding="utf-8")
        (d / "retired.json").write_text(json.dumps({
            "provider": "openrouter", "model": "vendor/gone"}), encoding="utf-8")
        (d / "toobig.json").write_text(json.dumps({
            "provider": "openrouter", "model": "vendor/live",
            "max_tokens": 999999, "seed": 1}), encoding="utf-8")
        (d / "noseed.json").write_text(json.dumps({
            "provider": "openrouter", "model": "vendor/nosampling", "max_tokens": 4096,
            "seed": 1}), encoding="utf-8")
        pv.catalogue = lambda *a, **k: {
            "vendor/live": {"context": 128000, "max_output": 8192, "prompt": 1.0,
                            "completion": 2.0, "name": "",
                            "parameters": ("temperature", "top_p", "seed")},
            "vendor/nosampling": {"context": 128000, "max_output": 8192, "prompt": 1.0,
                                  "completion": 2.0, "name": "",
                                  "parameters": ("max_tokens",)},
        }
        pv.PROFILE_DIR = d
        try:
            buf = io.StringIO()
            stdout, sys.stdout = sys.stdout, buf
            try:
                bad = r1.check_profiles("http://example.invalid/v1")
            finally:
                sys.stdout = stdout
        finally:
            pv.catalogue, pv.PROFILE_DIR = real_cat, real_dir
        out = buf.getvalue()
        chk.eq("--check-profiles counts every stale profile", bad, 3)
        chk.ok("... names a retired model id", "MODEL GONE" in out, out)
        chk.ok("... catches max_tokens over the model's output cap",
               "exceeds the model's output cap" in out, out)
        chk.ok("... catches a sampling key the model does not accept",
               "sends seed but the model accepts none" in out, out)
        chk.ok("... and passes the one that is current", "good: ok" in out, out)

    # -- Gemini thinking LEVEL, the replacement for the budget ----------------
    gem = pv.GeminiNative("gemini-x", api_key="k")
    lvl = gem.build_body(pv.GenRequest([pv.Msg("user", "U")],
                                       reasoning=pv.Reasoning(effort="high")))
    chk.eq("a thinking level is sent as thinkingLevel",
           lvl["generationConfig"].get("thinkingConfig"), {"thinkingLevel": "high"})
    bud = gem.build_body(pv.GenRequest([pv.Msg("user", "U")],
                                       reasoning=pv.Reasoning(budget=0, effort="high")))
    chk.eq("... and never beside a budget: Gemini rejects the two together",
           bud["generationConfig"].get("thinkingConfig"), {"thinkingBudget": 0})
    chk("thinking_level is a profile key, so selfcheck accepts the Flash configs",
        "thinking_level" in pv.PROFILE_KEYS)
    chk("the EU multi-region Vertex endpoint is Vertex too",
        r1.is_vertex("https://aiplatform.eu.rep.googleapis.com/v1/projects/p/locations/eu")
        and r1.is_vertex("https://europe-west4-aiplatform.googleapis.com/v1")
        and not r1.is_vertex("https://generativelanguage.googleapis.com/v1beta"))
    with tempfile.TemporaryDirectory() as td:
        both = Path(td) / "both.json"
        both.write_text(json.dumps({"provider": "gemini", "model": "gemini-x",
                                    "thinking_level": "high", "thinking_budget": 0}),
                        encoding="utf-8")
        bad = Path(td) / "bad.json"
        bad.write_text(json.dumps({"provider": "gemini", "model": "gemini-x",
                                   "thinking_level": "extreme"}), encoding="utf-8")
        probs_both, _ = r1.check_gemini_config(both)
        probs_bad, _ = r1.check_gemini_config(bad)
    chk("--check-profiles refuses a config that sets both a level and a budget",
        any("both thinking_level and thinking_budget" in p for p in probs_both), probs_both)
    chk("... and a level Gemini does not have",
        any("'extreme' is not one of" in p for p in probs_bad), probs_bad)

    # -- Anthropic's /models: native auth and native field names -------------
    seen = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=None):
        seen.append(req)
        return _Resp(json.dumps({"data": [{"id": "claude-x", "max_input_tokens": 1000000,
                                           "max_tokens": 128000}]}).encode())

    keep_open = pv.urllib.request.urlopen
    pv.urllib.request.urlopen = _fake_urlopen
    try:
        cat_a = pv.catalogue("https://api.anthropic.com/v1", "k")
        pv.catalogue("https://openrouter.ai/api/v1", "k")
    finally:
        pv.urllib.request.urlopen = keep_open
    chk.eq("Anthropic's /models is asked with x-api-key, not Bearer",
           (seen[0].get_header("X-api-key"), seen[0].get_header("Authorization")),
           ("k", None))
    chk.ok("... for every model, not the first page of 20",
           seen[0].full_url.endswith("?limit=1000"), seen[0].full_url)
    chk.eq("... and its limits are read, so the context guard can run",
           (cat_a["claude-x"]["context"], cat_a["claude-x"]["max_output"]),
           (1000000, 128000))
    chk.eq("any other endpoint keeps the Bearer key",
           seen[1].get_header("Authorization"), "Bearer k")
    chk.eq("a Claude run on Anthropic's API is priced from the book",
           pv.price_of("openai", "claude-opus-5"), (5.00, 25.00))

    pinned = pv.OpenAICompatible("m", extra_body={"provider": {"order": ["Together"]}})
    chk.eq("endpoint-specific routing reaches the body",
           pinned.build_body(pv.GenRequest([pv.Msg("user", "U")]))["provider"],
           {"order": ["Together"]})

    # -- an HTTP-200 error envelope is a failure, not an empty completion ----
    def _canned(body):
        prov = pv.OpenAICompatible("m", api_key="k")
        import providers as _pv
        keep = _pv._post
        _pv._post = lambda *a, **k: body
        try:
            return prov.generate(pv.GenRequest([pv.Msg("user", "U")]))
        finally:
            _pv._post = keep

    r = _canned({"error": {"code": 402, "message": "Insufficient credits"}})
    chk.eq("an OpenRouter 200-with-error body does NOT read as a clean stop",
           r.finish, "error")
    chk.ok("and the reason names the failure", "402" in r.provider_finish
           and "Insufficient credits" in r.provider_finish, r.provider_finish)
    chk.eq("an empty choices list is an error too, not a finished interview",
           _canned({"choices": []}).finish, "error")
    r = _canned({"choices": [{"message": {"content": None, "reasoning": "thinking..."},
                              "finish_reason": ""}]})
    chk.eq("a model that answered only in its reasoning field is flagged, not "
           "recorded as a clean empty stop", r.provider_finish, "REASONING_ONLY")
    r = _canned({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 100,
                           "completion_tokens_details": {"reasoning_tokens": 40}}})
    chk.eq("reasoning tokens are NOT added twice — OpenAI counts them inside "
           "completion_tokens", r.usage.billable_output, 100)
    chk.eq("Gemini's counts are disjoint and still sum",
           pv.Usage(output=100, reasoning=40).billable_output, 140)

    # -- a mid-interview API failure keeps what the earlier rounds paid for ---
    class _Dies:
        name, model, base_url = "openrouter", "stub", "stub://"
        def __init__(self, first):
            self._first, self._n = first, 0
        def capabilities(self):
            return OPENAI_CAPS
        def generate(self, req, on_retry=None):
            self._n += 1
            if self._n == 1:
                return self._first
            raise pv.ProviderError("HTTP 402: Insufficient credits")

    prov = _Dies(pv.GenResponse(REC % 1, "length", "length", pv.Usage(9, 9), {}, "none"))
    lines, _, _, _, outcome = r1.code_one(src, "OWN_01", "PL", "PROMPT", _args(), prov)
    chk.eq("records from the completed rounds survive an API failure", len(lines), 1)
    chk.ok("and the interview is marked as aborted, not complete",
           outcome.startswith("aborted"), outcome)

    # -- a finished answer whose findings were all dropped is not complete ---
    # gpt-oss-120b on Bologna interview01: a profile record parsed, the one line
    # after it did not, and the empty coding was written as complete and skipped
    # by every later run.
    profile = json.dumps({"record_type": "profile", "interview_id": "OWN_01"})
    prov = _Scripted("openrouter", [pv.GenResponse(
        profile + '\n{"record_type": "finding", "quote": "broken', "stop", "stop",
        pv.Usage(9, 9), {}, "none")], OPENAI_CAPS)
    lines, _, _, _, outcome = r1.code_one(src, "OWN_01", "PL", "PROMPT", _args(), prov)
    chk.ok("a coding with no finding left after dropping unparseable lines is incomplete",
           outcome.startswith("incomplete") and "no finding survived" in outcome, outcome)
    prov = _Scripted("openrouter", [pv.GenResponse(profile, "stop", "stop",
                                                   pv.Usage(9, 9), {}, "none")], OPENAI_CAPS)
    _, _, _, _, outcome = r1.code_one(src, "OWN_01", "PL", "PROMPT", _args(), prov)
    chk.eq("... but an interview with genuinely nothing to code, nothing dropped, is complete",
           outcome, "complete")

    # -- the fit is re-checked as the conversation grows ---------------------
    fat = "{" + " " * 60000 + '"record_type": "finding"}'
    prov = _Scripted("openrouter", [pv.GenResponse(fat, "length", "length", pv.Usage())] * 3,
                     OPENAI_CAPS)
    try:
        r1.code_one(src, "OWN_01", "PL", "PROMPT", _args(max_tokens=4096), prov,
                    {"context": 30000})
        chk.ok("a conversation that outgrows the window mid-interview is caught", False,
               "no SystemExit raised")
    except SystemExit as e:
        chk.ok("a conversation that outgrows the window mid-interview is caught",
               "continuation round" in str(e), str(e)[:200])

    # -- run profiles --------------------------------------------------------
    profiles = sorted(r1.PROFILE_DIR.glob("*.json"))
    chk.ok("run profiles are shipped", len(profiles) >= 2, len(profiles))

    # A version number is a dot, so Path("openrouter-llama-3.3-70b").suffix is
    # ".3-70b". Deciding "has an extension" that way made six of ten shipped
    # profiles unreachable by the name printed in their own availability list.
    for q in profiles:
        a = _args(profile=Path(q.stem), provider=None, model=None, base_url=None,
                  structured=None, max_tokens=None, thinking_budget=None,
                  max_continuations=None, sleep=None, seed=None, top_p=None,
                  no_top_p=False, temperature=None, no_temperature=False)
        try:
            r1.resolve_profile(a)
            chk.ok(f"[{q.stem}] --profile {q.stem} resolves by bare name", True)
        except SystemExit as e:
            chk.ok(f"[{q.stem}] --profile {q.stem} resolves by bare name", False, str(e)[:120])
    for path in profiles:
        args = _args(profile=path, provider=None, model=None, base_url=None,
                     structured=None, max_tokens=None, thinking_budget=None,
                     max_continuations=None, sleep=None, seed=None, top_p=None,
                     no_top_p=False, temperature=None, no_temperature=False)
        spec = r1.resolve_profile(args)
        name = path.stem
        try:
            prov = pv.build(dict(spec, api_key=""))
        except pv.ProviderError as e:
            chk.ok(f"[{name}] builds a provider", False, str(e))
            continue
        chk.ok(f"[{name}] builds a provider", True)
        chk.ok(f"[{name}] names the environment variable holding its key",
               bool(spec.get("api_key_env") or r1.KEY_ENV.get(spec["provider"])))
        chk.ok(f"[{name}] pins an exact model id, not a floating alias",
               "latest" not in prov.model)
        chk.ok(f"[{name}] leaves room to finish an interview across rounds",
               args.max_tokens * args.max_continuations >= 65536,
               args.max_tokens * args.max_continuations)
        chk.ok(f"[{name}] carries no API key",
               not any("key" in k.lower() and k != "api_key_env" for k in spec))

    suppressed = [q for q in profiles
                  if "top_p" in json.loads(q.read_text(encoding="utf-8"))
                  and json.loads(q.read_text(encoding="utf-8"))["top_p"] is None]
    chk.ok("some profile suppresses top_p — Anthropic rejects it beside temperature",
           bool(suppressed), [q.stem for q in profiles])
    for q in suppressed:
        args = _args(profile=q, provider=None, model=None, base_url=None,
                     structured=None, max_tokens=None, thinking_budget=None,
                     max_continuations=None, sleep=None, seed=None, top_p=None,
                     no_top_p=False, temperature=None, no_temperature=False)
        r1.resolve_profile(args)
        chk.ok(f"[{q.stem}] a null top_p survives resolution as None, not as 1",
               args.top_p is None, args.top_p)

    # -- the interview id is code's to assign, never the model's --------------
    import validate as val
    invented = [(1, {"record_type": "profile", "interview_id": "SK-XX",
                     "interview_id_source": "constructed"}),
                (2, {"record_type": "finding", "interview_id": "SK-XX",
                     "finding_id": "SK-XX-A1-01", "subq": "A1"}),
                (3, {"record_type": "note", "interview_id": "SK-XX", "subq": "A1"})]
    n, wrong = val.enforce_interview_id(invented, "F2_01_clean")
    chk.eq("every record carrying an invented id is corrected", n, 3)
    chk.eq("and the id it invented is named", wrong, ["SK-XX"])
    chk.eq("finding ids are renumbered onto the real id",
           invented[1][1]["finding_id"], "F2_01_clean-A1-01")
    chk.eq("and the profile stops claiming it constructed the id",
           invented[0][1]["interview_id_source"], "from_overrides")
    ok = [(1, {"record_type": "finding", "interview_id": "F2_01_clean",
               "finding_id": "F2_01_clean-A1-01"})]
    chk.eq("a coding that used the right id is left alone",
           val.enforce_interview_id(ok, "F2_01_clean"), (0, []))

    # The cheaper half of the same fix: the worked example must not demonstrate a
    # different id from the one the instruction gives.
    import prompt as pm
    sent = pm.assemble(vc.STUDY, {"interview_id": "F2_01_clean", "country": "SK"})
    stale = vc.STUDY.example_interview_id
    chk.ok("the placeholder id does not survive into a prompt that names a real one",
           bool(stale) and stale not in sent, stale)
    chk.ok("and the real id is what the example demonstrates",
           sent.count("F2_01_clean") > 1)

    # -- record parsing, on the shapes a non-Gemini model actually returns ---
    two = '{"record_type": "finding", "a": 1}\n{"record_type": "note", "b": 2}'
    arr = '[\n  {"record_type": "finding", "a": 1},\n  {"record_type": "note", "b": 2}\n]'
    chk.eq("plain JSONL parses", len(r1.clean_lines(two)), 2)
    chk.eq("pretty-printed JSONL parses",
           len(r1.clean_lines('{\n  "a": 1\n}\n{\n  "b": 2\n}')), 2)
    chk.eq("a JSON ARRAY is recovered rather than lost — every record ends in a "
           "comma, so the line parser finds nothing at all", len(r1.clean_lines(arr)), 2)
    chk.eq("a fenced JSON array is recovered too",
           len(r1.clean_lines("```json\n" + arr + "\n```")), 2)
    chk.eq("the fallback does not invent records out of prose",
           len(r1.clean_lines("Here are the findings I identified:")), 0)
    chk.ok("recovered records keep their non-ASCII characters intact",
           "ł" in r1.clean_lines('[{"q": "gdzie\u0142"}]')[0])

    # A malformed FIRST line must not swallow every record after it: each would
    # be glued onto the incomplete buffer and dropped with it (Gemini, sa-sc IP1).
    good = [json.dumps({"record_type": "finding", "n": i}) for i in range(3)]
    bad = '{"record_type": "profile", country: "INT"}'
    tally = {}
    chk.eq("the records after a malformed first line are kept",
           r1.clean_lines("\n".join([bad] + good), tally), good)
    chk.eq("and the malformed line is still counted as dropped",
           (tally.get("dropped"), tally.get("salvaged")), (1, 3))
    chk.eq("a pretty-printed record with an inner object on its own line is one record",
           len(r1.clean_lines('{\n  "record_type": "finding",\n  "q":\n  {"a": 1}\n}')), 1)
    chk.eq("an inner object of a broken pretty-printed record is not promoted",
           r1.clean_lines('{\n  "record_type": "finding",\n  "q":\n  {"a": 1}\n  oops\n'), [])

    # -- an interview too large for the context is refused, not truncated ----
    small = {"context": 20000}
    big = {"context": 200000}
    a = _args(max_tokens=8192)
    sent = "x" * int(30000 * r1.CHARS_PER_TOKEN)          # ~30k tokens
    chk.ok("an interview that fits is sent",
           r1.check_fits(big, sent, a, _Scripted("openrouter", [], OPENAI_CAPS),
                         Path("I.txt")) is None)
    try:
        r1.check_fits(small, sent, a, _Scripted("openrouter", [], OPENAI_CAPS),
                      Path("I.txt"))
        chk.ok("an over-context interview is refused before it is sent", False)
    except SystemExit as e:
        chk.ok("an over-context interview is refused before it is sent",
               "does not fit" in str(e) and "NOT IN TRANSCRIPT" in str(e))
    chk.ok("a model whose context the endpoint did not publish is not second-guessed",
           r1.check_fits({}, sent, a, _Scripted("openrouter", [], OPENAI_CAPS),
                         Path("I.txt")) is None)

    args = _args(profile=None, provider="openrouter", model="x/y", base_url=None,
                 structured=None, max_tokens=None, thinking_budget=None,
                 max_continuations=None, sleep=None, seed=None, top_p=None,
                 no_top_p=False, temperature=None, no_temperature=False)
    spec = r1.resolve_profile(args)
    chk.eq("an explicit --provider needs no profile file", spec["provider"], "openrouter")
    args = _args(profile=Path("gemini-3.1-pro"), provider="openrouter", model=None,
                 base_url=None, structured=None, max_tokens=None, thinking_budget=None,
                 max_continuations=None, sleep=None, seed=None, top_p=None, no_top_p=False, temperature=None, no_temperature=False)
    spec = r1.resolve_profile(args)
    chk.eq("--provider over a profile drops that profile's key variable, so one "
           "vendor's key is never sent to another's endpoint",
           spec.get("api_key_env"), None)
    chk.eq("and gets that endpoint's default base url",
           pv.build(dict(spec, api_key="")).base_url, pv.OPENROUTER)



# --------------------------------------------------------------------------- #
# Stage 2.5 — the cross-model comparison, and agreement with a human coding
#
# Built from scratch in a temp directory rather than from fixtures/, because what
# is under test is a RELATION between several codings of one interview, and the
# committed fixture corpus holds one coding. Codes are taken from whatever study
# is loaded, so this passes under any config — which is the property the whole
# generalisation exists to have.
# --------------------------------------------------------------------------- #

SYN_TRANSCRIPT = """# respondent: SYN_01

[001] Researcher: How did you begin?

[002] SYN_01: We started with a small pilot in the accounting team, and it saved perhaps two days a month.

[003] Researcher: What got in the way?

[004] SYN_01: The biggest obstacle was that nobody owned the data, so every question took a week.

[005] Researcher: And looking ahead?

[006] SYN_01: In two years I expect every department to have something running.
"""


def _fnd(iid, fid, code, quote, loc):
    return {"schema": vc.SCHEMA, "record_type": "finding", "interview_id": iid,
            "finding_id": fid, "subq": code, "unit": vc.GUIDE.section_of(code) or "",
            "finding": "synthetic", "quote": quote, "quote_loc": loc}


def test_manifest_provenance(chk):
    """Who made each coding, and what happens when nothing recorded it.

    The manifest is written after each interview, not once at the end of a run.
    A run killed part-way — a rate limit, a Ctrl-C — would otherwise leave its
    codings on disk with no row naming the model, prompt or upstream host behind
    them. The next run would skip them as 'already coded' and write a manifest
    describing only itself, so the folder would read as complete while eight of
    its eighteen interviews had no provenance at all, and the folder-level host
    list would read as if it covered them.
    """
    import code_interviews as r1
    print("\nrun manifest — an interrupted run must still say what it produced")

    chk.eq("a repaired file is the same interview, not a second one",
           vc.base_id("interview01.repaired"), "interview01")
    # Stage 2 names its output after the whole input filename, so validating a
    # repaired file yields interview01.repaired.repaired.jsonl — reachable,
    # because the documented command passes a shell glob.
    chk.eq("and a twice-repaired file is still that one interview",
           vc.base_id("interview01.repaired.repaired"), "interview01")

    def _row(iid, host="HostA", outcome="complete", tokens=(10, 20)):
        return {"interview_id": iid, "file": f"{iid}.txt", "records": 3,
                "findings": 2, "outcome": outcome, "written": f"{iid}.jsonl",
                "study_config_sha256": "s1", "prompt_sha256": "p1",
                "served_by": [host] if host else None,
                "tokens": {"prompt": tokens[0], "output": tokens[1]}}

    base = {"provider": "test", "model": "vendor/m", "routing_pinned": None}
    state = {"determinism_basis": "fixture", "thinking_budget_resolved": None}

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "coded"
        out.mkdir()
        for name in ("SYN_01.jsonl", "SYN_02.jsonl", "SYN_02.repaired.jsonl",
                     "SYN_03.jsonl.incomplete", "_prompt_used.md"):
            (out / name).write_text("{}\n", encoding="utf-8")

        # Only SYN_01 and SYN_02 are codings: the repaired file is SYN_02 again,
        # .jsonl.incomplete is the extension a partial result is parked under, and
        # an underscore-prefixed file is the run's own bookkeeping.
        chk.eq("the coded interviews of a folder, counted once each",
               r1.coded_ids_on_disk(out), ["SYN_01", "SYN_02"])
        chk.eq("a coding no manifest row accounts for is named",
               r1.unattested_codings(out, [_row("SYN_01")]), ["SYN_02"])
        chk.eq("and none is named when every coding has a row",
               r1.unattested_codings(out, [_row("SYN_01"), _row("SYN_02")]), [])

        # The hazard of an incremental write: writing after every interview means the
        # builder runs 19 times over a growing `coded`, and it has to give the
        # same answer for the same arguments every time.
        prev = {"tokens": {"prompt": 100, "output": 50}, "served_by": ["HostZ"],
                "interviews": [_row("SYN_00", host="HostZ", tokens=(100, 50))]}
        rows = [_row("SYN_01"), _row("SYN_02")]
        first = r1.manifest_doc(base, state, prev, rows, out)
        again = r1.manifest_doc(base, state, prev, rows, out)
        chk.eq("building the manifest twice gives the same document", first, again)
        chk.eq("tokens are the previous total plus this run's, counted once",
               first["tokens"], {"prompt": 120, "output": 90})
        # Written after each interview, an accumulator must not add the RUNNING
        # total to a `previous` that already holds it — quadratic over a batch.
        partial = r1.manifest_doc(base, state, prev, rows[:1], out)
        full = r1.manifest_doc(base, state, prev, rows, out)
        chk.eq("a second interview adds only its own tokens",
               full["tokens"]["prompt"] - partial["tokens"]["prompt"], 10)
        chk.eq("earlier interviews survive the merge",
               [c["interview_id"] for c in first["interviews"]],
               ["SYN_00", "SYN_01", "SYN_02"])
        chk.eq("every host that served the folder is kept",
               first["served_by"], ["HostA", "HostZ"])

        # The folder holds SYN_01 and SYN_02; the manifest here accounts for both
        # plus SYN_00, whose file is gone. Neither direction may be silent.
        chk.eq("a row whose coding is missing does not make the folder unattested",
               first["unattested"], None)
        thin = r1.manifest_doc(base, state, {}, [_row("SYN_01")], out)
        chk.eq("a coding with no row is recorded in the manifest itself",
               thin["unattested"], ["SYN_02"])

        # A row from a hand-edited or newer manifest that has no outcome must not
        # crash a write that happens after the batch has already been paid for.
        keyless = r1.manifest_doc(base, state,
                                  {"interviews": [{"interview_id": "SYN_09"}]}, rows, out)
        chk.ok("a row with no outcome is incomplete, not a crash",
               keyless["incomplete"] == ["SYN_09"])

        # Written by replacement, because an interrupt can land during a write
        # often enough to matter, and a half-written manifest costs the
        # provenance of the whole folder.
        mp = out / "_run_manifest.json"
        r1._write_json_atomic(mp, first)
        chk.ok("the manifest is written whole and parses back",
               json.loads(mp.read_text(encoding="utf-8"))["tokens"]["prompt"] == 120)
        chk.eq("and no temporary file is left behind",
               [f.name for f in out.glob("*.tmp*")], [])

    # -- a dropped connection is retried, not fatal -------------------------
    # http.client.IncompleteRead descends from Exception, not OSError, so the
    # network handler never caught it. A long completion is exactly when a proxy
    # drops the connection, and one dropped read ended a 19-interview batch in a
    # traceback partway through.
    import http.client as _http
    calls = {"n": 0}

    class _Flaky:
        def __init__(self, fail_times):
            self.fail_times = fail_times

        def __call__(self, url, headers, body, timeout, on_retry=None):
            calls["n"] += 1
            if calls["n"] <= self.fail_times:
                raise _http.IncompleteRead(b"xy")
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    real_post, real_sleep = pv._post, pv.time.sleep
    try:
        pv.time.sleep = lambda *_: None
        calls["n"] = 0
        pv._post = _Flaky(1)
        # Re-enter the real _post so the except clause under test runs.
        pv._post = real_post
        import urllib.request as _ur
        real_open = _ur.urlopen

        class _Conn:
            def __init__(self, fail_times):
                self.fail_times = fail_times

            def __call__(self, req, timeout=None):
                calls["n"] += 1
                if calls["n"] <= self.fail_times:
                    raise _http.IncompleteRead(b"xy")
                return self

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"ok": true}'

        calls["n"] = 0
        _ur.urlopen = _Conn(2)
        seen = []
        got = pv._post("http://example.invalid/v1/x", {}, {}, 5,
                       on_retry=lambda c, w: seen.append(c))
        chk.eq("a dropped connection is retried, not raised", got, {"ok": True})
        chk.eq("... after the reads that failed", calls["n"], 3)
        chk.eq("... and the retry is reported by name", seen, ["IncompleteRead"] * 2)

        calls["n"] = 0
        _ur.urlopen = _Conn(99)
        try:
            pv._post("http://example.invalid/v1/x", {}, {}, 5)
            raised = None
        except pv.ProviderError as e:
            raised = str(e)
        chk.ok("a connection that never recovers is a ProviderError, not a traceback",
               raised is not None and "dropped mid-response" in (raised or ""), raised)
        chk.ok("... naming how much arrived", "2 bytes read" in (raised or ""), raised)
    finally:
        _ur.urlopen = real_open
        pv._post, pv.time.sleep = real_post, real_sleep

    # -- records with no line break between them ----------------------------
    # gpt-oss-20b returned 1 profile and 14 findings, every field present, all
    # on one line with `}{` and nothing between. The line parser read it as one
    # malformed record and the whole interview came back as 'nothing usable'.
    a = '{"record_type": "profile", "interview_id": "SYN_01"}'
    b = '{"record_type": "finding", "finding_id": "SYN_01-1"}'
    c = '{"record_type": "finding", "finding_id": "SYN_01-2"}'
    chk.eq("records run together on one line are split on their own boundaries",
           r1._split_concatenated(a + b + c), [a, b, c])
    chk.eq("... and whitespace between them is allowed",
           len(r1._split_concatenated(a + "  " + b) or []), 2)
    chk.ok("one object is left to the ordinary path",
           r1._split_concatenated(a) is None)
    chk.ok("prose between objects is not swallowed",
           r1._split_concatenated(a + " and then I concluded " + b) is None)
    chk.ok("a truncated tail refuses the whole line",
           r1._split_concatenated(a + '{"record_type": "find') is None)

    # gpt-oss-20b, finish=error: 32,227 characters of concatenated records on one
    # line, the last one cut off mid-object. Returning None there discarded every
    # complete record ahead of the fragment and the run was reported as "nothing
    # usable returned" — a claim about the parser wearing the clothes of a claim
    # about the model.
    tally = {}
    salvaged = r1._split_concatenated(a + b + c + '{"record_type": "find', tally)
    chk.eq("a truncated tail keeps the complete records ahead of it",
           salvaged, [a, b, c])
    chk.eq("... and reports how many characters the fragment cost",
           tally.get("truncated_tail"), len('{"record_type": "find'))
    chk("... while one record plus a fragment is still left to the normal path",
        r1._split_concatenated(a + '{"rec') is None)
    chk("... as is one record followed by prose",
        r1._split_concatenated(a + " and then I concluded") is None)
    chk.eq("prose after SEVERAL records does not discard them either",
           r1._split_concatenated(a + b + " and then I concluded"), [a, b])
    fully = {}
    r1._split_concatenated(a + b, fully)
    chk("a fully consumed line reports no dropped tail",
        "truncated_tail" not in fully)

    buf = io.StringIO()
    stdout, sys.stdout = sys.stdout, buf
    try:
        tally = {}
        got = r1.clean_lines(a + b + c, tally)
    finally:
        sys.stdout = stdout
    chk.eq("the run-on line yields every record", len(got), 3)
    chk.eq("... counted, not silently absorbed", tally.get("run_on"), 3)
    chk.ok("... and reported on the console", "no break" in buf.getvalue(),
           buf.getvalue())
    # A well-formed JSONL response must be untouched: the split is never even
    # attempted on a line that is already one whole object.
    buf2 = io.StringIO()
    stdout, sys.stdout = sys.stdout, buf2
    try:
        plain = r1.clean_lines("\n".join([a, b, c]), {})
    finally:
        sys.stdout = stdout
    chk.eq("ordinary JSONL is unchanged", plain, [a, b, c])
    chk.eq("... and says nothing", buf2.getvalue(), "")

    # -- end to end: the run that was interrupted ---------------------------
    # Code three interviews, die on the third, and read the manifest a later run
    # would read.
    real_cat, real_code_one = pv.catalogue, r1.code_one
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tdir, out = root / "prepared", root / "coded"
        tdir.mkdir()
        for i in (1, 2, 3):
            (tdir / f"SYN_{i:02d}.txt").write_text(
                SYN_TRANSCRIPT.replace("SYN_01", f"SYN_{i:02d}"), encoding="utf-8")

        done = []

        def _stub(path, iid, country, prompt, args, prov, model_info=None, **kw):
            if len(done) == 2:            # the rate limit, then the Ctrl-C
                raise KeyboardInterrupt
            done.append(iid)
            rec = {"record_type": "finding", "finding_id": f"{iid}-1",
                   "interview_id": iid, "subq": vc.SUBQ[0], "quote": "x"}
            return [json.dumps(rec)], 11, 22, {"HostA"}, "complete"

        pv.catalogue = lambda *a, **k: {
            "vendor/live": {"context": 128000, "max_output": 8192, "prompt": 1.0,
                            "completion": 2.0, "name": "",
                            "parameters": ("temperature", "top_p", "seed")}}
        r1.code_one = _stub
        argv = sys.argv
        sys.argv = ["code_interviews.py", "--transcripts", str(tdir), "--out", str(out),
                    "--provider", "openrouter", "--model", "vendor/live",
                    "--sleep", "0", "--country", sorted(vc.VOCAB["country"])[0],
                    "--allow-unnumbered"]
        os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
        buf = io.StringIO()
        stdout, sys.stdout = sys.stdout, buf
        exc = None
        try:
            try:
                r1.main()
            except (KeyboardInterrupt, SystemExit) as e:
                exc = e
        finally:
            sys.stdout, sys.argv = stdout, argv
            pv.catalogue, r1.code_one = real_cat, real_code_one

        mp = out / "_run_manifest.json"
        if SCAFFOLD:
            chk.ok("a run under the template study is refused before anything is written",
                   not mp.exists() and "TEMPLATE config" in str(exc), str(exc)[:300])
            return
        chk.ok("an interrupted run still leaves a manifest", mp.exists(), buf.getvalue()[-900:])
        if mp.exists():
            man = json.loads(mp.read_text(encoding="utf-8"))
            chk.eq("... naming every interview it finished",
                   [c["interview_id"] for c in man["interviews"]], ["SYN_01", "SYN_02"])
            chk.eq("... with the host that served each one",
                   sorted({h for c in man["interviews"] for h in c["served_by"]}), ["HostA"])
            chk.eq("... and the tokens they cost, counted once",
                   man["tokens"], {"prompt": 22, "output": 44})

    # -- resuming a folder must say what changed under it --------------------
    # These three warnings are what stops a folder silently holding two
    # measurements.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        prev = {"provider": "openrouter", "model": "vendor/a",
                "study_config_sha256": "s" * 64, "prompt_sha256": "p" * 64,
                "routing_pinned": {"order": ["HostA"], "allow_fallbacks": False},
                "served_by": ["HostLegacy"], "tokens": {"prompt": 5, "output": 5},
                "interviews": [{"interview_id": "old", "outcome": "complete"}]}
        # A folder-level host list from a run that recorded no per-interview rows
        # is the ONLY record those interviews have; dropping it would lose them
        # silently.
        doc = r1.manifest_doc(base, state, prev, [_row("SYN_01")], out)
        chk.ok("a folder-level host list from an earlier run is carried forward",
               "HostLegacy" in (doc["served_by"] or []), doc["served_by"])

        src = (HERE / "code_interviews.py").read_text(encoding="utf-8")
        for what, marker in (("a changed model", "already holds coding from"),
                             ("a changed study or prompt", "are not comparable with"),
                             ("changed routing", "coded under different")):
            chk.ok(f"resuming a folder warns about {what}", marker in src)
        # ... and on the folder holding a coding. A run that failed every
        # interview leaves rows and no files, and telling the next run that the
        # folder's earlier interviews are not comparable is false when there are
        # none — which is exactly what a rate-limited batch leaves behind.
        chk.ok("a folder with no coding in it is not called incomparable",
               "held = bool(coded_ids_on_disk(args.out)) and previous" in src
               and src.count("if held ") + src.count("if held and") >= 3)

        # The warnings must be reachable before anything is spent, which is the
        # whole point of hoisting them above the loop.
        head = src[:src.index("    coded: list = []")]
        chk.ok("... and all three fire before the first interview is coded",
               all(m in head for m in ("already holds coding from",
                                       "are not comparable with",
                                       "coded under different")))

        # --force that fails leaves the earlier coding on disk; the row must go
        # on describing THAT file, not the attempt that replaced nothing.
        (out / "SYN_01.jsonl").write_text("{}\n", encoding="utf-8")
        (out / "SYN_01.jsonl.incomplete").write_text("{}\n", encoding="utf-8")
        good = dict(_row("SYN_01", host="HostA"), written="SYN_01.jsonl")
        failed = dict(_row("SYN_01", host="HostB", outcome="incomplete: finish=length"),
                      written="SYN_01.jsonl.incomplete")
        d = r1.manifest_doc(base, state, {"interviews": [good]}, [failed], out)
        chk.eq("a failed re-code does not take over the row of the coding on disk",
               d["interviews"][0]["served_by"], ["HostA"])
        chk.eq("... and the attempt is recorded rather than dropped",
               d["failed_recodes"], ["SYN_01"])
        chk.eq("... so the folder is not called incomplete for a complete coding",
               d["incomplete"], [])

        # A re-run that made no call (nothing left to ask) must not overwrite the
        # basis of the codings already in the folder ...
        no_call = {"determinism_basis": r1.NO_CALL_BASIS, "thinking_budget_resolved": None}
        earlier = {"interviews": [good], "determinism_basis": "thinking_level — measured",
                   "thinking_budget_resolved": "low"}
        d = r1.manifest_doc(base, no_call, earlier, [], out)
        chk.eq("a run that made no call keeps the folder's determinism basis",
               (d["determinism_basis"], d["thinking_budget_resolved"]),
               ("thinking_level — measured", "low"))
        # ... but with nothing earlier to keep, it still says it has none.
        d = r1.manifest_doc(base, no_call, {"interviews": []}, [], out)
        chk.eq("... and a first run that made no call still claims no basis",
               d["determinism_basis"], r1.NO_CALL_BASIS)
        d = r1.manifest_doc(base, state, earlier, [], out)
        chk.eq("... while a run that did call reports its own",
               d["determinism_basis"], "fixture")

    # A run whose every call failed never asked for a reasoning budget, so it
    # cannot have been refused one. Claiming otherwise is a false statement about
    # reproducibility in the one field that exists to record it.
    class _Caps:
        supports_reasoning_budget = True
        determinism_basis = "thinking_budget pinned"

    class _Args:
        thinking_budget, seed, temperature = 40960, None, None

    saved = dict(r1._THINKING)
    try:
        r1._THINKING.update({"resolved": False, "value": None})
        chk.eq("a run that never completed a call claims no determinism basis",
               r1.run_state(_Caps(), _Args())["determinism_basis"],
               "not established: no call completed")
        r1._THINKING.update({"resolved": True, "value": 40960})
        chk.eq("a run that got the budget it asked for says so",
               r1.run_state(_Caps(), _Args())["determinism_basis"], "thinking_budget pinned")
        r1._THINKING.update({"resolved": True, "value": None})
        chk.eq("a run that was refused it says that instead",
               r1.run_state(_Caps(), _Args())["determinism_basis"],
               "degraded: requested budget was refused")
    finally:
        r1._THINKING.clear()
        r1._THINKING.update(saved)


def _write_run(folder, model, records_by_iid, transcripts, rows=None):
    folder.mkdir(parents=True, exist_ok=True)
    for iid, recs in records_by_iid.items():
        (folder / f"{iid}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    (folder / "_run_manifest.json").write_text(json.dumps({
        "provider": "test", "model": model, "served_by": ["fixture"],
        "study_id": vc.STUDY.id, "prompt_sha256": "deadbeef",
        "transcripts": str(transcripts),
        "tokens": {"prompt": 1000, "output": 200},
        "determinism_basis": "fixture",
        # One row per coding unless a test asks for fewer, so an existing
        # fixture reads as fully attested and nothing changes under it.
        "interviews": rows if rows is not None else
                      [{"interview_id": i, "outcome": "complete", "written": f"{i}.jsonl",
                        "served_by": ["fixture"], "prompt_sha256": "deadbeef"}
                       for i in records_by_iid],
    }), encoding="utf-8")


def test_compare(chk):
    import compare as cmp
    import study as _st

    codes = list(vc.SUBQ)
    if len(codes) < 4:
        chk.ok("compare: study has enough codes for the fixture", False,
               f"needs 4, study {vc.STUDY.id} has {len(codes)}")
        return
    c0, c1, c2, c3 = codes[:4]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tdir = root / "t"
        tdir.mkdir()
        (tdir / "SYN_01.txt").write_text(SYN_TRANSCRIPT, encoding="utf-8")

        q_a1 = "We started with a small pilot in the accounting team"
        q_a2 = "The biggest obstacle was that nobody owned the data"
        # Begins verbatim, then continues into words nobody said. The failure
        # mode the whole method exists to catch, and the one no reader can see.
        q_a3 = ("In two years I expect every department to be fully automated "
                "and staffed by agents.")
        q_b1 = "nobody owned the data, so every question took a week"

        _write_run(root / "coded_a", "model-a", {"SYN_01": [
            _fnd("SYN_01", "SYN_01-1", c0, q_a1, "turn 002"),
            _fnd("SYN_01", "SYN_01-2", c2, q_a2, "turn 004"),
            _fnd("SYN_01", "SYN_01-3", c2, q_a3, "turn 006"),
        ]}, tdir)
        _write_run(root / "coded_b", "model-b", {"SYN_01": [
            _fnd("SYN_01", "SYN_01-1", c1, q_b1, "turn 004"),
        ]}, tdir)

        cache = {}
        a = cmp.load_run(str(root / "coded_a"), None, cache)
        b = cmp.load_run(str(root / "coded_b"), None, cache)

        # The transcript folder came from the manifest, not the command line.
        chk.eq("compare: transcript resolved from the run manifest",
               a.codings["SYN_01"].transcript.name, "SYN_01.txt")

        sa = cmp.run_stats(a, codes)
        sb = cmp.run_stats(b, codes)
        chk.eq("compare: model-a findings", sa["findings"], 3)
        chk.eq("compare: model-a verified", sa["verified"], 2)
        chk.eq("compare: model-a not found", sa["not_found"], 1)
        chk.eq("compare: model-a codes covered", sa["codes_covered"], 2)
        chk.eq("compare: model-a max per code", sa["max_per_code"], 2)
        chk.eq("compare: model-b max per code", sb["max_per_code"], 1)
        chk.eq("compare: no off-frame codes", sa["off_frame_codes"], {})

        # The splice, characterised: it begins with words the respondent really
        # said. A pipeline that only reported 'not found' would lose that.
        fab = sa["fabrications"]
        chk.eq("compare: one unverifiable quotation characterised", len(fab), 1)
        pre = fab[0]["real_prefix"] if fab else -1
        chk.eq("compare: splice prefix is the real head of the sentence",
               pre, len("In two years I expect every department to"))
        chk.ok("compare: outright invention would score zero prefix",
               cmp.longest_real_prefix("Nothing here was ever spoken aloud by anyone.",
                                       a.codings["SYN_01"].turns) == 0)

        # -- the human coding ------------------------------------------------ #
        ref_csv = root / "human.csv"
        with open(ref_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["pid", "code", "theme", "verbatim"])
            w.writerow(["SYN_01", c0, "first",
                        "We started with a small pilot in the accounting team, "
                        "and it saved perhaps two days a month."])
            w.writerow(["SYN_01", c1, "second",
                        "The biggest obstacle was that nobody owned the data, "
                        "so every question took a week."])
            w.writerow(["SYN_01", c3, "third",
                        "This sentence was never spoken by anybody in this interview."])
        ref = _st.Reference({"path": str(ref_csv), "frame": "study", "columns": {
            "interview_id": "pid", "code": "code", "label": "theme",
            "quote": "verbatim"}}, None)
        segs = cmp.load_reference(ref, None)
        chk.eq("compare: reference rows read", len(segs), 3)
        # Excel writes a UTF-8 BOM. Under plain utf-8 the first column comes back
        # as '\ufeffpid' and the lookup fails naming a column that is visibly there.
        bom = root / "human_bom.csv"
        bom.write_bytes(b"\xef\xbb\xbf" + ref_csv.read_bytes())
        ref_bom = _st.Reference({"path": str(bom), "columns": {
            "interview_id": "pid", "code": "code", "quote": "verbatim"}}, None)
        chk.eq("compare: a reference saved from Excel still loads",
               len(cmp.load_reference(ref_bom, None)), 3)

        id_map = cmp.map_ids((s.ref_id for s in segs), ["SYN_01"])
        chk.eq("compare: reference id mapped", id_map, {"SYN_01": "SYN_01"})
        chk.eq("compare: id maps across a filename suffix",
               cmp.map_ids(["F2_01"], ["F2_01_clean"]), {"F2_01": "F2_01_clean"})
        # A coding spreadsheet and a transcript filename never agree on
        # punctuation. Without this the real corpus joins on nothing at all and
        # every model scores zero recall with no error anywhere.
        chk.eq("compare: ... and across a separator the reference writes differently",
               cmp.map_ids(["F2.01"], ["F2_01_clean"]), {"F2.01": "F2_01_clean"})
        chk.eq("compare: an exact id beats a prefix",
               cmp.map_ids(["F2_01"], ["F2_01", "F2_01_clean"]), {"F2_01": "F2_01"})
        # Normalising with a [0-9a-z] class would delete every non-Latin letter,
        # collapsing two different interviews onto one key and attaching one
        # respondent's human coding to another's findings.
        chk.eq("compare: non-Latin ids stay distinct",
               cmp.map_ids(["Ф2.01", "Ц2.01"], ["Ф2_01_clean", "Ц2_01_clean"]),
               {"Ф2.01": "Ф2_01_clean", "Ц2.01": "Ц2_01_clean"})
        chk.eq("compare: an ambiguous id is refused, never guessed",
               cmp.map_ids(["F2_1"], ["F2_1_a", "F2_1_b"]), {})
        chk.eq("compare: a bare prefix is not a match",
               cmp.map_ids(["F2_1"], ["F2_15"]), {})

        turns = a.codings["SYN_01"].turns
        for s in segs:
            s.hit = vc.locate_quote(s.quote, turns)
        located = sum(1 for s in segs if s.hit is not None)
        chk.eq("compare: the reference is held to the same verifier", located, 2)

        by_iid = {"SYN_01": segs}
        ra = cmp.reference_stats(a, by_iid, 0.5, True)
        rb = cmp.reference_stats(b, by_iid, 0.5, True)
        chk.eq("compare: unlocatable human segments excluded from recall",
               ra["human_segments"], 2)
        chk.eq("compare: model-a recall", (ra["human_matched"], ra["recall_pct"]), (2, 100.0))
        chk.eq("compare: model-a precision",
               (ra["model_matched"], ra["model_findings"]), (2, 2))
        chk.eq("compare: model-b recall", (rb["human_matched"], rb["recall_pct"]), (1, 50.0))
        # Same evidence, different label: the span matched, the code did not.
        chk.eq("compare: code agreement counts only matched spans", ra["code_pairs"], 2)
        chk.eq("compare: code agreement", (ra["code_agree"], ra["code_agree_pct"]),
               (1, 50.0))
        chk.ok("compare: coverage is reported beside recall, and is a share",
               ra["text_coverage_pct"] is not None and 0 < ra["text_coverage_pct"] <= 100
               and ra["text_precision_pct"] is not None)
        chk.eq("compare: coverage takes no threshold",
               cmp.reference_stats(b, by_iid, 1.0, True)["text_coverage_pct"],
               rb["text_coverage_pct"])

        # -- alpha, over respondent speech ------------------------------------ #
        turns_a = a.codings["SYN_01"].turns
        starts, length = cmp.respondent_offsets(turns_a)
        chk.eq("alpha: the continuum is respondent speech only",
               length, sum(len(t.text) for t in turns_a if t.role == "respondent"))
        chk.ok("alpha: ... and interviewer turns have no place in it",
               all(t.number not in starts for t in turns_a if t.role != "respondent"))
        chk.ok("alpha: reported beside coverage", ra["alpha_chars"] is not None
               and -1 <= ra["alpha_chars"] <= 1)
        chk.eq("alpha: chance baselines are the marked shares of the continuum",
               (ra["chance_precision_pct"], ra["chance_coverage_pct"]),
               (round(100 * ra["alpha_human_chars"] / ra["alpha_continuum_chars"], 1),
                round(100 * ra["alpha_model_chars"] / ra["alpha_continuum_chars"], 1)))
        chk.eq("alpha: takes no threshold",
               cmp.reference_stats(a, by_iid, 1.0, True)["alpha_chars"], ra["alpha_chars"])

        # -- by the human's category ------------------------------------------ #
        ref_cat = _st.Reference({"path": str(ref_csv), "frame": "study", "columns": {
            "interview_id": "pid", "code": "code", "label": "theme",
            "quote": "verbatim", "category": "theme"}}, None)
        segs_cat = cmp.load_reference(ref_cat, None)
        chk.eq("category: read from the declared column",
               [x.category for x in segs_cat], ["first", "second", "third"])
        for x in segs_cat:
            x.hit = vc.locate_quote(x.quote, turns)
        rc = cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True)["by_category"]
        chk.eq("category: an unlocatable segment's category is not reported",
               sorted(rc), ["first", "second"])
        chk.eq("category: per-category recall",
               {k: (v["matched"], v["segments"]) for k, v in rc.items()},
               {"first": (1, 1), "second": (1, 1)})
        chk.ok("category: covered text is attributed to the model code it was quoted under",
               all(v["quoted_under"] and sum(v["quoted_under"].values()) >= v["covered"] > 0
                   for v in rc.values()))
        chk.eq("category: absent when no category column is declared",
               ra["by_category"], {})

        # -- alpha within a category, by declared mapping ---------------------- #
        # Model a quoted the 'first' passage under c0 and the 'second' under c2.
        good = cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True,
                                   {"first": [c0], "second": [c2]})["alpha_by_category"]
        wrong = cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True,
                                    {"first": [c3], "second": [c1]})["alpha_by_category"]
        chk.ok("category alpha: the right mapping agrees above chance",
               all(e["alpha"] is not None and e["alpha"] > 0 for e in good.values()))
        chk.ok("category alpha: a mapping to codes the model never used gets nothing — "
               "the passage was quoted, but not as an answer to that category",
               all(e["model_chars"] == 0 and (e["alpha"] is None or e["alpha"] <= 0)
                   for e in wrong.values()))
        chk.eq("category alpha: text quoted under a mapped code counts for the category",
               good["first"]["shared_chars"] > 0 and good["second"]["shared_chars"] > 0, True)
        chk.eq("category alpha: a category mapped to no code is reported, not scored",
               cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True,
                                   {"first": []})["alpha_by_category"]["first"]["alpha"], None)
        both = cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True, {"first": [c0]})
        chk.eq("category alpha: a category with no entry is named, not silently skipped",
               both["unmapped_categories"], ["second"])
        chk.eq("category alpha: a mapped category nobody coded is named too",
               cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True,
                                   {"nonexistent": [c0]})["mapped_categories_not_in_reference"],
               ["nonexistent"])
        chk.eq("category alpha: figures agree with the character counts they come from",
               good["first"]["alpha"],
               round(cmp.char_alpha(ra["alpha_continuum_chars"], good["first"]["human_chars"],
                                    good["first"]["model_chars"],
                                    good["first"]["shared_chars"]), 3))

        # -- the part of the guide the human did not code ---------------------- #
        # Model a quoted the 'second' passage under c2. Declared outside the
        # reference, those findings leave every figure and are counted instead.
        full = cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True)
        aside = cmp.reference_stats(a, {"SYN_01": segs_cat}, 0.5, True, None, [c2])
        n_c2 = sum(1 for c in a.codings.values() for f, h in zip(c.findings, c.hits)
                   if h is not None and h.role == "respondent" and str(f.get("subq")) == c2)
        chk.ok("outside the reference: findings under those codes are set aside and counted",
               n_c2 > 0 and aside["model_findings_outside_reference"] == n_c2
               and aside["model_findings"] == full["model_findings"] - n_c2
               and full["model_findings_outside_reference"] == 0
               and aside["outside_reference_codes"] == [c2],
               (n_c2, aside["model_findings_outside_reference"], aside["model_findings"],
                full["model_findings"]))
        chk.eq("outside the reference: ... and quote nothing any more, so the passage "
               "only they quoted is unmatched",
               (aside["by_category"]["second"]["matched"],
                full["by_category"]["second"]["matched"]), (0, 1))

        # -- the mapping is config, validated against the guide ---------------- #
        base_ref = {"path": str(ref_csv), "columns": {
            "interview_id": "pid", "quote": "verbatim", "category": "theme"}}
        r_obj = _st.Reference(dict(base_ref, category_map={
            "first": {"codes": [c0], "rationale": "asks about the first thing"},
            "second": [c2]}), None)
        chk.eq("category map: both the list and the object form are read",
               (r_obj.category_map, r_obj.category_rationale),
               ({"first": [c0], "second": [c2]},
                {"first": "asks about the first thing", "second": ""}))
        try:
            _st.Reference({"path": str(ref_csv), "columns": {
                "interview_id": "pid", "quote": "verbatim"}, "category_map": {"x": [c0]}}, None)
            refused = False
        except _st.ConfigError:
            refused = True
        chk.ok("category map: refused without a category column to map from", refused)
        # vc.STUDY.source, not the environment: they can disagree, and the
        # thing under test is what the loaded study actually says.
        cfg = json.loads(Path(vc.STUDY.source)
                         .read_text(encoding="utf-8"))
        cfg["reference"] = {"path": "unused.csv", "columns": {
            "interview_id": "i", "quote": "q", "category": "c"},
            "category_map": {"some category": [c0, "NOT_A_CODE_OF_THIS_STUDY"]}}
        bad_cfg = root / "bad_map_study.json"
        bad_cfg.write_text(json.dumps(cfg), encoding="utf-8")
        try:
            _st.load_study(bad_cfg)
            refused = False
        except _st.ConfigError as e:
            refused = "NOT_A_CODE_OF_THIS_STUDY" in str(e)
        chk.ok("category map: a code the guide does not have is refused, and named", refused)
        # A section other than c0's, where the guide has one (a guide of bare
        # questions has a single synthetic section).
        sec = next((x for x in vc.GUIDE.sections if x != vc.GUIDE.section_of(c0)), None)
        cfg["reference"] = {"path": "unused.csv", "columns": {
            "interview_id": "i", "quote": "q", "category": "c"},
            "category_map": {"some category": [c0]}, "outside_reference": [sec]}
        out_cfg = root / "outside_study.json"
        if sec is not None:
            out_cfg.write_text(json.dumps(cfg), encoding="utf-8")
            chk.eq("outside the reference: a section stands for its codes, in guide order",
                   _st.load_study(out_cfg).reference.outside, vc.GUIDE.codes_in(sec))
        for bad_out, needle in ((["NOT_A_SECTION_OR_CODE"], "NOT_A_SECTION_OR_CODE"),
                                ([c0], c0)):
            cfg["reference"]["outside_reference"] = bad_out
            out_cfg.write_text(json.dumps(cfg), encoding="utf-8")
            try:
                _st.load_study(out_cfg)
                said = ""
            except _st.ConfigError as e:
                said = str(e)
            chk.ok(f"outside the reference: {bad_out[0]} refused, and named — "
                   f"{'unknown' if needle != c0 else 'it is also in the category map'}",
                   needle in said and "outside_reference" in said, said[:200])

        # -- export for the reference software -------------------------------- #
        target = root / "ualpha.csv"
        written = cmp.write_ualpha_csv(
            target, [{"run": a.name, "key": str(a.path), "model": "m"}],
            {str(a.path): ra})
        rows_u = list(csv.reader(target.open(encoding="utf-8")))
        chk.eq("ualpha: one file for one run", written, [target])
        chk.eq("ualpha: the continuum length leads, in the software's own syntax",
               rows_u[0], [f"length={ra['alpha_continuum_chars']}", "0", "0", "0"])
        body = [(r[0], int(r[1]), int(r[2]), int(r[3])) for r in rows_u[1:]]
        chk.ok("ualpha: every unit is valued 1, by 'human' or 'model', inside the continuum",
               body and all(w in ("human", "model") and v == 1
                            and 0 <= lo < hi <= ra["alpha_continuum_chars"]
                            for w, v, lo, hi in body))
        overlapping = any(p1 == p2 and lo2 < hi1
                          for (p1, _, lo1, hi1), (p2, _, lo2, hi2) in zip(body, body[1:]))
        chk.ok("ualpha: no coder's units overlap — the software refuses those", not overlapping)

        # A threshold above the actual overlap must break the match, or the
        # metric is not measuring what it says it measures.
        strict = cmp.reference_stats(b, by_iid, 1.0, True)
        chk.ok("compare: min-overlap is load-bearing",
               strict["human_matched"] <= rb["human_matched"])

        # -- repaired files win ---------------------------------------------- #
        rep_dir = root / "coded_a"
        (rep_dir / "SYN_01.repaired.jsonl").write_text(
            json.dumps(_fnd("SYN_01", "SYN_01-1", c0, q_a1, "turn 002")) + "\n",
            encoding="utf-8")
        files = cmp.coded_files(rep_dir)
        chk.eq("compare: the repaired coding is the one read", len(files), 1)
        chk.ok("compare: ... and it is the repaired file",
               files[0].endswith(".repaired.jsonl"), files[0])


def _fake_qda(root: Path, rows, sources) -> Path:
    """A minimal QualCoder project, built from invented text.

    Only the five tables qda_import.py reads, with the columns it names. `rows`
    are (source_name, code, catid, pos0, pos1, seltext_override).
    """
    proj = root / "Fixture.qda"
    proj.mkdir(parents=True)
    con = sqlite3.connect(proj / "data.qda")
    con.executescript("""
        create table source (id integer primary key, name text, fulltext text);
        create table code_name (cid integer primary key, name text, catid integer);
        create table code_cat (catid integer primary key, name text, supercatid integer);
        create table code_text (ctid integer primary key, cid integer, fid integer,
                                seltext text, pos0 integer, pos1 integer, owner text);
        create table annotation (anid integer primary key);
    """)
    con.execute("insert into code_cat values (1, 'root topic', null)")
    con.execute("insert into code_cat values (2, 'a sub-topic', 1)")
    sid = {}
    for i, (name, text) in enumerate(sources.items(), 1):
        sid[name] = i
        con.execute("insert into source values (?,?,?)", (i, name, text))
    cids = {}
    for _, code, catid, *_ in rows:
        if code is not None and code not in cids:
            cids[code] = len(cids) + 1
            con.execute("insert into code_name values (?,?,?)",
                        (cids[code], code, catid))
    for n, (src, code, _catid, p0, p1, override) in enumerate(rows, 1):
        text = sources[src]
        # A code id with no code_name row: the orphan case.
        cid = cids[code] if code is not None else 999
        con.execute("insert into code_text values (?,?,?,?,?,?,?)",
                    (n, cid, sid[src], override if override is not None
                     else text[p0:p1], p0, p1, "coder1"))
    con.commit()
    con.close()
    return proj


def test_qda_import(chk):
    """A coded project becomes a corpus and a reference. Invented text only."""
    import qda_import as qi

    print("\nqda import — offsets are the reference, not a retyped quotation")
    # Three exchanges, because stage 0 wants a label to recur at least three
    # times before it will believe it is a speaker rather than a stray heading.
    one = ("*What did you collect?*\n"
           "I collected field notes and photographs.\n"
           "Mostly photographs, in the end.\n"
           "\n"
           "*And where do you keep them?*\n"
           "On an external drive that I never back up.\n"
           "\n"
           "*Would you share them?*\n"
           "Only with people I already know.\n")
    two = ("*What did you collect?*\nOnly interviews, nothing else.\n"
           "\n*And where do you keep them?*\nIn a drawer.\n"
           "\n*Would you share them?*\nNo.\n")

    i_notes = one.index("field notes")
    i_ans = one.index("I collected")
    i_photo_end = one.index("in the end.") + len("in the end.")
    i_drive = one.index("On an external drive")
    i_quest = one.index("*And where")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        proj = _fake_qda(root, [
            # (source, code, catid, pos0, pos1, seltext override)
            ("one.txt", "materials",  2, i_notes, i_notes + len("field notes"), None),
            # Two lines of one answer, cached with Qt's paragraph separator where
            # the source has a newline: equal length, right offsets, and it must
            # not be read as an edit.
            ("one.txt", "materials",  2, i_ans, i_photo_end,
             one[i_ans:i_photo_end].replace("\n", " ")),
            ("one.txt", "storage",    1, i_drive, i_drive + len("On an external drive"), None),
            # Crosses from the interviewer's question into the answer.
            ("one.txt", "storage",    1, i_quest, i_drive + 12, None),
            ("one.txt", "storage",    1, i_drive, i_drive, None),          # empty
            ("one.txt", None,         1, i_notes, i_notes + 5, None),      # orphan code
            ("two.txt", "materials",  2, two.index("Only"), two.index("Only") + 16, None),
        ], {"one.txt": one, "two.txt": two})

        exact, softened, empty, bad = qi.check_offsets(qi.open_project(proj))
        chk("every selection that is not empty recovers from its own offsets",
            (exact, softened, empty, bad) == (5, 1, 1, []))

        # The failure this whole design exists to make impossible: a source whose
        # text has drifted from the offsets that address it.
        shifted = _fake_qda(root / "shifted", [
            ("one.txt", "materials", 2, 0, 10, "not what those characters say"),
        ], {"one.txt": one})
        _, _, _, bad2 = qi.check_offsets(qi.open_project(shifted))
        chk("a selection that does not match its offsets is a hard failure",
            len(bad2) == 1 and "does not match" in bad2[0])

        out_t, out_r = root / "raw", root / "ref.csv"
        rc = qi.main(["--qda", str(proj), "--out-transcripts", str(out_t),
                      "--out-reference", str(out_r),
                      "--researcher-regex", r"^\s*\*",
                      "--researcher-label", "Q", "--respondent-label", "A"])
        chk("the import reports success", rc == 0)

        rows = list(csv.DictReader(out_r.open(encoding="utf-8")))
        chk("empty and orphaned selections are dropped, the rest are written",
            len(rows) == 5)
        chk("the root category travels with every segment",
            {r["code_root"] for r in rows} == {"root topic"})
        chk("the interview id is the source's stem",
            {r["interview_id"] for r in rows} == {"one", "two"})
        chk("a span inside an answer is marked respondent, one that runs from the "
            "question into the answer is marked as crossing",
            sorted(collections.Counter(r["role"] for r in rows).items())
            == [("crosses", 1), ("respondent", 4)])

        # The transcripts must carry the coder's own characters, or the reference
        # locates against a text the coder never saw.
        import prepare as prep
        if SCAFFOLD:
            # Stage 0 refuses under the template config; the rest of this test is
            # about a QDA export and has already run.
            chk("stage 0 refuses under the template study, so the rest is not asserted",
                True)
            return
        prepared = root / "prepared"
        argv = sys.argv
        sys.argv = ["prepare.py", "--in", str(out_t), "--out", str(prepared),
                    "--id-from", "filename"]
        try:
            prep.main()
        finally:
            sys.argv = argv
        turns = vc.parse_turns((prepared / "one.txt").read_text(encoding="utf-8"))
        chk("the exported transcript parses into interviewer and respondent turns",
            sorted({t.role for t in turns}) == ["researcher", "respondent"])
        located = [vc.locate_quote(r["quote"], turns) for r in rows
                   if r["interview_id"] == "one" and r["role"] == "respondent"]
        chk("every respondent segment locates in the prepared transcript",
            len(located) == 3 and all(h is not None for h in located))
        chk("and locates inside a RESPONDENT turn",
            all(h.role == "respondent" for h in located if h))
        multi = next(r["quote"] for r in rows if r["quote"].startswith("I collected"))
        chk("a selection spanning two lines of one answer keeps the source's own "
            "newline, not Qt's paragraph separator",
            " " not in multi and "\n" in multi)
        chk("and it still locates, in one turn",
            vc.locate_quote(multi, turns) is not None)


def _fake_qdpx(path: Path, sources, selections, crlf=False, shift_lf=False,
               end_inclusive=False, names=True) -> Path:
    """A minimal REFI-QDA project (.qdpx), built from invented text.

    `sources` is {name: text}; `selections` is [(source, phrase, [codes])] with
    each phrase located in its text. Codes are 'Parent/child' paths. `crlf`
    stores the text with CRLF line endings; `shift_lf` then writes positions
    counted as if each CRLF were one character, as some exporters do;
    `end_inclusive` writes the last selected character as the end.
    """
    import zipfile
    import xml.sax.saxutils as sx
    ns = "urn:QDA-XML:project:1.0"
    code_guid = {}
    for _, _, codes in selections:
        for c in codes:
            parts = c.split("/")
            for i in range(len(parts)):
                code_guid.setdefault("/".join(parts[:i + 1]), f"C{len(code_guid) + 1}")

    def code_xml(prefix):
        kids = sorted(k for k in code_guid
                      if (k.rsplit("/", 1)[0] if "/" in k else "") == prefix)
        return "".join(f'<Code guid="{code_guid[k]}" name="{sx.escape(k.rsplit("/", 1)[-1])}" '
                       f'isCodable="true">{code_xml(k)}</Code>' for k in kids)

    files, src_xml = {}, []
    for n, (name, text) in enumerate(sources.items(), 1):
        stored = text.replace("\n", "\r\n") if crlf else text
        files[f"sources/S{n}.txt"] = stored.encode("utf-8")
        sels = []
        for k, (src, phrase, codes) in enumerate(s for s in selections if s[0] == name):
            p0 = text.index(phrase)
            p1 = p0 + len(phrase)
            if crlf and not shift_lf:
                p0 += text[:p0].count("\n")
                p1 += text[:p1].count("\n")
            end = p1 - 1 if end_inclusive else p1
            label = sx.quoteattr(phrase[:14] + "...") if names else '""'
            codings = "".join(f'<Coding guid="G{n}{k}{j}" creatingUser="U1">'
                              f'<CodeRef targetGUID="{code_guid[c]}"/></Coding>'
                              for j, c in enumerate(codes))
            sels.append(f'<PlainTextSelection guid="P{n}{k}" name={label} '
                        f'startPosition="{p0}" endPosition="{end}">{codings}'
                        f'</PlainTextSelection>')
        src_xml.append(f'<TextSource guid="S{n}" name="{sx.escape(name)}" '
                       f'plainTextPath="internal://S{n}.txt">{"".join(sels)}</TextSource>')
    src_xml.append('<PDFSource guid="PDF1" name="questionnaire.pdf" path="internal://q.pdf"/>')
    qde = (f'<?xml version="1.0" encoding="utf-8"?><Project xmlns="{ns}" name="fixture">'
           f'<Users><User guid="U1" name="coder one"/></Users>'
           f'<CodeBook><Codes>{code_xml("")}</Codes></CodeBook>'
           f'<Sources>{"".join(src_xml)}</Sources></Project>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.qde", qde)
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_qdpx_import(chk):
    """A REFI-QDA project becomes a corpus and a reference. Invented text only."""
    import qda_import as qi
    print("\nqdpx import — the exchange format ATLAS.ti, MAXQDA and NVivo export")

    def iv(code, answers):
        qs = ["How do you move from the architecture to the code?",
              "Do you keep trace links between the two?",
              "How do you check that they still agree?",
              "Which tools help with that?",
              "Anything else you would add?"]
        return "".join(f"Interviewer: {q}\n{code}: {a}\n" for q, a in zip(qs, answers))

    one = iv("IP1", ["We draw the component diagram first and each team owns one part.",
                     "Only in the wiki, and nobody updates the wiki after release.",
                     "A dependency checker runs in the build and fails on bad imports.",
                     "Mostly the checker, sometimes a whiteboard.",
                     "No, that covers it."])
    two = iv("IP2", ["The architect writes interfaces before anyone writes code.",
                     "We tag each module with the decision record it implements.",
                     "Reviews catch drift, but only when the reviewer remembers.",
                     "A graph plugin in the editor, now and then.",
                     "Keep the diagrams small or nobody reads them."])
    survey = "Respondent R5 answered the open question about tools at length.\n"
    sources = {"Interview Transcript_IP1": one, "Interview Transcript_IP2": two,
               "Survey response R5": survey}
    sel = [("Interview Transcript_IP1", "the component diagram first", ["Relations/transform"]),
           ("Interview Transcript_IP1", "Only in the wiki", ["Relations/traceability"]),
           ("Interview Transcript_IP1", "A dependency checker runs in the build",
            ["Relations/consistency", "Tools"]),
           ("Interview Transcript_IP2", "writes interfaces before anyone writes code",
            ["Relations/transform"]),
           ("Interview Transcript_IP2", "Reviews catch drift", ["Relations/consistency"]),
           ("Interview Transcript_IP2", "A graph plugin in the editor", ["Tools"]),
           ("Survey response R5", "the open question about tools", ["Tools"])]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        good = _fake_qdpx(root / "good.qdpx", sources, sel)
        pr = qi.load_refi(good)
        fit = qi.refi_fit(pr)
        chk.eq("every selection is inside its source, both ends between words, and "
               "its name begins as its text does",
               (fit["in_range"], fit["selections"], fit["boundary"], fit["name_agrees"]),
               (7, 7, 1.0, 1.0))
        chk("a selection coded twice is two segments, one selection",
            len(pr.segments) == 8 and fit["selections"] == 7)
        chk("a non-text source is counted, not imported",
            any("PDFSource" in n for n in pr.notes) and len(pr.sources) == 3, pr.notes)
        chk.eq("the census finds the recurring speaker label, and only labels",
               [l for l, *_ in qi.label_census([one, two])], ["Interviewer", "IP1", "IP2"])
        sh = qi.line_shapes(one)
        chk.eq("line layout: every line opens with a recurring label",
               (sh["lines"], sh["labels"], sh["unlabelled"]),
               (10, {"Interviewer": 5, "IP1": 5}, 0))
        # Questions unlabelled and numbered, the respondent labelled, one answer
        # running to a second paragraph: the table has to tell those apart.
        bare = ("IQ2.1 How do you trace the code back?\nIP9: Through the wiki.\n"
                "Which is always out of date.\nIQ2.2 And consistency?\nIP9: Reviews.\n"
                "IQ2.3 Anything at runtime?\nIP9: Logs, a little.\n")
        sh = qi.line_shapes(bare)
        # Answers labelled, questions not: the interviewer's lines are the
        # numbered questions and what is read out before them.
        laid = ("Thank you for taking part today.\n"
                "IQ2.1 How do you trace the code back?\n"
                "IP9: Through the wiki, mostly.\n"
                "Which is always out of date by the second sprint.\n"
                "Our survey results show that few people trace at runtime.\n"
                "IQ2.3 Anything at runtime?\n"
                "IP9: Logs, a little.\n"
                "甲: 一些日志。\n"
                "IQ2.4 Anything else?\n"
                "Answer: Nothing more.\n")
        resp = re.compile(r"^\s*(IP\d+|[A-Z][a-z]+|[一-鿿]{1,3})\s*[:：]")
        tally = {}
        turns = qi.split_by_answers(laid, resp, re.compile(r"^\s*(Our survey results|IQ\s*\d)"),
                                    tally)
        roles = [r for r, a, b in turns for _ in laid[a:b].strip().splitlines()]
        chk.eq("labelled answers and their second paragraphs are the respondent's; "
               "questions and what is read out before them the interviewer's",
               (roles, tally),
               (["researcher"] * 2 + ["respondent"] * 2 + ["researcher"] * 2
                + ["respondent"] * 2 + ["researcher", "respondent"],
                {"labelled": 4, "continued": 1, "interviewer": 5, "scripted": 0}))
        tally = {}
        qi.split_by_answers(laid, resp, qi.QCODE_RE, tally)
        chk.eq("... with only question numbers to go by, a read-out line after an answer "
               "is taken as its continuation — which is what --researcher-regex is for",
               tally["continued"], 2)
        lq = _fake_qdpx(root / "laid.qdpx", {"Interview IP9": laid},
                        [("Interview IP9", "Through the wiki, mostly", ["Relations/traceability"]),
                         ("Interview IP9", "always out of date by the second sprint",
                          ["Relations/traceability"]),
                         ("Interview IP9", "一些日志", ["Tools"])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qi.main(["--qdpx", str(lq), "--out-transcripts", str(root / "laid_raw"),
                     "--out-reference", str(root / "laid.csv"), "--id-from", r"IP\d+",
                     "--respondent-regex", resp.pattern,
                     "--researcher-regex", r"^\s*(Our survey results|IQ\s*\d)"])
        got = list(csv.DictReader((root / "laid.csv").open(encoding="utf-8")))
        chk("through the import: every coded answer, second paragraph included, lies "
            "in a respondent turn, and the one in another script is counted",
            [r["role"] for r in got] == ["respondent"] * 3
            and "mostly in a non-Latin script     : 1" in buf.getvalue()
            and "answer continued   1" in buf.getvalue(), buf.getvalue()[-900:])
        # Once a turn is written as 'Respondent: ...', the answer's own label is a
        # second one. An answer in two labelled paragraphs (IP9, then 甲) put the
        # second label mid-turn, where stage 0 took it for another speaker and
        # kept its words out of evidence. The labels go; a quotation that began
        # on one is trimmed to match; one that was only a label is dropped.
        lq2 = _fake_qdpx(root / "labels.qdpx", {"Interview IP9": laid},
                         [("Interview IP9", "IP9: Logs, a little", ["Tools"]),
                          ("Interview IP9", "一些日志", ["Tools"]),
                          ("Interview IP9", "Answer:", ["Tools"]),
                          ("Interview IP9", "Through the wiki, mostly", ["Relations/traceability"])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qi.main(["--qdpx", str(lq2), "--out-transcripts", str(root / "labels_raw"),
                     "--out-reference", str(root / "labels.csv"), "--id-from", r"IP\d+",
                     "--respondent-regex", resp.pattern,
                     "--researcher-regex", r"^\s*(Our survey results|IQ\s*\d)"])
        written = (root / "labels_raw" / "IP9.txt").read_text(encoding="utf-8")
        got2 = list(csv.DictReader((root / "labels.csv").open(encoding="utf-8")))
        chk("answer labels are dropped from the speech written, the respondent's words "
            "kept, both paragraphs in one turn",
            not re.search(r"(IP9|Answer|甲)\s*[:：]", written)
            and "Respondent: Logs, a little. 一些日志。" in written, written)
        chk.eq("... a quotation that began on a label is trimmed to the speech, and one "
               "that was only a label is dropped and counted",
               (sorted(r["quote"] for r in got2),
                "began on an answer label, trimmed: 1" in buf.getvalue(),
                "an answer label and nothing else : 1, dropped" in buf.getvalue(),
                "answer labels dropped from the speech: 4" in buf.getvalue()),
               (sorted(["Logs, a little", "一些日志", "Through the wiki, mostly"]),
                True, True, True))
        # A question left unanswered: the label and nothing after it. Written as
        # 'Respondent: IP9:', stage 0 read an empty turn and a stray speaker.
        # The second is left unanswered with an invisible U+FEFF after the label,
        # as a Word export can leave it: stage 0 strips that character, so the
        # turn reached it empty and vanished uncounted.
        blank = laid.replace("IQ2.4 Anything else?\n",
                             "IQ2.3b And in production?\nIP9:\n"
                             "IQ2.3c And in testing?\nIP9: \ufeff\nIQ2.4 Anything else?\n")
        lq3 = _fake_qdpx(root / "blank.qdpx", {"Interview IP9": blank},
                         [("Interview IP9", "Logs, a little", ["Tools"])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qi.main(["--qdpx", str(lq3), "--out-transcripts", str(root / "blank_raw"),
                     "--out-reference", str(root / "blank.csv"), "--id-from", r"IP\d+",
                     "--respondent-regex", resp.pattern,
                     "--researcher-regex", r"^\s*(Our survey results|IQ\s*\d)"])
        written3 = (root / "blank_raw" / "IP9.txt").read_text(encoding="utf-8")
        chk("an unanswered question is named, and no empty turn is written for it",
            "answers that are a label and nothing else: 2 (IP9 2)" in buf.getvalue()
            and not re.search(r"^Respondent:[\s\ufeff]*$", written3, re.M)
            and "Researcher: IQ2.3b And in production?\n\nResearcher: IQ2.3c And in "
                "testing?\n\nResearcher: IQ2.4" in written3,
            (buf.getvalue()[-500:], written3))
        if not SCAFFOLD:
            import prepare as prep
            argv, sys.argv = sys.argv, ["prepare.py", "--in", str(root / "blank_raw"),
                                        "--out", str(root / "blank_prep"), "--id-from",
                                        "filename", "--speakers", "Researcher,Respondent",
                                        "--respondent", "Respondent"]
            out0 = io.StringIO()
            try:
                with contextlib.redirect_stdout(out0):
                    prep.main()
            finally:
                sys.argv = argv
            chk("... so stage 0 meets no stray speaker label",
                "minor speaker label" not in out0.getvalue(), out0.getvalue()[-600:])
            argv, sys.argv = sys.argv, ["prepare.py", "--in", str(root / "labels_raw"),
                                        "--out", str(root / "labels_prep"), "--id-from",
                                        "filename", "--speakers", "Researcher,Respondent",
                                        "--respondent", "Respondent"]
            out0 = io.StringIO()
            try:
                with contextlib.redirect_stdout(out0):
                    prep.main()
            finally:
                sys.argv = argv
            turns0 = vc.parse_turns((root / "labels_prep" / "IP9.txt")
                                    .read_text(encoding="utf-8"))
            hits0 = [vc.locate_quote(r["quote"], turns0) for r in got2]
            chk("stage 0 finds two speakers and no stray label, and every quotation "
                "locates in a respondent turn",
                "minor speaker label" not in out0.getvalue()
                and all(h is not None and h.role == "respondent" for h in hits0),
                (out0.getvalue()[-600:], [(r["quote"], h and h.role)
                                          for r, h in zip(got2, hits0)]))
        # Bilingual: the answer as given, then its translation; the coder coded
        # the translation. Keeping one script drops the other copy and moves
        # every segment onto the new text, character for character.
        bi = ("IQ1 What do you trace?\n甲: 我们用维基记录。\n"
              "IP9: We keep it in the wiki.\nIQ2 Anything else?\nIP9: Nothing more.\n")
        segs = [qi.Segment("s", bi.index("keep it in the wiki"),
                           bi.index("keep it in the wiki") + len("keep it in the wiki"),
                           "c", [], "", None, "1"),
                qi.Segment("s", bi.index("维基"), bi.index("维基") + 2, "c", [], "", None, "2")]
        new, moved, gone, lost = qi.keep_script(bi, segs, "LATIN")
        chk("--keep-script drops the other script's line, keeps every other character, "
            "and moves each segment onto the text it now sits in",
            "甲" not in new and new == bi.replace("甲: 我们用维基记录。\n", "")
            and (gone, lost, len(moved)) == (1, 1, 1)
            and new[moved[0].p0:moved[0].p1] == "keep it in the wiki", (gone, lost, moved))
        chk("a Unicode script is named as character names begin",
            qi.in_script("Привет", "CYRILLIC") and qi.in_script("维基", "CJK")
            and not qi.in_script("维基", "LATIN") and qi.in_script("— 42 —", "LATIN"))

        # A preamble the interviewer reads out after an answer, word for word in
        # every interview, is theirs whatever it says: two people do not give the
        # same 25 characters.
        pre = "The survey said five features matter to practitioners."
        q2 = "IQ2 Why does this matter to the people you work with?"
        many = [f"IQ1 How?\nIP{i}: Answer number {i} goes here.\n{pre}\nIQ3 And?\n"
                f"IP{i}: Because of {i}.\nA second paragraph of answer {i}.\n{q2}\n"
                f"IP{i}: Fine.\n" for i in range(1, 5)]
        chk.eq("a long line recurring in half the interviews is scripted; answers, "
               "short lines and one-offs are not",
               qi.shared_lines(many), {pre, q2})
        tally = {}
        qi.split_by_answers(many[0], resp, qi.QCODE_RE, tally, qi.shared_lines(many))
        chk.eq("... and it ends the answer before it instead of continuing it; the "
               "recurring question, which ends an answer anyway, is not counted so",
               tally, {"labelled": 3, "continued": 1, "interviewer": 4, "scripted": 1})
        chk("a line in another script is counted as such",
            qi.line_shapes(laid)["non_latin"] == 1 and qi.non_latin("一些日志")
            and not qi.non_latin("Logs, a little"))
        chk.eq("... unlabelled questions and a second paragraph are counted apart",
               (sh["labels"], sh["unlabelled"], sh["unlabelled_q"], sh["continuations"],
                sh["numbered"]),
               ({"IP9": 3}, 4, 3, 1, 3))

        out_t, out_r = root / "raw", root / "ref.csv"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = qi.main(["--qdpx", str(good), "--out-transcripts", str(out_t),
                          "--out-reference", str(out_r), "--sources", "^Interview",
                          "--id-from", r"(IP\d+)", "--as-is"])
        out = buf.getvalue()
        chk("the import reports success", rc == 0, out[-600:])
        rows = list(csv.DictReader(out_r.open(encoding="utf-8")))
        chk.eq("--sources keeps the interviews; --id-from names them",
               (sorted({r["interview_id"] for r in rows}),
                sorted(p.name for p in out_t.iterdir())),
               (["IP1", "IP2"], ["IP1.txt", "IP2.txt"]))
        chk.eq("every coding of every kept selection is a row", len(rows), 7)
        chk("the parent code is the root category; a top-level code has none",
            {r["code_root"] for r in rows if r["code"] != "Tools"} == {"Relations"}
            and {r["code_root"] for r in rows if r["code"] == "Tools"} == {""})
        chk("the quotation is the text the positions select, and the coder is named",
            all(r["quote"] in (one + two) for r in rows)
            and {r["coder"] for r in rows} == {"coder one"})
        chk("--as-is writes the transcript as it stands",
            (out_t / "IP1.txt").read_text(encoding="utf-8") == one)
        spoken = [line.split(": ", 1)[1] for line in (one + two).splitlines()]
        chk("nothing it printed is a line of transcript",
            not any(s[:25] in out for s in spoken if len(s) > 25), out)
        chk("it prints the layout table and the root categories by segment count",
            "line layout per interview" in out and "Relations 5; (no category) 2" in out,
            out[-900:])

        # Positions counted as if CRLF were one character, in a CRLF file: the
        # default reading misses, the import stops and names the reading that fits.
        shifted = _fake_qdpx(root / "shifted.qdpx", sources, sel, crlf=True, shift_lf=True)
        err = None
        with contextlib.redirect_stdout(io.StringIO()) as o:
            try:
                qi.main(["--qdpx", str(shifted), "--out-transcripts", str(root / "x"),
                         "--out-reference", str(root / "x.csv")])
            except SystemExit as e:
                err = str(e)
        chk("CRLF positions read the wrong way stop the import, writing nothing",
            err is not None and "do not select" in err and not (root / "x.csv").exists())
        chk("... and the report names the convention that fits",
            "--offsets lf --end exclusive fits" in o.getvalue(), o.getvalue()[-800:])
        with contextlib.redirect_stdout(io.StringIO()):
            rc = qi.main(["--qdpx", str(shifted), "--out-transcripts", str(root / "y"),
                          "--out-reference", str(root / "y.csv"), "--offsets", "lf",
                          "--sources", "^Interview", "--id-from", r"IP\d+", "--as-is"])
        quotes = {r["quote"] for r in csv.DictReader((root / "y.csv").open(encoding="utf-8"))}
        chk("with --offsets lf the same segments come out", rc == 0 and quotes ==
            {r["quote"] for r in rows})

        inclusive = _fake_qdpx(root / "incl.qdpx", sources, sel, end_inclusive=True,
                               names=False)
        with contextlib.redirect_stdout(io.StringIO()) as o:
            try:
                qi.main(["--qdpx", str(inclusive), "--out-transcripts", str(root / "z"),
                         "--out-reference", str(root / "z.csv")])
                err = None
            except SystemExit as e:
                err = str(e)
        chk("an end meant inclusively, read exclusively, cuts words and stops",
            err is not None and "--end inclusive fits" in o.getvalue(), o.getvalue()[-600:])

        for argv, word in ((["--id-from", r"IP\d+"], "matches no part"),
                           (["--sources", "^Interview", "--id-from", r"Interview"], "two sources"),
                           (["--sources", "^Nothing"], "no source name matches")):
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    qi.main(["--qdpx", str(good), "--out-transcripts", str(root / "w"),
                             "--out-reference", str(root / "w.csv"), *argv])
                    err = None
                except SystemExit as e:
                    err = str(e)
            chk(f"{' '.join(argv)}: refused, naming why", err is not None and word in err, err)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                qi.main(["--qda", str(good), "--out-transcripts", "w",
                         "--out-reference", "w.csv", "--offsets", "lf"])
                err = None
            except SystemExit as e:
                err = str(e)
        chk("--offsets is refused beside a QualCoder project", err is not None
            and "for a .qdpx" in err, err)

        if SCAFFOLD:
            chk("stage 0 refuses under the template study, so the rest is not asserted",
                True)
            return
        import prepare as prep
        prepared = root / "prepared"
        argv, sys.argv = sys.argv, ["prepare.py", "--in", str(out_t), "--out",
                                    str(prepared), "--id-from", "filename"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                prep.main()
        finally:
            sys.argv = argv
        hits = []
        for r in rows:
            turns = vc.parse_turns((prepared / f"{r['interview_id']}.txt")
                                   .read_text(encoding="utf-8"))
            hits.append(vc.locate_quote(r["quote"], turns))
        chk("stage 0 reads the speakers of an --as-is transcript, and every segment "
            "locates in a respondent turn",
            all(h is not None and h.role == "respondent" for h in hits),
            [(r["quote"], h and h.role) for r, h in zip(rows, hits)])


def test_alpha(chk):
    """Krippendorff's alpha, pinned to a figure its reference software publishes."""
    import compare as cmp
    print("\nalpha — chance-corrected agreement, checked against a published value")

    # The uAlpha software manual (Mathet, in consultation with Krippendorff,
    # 2016-11-29, s.8.2), example TestPredefinedUnits2011BenGerry: twelve units,
    # two coders, no missing values. It prints 0.692 for this data.
    ben = "a a b b d c c c e d d a".split()
    gerry = "b a b b b c c c e d d d".split()
    pairs = {}
    for x, y in zip(ben, gerry):
        pairs[(x, y)] = pairs.get((x, y), 0) + 1
    chk.eq("alpha: reproduces the reference software's published 0.692",
           round(cmp.nominal_alpha(pairs), 3), 0.692)

    def closed_form(n_units, h, m, shared):
        # alpha = 1 - (n-1) d / (n0 n1), two coders, binary, no missing values:
        # written out independently of the coincidence matrix above.
        n = 2 * n_units
        d = h + m - 2 * shared
        n1 = h + m
        n0 = n - n1
        return 1 - (n - 1) * d / (n0 * n1)

    for args in ((1000, 500, 500, 250), (1000, 120, 300, 90), (5000, 1234, 987, 800)):
        chk.eq(f"alpha: character form agrees with the closed form {args}",
               round(cmp.char_alpha(*args), 9), round(closed_form(*args), 9))
    chk.eq("alpha: identical marking is perfect agreement",
           cmp.char_alpha(1000, 300, 300, 300), 1.0)
    chk.ok("alpha: marking unrelated to the other side is near zero, however much of "
           "the text each covers",
           abs(cmp.char_alpha(1000, 500, 500, 250)) < 0.01)
    chk.ok("alpha: marking exactly what the other side left out is below zero",
           cmp.char_alpha(1000, 500, 500, 0) < -0.9)
    chk.ok("alpha: undefined with no variation, not a division error",
           cmp.char_alpha(1000, 0, 0, 0) is None)
    # Coverage cannot tell these apart; alpha must. A model marking everything
    # covers all of a coder's 100 characters and agrees with nothing in particular.
    chk.ok("alpha: marking everything covers everything and earns nothing",
           cmp.char_alpha(1000, 100, 1000, 100) is None
           or cmp.char_alpha(1000, 100, 1000, 100) <= 0.0)


def test_unverified_diagnosis(chk):
    """Why a model quotation failed. Invented text; a diagnosis, never a verdict."""
    import compare as cmp
    print("\nunverified diagnosis — what kind of failure, never whether it passes")

    chk.eq("align: identical words, distance 0",
           cmp.align_words("a b c".split(), "x a b c y".split()), (0, 0, 0, 0))
    chk.eq("align: the window's ends are free, so surrounding speech costs nothing",
           cmp.align_words("b c".split(), "a a a b c d d d".split())[0], 0)
    chk.eq("align: one word substituted",
           cmp.align_words("a X c".split(), "a b c".split()), (1, 1, 0, 0))
    chk.eq("align: one word added by the quote",
           cmp.align_words("a b X c".split(), "a b c".split()), (1, 0, 1, 0))
    # Long enough on both sides that leaving 'c' out is the only cost-1 alignment;
    # with 'a c' against 'a b c' an omission and an addition tie.
    chk.eq("align: one word left out of the quote",
           cmp.align_words("a b d e".split(), "a b c d e".split()), (1, 0, 0, 1))
    chk.eq("align: nothing in common costs every word",
           cmp.align_words("p q r".split(), "a b c".split())[0], 3)

    text = ("[001] Interviewer: How did it start?\n"
            "[002] Respondent: We started with a small pilot in the accounting team "
            "and it saved perhaps two days a month.\n"
            "[003] Interviewer: And the obstacles?\n"
            "[004] Respondent: The biggest obstacle was that nobody owned the data "
            "so every question took a week.\n")
    turns = vc.parse_turns(text)
    cases = [
        ("characters only", None,
         'We started with a small pilot in the "accounting" team'),
        ("word edits", None,
         "We started with a big pilot in the accounting team"),
        ("spliced, seamless", "within a turn",
         "We started with a small pilot and it saved perhaps two days a month"),
        ("spliced, marked", "across turns",
         "We started with a small pilot in the accounting team ... nobody owned the "
         "data so every question took a week"),
        ("heavy rewrite", None,
         "We started a pilot in the accounting team and it saved us about two days"),
        ("no close passage", None,
         "Nothing like this sentence was ever said by anybody here at all"),
    ]
    for want, splice, q in cases:
        chk.ok(f"diagnosis: the case for '{want}' really is unverified",
               vc.locate_quote(q, turns) is None)
        d = cmp.diagnose_quote(q, turns)
        chk.eq(f"diagnosis: {want}", (d["diagnosis"], d["splice"]), (want, splice))
    chk.eq("diagnosis: every class the report and CSV use has a case here",
           sorted(c[0] for c in cases), sorted(cmp.DIAG_CLASSES))

    chk.eq("diagnosis: a real passage wrapped in marks fails at the edges",
           cmp.diagnose_quote('... We started with a small pilot in the accounting team', turns)
           ["where"], "at the edges")
    chk.eq("diagnosis: a mark changed between words fails inside",
           cmp.diagnose_quote('We started with a small pilot in the "accounting" team', turns)
           ["where"], "inside")

    # A splice across an interviewer turn is not rescued by the interviewer's words:
    # only respondent (or unattributed) turns are searched.
    d = cmp.diagnose_quote("How did it start?", turns)
    chk.ok("diagnosis: interviewer speech is not a close passage for a model quote",
           d["best_turn"] != 1)
    # And the diagnosis carries numbers and labels only — no quotation text.
    chk.ok("diagnosis: no quotation text leaves the function",
           all(not isinstance(v, str) or v in cmp.DIAG_CLASSES
               or v in ("within a turn", "across turns", "at the edges", "inside")
               for c in cases for v in cmp.diagnose_quote(c[2], turns).values()))


def test_pilot_failures(chk):
    """What the six-model pilot on Bologna exposed. Invented records only."""
    import validate as val
    from types import SimpleNamespace
    print("\npilot failures — a malformed record is an error, an empty answer is described")

    # A finding whose single-value field came back as a list. Built from this
    # study's own worked example, so it is a valid record in every other respect.
    ex = next(json.loads(l) for l in vc.STUDY.example_block.splitlines()
              if l.strip() and json.loads(l).get("record_type") == "finding")
    ex["stance"] = ["positive", "negative"]
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / f"{ex['interview_id']}.jsonl"
        f.write_text(json.dumps(ex) + "\n", encoding="utf-8")
        try:
            _, _, errors, _, _, _ = val.check(f, None)
            crashed = False
        except TypeError:
            crashed, errors = True, []
    chk.ok("validate: a list where one value belongs does not crash the run", not crashed)
    chk.ok("validate: ... it is an error naming the field",
           any("stance must be one value" in e for e in errors), str(errors))

    # The shape of an answer that parsed to nothing, without its words.
    resp = SimpleNamespace(raw={"choices": [{"message": {"reasoning": "x" * 500}}]},
                           usage=SimpleNamespace(reasoning=1200))
    prose = r1.response_shape("I cannot code this transcript because it is long.", resp)
    chk.ok("shape: prose is told apart from JSON",
           "0 line(s) open with '{'" in prose and "first character 'I'" in prose)
    chk.ok("shape: a populated reasoning field is reported, with its token count",
           "reasoning field 500 chars" in prose and "1,200 reasoning tokens" in prose)
    pretty = r1.response_shape('```json\n{\n  "schema": "veriqualtool-1"\n}\n```', resp)
    chk.ok("shape: a fenced, pretty-printed object is told apart from JSONL",
           "inside a code fence" in pretty and "0 of them a whole JSON object" in pretty)
    chk.ok("shape: carries no content", "cannot code" not in prose)

    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "iv.raw.txt"
        r1.describe_unusable([(1, "not json at all", resp)], raw,
                             SimpleNamespace(dry_run=False))
        kept = raw.read_text(encoding="utf-8")
    chk.ok("raw: the unparsed content and the reasoning field are kept for the researcher",
           "not json at all" in kept and "reasoning field" in kept)
    chk.ok("raw: the kept file is not something any stage reads as a coding",
           not raw.name.endswith(".jsonl"))

    # Schema errors, counted from the model's own file, one per bad record.
    import compare as cmp
    good = next(json.loads(l) for l in vc.STUDY.example_block.splitlines()
                if l.strip() and json.loads(l).get("record_type") == "finding")
    bad_field = dict(good); bad_field["programmes_laids"] = bad_field.pop("programmes_laws")
    bad_vocab = dict(good); bad_vocab["stance"] = "enthusiastic"
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / f"{good['interview_id']}.jsonl"
        f.write_text("\n".join(json.dumps(x) for x in (good, bad_field, bad_vocab)) + "\n",
                     encoding="utf-8")
        chk.eq("schema: a misspelled field and an out-of-vocabulary value are two bad records",
               cmp.schema_errors(f), 2)
        rep = Path(td) / f"{good['interview_id']}.repaired.jsonl"
        rep.write_text(json.dumps(good) + "\n", encoding="utf-8")
        chk.eq("schema: counted from the model's own file, not the repaired one",
               cmp.schema_errors(rep), 2)

    # A run too small to round to a cent must not read as free.
    pv.PRICE_BOOK.setdefault("stub", {})["tiny"] = (0.04, 0.17)
    line = pv.cost_line("stub", "tiny", pv.Usage(prompt=10, output=10))
    chk.ok("cost: a fraction of a cent is not printed as $0.",
           "$0." not in line.replace("$0.0001 or less", "") and "0.0001 or less" in line, line)
    chk.ok("cost: a real cost still prints as a number",
           "$0.04" in pv.cost_line("stub", "tiny", pv.Usage(prompt=1_000_000, output=0)))


def test_compare_labels(chk):
    """Two folders of one model must not share a row label.

    The label cannot simply be the model id. Two comparisons put one model id
    in several folders — a pinned-host batch against an unpinned one, and
    repeats of a single profile for reproducibility — and the tables would carry
    two rows under the same name with nothing to tell them apart.
    """
    import compare as cmp
    print("\ncomparing two runs of one model — the label has to say which is which")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tdir = root / "prepared"
        tdir.mkdir()
        (tdir / "SYN_01.txt").write_text(SYN_TRANSCRIPT, encoding="utf-8")
        codes = list(vc.SUBQ)
        c0 = codes[0]
        q = "We started with a small pilot in the accounting team"
        rec = {"SYN_01": [_fnd("SYN_01", "SYN_01-1", c0, q, "turn 002")]}

        # Same model id, two folders: the comparison the pin was made for.
        _write_run(root / "coded_bologna_pinned_m", "vendor/model-x", rec, tdir)
        _write_run(root / "coded_bologna_mixed_m", "vendor/model-x", rec, tdir)
        # ... and a third run of a different model, which must be untouched.
        _write_run(root / "coded_bologna_other", "vendor/model-y", rec, tdir)

        cache = {}
        runs = [cmp.load_run(str(root / n), None, cache) for n in
                ("coded_bologna_pinned_m", "coded_bologna_mixed_m", "coded_bologna_other")]
        got = cmp.run_labels(runs)

        chk.eq("two folders of one model get two labels", len(set(got[:2])), 2)
        chk.ok("and both still name the model",
               all("vendor/model-x" in g for g in got[:2]), got)
        # The ordinary one-folder-per-model report keeps the bare model id.
        chk.eq("a model held by one folder keeps its bare id",
               got[2], "vendor/model-y")
        chk.ok("the tag is the part of the folder name that differs",
               "pinned_m" in got[0] and "mixed_m" in got[1], got)

        # Same model AND same folder name, in different parent directories —
        # which is what comparing two batches kept in separate trees looks like.
        # Keyed by folder name alone, both runs would share one entry and read as one run.
        for parent in ("tree_a", "tree_b"):
            _write_run(root / parent / "coded_m", "vendor/model-x", rec, tdir)
        twins = [cmp.load_run(str(root / p / "coded_m"), None, cache)
                 for p in ("tree_a", "tree_b")]
        tl = cmp.run_labels(twins)
        chk.eq("two folders of one name still get two labels", len(set(tl)), 2)

        # A folder whose manifest accounts for only some of its codings must say
        # so where the host is reported, not report the host as if it covered all.
        _write_run(root / "coded_bologna_gappy", "vendor/model-z",
                   {"SYN_01": [_fnd("SYN_01", "SYN_01-1", c0, q, "turn 002")]}, tdir,
                   rows=[])
        gappy = cmp.load_run(str(root / "coded_bologna_gappy"), None, cache)
        att = gappy.attestation()
        chk.eq("a folder with no per-interview rows is not accused of losing them",
               (att["known"], att["unattested"]), (False, []))

        (root / "coded_bologna_gappy" / "SYN_02.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in
                      [_fnd("SYN_02", "SYN_02-1", c0, q, "turn 002")]) + "\n",
            encoding="utf-8")
        _write_run(root / "coded_bologna_gappy2", "vendor/model-z", rec, tdir)
        (root / "coded_bologna_gappy2" / "SYN_02.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in
                      [_fnd("SYN_02", "SYN_02-1", c0, q, "turn 002")]) + "\n",
            encoding="utf-8")
        g2 = cmp.load_run(str(root / "coded_bologna_gappy2"), None, cache)
        a2 = g2.attestation()
        chk.eq("a coding the manifest cannot account for is named at read time",
               (a2["attested"], a2["unattested"]), (1, ["SYN_02"]))
        st = cmp.run_stats(g2, codes)
        chk.eq("and it reaches the stats every table and CSV row is built from",
               (st["attested"], st["coded_on_disk"], st["unattested"]),
               (1, 2, ["SYN_02"]))
        # Counted per interview, and the two kinds of not-knowing kept apart: a
        # row whose host is simply absent is not the same as no row at all.
        chk.eq("the host breakdown counts the interview with no row too",
               st["per_host"], {"fixture": 1, "no manifest row": 1})
        chk.eq("... and the breakdown partitions the folder exactly",
               sum(st["per_host"].values()), st["coded_on_disk"])


def test_span_coverage(chk):
    """Coverage in characters, threshold-free. Invented offsets, worked by hand."""
    import compare as cmp
    print("\nspan coverage — how much of the marked text was quoted, not only whether")

    def hit(turn, a, b):
        return vc.QuoteHit("x" * (b - a), turn, "S", "respondent", start=a, end=b)

    human = [hit(2, 0, 100),      # overlaps the next: the pair marks 150 chars, not 200
             hit(2, 50, 150),
             hit(4, 0, 40),       # nothing quoted in turn 4
             hit(5, 10, 20),      # wholly inside a longer model quotation
             vc.QuoteHit("no offsets", 6, "S", "respondent")]
    model = [hit(2, 20, 40), hit(2, 30, 60),   # overlapping: 40 chars, not 50
             hit(2, 140, 200),
             hit(3, 0, 10),                    # same offsets as nothing human: other turn
             hit(5, 0, 30)]
    c = cmp.span_coverage(human, model)

    chk.eq("coverage: overlapping human segments count their text once",
           c["human_chars"], 200)
    chk.eq("coverage: overlapping model quotations count their text once",
           c["model_chars"], 140)
    chk.eq("coverage: text is only shared within one turn",
           c["shared_chars"], 60)
    chk.eq("coverage: per segment, by the share of it that was quoted",
           c["buckets"], {"0": 1, "1-24": 1, "25-49": 1, "50-74": 0, "75-99": 0, "100": 1})
    chk.eq("coverage: a span with no offsets is counted aside, not guessed",
           c["unmeasured"], 1)
    chk.eq("coverage: lengths for the medians",
           (cmp._median(c["human_lengths"]), cmp._median(c["model_lengths"])),
           (70.0, 30.0))

    # The case the whole metric exists for: under shorter-span overlap a short
    # quotation inside a long segment is a 100% match, and it quotes a sliver.
    long_seg = [hit(1, 0, 1000)]
    short_q = [hit(1, 400, 460)]
    chk.eq("coverage: a short quote inside a long segment passes the overlap test",
           cmp.overlap_ratio(long_seg[0], short_q[0]), 1.0)
    chk.eq("coverage: ... and covers six percent of it",
           cmp.span_coverage(long_seg, short_q)["segment_shares"], [0.06])
    chk.eq("coverage: nothing quoted is nothing covered, not a division error",
           cmp.span_coverage(long_seg, [])["shared_chars"], 0)


def test_reference_locatability(chk):
    """Which rendering of a corpus did the human coders quote? Synthetic text only."""
    import compare as cmp
    from types import SimpleNamespace

    clean = ("Interviewer: How did it start?\n"
             "Respondent: We started a small pilot in accounting last spring.\n"
             "Respondent: The biggest obstacle was ownership of the data.\n")
    verbatim = ("Interviewer: How did it start?\n"
                "Respondent: Well, uh, we started, you know, a small pilot in accounting last spring.\n"
                "Respondent: The biggest obstacle was ownership of the data.\n")
    quotes = [
        "we started a small pilot in accounting",           # the cleaned rendering only
        "The biggest obstacle was ownership of the data",   # both
        "uh, we started, you know, a small pilot",          # the verbatim rendering only
        "an entirely invented sentence nobody ever said",   # neither
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for name, text in (("clean", clean), ("verbatim", verbatim)):
            d = root / f"transcripts_{name}"
            d.mkdir()
            (d / f"F1_01_{name}.txt").write_text(text, encoding="utf-8")
            (d / f"F1_01_{name}_EN.txt").write_text(text, encoding="utf-8")
        ref_csv = root / "coding.csv"
        with open(ref_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["participant_id", "theme_code", "quote"])
            for q in quotes:
                w.writerow(["F1.01", "A1", q])
        ref = SimpleNamespace(path=ref_csv, encoding="utf-8",
                              columns={"interview_id": "participant_id",
                                       "code": "theme_code", "quote": "quote"})
        segs = cmp.load_reference(ref, None)
        folders = [root / "transcripts_clean", root / "transcripts_verbatim"]

        # Translation beside the original: the id is ambiguous and must be refused.
        amb = cmp.reference_locatability(segs, folders, [], [])
        chk.eq("locatability: an original beside its translation is refused, not guessed",
               [v["ids_joined"] for v in amb["variants"]], [0, 0])

        res = cmp.reference_locatability(segs, folders, [], ["*_EN.txt"])
        chk.eq("locatability: --exclude narrows to the originals",
               [v["ids_joined"] for v in res["variants"]], [1, 1])
        chk.eq("locatability: located per rendering",
               [v["located"] for v in res["variants"]], [2, 2])
        chk.eq("locatability: per quotation across renderings", res["cross"],
               {"all": 1, "none": 1, "only transcripts_clean": 1,
                "only transcripts_verbatim": 1})
        chk.eq("locatability: a raw transcript is searched whole, not guessed into turns",
               [v["parsed_into_turns"] for v in res["variants"]], [0, 0])
        # Under 20 located characters is not evidence of a splice: short
        # openings like "we started" occur everywhere by chance.
        chk.eq("locatability: unlocated quotations bucketed by real prefix",
               [v["unlocated_by_real_prefix"] for v in res["variants"]],
               [{"none": 2}, {"none": 2}])
        import io, contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmp.print_locatability(res, "synthetic")
            cmp.print_locatability(amb, "synthetic")
        printed = out.getvalue()
        chk.ok("locatability: the report names the decisive quotations", "Decisive" in printed)
        chk.ok("locatability: ... and says why an ambiguous folder joined nothing",
               "--exclude" in printed)
        blob = json.dumps(res, ensure_ascii=False) + printed
        chk.ok("locatability: no quotation text leaves the function",
               not any(q in blob for q in quotes))


def test_reference_diagnosis(chk):
    """WHY a human reference does not locate: wrong join, edit, or another source."""
    import compare as cmp
    from types import SimpleNamespace

    one = ("Interviewer: How did it start?\n"
           "Respondent: We began a small pilot in accounting last spring, and it grew.\n"
           "Interviewer: Right, and then?\n"
           "Respondent: The finance team took it over completely by the autumn.\n")
    two = ("Interviewer: How did it start?\n"
           "Respondent: The board approved the budget only after a long argument.\n")
    rows = [
        # located in its own interview
        ("F1.01", "We began a small pilot in accounting last spring"),
        # verbatim, but in the OTHER interview: the id join is off by one
        ("F1.01", "The board approved the budget only after a long argument"),
        # the same interview, edited: every word of it is there, but 'only' was
        # dropped, so it is not verbatim and can never be located
        ("F1.02", "the board approved the budget after a long argument"),
        # words that are in neither interview: another source entirely
        ("F1.02", "quarterly logistics targets were renegotiated with the supplier"),
        # what a human coder writes: two real passages of the SAME respondent,
        # joined across the interviewer's question between them
        ("F1.01", "We began a small pilot in accounting last spring, "
                  "The finance team took it over completely by the autumn."),
        # marked as starting mid-sentence, which is not a change to the words
        ("F1.01", "\u2026The finance team took it over completely"),
        # the first word was CHANGED, not marked
        ("F1.01", "Our finance team took it over completely"),
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = root / "transcripts"
        d.mkdir()
        (d / "F1_01.txt").write_text(one, encoding="utf-8")
        (d / "F1_02.txt").write_text(two, encoding="utf-8")
        ref_csv = root / "coding.csv"
        with open(ref_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["participant_id", "theme_code", "quote"])
            for iid, q in rows:
                w.writerow([iid, "A1", q])
        ref = SimpleNamespace(path=ref_csv, encoding="utf-8",
                              columns={"interview_id": "participant_id",
                                       "code": "theme_code", "quote": "quote"})
        segs = cmp.load_reference(ref, None)

        plain = cmp.reference_locatability(segs, [d], [], [])
        chk.eq("diagnosis: absent unless asked for", plain["variants"][0]["diagnosis"], None)

        res = cmp.reference_locatability(segs, [d], [], [], True)
        diag = res["variants"][0]["diagnosis"]
        chk.eq("diagnosis: one group, since every id shares a leading component",
               [g["group"] for g in diag["groups"]], ["F1"])
        g = diag["groups"][0]
        # Two locate: the plain one, and the one marked as starting mid-sentence —
        # its ellipsis is the coder's mark, not speech, and comes off at the edges
        # (compare.locate_reference_quote), counted as such.
        chk.eq("diagnosis: located", (g["segments"], g["located"]), (7, 2))
        chk.eq("diagnosis: ... one of them only once the coder's edge mark was off",
               res["variants"][0]["located_after_marks"], 1)
        chk.eq("diagnosis: a quotation verbatim in another interview is counted as one",
               g["found_in_another_interview"], 1)
        chk.eq("diagnosis: ... and its id offset is reported, so a systematic "
               "off-by-one is visible", diag["id_offsets"], {"+1": 1})
        chk.eq("diagnosis: a rewording of its own interview has high word recall, "
               "text from elsewhere has low", g["word_recall"],
               {"90%+": 2, "75-90%": 1, "<50%": 1})
        chk.eq("diagnosis: an edited quotation covers in a couple of verbatim runs, "
               "a paraphrase does not", g["cover_pieces"], {"2-3": 2, "1": 1, "0": 1})
        chk.eq("diagnosis: ... and those runs cover nearly all of it",
               g["covered_by_verbatim_runs"].get("90%+"), 3)
        # The elision is NOT counted here: what it drops is on the transcript side,
        # so the quotation has no text of its own outside the runs. It is the
        # 2-piece cover above that says it happened.
        chk.eq("diagnosis: an altered opening is located, an elision leaves nothing "
               "outside the runs", (g["unmatched_where"], g["altered_opening_words"]),
               ({"front": 2}, {"1 word": 1}))
        # The elision needs no trim at all and is not here: it never locates, at any
        # trim, because what it drops is inside. The marked one is not here
        # either — it located, above; the altered one needs its first word gone.
        chk.eq("diagnosis: how few words off the ends make each one locate",
               g["locates_after_trimming"],
               {"1 front": 1, "not within 3 words": 3})

        import io, contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmp.print_locatability(res, "synthetic")
        printed = out.getvalue()
        chk.ok("diagnosis: the report warns about the wrong id join",
               "id offset" in printed)
        chk.ok("diagnosis: ... and says word recall is not evidence",
               "never evidence" in printed)
        blob = json.dumps(res, ensure_ascii=False) + printed
        chk.ok("diagnosis: no quotation text leaves the function",
               not any(q in blob for _, q in rows))



# --------------------------------------------------------------------------- #
# Stage 3 and stage 4 — do the workbook and the Word document agree?
#
# The two deliverables are built from the same coded run and were reading it by
# two different rules. Everything here is invented: one transcript written for
# this file, one interview with no transcript at all, codes taken from whichever
# study is loaded so it runs under every shipped config.
# --------------------------------------------------------------------------- #

def _profile_rec(iid: str) -> dict:
    """A schema-complete profile record, every vocabulary field filled legally."""
    rec = {}
    for f in vc.FIELDS["profile"]:
        if f == "schema":
            rec[f] = vc.SCHEMA
        elif f == "record_type":
            rec[f] = "profile"
        elif f == "interview_id":
            rec[f] = iid
        elif f in vc.LIST_VOCAB:
            rec[f] = [sorted(vc.LIST_VOCAB[f])[0]]
        elif f in vc.VOCAB:
            rec[f] = sorted(vc.VOCAB[f])[0]
        else:
            rec[f] = ""
    return rec


def _stage34_corpus(tmp: Path):
    """coded/ + prepared/ holding one verifiable interview and one with no transcript."""
    code = vc.SUBQ[0]
    quote = "We started with a small pilot in the accounting team"
    tdir = tmp / "prepared"
    tdir.mkdir(parents=True)
    (tdir / "SYN_01.txt").write_text(SYN_TRANSCRIPT, encoding="utf-8")
    coded = tmp / "coded"
    coded.mkdir(parents=True)
    for iid in ("SYN_01", "SYN_02"):
        recs = [_profile_rec(iid),
                _fnd(iid, f"{iid}-{code}-01", code, quote, "turn 002")]
        (coded / f"{iid}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    return coded, tdir


def _workbook(tmp: Path, coded: Path, tdir: Path, allow_unchecked: bool) -> Path:
    out = tmp / ("out_allow" if allow_unchecked else "out_strict")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rep.run(sorted(str(f) for f in coded.glob("*.jsonl")), tdir, out,
                None, allow_unchecked)
    return out / rep.SUMMARY_FILENAME, buf.getvalue()


def test_stage3_stage4_agreement(chk):
    print("\nstage 3 and stage 4 — one workbook, one rule about evidence")
    import tempfile, shutil, contextlib as _c
    from openpyxl import load_workbook

    tmp = Path(tempfile.mkdtemp(prefix="vqt_w1_"))
    try:
        coded, tdir = _stage34_corpus(tmp)

        # SYN_02 has no transcript. Stage 3 and stage 4 must agree on excluding it,
        # or the Coverage sheet is green and the Results empty.
        strict_xlsx, strict_log = _workbook(tmp, coded, tdir, allow_unchecked=False)
        allow_xlsx, allow_log = _workbook(tmp, coded, tdir, allow_unchecked=True)

        s_find, s_ivs, _, s_taken, s_facts = syn.load_findings(strict_xlsx, False)
        a_find, a_ivs, _, a_taken, _ = syn.load_findings(allow_xlsx, True)

        wb = load_workbook(strict_xlsx)
        cov = {r[0]: r for r in wb["Coverage"].iter_rows(values_only=True) if r and r[0]}
        row = list(cov.get("SYN_02") or ())
        chk("an interview with no transcript contributes no coverage to the workbook",
            bool(row) and all(str(v).startswith("none") for v in row[1:-1])
            and str(row[-1]).startswith("0 of "),
            f"SYN_02 coverage row: {row}")
        chk("... and none of its findings reach the Results document",
            not any(f["interview_id"] == "SYN_02" for f in s_find),
            [f["interview_id"] for f in s_find])
        chk("the verifiable interview is unaffected",
            any(f["interview_id"] == "SYN_01" for f in s_find))
        chk("stage 3 says on stdout that unchecked findings were excluded",
            "never checked against any" in strict_log, strict_log[-400:])

        chk("--allow-unchecked admits it, in the workbook and the document alike",
            any(f["interview_id"] == "SYN_02" for f in a_find)
            and "SYN_02" in a_ivs,
            f"findings {[f['interview_id'] for f in a_find]}, interviews {a_ivs}")
        chk("... and stage 3 says so, in words that name the consequence",
            "NEVER CHECKED" in allow_log and "--transcripts" in allow_log,
            allow_log[-400:])

        # The Run integrity sheet: the one place a reader can see this at all.
        awb = load_workbook(allow_xlsx)
        chk("the workbook carries a Run integrity sheet, ahead of Profiles",
            "Run integrity" in awb.sheetnames
            and awb.sheetnames.index("Run integrity") < awb.sheetnames.index("Profiles"),
            awb.sheetnames)
        cells = [str(c) for row in awb["Run integrity"].iter_rows(values_only=True)
                 for c in row if c is not None]
        chk("... and it banners the unverified material on its first row",
            any("UNVERIFIED MATERIAL ADMITTED" in c for c in cells), cells[:6])
        chk("... and names every axis the counts are broken down by",
            all(a in cells for a in rep.AXES), cells)

        # The header mangle: stage 3 writes 'transcript lang', stage 4 looked up
        # 'transcript_lang', so the Results could never name its own language.
        prof_header = [c for c in next(load_workbook(strict_xlsx)["Profiles"]
                                       .iter_rows(values_only=True))]
        chk("stage 3 still writes the Profiles header for a human to read",
            "transcript lang" in prof_header, prof_header)
        chk("... and stage 4 now resolves it anyway",
            bool(s_facts.get("language")), s_facts)
        chk("... alongside the country, which only ever worked for want of an underscore",
            bool(s_facts.get("site")), s_facts)

        # --sleep paced a per-minute quota and raised NameError instead.
        res = tmp / "results"
        buf = io.StringIO()
        with _c.redirect_stdout(buf):
            syn.run(str(strict_xlsx), str(res), "fixture-model", None,
                    sleep=0.01, allow_unchecked=False, dry_run=True)
        docs = sorted(res.glob("*.docx"))
        chk("stage 4 with --sleep writes its document instead of raising NameError",
            len(docs) == 1, f"{[d.name for d in docs]}\n{buf.getvalue()[-300:]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_axes_in_use(chk):
    """Run integrity — an axis that carries no information says so.

    The axis is invented and installed for the duration, rather than taken from
    whichever study is loaded: the four shipped studies declare between one and
    eight groups, so a test that read the real vocabulary would assert a
    different thing under each one.
    """
    print("\nRun integrity — an axis that carries no information says so")

    class _IV:
        allow_unchecked = False
        errors = ()
        def __init__(self, findings):
            self.findings = findings
        def counts(self):
            return {}

    FIELD = "groups"
    keep_list, keep_scalar = dict(vc.LIST_VOCAB), dict(vc.VOCAB)
    try:
        def declare(values):
            vc.LIST_VOCAB[FIELD] = list(values)
            vc.VOCAB.pop(FIELD, None)

        declare(["managers", "frontline_staff", "unspecified"])
        one = [_IV([{FIELD: ["managers"]} for _ in range(5)])]
        state, detail = rep.axis_state(FIELD, one)
        chk("three declared values of which one appears is called constant",
            state.startswith("CONSTANT in the data"), (state, detail))

        many = [_IV([{FIELD: ["managers"]}, {FIELD: ["frontline_staff"]}])]
        state, _ = rep.axis_state(FIELD, many)
        chk("... and an axis that varies is reported as used, not flagged",
            not state.startswith("CONSTANT") and "2 of 3" in state, state)

        # A vocabulary declared with one value is a design decision recorded
        # wrongly — a different failure from a coding outcome, and named so.
        declare(["unspecified"])
        state, detail = rep.axis_state(FIELD, one)
        chk("one declared value is called out as a design decision, not an outcome",
            state == "CONSTANT — one value declared" and "not a measurement" in detail,
            (state, detail))

        # An axis a study declares absent is an honest answer, not a missing one.
        declare([])
        state, detail = rep.axis_state(FIELD, one)
        chk("an axis declared absent is recorded as not in use, never as a constant",
            state == "not in use" and "declared absent" in detail, (state, detail))

        vc.LIST_VOCAB.pop(FIELD, None)
        chk("a field that is not in the record schema at all says that instead",
            rep.axis_state(FIELD, one)[0] == "not in this record schema",
            rep.axis_state(FIELD, one))
    finally:
        vc.LIST_VOCAB.clear(); vc.LIST_VOCAB.update(keep_list)
        vc.VOCAB.clear(); vc.VOCAB.update(keep_scalar)


def test_shared_profile_resolver(chk):
    """One merge for stages 1, 4 and -1 — and it must not move stage 1 an inch.

    Stage 1's merge is the one the published runs were made with, so the test is
    not 'the code looks right' but 'the code agrees with the reference rule on
    every shipped profile'. The reference rule is restated here, deliberately as a
    second implementation, and the two are compared.
    """
    print("\nrun profiles — one resolver, three stages")

    def old_rule(spec: dict, args):
        """The reference rule: code_interviews.resolve_profile's merge, stated independently of providers.resolve_spec."""
        spec = dict(spec)
        if args.provider is not None and args.provider != spec.get("provider"):
            spec.pop("api_key_env", None)
        for flag in ("provider", "model", "base_url", "structured"):
            if getattr(args, flag) is not None:
                spec[flag] = getattr(args, flag)
        spec.setdefault("provider", "gemini")
        spec.setdefault("model", r1.DEFAULT_MODEL)
        if args.no_top_p:
            top_p = None
        elif args.top_p is None:
            top_p = spec.get("top_p", 1)
        else:
            top_p = args.top_p
        if args.no_temperature:
            temperature = None
        elif args.temperature is None:
            temperature = spec.get("temperature", 0)
        else:
            temperature = args.temperature
        spec["timeout"] = spec.get("timeout", 600)
        return spec, top_p, temperature

    def _ra(**kw):
        """code_interviews's argparse defaults for every field the merge reads."""
        import argparse
        a = argparse.Namespace(profile=None, provider=None, model=None, base_url=None,
                               structured=None, top_p=None, temperature=None,
                               no_top_p=False, no_temperature=False,
                               max_tokens=None, thinking_budget=None,
                               max_continuations=None, sleep=None, seed=None)
        for k, v in kw.items():
            setattr(a, k, v)
        return a

    profiles = sorted(pv.PROFILE_DIR.glob("*.json"))
    chk("there are shipped run profiles to check", bool(profiles), str(pv.PROFILE_DIR))

    drift, sampling_drift = [], []
    for f in profiles:
        raw, _ = pv.load_profile(f)
        for flags in ({}, {"provider": "openrouter"}, {"model": "other/model"},
                      {"no_top_p": True}, {"no_temperature": True}, {"top_p": 0.9}):
            want_spec, want_p, want_t = old_rule(raw, _ra(**flags))
            args = _ra(profile=f, **flags)
            got_spec = r1.resolve_profile(args)
            # The sampling keys are compared separately and more strictly, below.
            # The reference rule leaves them in the spec as the PROFILE wrote them while
            # resolving the real values onto args, so `--top-p 0.9` against a
            # profile saying `"top_p": null` gives a spec that contradicts
            # the request it describes. The shared merge writes the resolved
            # values back, which is why these two keys are excluded here rather
            # than asserted equal.
            keys = [k for k in want_spec if k not in pv.SAMPLING_DEFAULTS]
            if {k: got_spec.get(k) for k in keys} != {k: want_spec[k] for k in keys}:
                drift.append((f.name, flags,
                              {k: want_spec[k] for k in keys},
                              {k: got_spec.get(k) for k in keys}))
            if (args.top_p, args.temperature) != (want_p, want_t):
                sampling_drift.append((f.name, flags, (want_p, want_t),
                                       (args.top_p, args.temperature)))
            if (got_spec["top_p"], got_spec["temperature"]) != (args.top_p, args.temperature):
                sampling_drift.append((f.name, flags, "spec disagrees with args",
                                       (got_spec["top_p"], got_spec["temperature"])))
    chk(f"the merge is unchanged for all {len(profiles)} shipped profiles, under six flag sets",
        not drift, drift[:2])
    chk("... and so is the three-valued sampling stage 1 records in its manifest",
        not sampling_drift, sampling_drift[:3])
    chk("... and the merged spec now describes the request it will produce",
        not [d for d in sampling_drift if d[2] == "spec disagrees with args"])

    # What the shared resolver guarantees: the profiles that say a model
    # rejects top_p are honoured when coding and when writing up.
    suppressed = [f for f in profiles
                  if pv.load_profile(f)[0].get("top_p", 1) is None]
    chk("some shipped profile declares that its model rejects top_p",
        bool(suppressed), "nothing to test the suppression path against")
    for f in suppressed:
        prov, spec = syn.resolve_provider(str(f), None, None, None, "k", 300, False)
        chk(f"stage 4 honours top_p: null in {f.name}",
            pv.sampling_of(prov)["top_p"] is None, pv.sampling_of(prov))
        body = prov.build_body(pv.GenRequest(messages=[pv.Msg("user", "x")],
                                             **pv.sampling_of(prov)))
        sent = body.get("generationConfig", body)
        chk(f"... so no topP key reaches the endpoint for {f.name}",
            "topP" not in sent and "top_p" not in sent, sorted(sent))

    # A provider built by hand, as the test doubles and any caller may do.
    chk("a provider with no sampling attribute gets the documented defaults",
        pv.sampling_of(object()) == pv.SAMPLING_DEFAULTS, pv.sampling_of(object()))



def test_vertex_auth_and_context_guard(chk):
    """The primary path: a token that outlives the run, and the guard it turned off.

    No GCP project and no network. The credential is a fake with the two
    attributes google-auth exposes, injected through the two module-level seams
    that exist so this can be tested at all.
    """
    print("\nVertex AI — the token, and the transcript-length guard")
    from datetime import datetime, timedelta, timezone

    class _Cred:
        def __init__(self, expiry):
            self.token = "tok-0"
            self.expiry = expiry
            self.refreshes = 0

    def _install(cred):
        keep = (pv.google_adc_credentials, pv.google_adc_refresh)
        def _refresh(c):
            c.refreshes += 1
            c.token = f"tok-{c.refreshes}"
            c.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
        pv.google_adc_credentials = lambda *a, **k: cred
        pv.google_adc_refresh = _refresh
        return keep

    far = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
    near = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(
        seconds=pv.ADC_REFRESH_MARGIN - 30)

    for label, expiry, want in (("valid for an hour", far, 0),
                                ("inside the refresh margin", near, 1)):
        cred = _Cred(expiry)
        keep = _install(cred)
        try:
            prov = pv.build({"provider": "gemini", "model": "m",
                             "auth_mode": "google_adc", "base_url": "https://x/v1"})
            first = prov._headers()["Authorization"]
            second = prov._headers()["Authorization"]
            chk(f"a token {label} is refreshed {want} time(s) across two requests",
                cred.refreshes == want, f"refreshed {cred.refreshes}")
            chk(f"... and the header is stable once refreshed ({label})",
                first == second, f"{first} then {second}")
        finally:
            pv.google_adc_credentials, pv.google_adc_refresh = keep

    # A credential with no token at all must be fetched, whatever its expiry.
    cred = _Cred(far)
    cred.token = ""
    keep = _install(cred)
    try:
        pv.build({"provider": "gemini", "model": "m",
                  "auth_mode": "google_adc", "base_url": "https://x/v1"})
        chk("an empty token is fetched before the first request",
            prov._headers()["Authorization"] == "Bearer tok-1",
            prov._headers().get("Authorization"))
    finally:
        pv.google_adc_credentials, pv.google_adc_refresh = keep

    # A naive UTC expiry must not be compared against local time: in UTC+2 that
    # reads an hour-old token as fresh for another two hours.
    naive_soon = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=60)
    chk("a naive UTC expiry inside the margin is seen as expiring",
        pv._expires_within(type("C", (), {"token": "t", "expiry": naive_soon})(),
                           pv.ADC_REFRESH_MARGIN))
    aware_soon = datetime.now(timezone.utc) + timedelta(seconds=60)
    chk("... and so is a timezone-aware one",
        pv._expires_within(type("C", (), {"token": "t", "expiry": aware_soon})(),
                           pv.ADC_REFRESH_MARGIN))

    # The other auth modes are untouched.
    api = pv.build({"provider": "gemini", "model": "m", "api_key": "K"})
    chk("an API-key config still sends x-goog-api-key and no Authorization",
        api._headers().get("x-goog-api-key") == "K"
        and "Authorization" not in api._headers(), api._headers())
    bearer = pv.build({"provider": "gemini", "model": "m", "api_key": "K",
                       "auth_mode": "bearer"})
    chk("a bearer config still sends the key it was given",
        bearer._headers().get("Authorization") == "Bearer K", bearer._headers())

    # --- the guard the Gemini short-circuit had disabled --------------------
    args = _args(max_tokens=8192, max_continuations=6)
    prov = pv.build({"provider": "gemini", "model": "m", "api_key": "K"})
    short = "x" * 1000
    long = "x" * (200_000 * int(r1.CHARS_PER_TOKEN))
    try:
        r1.check_fits({"context": 200_000}, short, args, prov, Path("INT_01.txt"))
        fits = True
    except SystemExit:
        fits = False
    chk("a transcript that fits is sent", fits)
    try:
        r1.check_fits({"context": 200_000}, long, args, prov, Path("INT_01.txt"))
        refused = False
    except SystemExit:
        refused = True
    chk("an over-long transcript is refused once a context is known", refused)
    try:
        r1.check_fits({}, long, args, prov, Path("INT_01.txt"))
        no_ctx = True
    except SystemExit:
        no_ctx = False
    chk("and with no context known the guard is off, not guessing", no_ctx)

    # gemini_model_info must report {} rather than a fabricated window when the
    # endpoint answers without limits, which is what Vertex does.
    class _Resp:
        def __init__(self, payload): self.payload = json.dumps(payload).encode()
        def read(self): return self.payload
        def __enter__(self): return self
        def __exit__(self, *a): return False
    import urllib.request as _u
    keep = _u.urlopen
    try:
        _u.urlopen = lambda *a, **k: _Resp({"name": "publishers/google/models/m"})
        chk("an endpoint that publishes no limits yields no context, not a guess",
            pv.gemini_model_info(prov) == {}, pv.gemini_model_info(prov))
        _u.urlopen = lambda *a, **k: _Resp({"inputTokenLimit": 1048576,
                                            "outputTokenLimit": 65536})
        info = pv.gemini_model_info(prov)
        chk("... and one that does is read straight through",
            (info["context"], info["max_output"]) == (1048576, 65536), info)
    finally:
        _u.urlopen = keep



def test_manifest_transcript_paths(chk):
    """A moved corpus must be found, or refused — never silently unchecked.

    The failure this guards against is the quiet one: stage 1 records the
    transcript folder as it was typed, the comparison tests that string against
    its own working directory, and when it misses, every quotation would be
    reported UNCHECKED instead of erroring. A published verified-% and recall
    could then be recomputed from nothing, behind a note at the bottom of the
    output.
    """
    print("\nstage 2.5 — finding the transcripts a run actually read")
    import compare as cmp
    import tempfile, shutil

    tmp = Path(tempfile.mkdtemp(prefix="vqt_paths_"))
    try:
        # verification/prepared_bologna + verification/coded_x, manifest saying
        # "prepared_bologna" — exactly what the move produces.
        root = tmp / "verification"
        tdir = root / "prepared_bologna"
        tdir.mkdir(parents=True)
        (tdir / "INT_01.txt").write_text(SYN_TRANSCRIPT.replace("SYN_01", "INT_01"),
                                         encoding="utf-8")
        coded = root / "coded_x"
        coded.mkdir()

        man = {"transcripts": "prepared_bologna"}
        got, how = cmp.resolve_manifest_transcripts(man, coded)
        chk("a cwd-relative folder is found beside the coded folder after a move",
            got == tdir, f"{got} ({how})")

        # The decisive case: a folder of the SAME NAME exists in the working
        # directory. It is a different corpus, and preferring it would report
        # every quotation in the benchmark as fabricated.
        decoy = tmp / "cwd" / "prepared_bologna"
        decoy.mkdir(parents=True)
        (decoy / "INT_01.txt").write_text("wrong corpus\n", encoding="utf-8")
        here = os.getcwd()
        try:
            os.chdir(tmp / "cwd")
            got, how = cmp.resolve_manifest_transcripts(man, coded)
            chk("... in preference to a same-named folder in the working directory",
                got == tdir, f"{got} ({how})")
        finally:
            os.chdir(here)

        here = os.getcwd()
        try:
            os.chdir(tmp / "cwd")
            got, how = cmp.resolve_manifest_transcripts(
                {"transcripts": "somewhere-else",
                 "transcripts_resolved": str(tdir)}, tmp / "nowhere")
            chk("... and the absolute path the run recorded is used before a bare name",
                got == tdir, f"{got} ({how})")
        finally:
            os.chdir(here)

        inside = coded / "prepared_here"
        inside.mkdir()
        got, _ = cmp.resolve_manifest_transcripts({"transcripts": "prepared_here"}, coded)
        chk("... and a folder inside the coded folder is found too", got == inside, got)

        got, why = cmp.resolve_manifest_transcripts({"transcripts": "gone"}, coded)
        chk("a folder that is nowhere resolves to nothing, with a reason",
            got is None and "gone" in why, (got, why))
        got, why = cmp.resolve_manifest_transcripts({}, coded)
        chk("a manifest that never recorded one says that, not 'not found'",
            got is None and "does not say" in why, why)

        # And the refusal: against a human reference an unchecked quotation
        # recomputes precision and recall over nothing.
        code = vc.SUBQ[0]
        _write_run(coded, "m", {"INT_01": [_fnd("INT_01", "INT_01-1", code, "x", "turn 002")]},
                   transcripts="a-folder-that-does-not-exist")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(buf):
                cmp.load_run(str(coded), None, {}, require_transcripts=True)
            refused = False
        except SystemExit as e:
            refused = "cannot be found" in str(e)
        chk("with a human reference in play, an unfindable corpus is refused",
            refused, buf.getvalue()[-200:])

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            cmp.load_run(str(coded), None, {}, require_transcripts=False)
        chk("... and without one it is a loud note, so a model-to-model run still works",
            "cannot be found" in buf.getvalue(), buf.getvalue()[-200:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



def test_generated_prompt_fallbacks(chk):
    """A config with no worked example still gets one — and it has to validate.

    `normalize_guide.py` writes no `prompt.example_block`, so a generated study
    emitted the EXAMPLE OUTPUT heading with nothing beneath it. A model follows a
    demonstration over a rule, and the absence of one leaves the record shape to
    be inferred from prose. The fallback fills it from the study's own frame —
    which means it can instruct a model to emit something the study's OWN
    validator rejects, unless that is checked. It is checked here.
    """
    print("\nprompt — the generated worked example, and what it must not do")
    import prompt as pmod
    import validate as val
    import tempfile, shutil

    tmp = Path(tempfile.mkdtemp(prefix="vqt_ex_"))
    try:
        block = pmod.generated_example(vc.STUDY)
        recs = [json.loads(l) for l in block.splitlines() if l.strip()]
        chk("the generated example carries a profile, findings and a note",
            [r["record_type"] for r in recs][:1] == ["profile"]
            and sum(1 for r in recs if r["record_type"] == "finding") >= 1
            and recs[-1]["record_type"] == "note",
            [r["record_type"] for r in recs])
        for r in recs:
            chk(f"the generated {r['record_type']} has its schema's fields, in order",
                list(r) == vc.FIELDS[r["record_type"]], list(r))

        f = tmp / "GEN_01.jsonl"
        f.write_text(block + "\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _recs, _lines, errors, _warn, _rep, *_ = val.check(f)
        chk("the study's own validator accepts the example the prompt shows it",
            not errors, errors[:4])

        # And the guard that keeps it a fallback rather than a substitute.
        chk("this study supplies its own worked example, so the fallback is unused",
            bool(vc.STUDY.example_block),
            f"{vc.STUDY.id} has no prompt.example_block — a generated stand-in "
            f"must never be in play for published work")
        chk("... and its own ROLE paragraph",
            bool(vc.STUDY.role_paragraph), vc.STUDY.id)

        # The fallback must not fire for a study that HAS one.
        asm = pmod.assemble(vc.STUDY)
        chk("assembly uses the study's example, not the generated one",
            vc.STUDY.example_block.splitlines()[0] in asm)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



IT_TURNS = [
    ("Intervistatore", "Come \u00e8 cambiato il carico di lavoro negli ultimi cinque anni?"),
    ("INT_07", "\u00c8 cambiato molto, soprattutto dopo il duemilaventi, e adesso facciamo il doppio delle pratiche."),
    ("Intervistatore", "E qual \u00e8 stata la parte pi\u00f9 difficile da gestire?"),
    ("INT_07", "La parte pi\u00f9 difficile \u00e8 stata spiegare alle persone perch\u00e9 serviva, non il lavoro in s\u00e9."),
    ("Intervistatore", "Quali di questi cambiamenti pensa che continueranno?"),
    ("INT_07", "Penso che continuer\u00e0 tutto, perch\u00e9 nessuno torner\u00e0 indietro adesso."),
    ("Intervistatore", "E se dipendesse da lei, cosa cambierebbe?"),
    ("INT_07", "Cambierei il modo in cui vengono prese le decisioni, con pi\u00f9 tempo per prepararsi."),
]


def test_intake_hardening(chk):
    """Where a corpus that is not this project's own fails, and how loudly.

    Everything here is invented Italian written for this file. It is the
    benchmark corpus's language, and it matched neither role list — so every
    Bologna file reached the who-spoke-most branch, which is the one step the
    respondent ladder exists to avoid.
    """
    print("\nstage 0 — a corpus that is not this project's own")
    import prepare as prep
    import tempfile, shutil

    chk("Italian interviewer labels are recognised as interviewer",
        all(vc._looks_like_researcher(x) for x in
            ("Intervistatore", "Intervistatrice", "Ricercatore", "Moderatore")))
    chk("... and Italian respondent labels as respondent",
        all(vc._looks_like_respondent(x) for x in
            ("Intervistato", "Partecipante", "Informatore")))
    for lang, who, what in (("Spanish", "Entrevistador", "Entrevistado"),
                            ("German", "Interviewerin", "Befragte"),
                            ("French", "Enqu\u00eateur", "R\u00e9pondant"),
                            ("Portuguese", "Pesquisador", "Entrevistada")):
        chk(f"{lang} settles both roles without guessing",
            vc._looks_like_researcher(who) and vc._looks_like_respondent(what))
    chk("a bare 'R' still settles nothing — it abbreviates both",
        not vc._looks_like_researcher("R") and not vc._looks_like_respondent("R"))

    tmp = Path(tempfile.mkdtemp(prefix="vqt_intake_"))
    try:
        src = tmp / "in"
        src.mkdir()
        (src / "INT_07.txt").write_text(
            "\n".join(f"{a}: {b}" for a, b in IT_TURNS) + "\n", encoding="utf-8")
        # The same interview as a two-column Word table: _docx_lines joins cells
        # with a tab, and both label detectors required a colon.
        (src / "INT_08.txt").write_text(
            "\n".join(f"{a}\t{b}" for a, b in IT_TURNS).replace("INT_07", "INT_08") + "\n",
            encoding="utf-8")

        keep = prep.TABLE_LABELS["on"]
        try:
            prep.TABLE_LABELS["on"] = False
            _r, resp, rep = prep.prepare_one(src / "INT_08.txt", None, None)
            chk("a two-column table is unreadable by default, as it always was",
                rep["status"] == "NO SPEAKER LABELS FOUND", rep["status"])

            prep.TABLE_LABELS["on"] = True
            colon_r, colon_resp, colon_rep = prep.prepare_one(src / "INT_07.txt", None, None)
            tab_r, tab_resp, tab_rep = prep.prepare_one(src / "INT_08.txt", None, None)
            chk("with --tables it yields the same turn sequence as its colon twin",
                tab_r.replace("INT_08", "INT_07") == colon_r,
                f"{tab_rep['turns']} turns vs {colon_rep['turns']}")
            chk("... and the same respondent", tab_resp == "INT_08", tab_resp)
            chk("the Italian file resolves without reaching the volume branch",
                colon_rep["why"][-1] != "volume", colon_rep["why"])
            chk("the report carries how much each label actually said",
                abs(sum(colon_rep["chars"].values())
                    - sum(len(t) for _, t in IT_TURNS)) < 2, colon_rep["chars"])
        finally:
            prep.TABLE_LABELS["on"] = keep

        # One unreadable file must not re-key the whole batch.
        good = ["INT_07", "INT_08", "INT_09"]
        use_label, note = prep.choose_id_source(good, [f"f{i}" for i in range(3)], "auto")
        chk("unique respondent codes key the batch on the label", use_label, note)
        use_label, note = prep.choose_id_source(good + [None],
                                                [f"f{i}" for i in range(4)], "auto")
        chk("... and one unparseable file does not, but says the real reason",
            not use_label and "produced no respondent label" in note, note)
        chk("... rather than blaming duplicate labels, which is not what happened",
            "not unique" not in note, note)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_intake_cli(chk):
    """--strict, --report and --roles, driven as the wrapper drives them."""
    print("\nstage 0 — the flags a wrapper needs")
    if SCAFFOLD:
        # The stage refuses under the template config, which test_input_filters
        # already asserts. Everything below drives it as a subprocess, so there
        # is nothing here that could run.
        chk("stage 0 refuses under the template study, so its flags are not driven here",
            True)
        return
    import subprocess, tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="vqt_cli_"))
    try:
        src = tmp / "in"
        src.mkdir()
        # Two speakers neither list knows, so nothing but volume can settle it.
        rows = [("Osoba A", "Vorrei sapere come sono cambiate le cose da voi negli ultimi anni."),
                ("Osoba B", "Sono cambiate."),
                ("Osoba A", "E in che modo esattamente sono cambiate, se pu\u00f2 raccontarmelo?"),
                ("Osoba B", "Poco."),
                ("Osoba A", "Capisco, e cosa si aspetta che succeda nei prossimi anni da voi?"),
                ("Osoba B", "Vedremo.")]
        (src / "AMB_01.txt").write_text(
            "\n".join(f"{a}: {b}" for a, b in rows) + "\n", encoding="utf-8")
        (src / "legacy.doc").write_bytes(b"not a real doc")

        rep = tmp / "report.json"
        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", str(src), "--dry-run", "--report", str(rep)],
                           capture_output=True, text=True, env=CHILD_ENV)
        chk("the default exit code stays 0 whatever happened",
            r.returncode == 0, f"exit {r.returncode}")
        chk("a .doc is named, with how to convert it",
            "legacy.doc" in r.stderr and "convert-to docx" in r.stderr, r.stderr[:300])
        data = json.loads(rep.read_text(encoding="utf-8"))
        chk("the report names the file whose respondent was a volume guess",
            data["guessed_from_volume"] == ["AMB_01.txt"], data["guessed_from_volume"])
        row = data["files"][0]
        chk("... and says so per file, with each label's share of the words",
            row["why"] == "volume" and len(row["speakers"]) == 2
            and all("char_share" in x for x in row["speakers"]), row)

        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", str(src), "--dry-run", "--strict"],
                           capture_output=True, text=True, env=CHILD_ENV)
        chk("--strict refuses a batch whose roles were guessed", r.returncode == 2,
            f"exit {r.returncode}")

        # A file nothing could read is an interview missing from every later
        # denominator, so it must fail --strict on its own — it reaches neither
        # the per-file loop nor the problem count that the loop builds.
        only_doc = tmp / "only_doc"
        only_doc.mkdir()
        (only_doc / "AMB_01.txt").write_text(
            "\n".join(f"{a}: {b}" for a, b in rows) + "\n", encoding="utf-8")
        (only_doc / "legacy.doc").write_bytes(b"not a real doc")
        roles_ok = tmp / "roles_ok.csv"
        roles_ok.write_text("File, Respondent, Interviewer\nAMB_01.txt,Osoba B,Osoba A\n",
                            encoding="utf-8")
        rep2 = tmp / "report2.json"
        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", str(only_doc), "--dry-run", "--strict",
                            "--roles", str(roles_ok), "--report", str(rep2)],
                           capture_output=True, text=True, env=CHILD_ENV)
        chk("a file that could not be read fails --strict on its own",
            r.returncode == 2, f"exit {r.returncode}")
        d2 = json.loads(rep2.read_text(encoding="utf-8"))
        chk("... and the report names it, so a wrapper can act on it",
            d2.get("skipped_unread") == ["legacy.doc"], d2.get("skipped_unread"))
        chk("a roles.csv header as Excel writes it is read, not silently ignored",
            d2["files"][0]["respondent"] == "Osoba B"
            and d2["files"][0]["why"] == "told", d2["files"][0])
        (only_doc / "legacy.doc").unlink()

        # --roles settles it per file, which --speakers cannot.
        roles = tmp / "roles.csv"
        roles.write_text("file,respondent,interviewer\nAMB_01.txt,Osoba B,Osoba A\n",
                         encoding="utf-8")
        (src / "legacy.doc").unlink()
        r = subprocess.run([sys.executable, str(HERE / "prepare.py"),
                            "--in", str(src), "--dry-run", "--strict",
                            "--roles", str(roles), "--report", str(rep)],
                           capture_output=True, text=True, env=CHILD_ENV)
        data = json.loads(rep.read_text(encoding="utf-8"))
        chk("--roles names the respondent per file and the batch passes --strict",
            r.returncode == 0 and data["files"][0]["respondent"] == "Osoba B"
            and data["files"][0]["why"] == "told",
            f"exit {r.returncode}: {data['files'][0]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



def test_review_regressions(chk):
    """One case each for the defects an adversarial review found, so they are guarded."""
    print("\nregressions — what a review caught, pinned")
    import normalize_guide as ngm
    import prompt as pmod

    # The boundary rules are what the drafted definitions are FOR. They must
    # survive from lines_proposal into the draft, not be built, paid for, and
    # dropped.
    proposal = ngm.lines_proposal(
        ["How has your workload changed?", "What was hardest to manage?"],
        [{"label": "Workload change", "definition": "How the work changed.",
          "include": "descriptions of present practice",
          "exclude": "proposals for change, which belong to question 2"},
         {"label": "Hardest part", "definition": "What was hard.",
          "include": "obstacles named by the respondent", "exclude": "expectations"}],
        "Invented")
    guide, prov = ngm.normalize(proposal, ngm.GuideSource(None))
    qs = guide["questions"]
    chk("include/exclude survive normalisation into the draft",
        all(q.get("include") and q.get("exclude") for q in qs),
        [sorted(q) for q in qs])
    chk("... and the draft records how the definitions were produced",
        "definitions_mode" in ngm.build_draft(
            proposal, ngm.GuideSource(None), study_id="x", country="XX", lang="en",
            locale="en", fold_scripts=["LATIN"], tokenizer="prefix",
            definitions_mode="model")["_provenance"])

    # Polish 'rozmówca' is the person being talked TO. Listed as an interviewer
    # it did not lose a signal — it settled the roles the wrong way round.
    chk("Polish 'rozmowca' names the interviewee, not the interviewer",
        vc._looks_like_respondent("Rozm\u00f3wca")
        and not vc._looks_like_researcher("Rozm\u00f3wca"))
    chk("... and no word is in both role lists at once",
        not (vc.RESEARCHER_HINTS & vc.RESPONDENT_HINTS),
        sorted(vc.RESEARCHER_HINTS & vc.RESPONDENT_HINTS))

    # A Google token refresh fails in ways that are not ProviderError, and stage
    # 1 catches only ProviderError — so it walked out of the interview loop.
    keep = pv.google_adc_credentials, pv.google_adc_refresh
    try:
        class _Cred:
            token, expiry = "", None
        def _boom(cred):
            raise RuntimeError("invalid_grant: token has been revoked")
        pv.google_adc_credentials = lambda *a, **k: _Cred()
        pv.google_adc_refresh = keep[1]
        prov = pv.build({"provider": "gemini", "model": "m",
                         "auth_mode": "google_adc", "base_url": "https://x/v1"})
        import google.auth.transport.requests  # noqa: F401
        has_google = True
    except ImportError:
        has_google = False
    finally:
        pv.google_adc_credentials, pv.google_adc_refresh = keep
    if not has_google:
        chk("a missing google-auth transport is reported as a ProviderError",
            _raises_provider_error(lambda: pv.google_adc_refresh(object())))
    else:
        chk("a refresh failure is a ProviderError, which stage 1 catches",
            _raises_provider_error(
                lambda: pv.google_adc_refresh(
                    type("C", (), {"refresh": lambda self, r: (_ for _ in ()).throw(
                        RuntimeError("invalid_grant"))})())))

    # A one-code guide must not make the worked example show one finding_id
    # twice — the collision stage 3 refuses as evidence.
    ids = [json.loads(l)["finding_id"] for l in
           pmod.generated_example(vc.STUDY).splitlines()
           if json.loads(l)["record_type"] == "finding"]
    chk("the generated worked example never repeats a finding_id",
        len(set(ids)) == len(ids), ids)
    asm_ids = {i.split("-")[0] for i in ids}
    chk("... and the FINDING_ID rule names the same interview the example does",
        pmod.finding_id_example(vc.STUDY).split("-")[0] in asm_ids
        or bool(vc.STUDY.finding_id_example),
        f"rule {pmod.finding_id_example(vc.STUDY)} vs example {ids}")


def _raises_provider_error(fn) -> bool:
    try:
        fn()
    except pv.ProviderError:
        return True
    except Exception:
        return False
    return False


def test_scope_filter(chk):
    """A scoped call may only contribute the units it was asked for.

    RUN SCOPE asks the model to emit records only for the listed units, and
    deepseek-v4-flash did not: it coded most of the guide in most of ten calls,
    each restarting its numbering at -01. Merging that blindly produced 233
    findings under 54 finding ids, several repeated six times carrying DIFFERENT
    quotes. An id that does not identify a finding makes the file unusable, and
    no later stage can repair it.

    The ids come from the loaded study, one code from its first unit and one from
    its last. Made-up ids such as "01" and "05" as both the unit and the subq are
    a flat guide's shape only; on a sectioned one the group names a section and
    the record a code, and a test using them could not see that every record was
    being dropped.
    """
    import json
    import prompt as pm
    from code_interviews import scope_filter
    rec = lambda t, s, i="x": json.dumps({"record_type": t, "subq": s, "finding_id": i})
    guide = vc.STUDY.guide
    units = [str(u) for u in pm._split_units(vc.STUDY)[0]]
    # A unit's first code: the unit itself on a flat guide, whose units ARE codes.
    code_in = lambda u: guide.codes_in(u)[0] if u in guide.sections else u
    ua, ub = units[0], units[-1]
    a, b = code_in(ua), code_in(ub)

    batch = [rec("profile", None), rec("finding", a, f"i-{a}-01"),
             rec("finding", b, f"i-{b}-01"), rec("note", a), rec("note", "general")]
    keep, dropped, dups, seen = scope_filter(batch, [ua], first=True, have_profile=False)
    chk.eq("a first call keeps its own unit, its profile and the general note",
           len(keep), 4)
    chk.eq("... and drops the finding for a unit it was not asked for", dropped, 1)
    chk("... and reports that the profile has now been seen", seen is True)

    keep2, dropped2, dups2, _ = scope_filter(batch, [ub], first=False, have_profile=True)
    chk.eq("a later call keeps only its own unit", len(keep2), 1)
    chk.eq("... dropping the other unit, the general note and a repeat profile",
           dropped2, 3)
    chk.eq("... and the repeated profile is counted separately", dups2, 1)

    chk("ids cannot collide, because each unit comes from exactly one call",
        json.loads(keep[1])["finding_id"] == f"i-{a}-01"
        and json.loads(keep2[0])["finding_id"] == f"i-{b}-01")

    bad = [f'{{"record_type": "finding", "subq": "{a}"', rec("finding", a)]
    keepb, _, _, _ = scope_filter(bad, [ua], first=True, have_profile=True)
    chk.eq("an unparseable line is passed through for the normal parser to report",
           len(keepb), 2)


def test_scope_filter_units(chk):
    """A scope group names units; a record names a code. On a sectioned guide they differ.

    resolve_scope builds its groups from prompt._split_units, which answers
    SECTION ids for a sectioned guide and code ids only for a flat one, while a
    record's subq is always a code. scope_filter compared the two as strings, so
    on every sectioned guide — example, bologna-ah, both ai-impactsk frames — each
    scoped call dropped every finding and note it returned, and nothing failed:
    the one test fed the filter unit ids as subqs, which no model emits.

    Both shapes are built here from invented guides, so each is exercised
    whichever study the suite runs under. The loaded study is then checked for
    the property a real --scope run depends on: every code it defines is kept by
    the one call for its own unit, and by no other. The expected unit is derived
    from codes_in, not from section_of, so the check does not restate the code
    under test.
    """
    import json
    from argparse import Namespace
    import prompt as pm
    from code_interviews import scope_filter, resolve_scope
    from study import Study, canonical_bytes

    vocab = {"country": ["XX"], "transcript_lang": ["en"],
             "time_frames": ["current", "unspecified"],
             "groups": ["all", "unspecified"]}

    def invented(guide):
        cfg = {"study": {"id": "scope-probe"}, "guide": guide, "vocabularies": vocab}
        return Study(cfg, None, canonical_bytes(cfg))

    sectioned = invented({"shape": "sections_with_questions", "sections": [
        {"id": "P", "title": "p", "questions": [{"id": "Pa", "label": "x"},
                                                 {"id": "Pb", "label": "y"}]},
        {"id": "Q", "title": "q", "questions": [{"id": "Qa", "label": "z"}]}]})
    flat = invented({"shape": "questions_only", "questions": [
        {"id": "k1", "label": "x"}, {"id": "k2", "label": "y"}, {"id": "k3", "label": "z"}]})
    rec = lambda t, s: json.dumps({"record_type": t, "subq": s})
    subqs = lambda lines: [json.loads(l)["subq"] for l in lines]
    run = lambda lines, group, s: scope_filter(lines, group, first=False,
                                               have_profile=True, study=s)

    # -- sectioned: the group holds sections, the records hold codes -------------
    chk.eq("the invented sectioned guide is split by section",
           [str(u) for u in pm._split_units(sectioned)[0]], ["P", "Q"])
    batch = [rec("finding", "Pa"), rec("finding", "Pb"), rec("note", "Pb"),
             rec("finding", "Qa"), rec("finding", "Zz")]
    keep, dropped, _, _ = run(batch, ["P"], sectioned)
    chk.eq("sectioned: a call scoped to a section keeps its codes, findings and notes",
           subqs(keep), ["Pa", "Pb", "Pb"])
    chk.eq("... and drops the other section's code and a code the guide lacks", dropped, 2)
    keep, _, _, _ = run(batch, ["Q"], sectioned)
    chk.eq("... while the other section's call keeps only its own", subqs(keep), ["Qa"])
    keep, dropped, _, _ = run(batch, ["P", "Q"], sectioned)
    chk.eq("... and one call listing both sections keeps both, still not the undefined code",
           (subqs(keep), dropped), (["Pa", "Pb", "Pb", "Qa"], 1))
    keep, dropped, _, _ = run([rec("finding", "P")], ["P"], sectioned)
    chk.eq("... and a section id written as a subq is not a code, so no call claims it",
           (keep, dropped), ([], 1))

    # -- flat: the units are the codes, compared as they always were -------------
    chk.eq("the invented flat guide is split by code",
           [str(u) for u in pm._split_units(flat)[0]], ["k1", "k2", "k3"])
    batch = [rec("finding", "k1"), rec("note", "k2"), rec("finding", "k3"),
             rec("finding", "Zz")]
    keep, dropped, _, _ = run(batch, ["k2"], flat)
    chk.eq("flat: a call scoped to a code keeps that code alone", subqs(keep), ["k2"])
    chk.eq("... dropping the other codes and the undefined one", dropped, 3)
    keep, _, _, _ = run(batch, ["k1", "k3"], flat)
    chk.eq("... and one call listing two codes keeps both", subqs(keep), ["k1", "k3"])

    # -- `general` and the profile are untouched by the unit lookup --------------
    for name, s, group in (("sectioned", sectioned, ["P"]), ("flat", flat, ["k1"])):
        extras = [rec("profile", None), rec("profile", None), rec("note", "general")]
        k1, d1, p1, seen = scope_filter(extras, group, first=True, have_profile=False, study=s)
        k2, d2, p2, _ = scope_filter(extras, group, first=False, have_profile=True, study=s)
        chk(f"{name}: the general note comes from the first call only, the profile once",
            (len(k1), d1, p1, seen) == (2, 0, 1, True) and (len(k2), d2, p2) == (0, 1, 2),
            ((len(k1), d1, p1, seen), (len(k2), d2, p2)))

    # -- the loaded study, through the groups --scope each actually builds --------
    guide = vc.STUDY.guide
    codes = [str(c) for c in guide.codes]
    units = [str(u) for u in pm._split_units(vc.STUDY)[0]]
    home = {c: next(u for u in units if c == u or c in guide.codes_in(u)) for c in codes}
    groups = resolve_scope(Namespace(scope="each", prompt=None))
    everything = [rec("finding", c) for c in codes]
    wrong = {}
    for group in groups:
        keep, _, _, _ = scope_filter(everything, group, first=False, have_profile=True)
        want = [c for c in codes if home[c] in group]
        if subqs(keep) != want:
            wrong[", ".join(group)] = (subqs(keep), want)
    chk(f"{vc.STUDY.id}: under --scope each, every call keeps exactly its own unit's codes",
        not wrong and len(groups) == len(units), wrong)


def test_wrapper_study_override(chk):
    """analyze.py must not resolve the study from settings and ignore STUDY_CONFIG.

    Setting STUDY_CONFIG for each stage subprocess from its own resolution,
    overwriting whatever the caller had exported, would make a run launched as

        STUDY_CONFIG=studies/<arm>/study.json python3 analyze.py run --model M

    code the SOURCE study, write into the source study's folder, skip the
    interview already coded there, and then re-run stages 2-4 over the whole
    corpus. Every banner would name the study it really used; two arms differ by
    one word in a path, and it would read as correct.

    Two rules apply: --study names a study folder and redirects every derived path
    INCLUDING the output folder (moving one without the other would put an
    arm's coding where stage 1's resume treats it as the source's), and an
    ambient STUDY_CONFIG that disagrees is refused rather than discarded.
    """
    import analyze as az

    s = {"study_folder": "src-study", "title": "x"}
    az._STUDY_OVERRIDE = None
    base_cfg, base_out = az.study_config(s), az.out_root(s, "some-model")
    chk("with no override, the study comes from the settings",
        base_cfg.parent.name == "src-study" and base_out.parent.name == "src-study")

    arm = HERE / "fixtures" / "_override_arm"
    (arm).mkdir(parents=True, exist_ok=True)
    (arm / "study.json").write_text("{}", encoding="utf-8")
    try:
        az.set_study_override(arm)
        chk("--study redirects the config", az.study_config(s).parent == arm)
        chk("... and the OUTPUT folder with it, so an arm never writes into "
            "the source study's coded folder",
            az.out_root(s, "some-model").parent.name == arm.name)
        chk("... and it is absolute, because every stage is a subprocess",
            az.study_config(s).is_absolute())
        az._STUDY_OVERRIDE = None
        az.set_study_override(arm / "study.json")
        chk("a study.json path is accepted as well as a folder",
            az.study_config(s).parent == arm)
    finally:
        az._STUDY_OVERRIDE = None
        (arm / "study.json").unlink(missing_ok=True)
        arm.rmdir()

    resolved = HERE / "studies" / "src-study" / "study.json"
    chk("an unset STUDY_CONFIG is nothing to refuse",
        az.ambient_study_check(None, resolved) == "")
    chk("the same study spelled differently is not a conflict",
        az.ambient_study_check("./studies/src-study/study.json", resolved) == "")
    msg = az.ambient_study_check(str(HERE / "studies" / "arm" / "study.json"), resolved)
    chk("a DIFFERENT study in the environment is refused, not discarded",
        bool(msg))
    chk("... and the refusal names both studies and the flag that fixes it",
        "src-study" in msg and "arm" in msg and "--study" in msg)


def test_wrapper_novice_path(chk):
    """What a researcher who does not program meets before anything is coded.

    Three things must not end in something only a programmer could read: a key
    that has to be exported again in every new terminal, a bare `analyze.py`
    that prints argparse help, and any unexpected failure, which prints a
    traceback. Each is plain language, and each is asserted here on
    invented files in a temporary folder — never the project's own.
    """
    import analyze as az
    import settings as stg
    print("\nanalyze.py — the path for someone who does not program")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # ---- api_keys.env ---------------------------------------------------
        kf = td / "api_keys.env"
        kf.write_text("﻿# a comment\n\nEMPTY_ONE=\nV4T_KEY_A=abc123\n"
                      "export V4T_KEY_B = \"quoted value\" \nnot a line\n"
                      "V4T_KEY_C='x'\nV4T_KEY_SET=from-file\n", encoding="utf-8")
        names = ("EMPTY_ONE", "V4T_KEY_A", "V4T_KEY_B", "V4T_KEY_C", "V4T_KEY_SET")
        saved = {n: os.environ.get(n) for n in names}
        try:
            for n in names:
                os.environ.pop(n, None)
            os.environ["V4T_KEY_SET"] = "from-environment"
            got = az.load_key_file(kf)
            chk.eq("api_keys.env: NAME=value, `export`, quotes and a BOM all read",
                   sorted(got["loaded"]), ["V4T_KEY_A", "V4T_KEY_B", "V4T_KEY_C"])
            chk.eq("... values unquoted and trimmed",
                   (os.environ.get("V4T_KEY_B"), os.environ.get("V4T_KEY_C")),
                   ("quoted value", "x"))
            chk("... an empty template line sets nothing",
                "EMPTY_ONE" not in os.environ)
            chk.eq("... a key already set in the terminal wins over the file",
                   (os.environ["V4T_KEY_SET"], got["ignored_env"]),
                   ("from-environment", ["V4T_KEY_SET"]))
            chk.eq("... a malformed line is reported by NUMBER, never by content",
                   got["bad_lines"], [6])
            chk("a missing api_keys.env is nothing at all, not an error",
                az.load_key_file(td / "absent.env") ==
                {"loaded": [], "ignored_env": [], "bad_lines": []})
        finally:
            for n, v in saved.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v

        chk("a local server needs no key",
            az.key_env_of({"provider": "openai-compatible",
                           "base_url": "http://localhost:11434/v1"}) is None)
        chk("... a named variable is used as named",
            az.key_env_of({"provider": "openrouter", "api_key_env": "MY_KEY"}) == "MY_KEY")
        chk("... and a provider's default otherwise",
            az.key_env_of({"provider": "gemini"}) == "GEMINI_API_KEY")
        chk("every printed fix names the interpreter that is running",
            az.RUN.endswith(" analyze.py") and not az.RUN.startswith(" "))

        # ---- the settings file, as Notepad saves it ------------------------
        ex = json.loads((HERE / "research" / "study_settings.example.json")
                        .read_text(encoding="utf-8"))
        sf = td / "study_settings.json"
        sf.write_text("﻿" + json.dumps(ex), encoding="utf-8")
        try:
            stg.load(sf)
            bom_ok = True
        except stg.SettingsError as e:
            bom_ok = "BOM" not in str(e) and "not valid JSON" not in str(e)
        chk("a settings file saved with a byte-order mark is read, not called invalid",
            bom_ok)
        sf.write_text('{\n  "country": ["CZ"]\n  "title": "x"\n}\n', encoding="utf-8")
        try:
            stg.load(sf)
            msg = ""
        except stg.SettingsError as e:
            msg = str(e)
        chk("broken JSON names the line and shows it",
            "line 3" in msg and '"title": "x"' in msg, msg[:300])

        # ---- `next`: where am I? -------------------------------------------
        names = ("TRANSCRIPTS", "RESEARCH", "QUESTIONS", "SETTINGS", "WORK",
                 "PREPARED", "INTAKE_REPORT", "ANALYSIS", "STUDIES")
        saved = {n: getattr(az, n) for n in names}
        try:
            az.TRANSCRIPTS, az.RESEARCH = td / "transcripts", td / "research"
            az.QUESTIONS = az.RESEARCH / "questions.txt"
            az.SETTINGS = az.RESEARCH / "study_settings.json"
            az.WORK = td / "work"
            az.PREPARED, az.INTAKE_REPORT = az.WORK / "prepared", az.WORK / "intake.json"
            az.ANALYSIS, az.STUDIES = td / "analysis", td / "studies"
            steps = az.progress()
            chk("an empty project: next says `check`, and nothing is ticked",
                az.next_command(steps).endswith("analyze.py check")
                and not any(d for _, d, _, _ in steps), steps)
            az.RESEARCH.mkdir()
            az.QUESTIONS.write_text("What changed?\nWhy?\n", encoding="utf-8")
            az.TRANSCRIPTS.mkdir()
            (az.TRANSCRIPTS / "T01.txt").write_text("A: x\nB: y\n", encoding="utf-8")
            steps = az.progress()
            chk.eq("... questions and interviews are ticked as they arrive",
                   [d for _, d, _, _ in steps], [False, True, True])
            chk("... and a broken settings file is still where it stops",
                az.next_command(steps).endswith("analyze.py check"))
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = az.cmd_next(None)
            chk("`next` itself never fails on a half-built project", rc == 0)
        finally:
            for n, v in saved.items():
                setattr(az, n, v)


def test_benchmark_runner(chk):
    """verification/benchmark.py builds the run the READMEs describe.

    The runner itself spends money, so the commands are built and checked
    here without running one: the configuration, its order, the batch folder
    and the one thing that silently breaks a gap round — a --window different
    from the coding it fills.
    """
    import importlib.util
    print("\nverification/benchmark.py — the commands a benchmark run makes")
    spec = importlib.util.spec_from_file_location(
        "benchmark", HERE / "verification" / "benchmark.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    found = bm.corpora()
    chk("every benchmark corpus is discovered by its folder",
        {"bologna", "sa-sc", "ai-impactsk"} <= set(found), sorted(found))
    for name, c in found.items():
        chk(f"[{name}] its benchmark.json names a study config that exists",
            c.study.is_file(), str(c.study))
        chk(f"[{name}] ... and it has a README", (c.folder / "README.md").is_file())

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "studies" / "x").mkdir(parents=True)
        (td / "studies" / "x" / "study.json").write_text(
            json.dumps({"study": {"id": "x-study"}}), encoding="utf-8")
        c = bm.Corpus(td, {"study": "studies/x/study.json"})
        steps, root = bm.plan(c, ["m-one", "m-two.json"], replicates=2, window=8000,
                              gaps=True, batch="2026-01-01")
        kinds = [k for k, _, _ in steps]
        chk.eq("per model: code r1, gap r1, code r2, gap r2 — then ONE comparison",
               kinds, ["code", "gaps", "code", "gaps"] * 2 + ["compare"])
        chk.eq("the batch folder is analysis/<study id>/benchmark/<batch>",
               root.as_posix(), "analysis/x-study/benchmark/2026-01-01")
        gap = steps[1][2]
        chk("a gap round fills the coding made just before it",
            gap[gap.index("--fill-gaps-only") + 1] == steps[0][2][steps[0][2].index("--out") + 1])
        chk("... with the same --window, or stage 1 warns the calls do not match",
            gap[gap.index("--window") + 1] == "8000")
        cmp_ = steps[-1][2]
        arms = [a for a in cmp_ if "=" in a and not a.startswith("-")]
        chk.eq("every configuration is an arm, its replicates pooled",
               [a.split("=")[0] for a in arms],
               ["m-one-w8000", "m-one-w8000-gaps", "m-two-w8000", "m-two-w8000-gaps"])
        code1 = steps[0][2]
        chk("the coding step passes --no-gaps: its gap round is a step and folder of its own",
            "--no-gaps" in code1 and "--no-gaps" not in gap)
        wsteps, _ = bm.plan(c, ["m-one"], replicates=1, window=None, gaps=False,
                            batch="2026-01-01")
        chk("--whole is passed by name: stage 1's default is windows of 8000",
            "--whole" in wsteps[0][2] and "--window" not in wsteps[0][2])

        ssteps, _ = bm.plan(c, ["m-one"], replicates=1, window=8000, gaps=True,
                            batch="2026-01-01", subset=["A_01", "B_02"])
        chk("a declared subset limits every coding step to its interviews",
            all(s[2].count("--only") == 2 and "A_01" in s[2] and "B_02" in s[2]
                for s in ssteps if s[0] != "compare"))
        psteps, proot = bm.plan(c, ["m-one"], replicates=1, window=8000, gaps=True,
                                only="A_01", batch="2026-01-01", subset=["A_01", "B_02"])
        chk("... while a pilot codes its one interview, in its own folder",
            psteps[0][2].count("--only") == 1 and proot.name.endswith("-pilot-A_01"))

        # -- article batches: fingerprint, freeze, resume ----------------------
        old = {"pipeline": {"a.py": "1", "b.py": "2"}, "corpus": "x", "reference": "r"}
        new = {"pipeline": {"a.py": "1", "b.py": "3"}, "corpus": "y", "reference": "r"}
        chk.eq("a changed fingerprint names what changed, file by file",
               bm.fingerprint_changes(old, new), ["corpus", "pipeline: b.py"])
        chk.eq("... and an unchanged one names nothing", bm.fingerprint_changes(old, old), [])
        (td / "prepared").mkdir()
        (td / "prepared" / "A.txt").write_text("invented", encoding="utf-8")
        chk.eq("the corpus hash is corpus_sha.py's",
               bm.corpus_sha(td / "prepared"),
               subprocess.run([sys.executable, str(HERE / "verification" / "corpus_sha.py"),
                               str(td / "prepared")], capture_output=True,
                              text=True).stdout.strip())
        chk("the test suites are not part of an article fingerprint",
            not any(p.name.startswith("fixtures_test") for p in bm.pipeline_files())
            and any(p.name == "code_interviews.py" for p in bm.pipeline_files()))
        ns = argparse.Namespace(model=["m-one", "m-two"], batch="article-x", pilot_id=None,
                                subset_ids=["A_01", "B_02"],
                                whole=False, window=8000, no_gaps=False, replicates=2,
                                min_overlap=None, exact_reference=False,
                                compare_only=False, article=True, parallel=True,
                                allow_dirty=False)
        resume = bm.resume_command(c, ns, root)
        chk("the resume command keeps --article and --parallel, and the batch",
            "--article" in resume and "--parallel" in resume and "--batch article-x" in resume
            and "--subset A_01,B_02" in resume,
            resume)

        # -- a step that exits 0 can still have coded nothing -------------------
        (td / "prepared" / "B.txt").write_text("invented", encoding="utf-8")
        outd = td / "out_short"
        outd.mkdir()
        (outd / "A.jsonl").write_text("{}", encoding="utf-8")
        keep_root = bm.ROOT
        bm.ROOT = td
        try:
            got_all = bm.coded_count(["code_interviews.py", "--transcripts", "prepared",
                                      "--out", "out_short"])
            got_one = bm.coded_count(["code_interviews.py", "--transcripts", "prepared",
                                      "--only", "A", "--out", "out_short"])
        finally:
            bm.ROOT = keep_root
        chk.eq("a coding step is counted against the interviews it was asked for",
               (got_all, got_one), ((1, 2), (1, 1)))

        # -- models side by side: each model's steps in order --------------------
        ran = []
        class _Proc:
            """A finished stage-1 process: exit 1 for m-two's coding, else 0."""
            def __init__(self, cmd, **kw):
                ran.append(cmd[2:])
                self.rc = 1 if "m-two.json" in cmd and "--fill-gaps-only" not in cmd else 0

            def wait(self, timeout=None):
                return self.rc

            def poll(self):
                return self.rc

        keep_popen = bm.subprocess.Popen
        bm.subprocess.Popen = _Proc
        try:
            with tempfile.TemporaryDirectory() as out:
                with contextlib.redirect_stdout(io.StringIO()):
                    done = bm.run_parallel([s for s in steps if s[0] != "compare"],
                                           c.study, Path(out))
        finally:
            bm.subprocess.Popen = keep_popen

        # Ctrl-C: every running model process is stopped, none left spending.
        stopped = []

        class _Running:
            def __init__(self, cmd, **kw):
                self.alive = True

            def wait(self, timeout=None):
                while self.alive:
                    time.sleep(0.01)
                return -15

            def poll(self):
                return None if self.alive else -15

            def terminate(self):
                stopped.append(self)
                self.alive = False

            def kill(self):
                self.alive = False

        keep_join = bm.threading.Thread.join
        calls = {"n": 0}

        def _join(self, timeout=None):
            calls["n"] += 1
            if calls["n"] > 2:              # once both models are running
                raise KeyboardInterrupt
            time.sleep(0.05)

        bm.subprocess.Popen = _Running
        bm.threading.Thread.join = _join
        interrupted = False
        try:
            with tempfile.TemporaryDirectory() as out:
                with contextlib.redirect_stdout(io.StringIO()):
                    bm.run_parallel([s for s in steps if s[0] != "compare"],
                                    c.study, Path(out))
        except KeyboardInterrupt:
            interrupted = True
        finally:
            bm.subprocess.Popen = keep_popen
            bm.threading.Thread.join = keep_join
        chk("Ctrl-C stops every running model process and is passed on",
            interrupted and len(stopped) == 2, (interrupted, len(stopped)))
        one = [a for a in ran if "m-one" in a]
        chk.eq("a model's steps run in order: code, gap, code, gap",
               ["--fill-gaps-only" in a for a in one], [False, True, False, True])
        chk.eq("a model that fails stops at that step; the other carries on",
               (len(one), len([a for a in ran if "m-two.json" in a]),
                sorted(rc for _, rc, _ in done)), (4, 1, [0, 0, 0, 0, 1]))
        chk("... two folders each", all(len(a.split("=")[1].split(",")) == 2 for a in arms))
        chk("... and the baseline is the first model's plain configuration",
            cmp_[cmp_.index("--baseline") + 1] == "m-one-w8000")
        chk("the comparison is against the human coding, per interview as well",
            "--reference" in cmp_ and "--per-interview" in cmp_)

        steps, root = bm.plan(c, ["m"], replicates=1, window=None, gaps=False,
                              only="T01", batch="b")
        chk.eq("--whole --no-gaps --pilot: one coding, one comparison",
               [k for k, _, _ in steps], ["code", "compare"])
        chk("... no --window, and the pilot interview only",
            "--window" not in steps[0][2] and steps[0][2][steps[0][2].index("--only") + 1] == "T01")
        chk("... in a pilot batch of its own, never the full run's folder",
            root.name == "b-pilot-T01")
        steps, _ = bm.plan(c, ["m"], min_overlap=0.3, batch="b")
        chk("--min-overlap reaches the comparison",
            steps[-1][2][steps[-1][2].index("--min-overlap") + 1] == "0.3")
        out = lambda st, flag: Path(st[-1][2][st[-1][2].index(flag) + 1]).name
        chk("... and writes files of its own, beside the default reading's",
            (out(steps, "--arms-csv"), out(steps, "--per-interview"))
            == ("arms-overlap30.csv", "per_interview-overlap30.csv"))
        plain, _ = bm.plan(c, ["m"], batch="b")
        chk.eq("the default reading keeps the names it always had",
               (out(plain, "--arms-csv"), out(plain, "--per-interview"), bm.reading()),
               ("arms.csv", "per_interview.csv", ""))
        exact, _ = bm.plan(c, ["m"], batch="b", exact_reference=True)
        chk("--exact-reference reaches the comparison, under a name of its own",
            "--exact-reference" in exact[-1][2] and "--exact-reference" not in plain[-1][2]
            and out(exact, "--arms-csv") == "arms-exact.csv"
            and bm.reading(0.7, True) == "-exact-overlap70")
        chk("... and changes nothing about what is coded",
            [a for _, _, a in exact[:-1]] == [a for _, _, a in plain[:-1]])

        # --compare-only: no model, no key — and a batch that is not there is
        # named, not half-run.
        err, code = io.StringIO(), None
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                bm.main(["bologna", "--model", "no-such-model", "--batch",
                         "no-such-batch", "--compare-only"])
            except SystemExit as e:
                code = e.code
        # On a checkout without the corpus the stop is 'not ready', which is as good.
        chk("--compare-only on a batch that was never coded stops before running anything",
            code not in (0, None)
            and ("already coded" in err.getvalue() or "not ready" in err.getvalue())
            and "model_configs" not in err.getvalue(), err.getvalue()[-400:])
        with contextlib.redirect_stdout(io.StringIO()) as shown_:
            rc = bm.main(["bologna", "--model", "m", "--batch", "b", "--compare-only",
                          "--show"])
        chk("--compare-only --show prints the comparison and no coding step",
            rc == 0 and "compare.py" in shown_.getvalue()
            and "code_interviews.py" not in shown_.getvalue(), shown_.getvalue()[-300:])


def test_deduplication_switch(chk):
    """Three clauses telling the model when NOT to emit a finding.

    Measured against the Bologna human coding, which is grounded-theory with an
    emergent frame — so these are properties of how people were coded, not of
    this codebase:

      * 279 of 874 segments (32%; 48 of 96 in the densest interview) re-use a
        code already used in that interview, median 1,086 characters apart. The
        recurrence rule tells a model to drop exactly those.
      * 272 adjacent human spans overlap. Two are the same leaf code — the
        duplication the overlap rule exists to stop. The other 270 are one
        passage coded under two questions, which the same rule also forbids.
      * The human used 6 of 16 codes with 34 findings in one; gemini-3.1-pro
        used 10 of 10 with at most 5. Across 19 interviews the largest single
        category holds a mean 45% of that interview's coding.

    The switch defaults to the published wording, so every pinned prompt sha
    still holds; selfcheck asserts that separately. It is independent of
    sufficiency_hints, which is asserted here so the two can be run as a 2x2.
    """
    import json, difflib, prompt as pm, study as stm

    src = HERE / "studies" / "_scaffold" / "study.json"
    base = stm.load_study(src)
    chk("deduplication is ON unless a study turns it off",
        base.deduplication is True)
    on = pm.assemble(base)
    chk("... so the published recurrence and overlap wordings still reach the model",
        "emit the later one as its own finding only if it adds something new" in on
        and "do not let one record's quote overlap another's" in on)

    def variant(**prompt_keys):
        cfg = json.loads(src.read_text("utf-8"))
        cfg.setdefault("prompt", {}).update(prompt_keys)
        p = HERE / "fixtures" / "_dedup_switch.study.json"
        p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        try:
            return pm.assemble(stm.load_study(p))
        finally:
            p.unlink(missing_ok=True)

    off = variant(deduplication=False)
    chk("with it off, neither suppressing clause survives",
        "only if it adds something new" not in off
        and "do not let one record's quote overlap another's" not in off)
    chk("... recurrence is stated to be evidence rather than duplication",
        "emit both" in off and "returned to it" in off)
    chk("... one passage may be coded under two different sub-questions",
        "**different**" in off and "wholly inside the other" in off)
    chk("... and an uneven profile is named as the expected outcome",
        "never as a quota" in off and "lopsided" in off)
    chk("... while the literal-duplicate guard is kept, under the same code",
        "**same** sub-question code must never quote overlapping spans" in off)

    def changed(a, b):
        return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(),
                                                lineterm="", n=0)
                if l[:1] in "+-" and not l.startswith(("---", "+++"))]

    chk("the switch changes three lines and no others",
        len(changed(on, off)) == 6, f"{len(changed(on, off)) // 2} line(s) changed")

    # --- the two switches must be independent, or a 2x2 is not available ------
    hints_off = variant(sufficiency_hints=False)
    both_off = variant(sufficiency_hints=False, deduplication=False)
    chk("deduplication does not touch what sufficiency_hints owns",
        ("3 or more" in off) and ("at least one `finding`" in off))
    chk("sufficiency_hints does not touch what deduplication owns",
        "only if it adds something new" in hints_off
        and "do not let one record's quote overlap another's" in hints_off)
    chk("both off carries both alternatives at once",
        all(m in both_off for m in ("emit both", "lopsided", "wholly inside the other"))
        and "3 or more" not in both_off
        and "at least one `finding`" not in both_off)

    # The two switches share the Pass 4 paragraph — sufficiency_hints owns the
    # sentence in the middle of it, deduplication the one appended to the end —
    # so counting changed LINES understates neither and cannot express
    # independence. Compare which lines each switch touches instead.
    def touched(a, b):
        import difflib as _d
        al, bl = a.splitlines(), b.splitlines()
        return {i for tag, i1, i2, _j1, _j2 in _d.SequenceMatcher(None, al, bl).get_opcodes()
                if tag != "equal" for i in range(i1, i2)}

    chk("both off touches exactly the lines the two switches touch separately",
        touched(on, both_off) == touched(on, off) | touched(on, hints_off),
        f"{sorted(touched(on, both_off))} vs "
        f"{sorted(touched(on, off) | touched(on, hints_off))}")
    chk("and the two switches overlap on the Pass 4 paragraph only",
        len(touched(on, off) & touched(on, hints_off)) == 1)


def test_sufficiency_hints_and_scope(chk):
    """Two numbers in the prompt told the model when it had done enough.

    Measured on Bologna: all ten of gemini-3.1-pro's per-question means fell
    between 1.5 and 3.3 while the human coder's per-interview totals ranged over
    4.6x, and llama-3.3-70b returned exactly one finding per question, ten times
    out of ten. The prompt offered a floor ("at least one finding for that code")
    and a sufficiency threshold ("3 or more is full") — the latter for a record
    type the same paragraph forbids the model to emit.

    The switch defaults to the published wording, so every pinned prompt sha
    still holds; selfcheck asserts that separately. Neither wording names any
    study's subject matter.
    """
    import json, prompt as pm, study as stm

    base = stm.load_study(HERE / "studies" / "_scaffold" / "study.json")
    chk("sufficiency hints are ON unless a study turns them off",
        base.sufficiency_hints is True)
    on = pm.assemble(base)
    chk("... so the published prompt still states the coverage thresholds",
        "3 or more" in on and "at least one `finding`" in on)

    cfg = json.loads((HERE / "studies" / "_scaffold" / "study.json").read_text("utf-8"))
    cfg.setdefault("prompt", {})["sufficiency_hints"] = False
    variant = HERE / "fixtures" / "_hints_off.study.json"
    variant.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    try:
        off = pm.assemble(stm.load_study(variant))
    finally:
        variant.unlink(missing_ok=True)

    chk("with them off, no coverage threshold reaches the model",
        "3 or more" not in off and "none`, `1" not in off)
    chk("... and the completeness sweep names no quantity to stop at",
        "at least one `finding`" not in off and "not merely one" in off)
    chk("... while the sweep itself survives, so a skipped code is still caught",
        "completeness sweep" in off and "never came up" in off)
    chk("... and the model is still forbidden to emit coverage records",
        "Do not produce coverage records" in off)
    chk("... and still told to be exhaustive",
        "exhaustive over the transcript" in off)
    chk("flipping the switch really does change the prompt", on != off)

    # RUN SCOPE: `all` unless asked, so an unsplit run is byte-identical.
    line = lambda t: next(l for l in t.splitlines() if l.startswith("units:"))
    chk.eq("an unscoped prompt still says units: all", line(on), "units: all")
    units, noun = pm._split_units(base)
    names = [str(u) for u in units]
    chk.eq("one unit renders as that unit alone",
           line(pm.assemble(base, scope=names[0])), f"units: {names[0]}")
    if len(names) > 1:
        chk.eq("several units render as a list, which is ONE call",
               line(pm.assemble(base, scope=names[:2])),
               f"units: {names[0]}, {names[1]}")
    try:
        pm.assemble(base, scope="no-such-unit")
        chk("an unknown unit is refused rather than silently sent", False)
    except ValueError as e:
        chk("an unknown unit is refused rather than silently sent",
            "no-such-unit" in str(e) and noun is not None)


def test_degraded_results_document(chk):
    """A Results document whose grouping calls all failed must say so on its face.

    A failed call substitutes an EMPTY synthesis and the loop carries on, so a run
    where every call returned HTTP 402 still saved a .docx with real counts, real
    quotations and no analytical text — indistinguishable from a --dry-run
    document, announced with the same "Saved Results document ->", and listed by
    the wrapper under "What you have". The .docx is what gets mailed to a
    co-author, so the warning belongs in the file, not only in a terminal that
    has scrolled away.
    """
    import synthesize as sv
    every = sv.degraded_notice(list(sv.SUBQ), "HTTP 402: requires more credits")
    some = sv.degraded_notice(list(sv.SUBQ)[:2], "HTTP 402: requires more credits")

    chk("a wholly ungenerated document opens by saying it is incomplete",
        every.startswith("INCOMPLETE — READ BEFORE USING."), every[:80])
    chk("... and says that none of the analytical text was generated",
        "None of the analytical text" in every)
    chk("... while a partial failure names the sub-questions that are missing",
        "2 of" in some and "have no analytical text" in some, some[:120])
    chk("... and does not claim the whole document is ungenerated",
        "None of the analytical text" not in some)
    chk("both carry the provider's own reason, so it is actionable",
        "402" in every and "402" in some)
    chk("both distinguish an absent ANSWER from an absence of EVIDENCE",
        all("absent answer rather than an absence of evidence" in n
            for n in (every, some)))
    chk("... and say the counts and quotations are still real",
        all("were computed from the coding" in n for n in (every, some)))


def test_capped_reasoning_report(chk):
    """A host may report more reasoning tokens than output tokens.

    completion_tokens is meant to INCLUDE reasoning_tokens, so the wording
    "N of this round's M output tokens were reasoning" is safe by assumption.
    CoreWeave clamped completion_tokens to the 16,384 cap while still reporting
    the 17,538 reasoning tokens it really generated, and the pipeline printed
    "17,538 of this round's 16,384 output tokens" — a sentence its own numbers
    refute, in the one place the reader is relying on it to explain a failure.
    """
    from code_interviews import describe_capped_reasoning as d

    subset = d(9_000, 16_384, 16_384, "openrouter")
    chk("reasoning within the reported output is described as a share of it",
        len(subset) == 1 and "9,000 of this round's 16,384" in subset[0], subset)

    over = d(17_538, 16_384, 16_384, "openrouter")
    chk("... but reasoning ABOVE the reported output never claims to be a share",
        not any("17,538 of this round's 16,384" in l for l in over), over)
    chk("... it says the cap was reached inside the reasoning",
        any("still reasoning" in l for l in over), over)
    chk("... and that the reported output is the cap, so the cost is a floor",
        any("floor" in l and "16,384" in l for l in over), over)

    chk("reasoning reported with no output count still says what it knows",
        d(4_000, None, 16_384, "gemini") == ["4,000 reasoning tokens and no record written"],
        d(4_000, None, 16_384, "gemini"))
    chk("a round with no reasoning reported adds no reasoning line at all",
        d(None, 16_384, 16_384, "openrouter") == [] and d(0, 0, 16_384, "x") == [])

    # Measured twice on Bologna interview03: cap 16,384 -> 17,538 reasoning
    # tokens, cap 65,536 -> 68,777. Four times the budget, same outcome. Advice
    # that only says "raise max_tokens" invites paying more for the same failure.
    chk("... and reasoning that ran to the ceiling warns that a bigger cap may not help",
        any("without changing the outcome" in l for l in over), over)
    chk("... which a round that stopped below the cap does not say",
        not any("without changing the outcome" in l for l in subset), subset)

    # claude-opus-5: 16,384 reasoning of a 16,384 cap. Reaching the ceiling and
    # running past it are the same situation for the reader's next decision, so
    # both are warned about.
    exact = d(16_384, 16_384, 16_384, "openrouter")
    chk("reasoning that stops exactly AT the cap gets the same warning",
        any("without changing the outcome" in l for l in exact), exact)
    chk("... and is still described as a share of the output, which it is",
        any("16,384 of this round's 16,384" in l for l in exact), exact)

    # The inverse of the cap-too-high check, which already existed. This is the
    # more expensive direction: claude-opus-5 shipped asking for 16,384 of the
    # 128,000 its host allows and spent all of it reasoning, for $0.53.
    from code_interviews import headroom_note as h
    chk("a small output cap with room above it is flagged",
        h(16_384, 128_000) is not None, h(16_384, 128_000))
    chk("... naming the cap itself, not a percentage of the host's limit",
        "16,384" in h(16_384, 128_000) and "%" not in h(16_384, 128_000),
        h(16_384, 128_000))
    # The false positives the share-based version produced: a generous host cap
    # made an entirely adequate config look deficient, and went on saying so
    # after the config had been correctly raised.
    chk("... but an ample cap under a very generous host limit is NOT flagged",
        h(131_072, 943_718) is None, h(131_072, 943_718))
    chk("... nor is a cap that was just deliberately raised",
        h(65_536, 384_000) is None, h(65_536, 384_000))
    chk("... nor one already at the ceiling, where there is no remedy to offer",
        h(16_000, 16_000) is None and h(16_384, 16_384) is None)
    chk("... and an unknown or absent cap is never guessed at",
        h(16_384, None) is None and h(None, 128_000) is None)


def test_repair_breakdown(chk):
    """A locator the model wrote as '002' is not a correction of anything.

    apply_verification returned one integer, incremented once for a replaced
    quote and again for a rewritten locator, and the caller printed it as
    "N exact-transcript quote/locator correction(s)". A run whose model quoted
    all 25 passages verbatim AND put every one in the right turn reported 25
    corrections, because the canonical locator is 'turn 002' and the model had
    written '002'.
    """
    import types
    import validate as val
    V = lambda turn, verbatim: types.SimpleNamespace(turn=turn, verbatim=verbatim)
    recs = [(1, {"record_type": "finding", "finding_id": "A1",
                 "quote": "the blue kettle", "quote_loc": "002"}),
            (2, {"record_type": "finding", "finding_id": "A2",
                 "quote": "the blue kettle", "quote_loc": "turn 009"}),
            (3, {"record_type": "finding", "finding_id": "A3",
                 "quote": "the BLUE kettle.", "quote_loc": "turn 004"}),
            (4, {"record_type": "finding", "finding_id": "A4",
                 "quote": "the blue kettle", "quote_loc": "turn 005"})]
    # Positional, as check() returns them: entry i is the verdict on finding i.
    ver = [V(2, "the blue kettle"), V(3, "the blue kettle"),
           V(4, "the blue kettle"), V(5, "the blue kettle")]
    n = val.apply_verification(recs, ver)
    chk("a locator the model had right is counted as a formatting fix, not a correction",
        n == {"quote": 1, "loc": 1, "loc_format": 1}, n)
    chk("... the reformatted locator still ends up canonical",
        recs[0][1]["quote_loc"] == "turn 002", recs[0][1]["quote_loc"])
    chk("... a genuinely wrong turn is corrected",
        recs[1][1]["quote_loc"] == "turn 003", recs[1][1]["quote_loc"])
    chk("... a quote that did not match is replaced with the transcript's own text",
        recs[2][1]["quote"] == "the blue kettle", recs[2][1]["quote"])
    chk("... and a finding that was already right is left alone",
        recs[3][1] == {"record_type": "finding", "finding_id": "A4",
                       "quote": "the blue kettle", "quote_loc": "turn 005"})


def test_respondent_coverage(chk):
    """The shared measure of how much respondent speech a coding takes in.

    Stage 2 reports it for every study and stage 1's gap round is driven by it,
    so both must agree on what counts: respondent turns only, a union, and a
    quote that does not locate covering nothing rather than failing the count.
    """
    text = ("[001] Researcher: How do you keep your notes?\n"
            "[002] Anna: I keep everything in paper notebooks. The archive gave us "
            "scanners last year, but nobody uses them. We still copy by hand.\n"
            "[003] Researcher: Why?\n"
            "[004] Anna: Habit, mostly. And the scanners are slow.\n")
    turns = vc.parse_turns(text, "Anna")
    t2 = next(t for t in turns if t.number == 2)
    q1 = "I keep everything in paper notebooks."
    q2 = "nobody uses them"
    findings = [{"finding_id": "a", "quote": q1},
                {"finding_id": "b", "quote": q1},                 # same passage, twice
                {"finding_id": "c", "quote": q2},
                {"finding_id": "d", "quote": "How do you keep your notes?"},
                {"finding_id": "e", "quote": "an invented sentence nobody said"}]
    cov = vc.respondent_coverage(findings, turns)
    total = sum(len(t.text) for t in turns if t.role == "respondent")
    chk("coverage counts respondent speech only",
        cov["respondent_chars"] == total, (cov["respondent_chars"], total))
    chk("... as a union: one passage quoted twice is taken in once",
        cov["coded_chars"] == len(q1) + len(q2), cov["coded_chars"])
    chk("... an interviewer-turn quote covers nothing and is counted aside",
        cov["outside_respondent"] == 1, cov)
    chk("... and so does a quote that is not in the transcript",
        cov["unlocated"] == 1 and cov["located"] == 3, cov)
    chk("... density is coded over respondent characters",
        abs(cov["density"] - (len(q1) + len(q2)) / total) < 1e-9, cov["density"])
    chk("no respondent speech gives no density, not zero",
        vc.respondent_coverage([], vc.parse_turns("[001] Researcher: hello\n",
                                                  "Anna"))["density"] is None)

    gaps = vc.uncovered_stretches(turns, cov["spans"], min_chars=10)
    got = [t2.text[a:b] if n == 2 else next(t for t in turns if t.number == n).text[a:b]
           for n, a, b in gaps]
    chk("uncovered stretches are listed per respondent turn, never interviewer turns",
        {n for n, _, _ in gaps} == {2, 4}, gaps)
    chk("... trimmed of the punctuation and space a quote left behind",
        got[0] == "The archive gave us scanners last year, but", got)
    chk("... the untouched turn is one whole stretch",
        got[-1] == "Habit, mostly. And the scanners are slow", got)
    long_only = vc.uncovered_stretches(turns, cov["spans"], min_chars=25)
    chk("... and a stretch shorter than the minimum is left out",
        "We still copy by hand" in got and len(gaps) == 3
        and long_only == [g for g in gaps if g[2] - g[1] >= 25] and len(long_only) == 2,
        (gaps, long_only))
    whole = {t.number: [(0, len(t.text))] for t in turns}
    chk("a fully coded interview has no stretches left",
        vc.uncovered_stretches(turns, whole, 1) == [])
    chk("merge_spans joins touching and overlapping spans, drops empty ones",
        vc.merge_spans([(5, 9), (0, 3), (3, 4), (8, 12), (7, 7)]) == [(0, 4), (5, 12)])


def main():
    chk = Check()
    test_stage0(chk)
    test_labels(chk)
    test_input_filters(chk)
    test_draft_refusal(chk)
    test_front_matter_and_ids(chk)
    test_role_labels(chk)
    test_intake_hardening(chk)
    test_intake_cli(chk)
    test_verification(chk)
    test_derivations(chk)
    test_stage3_contract(chk)
    test_stage3_stage4_agreement(chk)
    test_axes_in_use(chk)
    test_scripts(chk)
    test_encoding(chk)
    test_locales(chk)
    test_stage_minus_one(chk)
    test_generated_prompt_fallbacks(chk)
    test_review_regressions(chk)
    test_stage_minus_one_cli(chk)
    test_providers(chk)
    test_shared_profile_resolver(chk)
    test_vertex_auth_and_context_guard(chk)
    test_manifest_provenance(chk)
    test_compare(chk)
    test_manifest_transcript_paths(chk)
    test_compare_labels(chk)
    test_span_coverage(chk)
    test_alpha(chk)
    test_unverified_diagnosis(chk)
    test_pilot_failures(chk)
    test_qda_import(chk)
    test_qdpx_import(chk)
    test_reference_locatability(chk)
    test_reference_diagnosis(chk)
    test_repair_breakdown(chk)
    test_capped_reasoning_report(chk)
    test_degraded_results_document(chk)
    test_sufficiency_hints_and_scope(chk)
    test_deduplication_switch(chk)
    test_wrapper_study_override(chk)
    test_wrapper_novice_path(chk)
    test_benchmark_runner(chk)
    test_scope_filter(chk)
    test_scope_filter_units(chk)
    test_respondent_coverage(chk)
    # Stage 1's windows, gap round and retries, stage 2's coverage meter, and
    # stage 2.5's scorecard and arms each keep their tests in a file of their own,
    # runnable alone. They run here as well, so this one command — and
    # selfcheck.py, which runs it under every shipped study — still covers all of
    # it. Imported here rather than at the top: each of them imports Check from
    # this file.
    import fixtures_test_stage1
    import fixtures_test_validate
    import fixtures_test_compare
    for suite in (fixtures_test_stage1, fixtures_test_validate, fixtures_test_compare):
        suite.run_all(chk)
    print()
    if chk.failed:
        print(f"{len(chk.failed)} check(s) FAILED:")
        for n in chk.failed:
            print(f"  - {n}")
        sys.exit(1)
    print("all fixture tests pass")


if __name__ == "__main__":
    main()
