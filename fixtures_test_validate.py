#!/usr/bin/env python3
"""
fixtures_test_validate.py — tests for stage 2's coverage-of-respondent-speech meter,
and for the repairs stage 2 makes to a finding's code and id.

Every transcript and coding here is invented in this file. Nothing reads the
fixtures corpus or any real interview, and no stage is run as a command: the
one test that goes through validate.main() calls it in-process, on
invented files in a temporary folder.

    python3 fixtures_test_validate.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

# Before the first import that loads a study at module scope, as fixtures_test.py.
os.environ.setdefault("STUDY_CONFIG",
                      str(Path(__file__).resolve().parent / "studies" / "example" / "study.json"))

import core as vc
import validate as val
from fixtures_test import Check, SCAFFOLD


# An invented interview. Turn 2 and turn 4 are the respondent's; the rest is the
# interviewer, whose words must never count as coded speech.
TEXT = ("# respondent: Anna\n"
        "[001] Researcher: How do you keep your notes?\n"
        "[002] Anna: I keep everything in paper notebooks. The archive gave us "
        "scanners last year, but nobody uses them. We still copy by hand.\n"
        "[003] Researcher: Why is that?\n"
        "[004] Anna: Habit, mostly. And the scanners are slow.\n")
Q1 = "I keep everything in paper notebooks."
Q2 = "nobody uses them"
Q3 = "And the scanners are slow."
QUESTION = "How do you keep your notes?"
FABRICATED = "an invented sentence nobody said"


def _turns(text=TEXT):
    return vc.parse_turns(text)


def _resp_chars(turns):
    return sum(len(t.text) for t in turns if t.role == "respondent")


def _row(iid, resp, dens):
    """A row as coverage_row builds it, for tests of the corpus arithmetic."""
    coded = None if dens is None else round(resp * dens)
    return {"interview_id": iid, "respondent_chars": resp,
            "coded_chars": coded or 0, "density": dens, "findings": 1,
            "located": 1, "outside_respondent": 0, "unlocated": 0}


def _rows_by_rank(perm):
    """Rows whose length ranks are 1..n and whose coverage ranks are `perm`."""
    return [_row(f"IV_{i + 1:02d}", 1000 * (i + 1), p / 10)
            for i, p in enumerate(perm)]


def _strings(obj, key=None):
    """Every (key, string) in a JSON value, however deep."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, key)
    elif isinstance(obj, str):
        yield key, obj


def test_coverage_row(chk):
    """One interview's figures come from respondent turns only, as a union."""
    print("stage 2 coverage — one interview")
    turns = _turns()
    total = _resp_chars(turns)
    findings = [{"finding_id": "a", "quote": Q1},
                {"finding_id": "b", "quote": Q1},          # same passage, second code
                {"finding_id": "c", "quote": Q2},
                {"finding_id": "d", "quote": QUESTION},    # interviewer's words
                {"finding_id": "e", "quote": FABRICATED}]  # not in the transcript
    row = val.coverage_row("IV_01", findings, turns)
    chk("respondent characters are the respondent turns' own text",
        row["respondent_chars"] == total, (row["respondent_chars"], total))
    chk("coded characters are a union: a passage quoted twice counts once",
        row["coded_chars"] == len(Q1) + len(Q2), row["coded_chars"])
    chk("density is coded over respondent characters",
        abs(row["density"] - (len(Q1) + len(Q2)) / total) < 1e-12, row["density"])
    chk("an interviewer-turn quote is counted aside and covers nothing",
        row["outside_respondent"] == 1, row)
    chk("... and so is a quote that is not in the transcript",
        row["unlocated"] == 1 and row["located"] == 3, row)
    chk("every finding is counted, whatever became of its quote",
        row["findings"] == 5, row["findings"])
    chk("the row carries the id and numbers only — no quote text",
        [k for k, v in row.items() if isinstance(v, str)] == ["interview_id"], row)

    overlap = [{"finding_id": "a", "quote": "paper notebooks. The archive"},
               {"finding_id": "b", "quote": "The archive gave us scanners"}]
    both = val.coverage_row("IV_01", overlap, turns)
    want = len("paper notebooks. The archive gave us scanners")
    chk("overlapping quotes are merged, not added",
        both["coded_chars"] == want, (both["coded_chars"], want))

    whole = [{"finding_id": str(t.number), "quote": t.text}
             for t in turns if t.role == "respondent"]
    full = val.coverage_row("IV_01", whole, turns)
    chk("quoting every respondent turn whole is full coverage",
        full["density"] == 1.0, full["density"])
    none = val.coverage_row("IV_01", [], turns)
    chk("no findings is zero coverage, not missing",
        none["density"] == 0.0 and none["coded_chars"] == 0, none)
    silent = val.coverage_row("IV_02", [{"finding_id": "x", "quote": "hello"}],
                              vc.parse_turns("# respondent: Anna\n"
                                             "[001] Researcher: hello\n"))
    chk("an interview with no respondent speech has no density, never zero",
        silent["density"] is None and silent["respondent_chars"] == 0, silent)


def test_spearman(chk):
    """Rank correlation in pure Python, ties at their average rank."""
    print("stage 2 coverage — Spearman")
    chk("ties share the average of the ranks they span",
        val._ranks([10, 20, 20, 30, 20]) == [1, 3, 3, 5, 3], val._ranks([10, 20, 20, 30, 20]))
    chk("... and a single value is rank 1",
        val._ranks([7]) == [1])
    up = val.spearman([1, 2, 3, 4, 5], [0.1, 0.5, 0.6, 0.9, 0.95])
    chk("perfectly monotone increasing data is +1",
        up is not None and abs(up - 1.0) < 1e-12, up)
    down = val.spearman([100, 200, 300, 400, 500, 600], [0.9, 0.8, 0.5, 0.4, 0.3, 0.1])
    chk("perfectly monotone decreasing data is -1",
        down is not None and abs(down + 1.0) < 1e-12, down)
    chk("only the order matters, not the spacing",
        val.spearman([1, 2, 3, 1000], [5, 6, 7, 8]) == val.spearman([1, 2, 3, 4], [5, 6, 7, 8]))
    tied = val.spearman([1, 2, 2, 3], [1, 2, 3, 4])
    # Pearson over ranks [1, 2.5, 2.5, 4] and [1, 2, 3, 4] is 4.5 / sqrt(22.5).
    # The 1 - 6*sum(d^2) shortcut would give 0.95: wrong once there are ties.
    chk("ties are correlated as average ranks, not by the no-ties shortcut",
        tied is not None and abs(tied - 4.5 / 22.5 ** 0.5) < 1e-12
        and abs(tied - 0.95) > 1e-3, tied)
    chk("a side on which every value ties has no correlation",
        val.spearman([1, 2, 3, 4, 5], [0.5] * 5) is None
        and val.spearman([300] * 5, [0.1, 0.2, 0.3, 0.4, 0.5]) is None)
    chk("fewer than two pairs, or unequal lengths, have none either",
        val.spearman([1], [1]) is None and val.spearman([], []) is None
        and val.spearman([1, 2, 3], [1, 2]) is None)
    scrambled = val.spearman(list(range(9)), [(i * 7) % 9 for i in range(9)])
    chk("a scrambled order lies strictly between -1 and 1",
        scrambled is not None and -1.0 < scrambled < 1.0, scrambled)


def test_coverage_summary(chk):
    """Pooled, mean, range, and a correlation only from five interviews up."""
    print("stage 2 coverage — corpus summary")
    rows = [_row("IV_01", 1000, 0.9), _row("IV_02", 3000, 0.3),
            _row("IV_03", 2000, 0.5), _row("IV_04", 0, None)]
    s = val.coverage_summary(rows)
    pooled = (900 + 900 + 1000) / (1000 + 3000 + 2000)
    chk("pooled coverage weighs interviews by length",
        abs(s["pooled"] - pooled) < 1e-12, s["pooled"])
    chk("the mean weighs every measured interview alike",
        abs(s["mean"] - (0.9 + 0.3 + 0.5) / 3) < 1e-12, s["mean"])
    chk("the range names its interviews",
        (s["min"], s["min_interview"], s["max"], s["max_interview"])
        == (0.3, "IV_02", 0.9, "IV_01"), s)
    chk("an interview with no respondent speech is counted but not measured",
        s["interviews"] == 4 and s["measured"] == 3, s)
    chk("below five measured interviews there is no rho, and n says why",
        s["spearman_rho"] is None and s["spearman_n"] == 3
        and s["length_gradient"] is False, s)

    four = val.coverage_summary(_rows_by_rank([4, 3, 2, 1]))
    chk("four perfectly falling interviews still give no rho",
        four["spearman_rho"] is None and not four["length_gradient"], four)
    five = val.coverage_summary(_rows_by_rank([5, 4, 3, 2, 1]))
    chk("five perfectly falling interviews give rho -1 and the gradient",
        five["spearman_rho"] is not None and abs(five["spearman_rho"] + 1) < 1e-12
        and five["length_gradient"] is True and five["spearman_n"] == 5, five)
    padded = val.coverage_summary(_rows_by_rank([4, 3, 2, 1]) + [_row("IV_99", 0, None)])
    chk("an unmeasured interview does not make up the five",
        padded["spearman_rho"] is None and padded["interviews"] == 5, padded)
    empty = val.coverage_summary([_row("IV_01", 0, None)])
    chk("nothing measured leaves every figure None rather than failing",
        all(empty[k] is None for k in ("pooled", "mean", "min", "max", "spearman_rho")),
        empty)


def test_gradient_warning(chk):
    """The warning is due at rho <= -0.5, and only then."""
    print("stage 2 coverage — the length-gradient warning")

    def warned(perm):
        rows = _rows_by_rank(perm)
        s = val.coverage_summary(rows)
        lines = val.coverage_lines(rows, s)
        return s, lines, [ln for ln in lines if ln.lstrip().startswith("!")]

    # Length ranks 1..5 against coverage ranks 3,4,5,1,2: sum d^2 = 30, rho -0.5.
    s, lines, bang = warned([3, 4, 5, 1, 2])
    chk("the threshold rank order really is rho -0.5",
        abs(s["spearman_rho"] + 0.5) < 1e-12, s["spearman_rho"])
    chk("rho exactly at the threshold warns",
        len(bang) == 1, lines)
    msg = bang[0] if bang else ""
    chk("... naming both stage-1 remedies",
        "code_interviews.py --window CHARS" in msg and "--fill-gaps" in msg, msg)
    chk("... and the human coder's level as the only fair target",
        "compare.py" in msg and "human coder" in msg, msg)
    # Coverage ranks 2,5,4,3,1: sum d^2 = 28, rho -0.4.
    s, lines, bang = warned([2, 5, 4, 3, 1])
    chk("rho just above the threshold (-0.4) does not warn",
        abs(s["spearman_rho"] + 0.4) < 1e-12 and not bang, (s["spearman_rho"], lines))
    s, lines, bang = warned([1, 2, 3, 4, 5])
    chk("coverage rising with length does not warn",
        not bang and "+1.00" in lines[-1], lines)
    s, lines, bang = warned([4, 3, 2, 1])
    chk("four falling interviews: no rho, no warning, and the line says why",
        not bang and "no rank correlation below 5" in lines[-1], lines)

    rows = _rows_by_rank([3, 1, 2, 5, 4])
    lines = val.coverage_lines(rows, val.coverage_summary(rows))
    chk("the table has a heading, a header row, one line per interview and a corpus line",
        lines[1] == "=== Coverage of respondent speech ===" and len(lines) == 3 + 5 + 1
        and lines[-1].startswith("corpus: "), lines)
    chk("... each interview's coverage printed as a percentage",
        lines[3].split()[0] == "IV_01" and lines[3].rstrip().endswith("30.0%"), lines[3])
    aside = [dict(r) for r in rows]
    aside[0]["unlocated"], aside[1]["outside_respondent"] = 2, 1
    lines = val.coverage_lines(aside, val.coverage_summary(aside), skipped=2)
    chk("quotes that cover nothing, and interviews left out, are said so",
        any("3 quote(s)" in ln for ln in lines)
        and any("2 interview(s) with no usable transcript" in ln for ln in lines), lines)
    none = [_row("IV_01", 0, None)]
    lines = val.coverage_lines(none, val.coverage_summary(none))
    chk("an interview with no respondent speech prints a dash, not a crash",
        "—" in lines[3] and "no respondent speech" in lines[3], lines)


def test_gradient_remedy(chk):
    """The warning's remedy is what the folder was not already made with."""
    print("stage 2 coverage — the remedy the gradient warning offers")
    rows = _rows_by_rank([3, 4, 5, 1, 2])
    s = val.coverage_summary(rows)

    def remedy(made_with):
        bang = [ln for ln in val.coverage_lines(rows, s, made_with=made_with)
                if ln.lstrip().startswith("!")]
        return bang[0] if bang else ""

    plain = remedy({"folder": "coded", "window_chars": None, "fill_gaps": False})
    chk("a folder made with neither: both remedies, as with no manifest at all",
        plain == remedy(None) and "--window CHARS" in plain and "--fill-gaps" in plain, plain)
    win = remedy({"folder": "coded_w", "window_chars": 8000, "fill_gaps": False})
    chk("a windowed folder is not told to window: it is given its own gap round",
        "--window CHARS" not in win and "~8,000 characters" in win
        and "--window 8000 --fill-gaps-only coded_w" in win and "smaller" in win, win)
    gaps = remedy({"folder": "coded_g", "window_chars": None, "fill_gaps": True})
    chk("a gap-filled folder is not told to fill gaps: it is told to window",
        "already had a gap round" in gaps and "--window CHARS --fill-gaps" in gaps
        and "--fill-gaps-only" not in gaps, gaps)
    both = remedy({"folder": "coded_wg", "window_chars": 8000, "fill_gaps": True})
    chk("windowed and gap-filled: only a smaller window is left",
        "smaller window" in both and "~8,000 characters" in both
        and "--fill-gaps" not in both and "--window CHARS" not in both, both)
    chk("... and every remedy keeps the human coder as the only fair target",
        all("human coder" in m for m in (plain, win, gaps, both)))

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        chk("no manifest: nothing is known of how the folder was made",
            val.stage1_settings(folder) is None)
        (folder / "_run_manifest.json").write_text("{not json", encoding="utf-8")
        chk("an unreadable manifest is the same as none", val.stage1_settings(folder) is None)
        (folder / "_run_manifest.json").write_text(json.dumps(
            {"window_chars": 8000, "fill_gaps": {"min_tokens": 60}}), encoding="utf-8")
        got = val.stage1_settings(folder)
        chk("the manifest's window and gap round are read",
            got == {"folder": str(folder), "window_chars": 8000, "fill_gaps": True}, got)
        (folder / "_run_manifest.json").write_text(json.dumps(
            {"window_chars": None, "fill_gaps": None}), encoding="utf-8")
        chk("... and their absence",
            val.stage1_settings(folder) == {"folder": str(folder), "window_chars": None,
                                            "fill_gaps": False})
        (folder / "_run_manifest.json").write_text(json.dumps(
            {"window_chars": 8000, "fill_gaps": {"min_tokens": 60}}), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            val.report_coverage(rows, folder, True)
        chk("report_coverage reads the folder's own manifest",
            "smaller window" in buf.getvalue() and "--window CHARS" not in buf.getvalue(),
            buf.getvalue())


def test_pick_codings(chk):
    """Which file stands for an interview: the repair, unless it is stale."""
    print("stage 2 repairs — which file later stages read")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)

        def put(name, age):
            f = d / name
            f.write_text("{}\n", encoding="utf-8")
            os.utime(f, (1_000_000 - age, 1_000_000 - age))
            return str(f)
        a_raw, a_rep = put("A.jsonl", 20), put("A.repaired.jsonl", 10)
        b_raw, b_rep = put("B.jsonl", 10), put("B.repaired.jsonl", 20)
        c_raw, c_rep = put("C.jsonl", 30), put("C.repaired.jsonl", 20)
        c_rep2 = put("C.repaired.repaired.jsonl", 10)
        d_raw = put("D.jsonl", 10)
        e_rep = put("E.repaired.jsonl", 10)
        f_raw, f_rep = put("F.jsonl", 10), put("F.repaired.jsonl", 10)
        every = vc.expand([str(d)], skip_repaired=False)
        files, notes = vc.pick_codings(every)
        chk.eq("one file per interview: the repair where it is fresh, the model's own "
               "where there is none or it is stale, the newest of two repairs",
               sorted(Path(f).name for f in files),
               ["A.repaired.jsonl", "B.jsonl", "C.repaired.repaired.jsonl", "D.jsonl",
                "E.repaired.jsonl", "F.repaired.jsonl"])
        chk("a repair written the same moment as its coding is fresh",
            f_rep in files and f_raw not in files, files)
        chk("the stale repair is named, with what to do about it",
            len(notes) == 1 and notes[0].startswith("B.repaired.jsonl is older than B.jsonl")
            and "validate.py" in notes[0], notes)
        chk.eq("a file named on its own is read as named",
               vc.pick_codings([a_raw]), ([a_raw], []))
        other = d / "other"
        other.mkdir()
        (other / "A.jsonl").write_text("{}\n", encoding="utf-8")
        both, _ = vc.pick_codings([a_raw, a_rep, str(other / "A.jsonl")])
        chk("one id in two folders is two codings",
            sorted(both) == sorted([a_rep, str(other / "A.jsonl")]), both)
        chk.eq("a named file that is not there is passed on, for the stage to report",
               vc.pick_codings([str(d / "Z.repaired.jsonl")])[0], [str(d / "Z.repaired.jsonl")])
        import compare as cmp
        chk.eq("stage 2.5 reads exactly the files stage 3 does",
               sorted(cmp.coded_files(d)), sorted(files))
        passed = []
        cmp.coded_files(d, passed)
        chk.eq("... and says the same about the stale one", passed, notes)


def test_stage3_reads_the_repair(chk):
    """A restored code and a fresh id reach the workbook through stage 3."""
    print("stage 2 repairs — stage 3 reads the repaired file")
    if SCAFFOLD:
        return
    import report as rep
    a = vc.SUBQ[0]
    ua = vc.GUIDE.section_of(a)
    with tempfile.TemporaryDirectory() as td:
        coded, tdir, out = Path(td) / "coded", Path(td) / "transcripts", Path(td) / "reports"
        coded.mkdir()
        tdir.mkdir()
        (tdir / "IV_01.txt").write_text(TEXT, encoding="utf-8")
        fs = [_finding("IV_01", f"IV_01-{a}-01", Q1, unit=ua, subq=a),
              _finding("IV_01", f"IV_01-{a}-01", Q2, unit=ua)]      # no subq, repeat id
        raw = coded / "IV_01.jsonl"
        raw.write_text("\n".join(json.dumps(f) for f in fs) + "\n", encoding="utf-8")
        _run_main([coded, "--transcripts", tdir], quiet_coverage=True)
        repaired = coded / "IV_01.repaired.jsonl"
        chk("(fixture) stage 2 wrote its repair", repaired.exists())

        before, after = rep.Interview(raw, tdir), rep.Interview(repaired, tdir)
        chk.eq("the model's file: one finding under its code, and both kept out of the "
               "evidence for sharing an id",
               (len(before.by_subq(a)), len(before.verified_by_subq(a))), (1, 0))
        chk.eq("the repair: both under the code, both evidence",
               (len(after.by_subq(a)), len(after.verified_by_subq(a))), (2, 2))
        chk.eq("... and the interview is still IV_01", after.id, "IV_01")

        def stage3(*argv):
            keep = sys.argv
            sys.argv = ["report.py", *map(str, argv)]
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                    rep.main()
            finally:
                sys.argv = keep
            man = json.loads((out / "_manifest.json").read_text(encoding="utf-8"))
            return man.get("coding_files"), buf.getvalue()

        files, log = stage3(coded, "--transcripts", tdir, "--out", out)
        chk.eq("given the folder, stage 3 reads the repair, and records that it did",
               files, {"IV_01": "IV_01.repaired.jsonl"})
        chk("... and says so", "1 of 1 interview(s) read from stage 2's repaired file" in log,
            log)
        files, _ = stage3(raw, "--transcripts", tdir, "--out", out)
        chk.eq("the model's file named on its own is read as named",
               files, {"IV_01": "IV_01.jsonl"})
        t = repaired.stat().st_mtime
        os.utime(raw, (t + 60, t + 60))
        files, log = stage3(coded, "--transcripts", tdir, "--out", out)
        chk.eq("coded again after stage 2: the stale repair is passed over",
               files, {"IV_01": "IV_01.jsonl"})
        chk("... with a note naming it", "IV_01.repaired.jsonl is older than IV_01.jsonl" in log,
            log)


def test_coverage_file(chk):
    """_coverage_density.json: numbers and ids, overwritten, and absent without
    transcripts."""
    print("stage 2 coverage — _coverage_density.json")
    turns = _turns()
    rows = [val.coverage_row("IV_01", [{"finding_id": "a", "quote": Q1},
                                       {"finding_id": "b", "quote": Q3},
                                       {"finding_id": "c", "quote": FABRICATED}], turns),
            val.coverage_row("IV_02", [{"finding_id": "a", "quote": Q2}], turns)]
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        target = folder / val.COVERAGE_FILE
        target.write_text('{"stale": true}\n', encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = val.report_coverage(rows, folder, True)
        chk("with transcripts the file is written into the folder",
            out == target and target.exists(), (out, target))
        raw = target.read_text(encoding="utf-8")
        data = json.loads(raw)
        chk("... overwriting what an earlier run left",
            "stale" not in data, list(data))
        chk("... with the per-interview rows, the corpus summary and a _what",
            [r["interview_id"] for r in data["interviews"]] == ["IV_01", "IV_02"]
            and data["corpus"]["interviews"] == 2 and data["_what"], list(data))
        chk("... the rho and its n are both there, rho null below five",
            "spearman_rho" in data["corpus"] and data["corpus"]["spearman_rho"] is None
            and data["corpus"]["spearman_n"] == 2, data["corpus"])
        allowed_keys = {"_what", "study", "study_sha", "interview_id",
                        "min_interview", "max_interview"}
        strays = [(k, v) for k, v in _strings(data) if k not in allowed_keys]
        chk("no field carries text: every string is an id, the study or the _what",
            not strays, strays)
        leaked = [q for q in (Q1, Q2, Q3, FABRICATED, "notebooks", "scanners")
                  if q in raw]
        chk("... and no quote or transcript word appears anywhere in the file",
            not leaked, leaked)
        chk("... densities are rounded, not float noise",
            all(r["density"] == round(r["density"], 4) for r in data["interviews"]),
            [r["density"] for r in data["interviews"]])
        chk("the table is printed and says where the file went",
            "=== Coverage of respondent speech ===" in buf.getvalue()
            and f"wrote {target}" in buf.getvalue(), buf.getvalue())

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = val.report_coverage(rows, folder, False)
        printed = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        chk("without transcripts nothing is written",
            out is None and not any(folder.iterdir()), list(folder.iterdir()))
        chk("... and one line says coverage needs --transcripts",
            len(printed) == 1 and "--transcripts" in printed[0], printed)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = val.report_coverage([], folder, True)
        chk("transcripts given but none usable: nothing written, and said so",
            out is None and not any(folder.iterdir())
            and "nothing written" in buf.getvalue(), buf.getvalue())


def test_unwritable_folder(chk):
    """A folder that refuses the file costs the file, not the run."""
    print("stage 2 coverage — a folder that cannot be written to")
    rows = [_row("IV_01", 1000, 0.5)]
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "published"
        folder.mkdir()
        os.chmod(folder, 0o555)
        try:
            if os.access(folder, os.W_OK):
                # Root, or a filesystem that ignores modes: nothing to test here.
                chk("(skipped: this folder stays writable after chmod 555)", True)
                return
            buf, raised = io.StringIO(), None
            with contextlib.redirect_stdout(buf):
                try:
                    out = val.report_coverage(rows, folder, True)
                except OSError as e:
                    raised, out = e, "raised"
            chk("an unwritable folder does not raise out of the report",
                raised is None, repr(raised))
            chk("... returns no path, and warns with '!'",
                out is None and "! could not write" in buf.getvalue(), buf.getvalue())
            chk("... after the table was printed in full",
                "=== Coverage of respondent speech ===" in buf.getvalue()
                and "corpus: " in buf.getvalue(), buf.getvalue())
        finally:
            os.chmod(folder, 0o755)


def test_coverage_folder(chk):
    """The file goes in the folder the validated codings are in."""
    print("stage 2 coverage — where the file goes")
    chk("a folder run writes into that folder",
        val.coverage_folder(["coded/IV_01.jsonl", "coded/IV_02.jsonl"]) == Path("coded"))
    chk("a single file writes beside itself",
        val.coverage_folder(["runs/a/IV_01.jsonl"]) == Path("runs/a"))
    chk("a bare file name writes into the current folder",
        val.coverage_folder(["IV_01.jsonl"]) == Path("."))
    chk("files from several folders go to their common folder",
        val.coverage_folder(["runs/a/IV_01.jsonl", "runs/b/IV_02.jsonl"]) == Path("runs"))
    chk("folders with nothing in common fall back to the current folder",
        val.coverage_folder(["a/IV_01.jsonl", "b/IV_02.jsonl"]) == Path("."))
    mixed = val.coverage_folder(["/abs/a/IV_01.jsonl", "rel/IV_02.jsonl"])
    chk("absolute mixed with relative falls back to the first file's folder",
        mixed == Path("/abs/a"), mixed)


def _run_main(argv, quiet_coverage=False):
    """validate.main() in-process on invented files: (exit code, stdout).

    `quiet_coverage` replaces the coverage section with a no-op, giving the
    stage's output without that section.
    """
    keep_argv, keep_report = sys.argv, val.report_coverage
    sys.argv = ["validate.py"] + [str(a) for a in argv]
    if quiet_coverage:
        val.report_coverage = lambda *a, **k: None
    buf, code = io.StringIO(), None
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                val.main()
            except SystemExit as e:
                code = e.code
    finally:
        sys.argv, val.report_coverage = keep_argv, keep_report
    return code, buf.getvalue()


def test_main_flow(chk):
    """Stage 2 end to end, in-process, on two invented interviews."""
    print("stage 2 coverage — through main()")
    with tempfile.TemporaryDirectory() as td:
        coded, tdir = Path(td) / "coded", Path(td) / "transcripts"
        coded.mkdir()
        tdir.mkdir()
        if SCAFFOLD:
            # --all-studies runs this under the template config, which stage 2
            # refuses by design. The refusal is the thing to assert there.
            code, _ = _run_main([coded, "--transcripts", tdir])
            chk("stage 2 under the template study is refused and writes nothing",
                code not in (None, 0) and not (coded / val.COVERAGE_FILE).exists(), code)
            return
        (tdir / "IV_01.txt").write_text(TEXT, encoding="utf-8")
        (tdir / "IV_02.txt").write_text(TEXT, encoding="utf-8")
        # Q1 in capitals, which verifies and which the repair rewrites to the
        # transcript's own text; a locator the repair corrects; and one quote
        # that is not in the transcript at all.
        recs = {"IV_01": [{"record_type": "finding", "interview_id": "IV_01",
                           "finding_id": "IV_01-x-01", "quote": Q1.upper(),
                           "quote_loc": "turn 004"},
                          {"record_type": "finding", "interview_id": "IV_01",
                           "finding_id": "IV_01-x-02", "quote": FABRICATED,
                           "quote_loc": "turn 002"}],
                "IV_02": [{"record_type": "finding", "interview_id": "IV_02",
                           "finding_id": "IV_02-x-01", "quote": Q3,
                           "quote_loc": "turn 004"}]}
        for iid, rs in recs.items():
            (coded / f"{iid}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rs) + "\n", encoding="utf-8")
        target = coded / val.COVERAGE_FILE

        code_plain, out_plain = _run_main([coded])
        chk("without --transcripts no coverage file is written",
            not target.exists(), sorted(p.name for p in coded.iterdir()))
        chk("... and the run says coverage needs --transcripts",
            "coverage of respondent speech: not measured" in out_plain
            and "--transcripts" in out_plain.strip().splitlines()[-1], out_plain[-300:])

        code_old, out_old = _run_main([coded, "--transcripts", tdir], quiet_coverage=True)
        chk("the stage without the new section writes no coverage file either",
            not target.exists())
        code_new, out_new = _run_main([coded, "--transcripts", tdir])
        chk("with --transcripts the file is written into the coded folder",
            target.exists() and not (tdir / val.COVERAGE_FILE).exists(),
            sorted(p.name for p in coded.iterdir()))
        chk("every line printed before is printed unchanged, ahead of the new section",
            out_new.startswith(out_old) and "=== Coverage of respondent speech ==="
            in out_new[len(out_old):], out_new[len(out_old) - 200:len(out_old) + 200])
        chk("the exit code is unchanged by the new section",
            code_new == code_old, (code_old, code_new))

        data = json.loads(target.read_text(encoding="utf-8"))
        turns = _turns()
        rows = {r["interview_id"]: r for r in data["interviews"]}
        chk("both interviews are measured",
            sorted(rows) == ["IV_01", "IV_02"], sorted(rows))
        chk("the coverage is of the verified findings, the fabricated one covering nothing",
            rows.get("IV_01", {}).get("coded_chars") == len(Q1)
            and rows.get("IV_01", {}).get("unlocated") == 1
            and rows.get("IV_02", {}).get("coded_chars") == len(Q3), rows)
        chk("... over the respondent characters of each transcript",
            all(r["respondent_chars"] == _resp_chars(turns) for r in rows.values()), rows)
        repaired = (coded / "IV_01.repaired.jsonl")
        rq = [json.loads(ln)["quote"] for ln in
              repaired.read_text(encoding="utf-8").splitlines()
              if '"finding"' in ln] if repaired.exists() else []
        chk("the repaired file holds the transcript's own text the figure was measured on",
            Q1 in rq, rq)

        (tdir / "IV_02.txt").unlink()
        code_skip, out_skip = _run_main([coded, "--transcripts", tdir])
        data = json.loads(target.read_text(encoding="utf-8"))
        chk("an interview without a transcript is left out of the table, and said so",
            [r["interview_id"] for r in data["interviews"]] == ["IV_01"]
            and "1 interview(s) with no usable transcript" in out_skip, out_skip[-400:])


def _finding(iid, fid, quote, loc="turn 002", **kw):
    """An invented finding; `subq`/`unit` only when given, so a test can leave one out."""
    return {"record_type": "finding", "interview_id": iid, "finding_id": fid, **kw,
            "quote": quote, "quote_loc": loc}


def test_subq_named_by_id(chk):
    """The code a finding's own id names — read from a whole id, never guessed."""
    print("stage 2 repairs — the code a finding_id names")
    a, b = vc.SUBQ[0], vc.SUBQ[1]
    chk.eq("the code in <interview_id>-<subq>-NN is read back",
           vc.subq_named_by_id(f"IV_01-{a}-03", "IV_01"), a)
    chk.eq("... when the interview id carries hyphens of its own",
           vc.subq_named_by_id(f"IT-XX-7-{b}-12", "IT-XX-7"), b)
    chk("an id naming no code on the list gives nothing",
        vc.subq_named_by_id("IV_01-not_a_code-01", "IV_01") is None)
    chk("... nor does an id without its number, or one that is not text",
        vc.subq_named_by_id(f"IV_01-{a}", "IV_01") is None
        and vc.subq_named_by_id(None, "IV_01") is None
        and vc.subq_named_by_id(7, "IV_01") is None)
    chk("an id under another interview's name, or no interview named, gives nothing",
        vc.subq_named_by_id(f"XX_9-{a}-01", "IV_01") is None
        and vc.subq_named_by_id(f"IV_01-{a}-01", "") is None)
    flat = ["01", "02", "03"]
    chk("on a flat numeric guide, an id missing its code does not read the "
        "interview's own number as one",
        vc.subq_named_by_id("IT-03-02", "IT-03", codes=flat) is None)
    chk.eq("... while a whole id there is read", vc.subq_named_by_id("IT-03-02-01", "IT-03",
                                                                     codes=flat), "02")
    chk.eq("a code that itself holds a hyphen is read whole",
           vc.subq_named_by_id("IV-A-1-01", "IV", codes=["1", "A-1"]), "A-1")


def test_restore_subq(chk):
    """A left-out subq comes back only where the id and the unit agree."""
    print("stage 2 repairs — a subq the model left out")
    a, b = vc.SUBQ[0], vc.SUBQ[1]
    ua, ub = vc.GUIDE.section_of(a), vc.GUIDE.section_of(b)
    ok = _finding("IV_01", f"IV_01-{a}-01", Q1, unit=ua)
    ok_keys = list(ok)
    other_unit = next((u for u in vc.GUIDE.sections if u != ua), None)
    records = list(enumerate([
        ok,
        _finding("IV_01", f"IV_01-{b}-01", Q2, unit=ub, subq=""),            # said empty
        _finding("IV_01", "IV_01-x-01", Q3, unit=ua),                         # no code in id
        _finding("IV_01", f"IV_01-{a}-02", Q3),                               # no unit
        _finding("IV_01", f"XX_9-{a}-03", Q3, unit=ua),                       # another's name
        _finding("IV_01", f"IV_01-{b}-02", Q2, subq=b, unit=ub),              # already fine
    ] + ([_finding("IV_01", f"IV_01-{a}-04", Q1, unit=other_unit)]            # unit disagrees
         if other_unit is not None else []), start=1))
    before = [dict(r) for _, r in records]
    got = val.restore_subq(records, "IV_01")
    chk.eq("only the finding whose id names a code its unit agrees with is restored, "
           "reported by its line", got, [(1, a)])
    chk.eq("... and the key goes back where the schema has it, right after unit",
           list(ok), ok_keys[:ok_keys.index("unit") + 1] + ["subq"]
           + ok_keys[ok_keys.index("unit") + 1:])
    chk("an empty subq, an id naming no code, a missing unit, another interview's "
        "id and a disagreeing unit are all left exactly as written",
        [r for _, r in records][1:] == before[1:], [r for _, r in records][1:])


def test_number_duplicate_ids(chk):
    """The first holder keeps an id; each later one gets its own."""
    print("stage 2 repairs — a finding_id another finding already holds")
    a, b = vc.SUBQ[0], vc.SUBQ[1]
    fs = [_finding("IV_01", f"IV_01-{a}-01", Q1, subq=a),
          _finding("IV_01", f"IV_01-{a}-02", Q2, subq=a),
          _finding("IV_01", f"IV_01-{a}-01", Q3, subq=a),       # repeats the first
          _finding("IV_01", "", Q2, subq=b),                    # an empty id
          _finding("IV_01", f"IV_01-{b}-05", Q1, subq=b),
          _finding("IV_01", f"IV_01-{a}-02", Q3),               # repeats, and no subq
          _finding("IV_01", f"IV_01-{b}-05", Q3, subq=b)]       # repeats the fifth
    quotes = [f["quote"] for f in fs]
    got = val.number_duplicate_ids(list(enumerate(fs, 1)), "IV_01")
    chk.eq("each later holder is numbered one above the highest of its code, a finding "
           "with an empty id gets one, and each is reported by its line",
           got, [(3, f"IV_01-{a}-01", f"IV_01-{a}-03"), (4, "", f"IV_01-{b}-06"),
                 (7, f"IV_01-{b}-05", f"IV_01-{b}-07")])
    ids = [f["finding_id"] for f in fs]
    chk.eq("the first holder of every id keeps it",
           [ids[0], ids[1], ids[4]], [f"IV_01-{a}-01", f"IV_01-{a}-02", f"IV_01-{b}-05"])
    chk("a repeat with no subq has no id to be given, and keeps its own",
        ids[5] == f"IV_01-{a}-02")
    chk("nothing but finding_id changes", [f["quote"] for f in fs] == quotes)
    clean = [_finding("IV_01", f"IV_01-{a}-01", Q1, subq=a)]
    chk("a file with no repeat is left alone",
        val.number_duplicate_ids(list(enumerate(clean, 1)), "IV_01") == []
        and clean[0]["finding_id"] == f"IV_01-{a}-01")
    # An id stage 1 gave a finding that left subq out, which stage 2 could not
    # restore (its unit disagrees), holds -02 under no subq. The next free number
    # is the only safe one to give a repeat of -01.
    held = [_finding("IV_01", f"IV_01-{a}-01", Q1, subq=a),
            _finding("IV_01", f"IV_01-{a}-02", Q2),
            _finding("IV_01", f"IV_01-{a}-01", Q3, subq=a)]
    val.number_duplicate_ids(list(enumerate(held, 1)), "IV_01")
    got_ids = [f["finding_id"] for f in held]
    chk.eq("an id already in the file is stepped over, even one held under no subq",
           got_ids, [f"IV_01-{a}-01", f"IV_01-{a}-02", f"IV_01-{a}-03"])
    bare = {"record_type": "finding", "interview_id": "IV_01", "unit": "u", "subq": a,
            "quote": Q1}
    val.number_duplicate_ids([(1, bare)], "IV_01")
    chk.eq("a finding with no finding_id key is given one where the schema has it",
           list(bare), ["record_type", "interview_id", "finding_id", "unit", "subq", "quote"])


def test_verdicts_by_position(chk):
    """Two findings sharing an id each get their own verdict, and only their own text."""
    print("stage 2 repairs — verdicts by position, not by id")
    a = vc.SUBQ[0]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "IV_01.jsonl"
        # The fabricated quote first: keyed by id, the second finding's verdict —
        # verified, with the transcript's text — was read for BOTH, and the repair
        # wrote a real quotation into the finding that never cited it.
        fs = [_finding("IV_01", f"IV_01-{a}-01", FABRICATED, subq=a),
              _finding("IV_01", f"IV_01-{a}-01", Q1.upper(), subq=a)]
        path.write_text("\n".join(json.dumps(f) for f in fs) + "\n", encoding="utf-8")
        records, _, errors, _, _, verifications = val.check(path, _turns())
        chk.eq("one verdict per finding, in file order",
               [v.status for v in verifications], ["not_found", "verified"])
        chk("... each carrying its finding's own id",
            all(v.finding_id == f"IV_01-{a}-01" for v in verifications))
        chk("the fabricated quotation is reported by its line, since its id is shared",
            any(e.startswith(f"line 1 (IV_01-{a}-01): quote does not occur") for e in errors),
            errors)
        val.apply_verification(records, verifications)
        got = [r["quote"] for r in vc.findings_of(records)]
        chk.eq("the repair gives the transcript's text to the finding that cited it, and "
               "leaves the fabricated one as the model wrote it", got, [FABRICATED, Q1])
        chk("verdicts that do not line up with the findings are refused, not zipped short",
            _raises(lambda: val.apply_verification(records, verifications[:1])))


def test_unhashable_values(chk):
    """A list where one value belongs is that record's error, not the run's end."""
    print("stage 2 repairs — a list where one value belongs")
    a = vc.SUBQ[0]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "IV_01.jsonl"
        fs = [_finding("IV_01", [f"IV_01-{a}-01"], Q1, subq=a),
              _finding("IV_01", f"IV_01-{a}-02", Q2, subq=[a]),
              _finding(["IV_01"], f"IV_01-{a}-03", Q3, subq=a)]
        path.write_text("\n".join(json.dumps(f) for f in fs) + "\n", encoding="utf-8")
        try:
            _, _, errors, _, _, _ = val.check(path, _turns())
            crashed = None
        except TypeError as e:
            crashed, errors = e, []
        chk("check() reports them instead of raising", crashed is None, crashed)
        chk("... naming the finding_id that is not text and the subq that is no code",
            any("finding_id must be text" in e for e in errors)
            and any("is not a valid code" in e for e in errors), errors)


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def test_repairs_through_main(chk):
    """The restored code and the fresh ids reach the repaired file, and are said."""
    print("stage 2 repairs — through main()")
    a, b = vc.SUBQ[0], vc.SUBQ[1]
    with tempfile.TemporaryDirectory() as td:
        coded, tdir = Path(td) / "coded", Path(td) / "transcripts"
        coded.mkdir()
        tdir.mkdir()
        if SCAFFOLD:
            code, _ = _run_main([coded, "--transcripts", tdir])
            chk("stage 2 under the template study is refused", code not in (None, 0), code)
            return
        (tdir / "IV_01.txt").write_text(TEXT, encoding="utf-8")
        ua = vc.GUIDE.section_of(a)
        fs = [_finding("IV_01", f"IV_01-{a}-01", Q1, unit=ua, subq=a),
              _finding("IV_01", f"IV_01-{a}-01", Q2, unit=ua),          # no subq, repeat id
              _finding("IV_01", f"IV_01-{b}-01", FABRICATED, unit=vc.GUIDE.section_of(b),
                       subq=b, loc="turn 004")]
        # Ends in '}' so it stays a line of its own (vc.unwrap would rejoin a record
        # left open with the next one), and still will not parse.
        broken = '{"record_type": "finding", "quote": cut off}'
        original = "\n".join([json.dumps(fs[0]), json.dumps(fs[1]), broken,
                              json.dumps(fs[2])]) + "\n"
        (coded / "IV_01.jsonl").write_text(original, encoding="utf-8")
        code, out = _run_main([coded, "--transcripts", tdir])
        repaired = coded / "IV_01.repaired.jsonl"
        text = repaired.read_text(encoding="utf-8") if repaired.exists() else ""
        recs = [json.loads(l) for l in text.splitlines() if l != broken]
        got = [r for r in recs if r.get("record_type") == "finding"]
        chk.eq("the left-out subq is restored in the repaired file",
               [r.get("subq") for r in got], [a, a, b])
        chk.eq("... and the repeated id is given one of its own",
               [r.get("finding_id") for r in got],
               [f"IV_01-{a}-01", f"IV_01-{a}-02", f"IV_01-{b}-01"])
        chk.eq("every finding keeps its own quotation",
               [r.get("quote") for r in got], [Q1, Q2, FABRICATED])
        chk("a line that would not parse is kept in its place, for later stages to report",
            text.splitlines()[2:3] == [broken], text.splitlines()[:4])
        cov = {r.get("subq"): r.get("n_findings") for r in recs
               if r.get("record_type") == "coverage"}
        chk("the generated coverage records count the restored finding under its code",
            cov.get(a) == 2 and cov.get(b) == 1, cov)
        chk("both repairs are printed, by line",
            "restored the subq that 1 finding(s) left out" in out
            and f"line 2 -> {a}" in out
            and f"line 2 IV_01-{a}-01 -> IV_01-{a}-02" in out, out[-900:])
        chk("the errors they settle are still reported, as what the model wrote",
            any("missing field(s)" in ln and "'subq'" in ln for ln in out.splitlines())
            and "duplicate finding_id(s)" in out and code not in (None, 0),
            (code, out[-900:]))
        chk("the model's own file is left exactly as it was",
            (coded / "IV_01.jsonl").read_text(encoding="utf-8") == original)
        chk("no id-format warning is raised against a subq that is not there",
            "does not follow" not in out, out[-900:])

        # The model wrote coverage records of its own, counting as it coded.
        own = [{"record_type": "coverage", "interview_id": "IV_01", "subq": sq,
                "coverage": vc.cov_for(n), "n_findings": n}
               for sq in vc.SUBQ for n in [1 if sq in (a, b) else 0]]
        (coded / "IV_01.jsonl").write_text(
            "\n".join(json.dumps(r) for r in fs + own) + "\n", encoding="utf-8")
        code, out = _run_main([coded, "--transcripts", tdir])
        recs = [json.loads(l) for l in
                repaired.read_text(encoding="utf-8").splitlines()]
        cov = [r for r in recs if r.get("record_type") == "coverage"]
        chk("coverage records the model wrote are rebuilt once a code is restored, "
            "one set, counting the restored finding",
            len(cov) == len(vc.SUBQ)
            and {r["subq"]: r["n_findings"] for r in cov}.get(a) == 2, cov)
        chk("... and the run says it replaced them", "replacing the model's" in out, out[-600:])

        # A repaired file named on the command line is still its interview's coding.
        code, out = _run_main([repaired, "--transcripts", tdir])
        chk("validating a repaired file by name finds its transcript and keeps its id",
            "no transcript found" not in out and "IV_01.repaired'" not in out, out[-600:])
        (coded / "IV_01.repaired.repaired.jsonl").unlink(missing_ok=True)


def test_left_incomplete(chk):
    """An interview coded only in part is named by every stage after stage 1.

    Stage 1 parks a partial coding as <id>.jsonl.incomplete, and every later
    stage globs *.jsonl: on the Bologna example interview03 vanished, and stage
    3 reported "18 of 18" for a corpus of 19.
    """
    print("left-out interviews — named by stages 2, 3, 4 and the wrapper")
    a = vc.SUBQ[0]
    ua = vc.GUIDE.section_of(a)
    with tempfile.TemporaryDirectory() as td:
        coded, tdir = Path(td) / "coded", Path(td) / "transcripts"
        coded.mkdir()
        tdir.mkdir()
        (tdir / "IV_01.txt").write_text(TEXT, encoding="utf-8")
        one = json.dumps(_finding("IV_01", f"IV_01-{a}-01", Q1, unit=ua, subq=a)) + "\n"
        (coded / "IV_01.jsonl").write_text(one, encoding="utf-8")
        (coded / "IV_03.jsonl.incomplete").write_text(one, encoding="utf-8")
        (coded / "IV_04.jsonl").write_text(one, encoding="utf-8")
        (coded / "IV_04.jsonl.incomplete").write_text(one, encoding="utf-8")
        (coded / "._IV_05.jsonl.incomplete").write_text("", encoding="utf-8")
        chk.eq("only the interview with no finished coding is named; a re-run's "
               "finished file wins, and a macOS sidecar is not an interview",
               vc.incomplete_codings([coded]), ["IV_03"])
        chk.eq("... the same from a file or a pattern in that folder",
               (vc.incomplete_codings([coded / "IV_01.jsonl"]),
                vc.incomplete_codings([str(coded / "*.jsonl")])), (["IV_03"], ["IV_03"]))
        chk.eq("... and nothing from a folder that does not exist",
               vc.incomplete_codings([Path(td) / "nowhere"]), [])
        msg = vc.incomplete_warning(["IV_03"], 2)
        chk("the warning names the interview, the count it leaves, and the way back",
            "IV_03" in msg and "over the 2 interview(s)" in msg and "--only" in msg, msg)

        import analyze as az
        chk.eq("the wrapper finds the same, without importing core",
               az.left_incomplete(coded), ["IV_03"])

        if SCAFFOLD:
            return
        (coded / "IV_04.jsonl").unlink()
        (coded / "IV_04.jsonl.incomplete").unlink()
        _, out = _run_main([coded, "--transcripts", tdir], quiet_coverage=True)
        chk("stage 2 ends by naming it", "IV_03" in out and "NOT in this result" in out,
            out[-600:])

        import report as rep
        from openpyxl import Workbook
        iv = rep.Interview(coded / "IV_01.jsonl", tdir)
        wb = Workbook()
        rep.sheet_run_integrity(wb, [iv], ["IV_03"])
        ws = wb["Run integrity"]
        first = [ws.cell(r, 1).value for r in range(1, 4)]
        chk("the workbook's Run integrity sheet says so on its first row",
            "INTERVIEWS LEFT OUT" in first and "IV_03" in str(ws.cell(2, 3).value),
            (first, ws.cell(2, 3).value))
        xlsx = Path(td) / "reports" / "summary_table.xlsx"
        xlsx.parent.mkdir()
        rep.write_manifest([iv], xlsx, ["IV_03"])
        man = json.loads((xlsx.parent / "_manifest.json").read_text(encoding="utf-8"))
        chk.eq("... and its manifest records it", man["left_incomplete"], ["IV_03"])

        import synthesize as syn
        from collections import Counter
        chk.eq("stage 4 reads it back from the manifest", syn.left_incomplete(xlsx), ["IV_03"])
        chk.eq("... and finds nothing beside a workbook with no manifest",
               syn.left_incomplete(Path(td) / "elsewhere" / "x.xlsx"), [])
        empty = {sq: {"groups": [], "overview": "", "divergence": "", "participants": [],
                      "silent": 1, "total": 1} for sq in vc.SUBQ}
        doc = syn.build_results_doc(["IV_01"], [], empty, Counter(), "model", xlsx,
                                    left_incomplete=["IV_03"])
        text = "\n".join(p.text for p in doc.paragraphs[:6])
        chk("the Results document says so on its first page",
            "IV_03" in text and "MISSING" in text, text[:400])
        doc = syn.build_results_doc(["IV_01"], [], empty, Counter(), "model", xlsx)
        chk("... and says nothing when nothing is missing",
            "MISSING" not in "\n".join(p.text for p in doc.paragraphs))


def test_run_feedback_fixes(chk):
    """Run feedback from the Bologna example: a gap-round record with no schema,
    a cascade of id warnings from one invented interview id, two noisy warnings,
    and stage 4's requests refused as too long."""
    print("run feedback — stage 2 repairs and warnings, stage 4 long requests")
    for fig, date in (("220", False), ("200 euro", False), ("1,200 books", False),
                      ("20 000", False), ("2000", True), ("in 2015", True),
                      ("12/03/2020", True), ("1920s", True)):
        chk.eq(f"figures {fig!r} {'is' if date else 'is not'} date-like",
               bool(val.DATE_LIKE.search(fig)), date)

    a = vc.SUBQ[0]
    ua = vc.GUIDE.section_of(a)
    prof = {"schema": vc.SCHEMA, "record_type": "profile", "interview_id": "IV_01",
            "country": "XX"}
    f1 = _finding("IV_01", f"IV_01-{a}-01", Q1, unit=ua, subq=a)
    f1.pop("schema", None)
    f1.pop("country", None)
    records = [(1, dict(prof)), (2, f1)]
    got = val.restore_constant_fields(records)
    chk.eq("a finding without schema or country gets the study's and the profile's",
           (got, records[1][1].get("schema"), records[1][1].get("country")),
           ({"schema": 1, "country": 1}, vc.SCHEMA, "XX"))
    order = [k for k in records[1][1] if k in vc.FIELDS["finding"]]
    chk.eq("... in schema order, so it is not then reported as out of order",
           order, [k for k in vc.FIELDS["finding"] if k in records[1][1]])
    f2 = dict(f1, country="YY")
    chk.eq("a value the model did write is left as it is",
           (val.restore_constant_fields([(1, dict(prof)), (2, f2)]), f2["country"]),
           ({}, "YY"))

    if not SCAFFOLD:
        with tempfile.TemporaryDirectory() as td:
            coded, tdir = Path(td) / "coded", Path(td) / "transcripts"
            coded.mkdir()
            tdir.mkdir()
            (tdir / "IV_01.txt").write_text(TEXT, encoding="utf-8")
            good = _finding("IV_01", f"IV_01-{a}-01", Q1, unit=ua, subq=a)
            stray = _finding("IV_01-x", f"IV_01-x-{a}-02", Q2, unit=ua, subq=a)
            bare = _finding("IV_01", f"IV_01-{a}-03", Q1, unit=ua, subq=a)
            bare.pop("schema", None)
            lines = [json.dumps(r) for r in (good, stray, bare)]
            (coded / "IV_01.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            _, out = _run_main([coded, "--transcripts", tdir], quiet_coverage=True)
            fmt = [ln for ln in out.splitlines() if "does not follow" in ln]
            chk("one invented interview id does not turn every finding id into a "
                "warning: only the stray record's is flagged",
                len(fmt) <= 1 and f"IV_01-{a}-01'" not in "".join(fmt), fmt)
            chk("the missing schema is restored, and the repair is said",
                "restored the schema field on 3 record(s)" in out, out[-900:])
            repaired = [json.loads(l) for l in (coded / "IV_01.repaired.jsonl")
                        .read_text(encoding="utf-8").splitlines() if l.strip()]
            chk("... in the repaired file stage 3 reads",
                all(r.get("schema") == vc.SCHEMA for r in repaired
                    if r.get("record_type") == "finding"), repaired)
            chk("no warning that coverage records are missing: the prompt asks for none",
                "no coverage records" not in out, out[-900:])

    import synthesize as syn
    import providers as pv

    class _Prov:
        name, model, base_url = "openrouter", "stub", "stub://"
        def __init__(self, script):
            self.script, self.seen = list(script), []
        def generate(self, req, on_retry=None):
            self.seen.append(req)
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return pv.GenResponse(item, "stop", "stop", pv.Usage(1, 1), {}, "none")

    parts = [{"id": f"IV_{i:02d}", "findings": [f"finding {j} " * 30 for j in range(12)],
              "quotes": [{"en": f"quote {i}-{j} " * 60, "orig": "", "loc": ""}
                         for j in range(6)]} for i in range(1, 6)]
    ok = json.dumps({"overview": "o", "divergence": "", "groups": [
        {"label": "g", "interviews": ["IV_01"], "exemplar_interview": "IV_01",
         "exemplar_quote": "quote 1-0"}]})
    too_long = pv.ProviderError('HTTP 400: {"message":"The input is longer than the '
                                'model\'s context length"}')
    prov = _Prov([too_long, ok])
    with contextlib.redirect_stdout(io.StringIO()) as out:
        s = syn.generate_synthesis(prov, a, parts, 0, None, 16384)
    sent = [len(r.messages[-1].content) for r in prov.seen]
    chk("a request refused as too long is sent again, shorter, and its answer used",
        len(prov.seen) == 2 and sent[1] < sent[0] / 2 and s.groups, sent)
    chk("... the log says what was cut", "Sending it again with at most" in out.getvalue(),
        out.getvalue())
    chk.eq("... and the output cap from the model config is sent on both",
           [r.max_output_tokens for r in prov.seen], [16384, 16384])
    prov = _Prov([too_long, too_long, too_long])
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            syn.generate_synthesis(prov, a, parts, 0)
            raised = False
        except RuntimeError:
            raised = True
    chk("it gives up after the last step, as an ordinary failure", raised and
        len(prov.seen) == len(syn.COMPACTION), len(prov.seen))
    prov = _Prov([pv.ProviderError("HTTP 500: upstream")])
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            syn.generate_synthesis(prov, a, parts, 0)
            raised = False
        except RuntimeError:
            raised = True
    chk("any other error is not retried here", raised and len(prov.seen) == 1)
    chk("a cut quote is still the start of the respondent's own quote",
        syn.synthesis_request(a, parts, 0, syn.COMPACTION[-1]).count("quote 1-0 quote 1-0") >= 1)


def run_all(chk):
    """Every test in this file, in order. fixtures_test.py calls this too, so
    `python3 fixtures_test.py` still covers the whole pipeline in one command."""
    test_coverage_row(chk)
    test_spearman(chk)
    test_coverage_summary(chk)
    test_gradient_warning(chk)
    test_gradient_remedy(chk)
    test_coverage_file(chk)
    test_unwritable_folder(chk)
    test_coverage_folder(chk)
    test_main_flow(chk)
    test_subq_named_by_id(chk)
    test_restore_subq(chk)
    test_number_duplicate_ids(chk)
    test_verdicts_by_position(chk)
    test_unhashable_values(chk)
    test_repairs_through_main(chk)
    test_pick_codings(chk)
    test_stage3_reads_the_repair(chk)
    test_left_incomplete(chk)
    test_run_feedback_fixes(chk)


def main():
    chk = Check()
    run_all(chk)
    print()
    if chk.failed:
        print(f"{len(chk.failed)} check(s) FAILED:")
        for n in chk.failed:
            print(f"  - {n}")
        sys.exit(1)
    print("all stage 2 coverage and repair tests pass")


if __name__ == "__main__":
    main()
