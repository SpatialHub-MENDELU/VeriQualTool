#!/usr/bin/env python3
"""
fixtures_test_stage1.py — tests for stage 1's --window, --retry-empty and the
gap round (--fill-gaps, --fill-gaps-only), and analyze.py's pass-through of them.

Everything here is invented: the transcripts are a few sentences about an
allotment committee, written for these tests, and every model is a scripted
stand-in that records what it was sent and answers from a list. Nothing is
read from transcripts/, work/ or any other folder holding interview material,
and no request leaves the process.

    python3 fixtures_test_stage1.py

Kept apart from fixtures_test.py so the two can be edited in parallel; the
functions follow its pattern and can be moved into it as they stand.
"""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("STUDY_CONFIG",
                      str(Path(__file__).resolve().parent / "studies" / "example" / "study.json"))

from fixtures_test import Check, SCAFFOLD   # importing it does not run its tests

import core as vc
import prompt as prompt_mod
import providers as pv
import code_interviews as r1

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------- invented text

SENT = ("The allotment committee meets every second Tuesday and mostly argues "
        "about who gets the water butt first. ")


def _said(n_chars: int) -> str:
    """Invented respondent speech of about n_chars characters."""
    return (SENT * (n_chars // len(SENT) + 1))[:n_chars].rstrip()


HEADER = "# Invented interview for tests. No real person.\n# respondent: Bea\n\n"

# Ada and Bea are in neither built-in label list, so without the header both
# would be read as respondents. Only the header makes Ada the interviewer —
# which is what makes "the header goes into every window" testable.
T_LONG = (HEADER
          + "[001] Ada: Thank you for joining. Could you describe your work?\n"
          + f"[002] Bea: {_said(900)}\n"
          + "and this line continues turn two without a marker.\n"
          + "[003] Ada: And how has that changed over the years?\n"
          + f"[004] Bea: {_said(900)}\n"
          + "[005] Ada: What about the money?\n"
          + f"[006] Bea: {_said(2500)}\n"
          + "[007] Ada: Anything else?\n"
          + f"[008] Bea: {_said(400)}\n"
          + "[009] Ada: Thank you very much.\n"
          + "[010] Ada: Goodbye.\n")

# An interviewer turn longer than the window, and the answer it introduces.
T_BIG_QUESTION = (HEADER
                  + f"[001] Bea: {_said(700)}\n"
                  + f"[002] Ada: {_said(2600)}\n"
                  + "[003] Bea: Yes, broadly.\n"
                  + f"[004] Ada: {_said(300)}\n"
                  + f"[005] Bea: {_said(1200)}\n")

T_SHORT = (HEADER
           + "[001] Ada: How long have you been on the committee?\n"
           + f"[002] Bea: {_said(300)}\n"
           + "[003] Ada: Thanks.\n")


def _header_of(text: str) -> str:
    out = []
    for line in text.splitlines(keepends=True):
        if vc.TURN_RE.match(line.splitlines()[0]):
            break
        out.append(line)
    return "".join(out)


# ----------------------------------------------------------- scripted provider

class _Fake:
    """A provider answering from a script, recording every request.

    Each scripted item is a GenResponse, a callable(request) -> GenResponse, or
    an exception instance to raise. When the script runs out, `default` answers,
    and without one the test fails loudly rather than inventing a reply.
    """

    def __init__(self, script=(), default=None, name="openrouter", model="vendor/live"):
        self.name, self.model, self.base_url, self.api_key = name, model, "stub://", ""
        self.script, self.default, self.seen = list(script), default, []

    def capabilities(self):
        return pv.Capabilities("prompted", True, True, False, False, "seeded")

    def generate(self, req, on_retry=None):
        self.seen.append(req)
        item = self.script.pop(0) if self.script else self.default
        if item is None:
            raise AssertionError("the scripted provider was called more often than scripted")
        if isinstance(item, BaseException):
            raise item
        return item(req) if callable(item) else item


def _resp(text, finish="stop", shown=None, p=10, o=20, raw=None):
    return pv.GenResponse(text, finish, shown or finish, pv.Usage(p, o), raw or {}, "none")


def _rec(**kw):
    return json.dumps(kw, ensure_ascii=False)


def _sent_transcript(req) -> str:
    return req.messages[-1].content.split("--- TRANSCRIPT ---\n\n", 1)[1]


def _coding_reply(req, p=100, o=50):
    """What a well-behaved model would send for whatever excerpt it was given.

    A profile every time (so the merge has extras to drop), one finding per
    respondent turn quoting its opening words, numbered from 01 per sub-question
    as every call does, and one note.
    """
    iid = re.search(r"(?m)^interview_id: (\S+)", req.messages[-1].content).group(1)
    turns = vc.parse_turns(_sent_transcript(req))
    out = [_rec(record_type="profile", interview_id=iid)]
    seq = {}
    for i, t in enumerate(x for x in turns if x.role == "respondent"):
        subq = vc.SUBQ[i % 2]
        seq[subq] = seq.get(subq, 0) + 1
        out.append(_rec(record_type="finding", interview_id=iid,
                        finding_id=f"{iid}-{subq}-{seq[subq]:02d}", subq=subq,
                        quote=t.text[:60], quote_loc=f"turn {t.number:03d}"))
    out.append(_rec(record_type="note", interview_id=iid, subq="general",
                    note=f"note from turns {turns[0].number}-{turns[-1].number}"))
    return _resp("\n".join(out), p=p, o=o)


def _args(out=None, **kw):
    a = Namespace(prompt=None, max_tokens=8192, thinking_budget=0, max_continuations=6,
                  seed=None, top_p=1, temperature=0, out=out, dry_run=False,
                  retry_empty=0, window=None, scope=None)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


@contextlib.contextmanager
def _quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf


# ---------------------------------------------------------------------- tests

def _window_invariants(chk, tag, text, chars):
    """Every property split_windows promises, on one transcript at one size."""
    ws = r1.split_windows(text, chars)
    full = vc.parse_turns(text)
    head = _header_of(text)
    wturns = [vc.parse_turns(w) for w, _, _ in ws]
    chk(f"[{tag} @ {chars}] every window starts with the whole header",
        all(w.startswith(head) for w, _, _ in ws))
    chk(f"[{tag} @ {chars}] header + the windows' turns rebuild the transcript byte for "
        f"byte — verbatim, no overlap, nothing lost",
        head + "".join(w[len(head):] for w, _, _ in ws) == text)
    chk.eq(f"[{tag} @ {chars}] every turn appears exactly once, in order",
           [t.number for ts in wturns for t in ts], [t.number for t in full])
    chk.eq(f"[{tag} @ {chars}] each window reads the same roles as the whole transcript",
           [t.role for ts in wturns for t in ts], [t.role for t in full])
    chk.eq(f"[{tag} @ {chars}] each turn's text is carried verbatim, continuation lines included",
           [t.text for ts in wturns for t in ts], [t.text for t in full])
    chk.eq(f"[{tag} @ {chars}] the turn numbers returned are each window's first and last",
           [(a, b) for _, a, b in ws], [(ts[0].number, ts[-1].number) for ts in wturns])
    chk(f"[{tag} @ {chars}] no window but the last ends on an interviewer turn",
        all(ts[-1].role == "respondent" for ts in wturns[:-1]),
        [(ts[-1].number, ts[-1].role) for ts in wturns])
    chk(f"[{tag} @ {chars}] every window holds at least one respondent turn",
        all(any(t.role == "respondent" for t in ts) for ts in wturns))
    # About `chars`: a window runs past it only to carry a question into the
    # window of its answer, or to hold a turn that is itself longer than that.
    over = [i for i, (w, _, _) in enumerate(ws) if len(w) > chars
            and sum(t.role == "respondent" for t in wturns[i]) > 1
            and i != len(ws) - 1]
    chk(f"[{tag} @ {chars}] a window longer than the size holds a single respondent turn",
        not over, over)
    return ws


def test_split_windows(chk):
    for chars in (2000, 3000, 5000, 100_000):
        _window_invariants(chk, "long", T_LONG, chars)
    for chars in (2000, 2500, 4000):
        _window_invariants(chk, "big question", T_BIG_QUESTION, chars)

    ws = r1.split_windows(T_LONG, 2000)
    nums = [[t.number for t in vc.parse_turns(w)] for w, _, _ in ws]
    chk("a question at a window's edge moves to the next window, with its answer",
        [3, 4] == nums[1][:2] and nums[0][-1] == 2, nums)
    big = next(ts for ts in nums if 6 in ts)
    chk.eq("a respondent turn longer than the window is a window of its own, joined only "
           "by the question leading into it", big, [5, 6])
    chk("... and is not cut", _said(2500) in next(w for w, _, _ in ws if "[006]" in w))
    chk.eq("interviewer turns at the very end join the window before them rather than "
           "make a window with nothing to code", nums[-1][-3:], [8, 9, 10])

    wq = r1.split_windows(T_BIG_QUESTION, 2000)
    qn = [[t.number for t in vc.parse_turns(w)] for w, _, _ in wq]
    chk("an interviewer turn longer than the window keeps the answer it introduces",
        any(ts[:2] == [2, 3] for ts in qn), qn)

    for label, text in (("whole", T_LONG), ("CRLF", T_LONG.replace("\n", "\r\n")),
                        ("no final newline", T_LONG.rstrip("\n")),
                        ("no header", T_LONG[len(HEADER):])):
        one = r1.split_windows(text, len(text))
        chk(f"[{label}] a transcript that fits is ONE window equal to the input, byte for byte",
            len(one) == 1 and one[0][0] == text and one[0][1:] == (1, 10),
            [(len(w), a, b) for w, a, b in one])
        # T_LONG ends on two interviewer turns, and those rejoin the window before
        # them, so the size has to fall short of the respondent's last turn.
        tail = text[text.index("[009]"):] if "[009]" in text else ""
        chk(f"[{label}] ... and one character less than that splits it",
            len(r1.split_windows(text, len(text) - len(tail) - 1)) > 1)
        if text.startswith(HEADER[:10]):     # without the header Ada is no interviewer
            chk(f"[{label}] ... while an overflow of closing interviewer turns alone "
                f"does not", len(r1.split_windows(text, len(text) - 1)) == 1)
    _window_invariants(chk, "CRLF", T_LONG.replace("\n", "\r\n"), 2000)
    _window_invariants(chk, "no final newline", T_LONG.rstrip("\n"), 2000)

    prose = "An unnumbered note.\nNothing here carries a turn marker.\n"
    chk.eq("a text with no turn markers is one window, the text itself",
           r1.split_windows(prose, 2000), [(prose, None, None)])

    # The header decides the roles. A window without it would read Ada as a
    # respondent, and her questions would become quotable evidence.
    bare = [t.role for t in vc.parse_turns(T_LONG[len(HEADER):])]
    chk("(the fixture is meaningful: without the header the interviewer is misread)",
        "researcher" not in bare)


def test_window_prompt(chk):
    study = vc.STUDY
    chk.eq("the window scope line is empty by default", prompt_mod.window_scope_line(None), "")
    chk.eq("the window note is empty by default", prompt_mod.window_note(study, None), "")
    plain = prompt_mod.assemble(study, {"interview_id": "T_01", "country": "PL"})
    chk.eq("window=None assembles exactly the prompt assembled without it",
           prompt_mod.assemble(study, {"interview_id": "T_01", "country": "PL"}, window=None),
           plain)

    w2 = prompt_mod.Window("041", "078", "001", "120", 2, 3)
    w1 = prompt_mod.Window("001", "040", "001", "120", 1, 3)
    p2 = prompt_mod.assemble(study, {"interview_id": "T_01", "country": "PL"}, window=w2)
    p1 = prompt_mod.assemble(study, {"interview_id": "T_01", "country": "PL"}, window=w1)
    scope = p2[p2.index("## RUN SCOPE"):p2.index("## ROLE")]
    chk("a windowed prompt names its turns inside the RUN SCOPE block, under units:",
        "units: all\nturns: [041]-[078] of [001]-[120] (call 2 of 3)\n```" in scope, scope[:300])
    note = prompt_mod.window_note(study, w2)
    chk("the note closes the RUN SCOPE paragraph",
        f"never repeat records from another run.{note}\n" in p2)
    for what, needle in (("says which call of how many", "call 2 of 3"),
                         ("names the excerpt's turns as printed", "turns [041]-[078]"),
                         ("asks for every substantive respondent passage",
                          "Code every substantive respondent passage in those turns"),
                         ("confines the Pass 4 sweep to the excerpt",
                          "Pass 4 completeness sweep applies to this excerpt only"),
                         ("says another call covers the rest", "another call covers the rest"),
                         ("withholds the profile from a later excerpt",
                          "emits no `profile` record")):
        chk(f"the window note {what}", needle in note, note)
    chk("the first excerpt is told to emit the profile",
        "this one does, so emit it as usual" in prompt_mod.window_note(study, w1))
    chk("a windowed prompt differs from the plain one ONLY by the two insertions",
        p2.replace(prompt_mod.window_scope_line(w2), "", 1).replace(note, "", 1) == plain
        and p1.replace(prompt_mod.window_scope_line(w1), "", 1)
              .replace(prompt_mod.window_note(study, w1), "", 1) == plain)
    chk("no placeholder survives a windowed assembly", "$" not in p2)
    chk("the note names no study's subject matter or quantity beyond the window's own",
        not re.search(r"(?i)bologna|cycl|%", note), note)

    wide = "# respondent: Bea\n[0001] Ada: q?\n[0002] Bea: a.\n[0003] Ada: q?\n[0004] Bea: a."
    fr = r1.frame_windows(wide, [(wide, 1, 2), (wide, 3, 4)])
    chk.eq("turn numbers are shown the way the transcript prints them",
           (fr[1].first, fr[1].last, fr[1].interview_first, fr[1].interview_last),
           ("0003", "0004", "0001", "0004"))


def test_prompt_shas_unchanged(chk):
    """Every pinned study assembles to its pinned prompt.

    One process per study, with STUDY_CONFIG naming it, because core
    loads its study once at import.
    """
    pins = json.loads((HERE / "prompt_shas.json").read_text(encoding="utf-8"))["shas"]
    code = ("import hashlib, prompt, core as vc; "
            "print(hashlib.sha256(prompt.assemble(vc.STUDY).encode('utf-8')).hexdigest())")
    for sid, want in pins.items():
        import study as _st
        cfg = _st.find_study(sid)
        if cfg is None:
            chk(f"[{sid}] study config present to check (skipped: not in this checkout)",
                sid != "example")
            continue
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=HERE, env={**os.environ, "STUDY_CONFIG": str(cfg)})
        got = (r.stdout.strip().splitlines() or [""])[-1]
        chk(f"[{sid}] the assembled prompt matches its pin",
            got.startswith(want), f"got {got}\nwant {want}\n{r.stderr[-400:]}")


def test_merge_windows(chk):
    iid = "T_01"
    a, b = vc.SUBQ[0], vc.SUBQ[1]
    quote = 'She said \\"no\\" twice — caf\\u00e9, naïve, a back\\\\slash'
    f = lambda sq, n, q="plain": ('{"record_type": "finding", "interview_id": "T_01", '
                                  f'"finding_id": "T_01-{sq}-{n:02d}", "subq": "{sq}", '
                                  f'"quote": "{q}"}}')
    w1 = [_rec(record_type="profile", interview_id=iid), f(a, 1, quote), f(a, 2),
          f(b, 1), _rec(record_type="note", subq="general", note="w1")]
    w2 = [_rec(record_type="profile", interview_id=iid), f(a, 1), f(b, 1),
          _rec(record_type="note", subq=a, note="w2"), '{"record_type": "finding", "sub']
    w3 = [f(b, 1), _rec(record_type="finding", finding_id="T_01-x-01", quote="no subq")]
    lines, dropped, renumbered = r1.merge_windows([w1, w2, w3], iid)
    recs = [json.loads(l) if l.startswith("{") and l.endswith("}") else None for l in lines]
    kinds = [r.get("record_type") if r else "unparsed" for r in recs]
    chk.eq("merged as profile, findings, notes, each in window order",
           kinds, ["profile"] + ["finding"] * 7 + ["note", "note", "unparsed"])
    chk.eq("only the first window's profile is kept, and the extra is counted", dropped, 1)
    ids = [r["finding_id"] for r in recs if r and r.get("record_type") == "finding"]
    chk.eq("finding ids are renumbered per sub-question in merged order",
           ids, [f"T_01-{a}-01", f"T_01-{a}-02", f"T_01-{b}-01", f"T_01-{a}-03",
                 f"T_01-{b}-02", f"T_01-{b}-03", "T_01-x-01"])
    chk.eq("... and the count of changed ids is reported", renumbered, 3)
    chk("no finding_id repeats after the merge", len(ids) == len(set(ids)))
    chk("a finding with no subq keeps the id it came with", ids[-1] == "T_01-x-01")
    chk.eq("both notes are kept", [r["note"] for r in recs if r and r.get("record_type") == "note"],
           ["w1", "w2"])
    chk("an unparseable line is passed through for the normal parser to report",
        lines[-1] == '{"record_type": "finding", "sub')
    # Only finding_id may change: every other byte of the line is the model's.
    moved = lines[4]           # window 2's first finding, renumbered 01 -> 03
    chk.eq("a renumbered line differs from the original ONLY in its finding_id",
           moved.replace(f"T_01-{a}-03", f"T_01-{a}-01"), f(a, 1))
    chk("... and an unchanged id leaves the line byte-identical, escapes and all",
        lines[1] == f(a, 1, quote))
    wrong = _rec(record_type="finding", finding_id="XX_9-1a-07", subq=a, quote="q")
    got, _, n = r1.merge_windows([[wrong], []], iid)
    chk("an id carrying the wrong interview is renumbered to the real one",
        json.loads(got[0])["finding_id"] == f"T_01-{a}-01" and n == 1, got)
    none, d0, _ = r1.merge_windows([[f(a, 1)], [_rec(record_type="profile")]], iid)
    chk("a profile from a later window is dropped even when the first sent none",
        d0 == 1 and all(json.loads(l)["record_type"] != "profile" for l in none))
    # A window that wrote `unit` and an id naming the code but left `subq` out:
    # kept as it came, its id repeats window 1's, and stage 2 would read one
    # finding's verdict for both.
    unit = vc.GUIDE.section_of(a)
    left_out = _rec(record_type="finding", interview_id=iid, finding_id=f"T_01-{a}-01",
                    unit=unit, quote="left out")
    got, _, n = r1.merge_windows([[f(a, 1)], [left_out]], iid)
    recs = [json.loads(l) for l in got]
    chk.eq("a finding that left subq out is numbered under the code its own id names",
           [r["finding_id"] for r in recs], [f"T_01-{a}-01", f"T_01-{a}-02"])
    chk("... its subq field stays absent — the file is the model's; stage 2 restores it",
        "subq" not in recs[1] and recs[1]["unit"] == unit and n == 1, recs[1])
    chk.eq("... and nothing but its finding_id changed",
           got[1].replace(f"T_01-{a}-02", f"T_01-{a}-01"), left_out)
    said_empty = _rec(record_type="finding", finding_id=f"T_01-{a}-01", subq="", quote="q")
    got, _, _ = r1.merge_windows([[f(a, 1)], [said_empty]], iid)
    chk("a subq the model wrote as empty is not second-guessed from the id",
        got[1] == said_empty, got)
    got, _, _ = r1.merge_windows([[said_empty], [f(a, 1)]], iid)
    chk.eq("the id such a finding keeps is reserved: no renumbered finding is given it",
           [json.loads(l)["finding_id"] for l in got], [f"T_01-{a}-01", f"T_01-{a}-02"])
    other_iv = _rec(record_type="finding", finding_id=f"XX_9-{a}-01", unit=unit, quote="q")
    got, _, _ = r1.merge_windows([[other_iv]], iid)
    chk("an id under another interview's name names no code, and is kept as written",
        got == [other_iv], got)


def test_windowed_calls(chk):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "T_01.txt"
        src.write_text(T_LONG, encoding="utf-8")
        args = _args(out=td, window=2000)
        windows = r1.split_windows(T_LONG, 2000)
        k = len(windows)

        prov = _Fake(default=_coding_reply)
        trace = {"windows": None, "retries": []}
        with _quiet() as out:
            lines, t_in, t_out, served, outcome = r1.code_one_windowed(
                src, "T_01", "PL", "PROMPT", args, prov, None, 2000, trace=trace)
        chk.eq("one call per window", len(prov.seen), k)
        chk("(the fixture really is split)", k >= 3, k)
        chk.eq("the number of windows is traced for the manifest row", trace["windows"], k)
        chk.eq("each call carries exactly its own window as the transcript",
               [_sent_transcript(r) for r in prov.seen], [w for w, _, _ in windows])
        chk("each call's prompt carries its own window note",
            all(f"call {i} of {k}" in r.messages[-1].content
                for i, r in enumerate(prov.seen, 1)))
        chk.eq("every window completed, so the interview did", outcome, "complete")
        chk.eq("tokens are summed over the windows", (t_in, t_out), (100 * k, 50 * k))
        recs = [json.loads(l) for l in lines]
        chk.eq("exactly one profile survives the merge",
               sum(r["record_type"] == "profile" for r in recs), 1)
        fids = [r["finding_id"] for r in recs if r["record_type"] == "finding"]
        chk("merged finding ids are unique", len(fids) == len(set(fids)), fids)
        full = vc.parse_turns(T_LONG)
        ver = vc.verify_findings([r for r in recs if r["record_type"] == "finding"], full)
        chk("every merged quote verifies against the WHOLE transcript",
            ver and all(v.ok for v in ver.values()),
            [(k_, v.status) for k_, v in ver.items()])
        chk("progress is printed per window", f"window {k}/{k} done" in out.getvalue())

        # -- a transcript that fits is today's call, byte for byte ------------
        short = td / "S_02.txt"
        short.write_text(T_SHORT, encoding="utf-8")
        plain_prov = _Fake([_resp(_rec(record_type="profile"))])
        win_prov = _Fake([_resp(_rec(record_type="profile"))])
        with _quiet():
            r1.code_one(short, "S_02", "PL", "PROMPT", _args(out=td), plain_prov)
            tr = {"windows": None, "retries": []}
            r1.code_one_windowed(short, "S_02", "PL", "PROMPT", args, win_prov, None, 2000,
                                 trace=tr)
        a_, b_ = plain_prov.seen[0], win_prov.seen[0]
        chk("a transcript that fits in one window is sent exactly as without --window",
            [(m.role, m.content) for m in a_.messages] == [(m.role, m.content) for m in b_.messages]
            and (a_.seed, a_.max_output_tokens, a_.temperature)
            == (b_.seed, b_.max_output_tokens, b_.temperature))
        chk("... with no window note", "split by turns" not in b_.messages[-1].content)
        chk.eq("... and is recorded as one window", tr["windows"], 1)

        # -- a window whose findings leave subq out --------------------------------
        def dropping(req):
            r = _coding_reply(req)
            out = []
            for line in r.text.splitlines():
                rec = json.loads(line)
                if rec.get("record_type") == "finding":
                    rec.pop("subq", None)
                out.append(json.dumps(rec, ensure_ascii=False))
            return _resp("\n".join(out), p=100, o=50)
        prov = _Fake([_coding_reply, dropping], default=_coding_reply)
        with _quiet() as out:
            lines, _, _, _, _ = r1.code_one_windowed(src, "T_01", "PL", "PROMPT", args,
                                                     prov, None, 2000)
        recs = [json.loads(l) for l in lines]
        fids = [r["finding_id"] for r in recs if r["record_type"] == "finding"]
        n_left = sum(1 for r in recs if r["record_type"] == "finding" and "subq" not in r)
        chk("ids stay unique when one window's findings leave subq out",
            n_left and len(fids) == len(set(fids)), fids)
        chk("... and the run says how many, and that stage 2 restores the field",
            f"{n_left} finding(s) came back without a `subq` field" in out.getvalue()
            and "stage 2 restores the field" in out.getvalue(), out.getvalue()[-600:])

        # -- one window fails ---------------------------------------------------
        prov = _Fake([_coding_reply, _resp(_rec(record_type="finding", subq=vc.SUBQ[0],
                                                finding_id="T_01-x-01", quote="q"),
                                           "other", "content_filter")],
                     default=_coding_reply)
        with _quiet():
            _, _, _, _, outcome = r1.code_one_windowed(src, "T_01", "PL", "PROMPT", args,
                                                       prov, None, 2000)
        chk("a window that did not complete makes the interview incomplete, and says which",
            outcome.startswith("windowed: window 2/") and "content_filter" in outcome, outcome)

        # -- interrupted ---------------------------------------------------------
        prov = _Fake([_coding_reply, KeyboardInterrupt()], default=_coding_reply)
        with _quiet() as out:
            lines, _, _, _, outcome = r1.code_one_windowed(src, "T_01", "PL", "PROMPT", args,
                                                           prov, None, 2000)
        chk("Ctrl-C keeps the windows already finished",
            lines and all(json.loads(l).get("quote_loc", "turn 001") <= "turn 002"
                          for l in lines if json.loads(l)["record_type"] == "finding"),
            lines)
        chk("... and the outcome is not complete, naming where it stopped",
            outcome != "complete" and f"interrupted at window 2 of {k}" in outcome, outcome)
        chk("... and says the coding is partial", "PARTIAL" in out.getvalue())

        # -- an empty window is said, never passed over ----------------------------
        prov = _Fake([_coding_reply, _resp("")], default=_coding_reply)
        with _quiet() as out:
            r1.code_one_windowed(src, "T_01", "PL", "PROMPT", args, prov, None, 2000)
        chk("a window that returned nothing is reported by its turns",
            "window 2/" in out.getvalue() and "returned no records" in out.getvalue())


def test_retry_empty(chk):
    good = _rec(record_type="finding", finding_id="R_01-1a-01", subq="1a", quote="q")
    chk("no records at all is EMPTY", r1.empty_call([], "complete"))
    chk("a profile and no finding, not complete, is EMPTY",
        r1.empty_call([_rec(record_type="profile")], "incomplete: finish=length"))
    chk("a profile and no finding, complete, is an answer — not empty",
        not r1.empty_call([_rec(record_type="profile")], "complete"))
    chk("a finding in an incomplete call is kept, not retried",
        not r1.empty_call([good], "incomplete: finish=length"))
    chk.eq("raw file names: the first attempt keeps the plain name, the rest get their own",
           [r1.raw_file_name("X", 1), r1.raw_file_name("X", 2), r1.raw_file_name("X", 1, "w3"),
            r1.raw_file_name("X", 3, "w3")],
           ["X.raw.txt", "X.raw.2.txt", "X.raw.w3.txt", "X.raw.w3.3.txt"])
    chk("none but the first matches *.raw.txt, which recover_reasoning reads as a "
        "whole interview's answer",
        [n for n in ("X.raw.2.txt", "X.raw.w3.txt", "X.raw.w3.3.txt") if n.endswith(".raw.txt")]
        == [])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "R_01.txt"
        src.write_text(T_SHORT, encoding="utf-8")

        # -- empty, then good ------------------------------------------------------
        prov = _Fake([_resp("", p=7, o=900), _resp(good, p=8, o=30)])
        trace = {"windows": None, "retries": []}
        with _quiet() as out:
            lines, t_in, t_out, _, outcome = r1.code_with_retry(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=2, seed=41), prov,
                trace=trace)
        chk.eq("an empty call is asked again and the good answer kept",
               (lines, outcome), ([good], "complete"))
        chk.eq("it stops as soon as an attempt is not empty", len(prov.seen), 2)
        chk.eq("both attempts are recorded", [a["attempt"] for a in trace["retries"]], [1, 2])
        chk.eq("... with their outcomes and their own tokens",
               [(a["records"], a["tokens"]) for a in trace["retries"]],
               [(0, {"prompt": 7, "output": 900}), (1, {"prompt": 8, "output": 30})])
        chk.eq("the failed attempt's tokens count in the totals (it was paid for)",
               (t_in, t_out), (15, 930))
        chk.eq("a retry is sent seed + attempt - 1, so it is a new sample",
               [r.seed for r in prov.seen], [41, 42])
        chk.eq("the seed each attempt used is recorded", [a["seed"] for a in trace["retries"]],
               [41, 42])
        chk.eq("one '!' line per retry",
               sum("came back empty" in l and l.lstrip().startswith("!")
                   for l in out.getvalue().splitlines()), 1)
        chk("the empty attempt's response is kept", (td / "R_01.raw.txt").exists())

        # -- N = 0 never retries ------------------------------------------------------
        prov = _Fake([_resp("")])
        trace = {"windows": None, "retries": []}
        with _quiet() as out:
            lines, _, _, _, _ = r1.code_with_retry(src, "R_01", "PL", "PROMPT",
                                                   _args(out=td, seed=41), prov, trace=trace)
        chk("--retry-empty 0 makes exactly one call, as before",
            len(prov.seen) == 1 and lines == [] and trace["retries"] == []
            and "came back empty" not in out.getvalue())
        prov = _Fake([_resp("")])
        with _quiet():
            r1.code_with_retry(src, "R_01", "PL", "PROMPT",
                               Namespace(prompt=None, max_tokens=8192, thinking_budget=0,
                                         max_continuations=6, seed=None, top_p=1,
                                         temperature=0), prov)
        chk("... including for callers whose args lack the flag", len(prov.seen) == 1)

        # -- every attempt empty: every raw response survives -----------------------
        for f in td.glob("*.raw*.txt"):
            f.unlink()
        prov = _Fake([_resp("first: not json"), _resp("second: not json"),
                       _resp("third: not json")])
        with _quiet():
            lines, t_in, _, _, _ = r1.code_with_retry(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=2), prov)
        raws = {n: (td / n).read_text(encoding="utf-8") if (td / n).exists() else ""
                for n in ("R_01.raw.txt", "R_01.raw.2.txt", "R_01.raw.3.txt")}
        chk("N retries means N + 1 attempts at most", len(prov.seen) == 3 and lines == [])
        chk("each attempt's raw response is kept under its own name, none overwritten",
            "first" in raws["R_01.raw.txt"] and "second" in raws["R_01.raw.2.txt"]
            and "third" in raws["R_01.raw.3.txt"], {k: v[:40] for k, v in raws.items()})
        chk.eq("... and all three attempts' tokens are counted", t_in, 30)
        chk.eq("without a seed, none is invented for a retry", [r.seed for r in prov.seen],
               [None, None, None])

        # -- the three failures that motivated it --------------------------------------
        hidden = "\n".join([_rec(record_type="profile"), good])
        only_reasoning = _resp("", "other", "REASONING_ONLY",
                               raw={"choices": [{"message": {"reasoning": hidden}}]})
        for label, first in (("the whole answer in the reasoning field", only_reasoning),
                             ("reasoning that ran to the output cap", _resp("", "length")),
                             ("finish=stop with nothing", _resp(""))):
            prov = _Fake([first, _resp(good)])
            with _quiet():
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=1), prov)
            chk(f"retried: {label}", len(prov.seen) == 2 and lines == [good], outcome)
        prov = _Fake([only_reasoning, only_reasoning])
        with _quiet():
            lines, _, _, _, _ = r1.code_with_retry(src, "R_01", "PL", "PROMPT",
                                                   _args(out=td, retry_empty=1), prov)
        chk("nothing is ever recovered from reasoning text, even valid JSONL", lines == [])

        prov = _Fake([_resp(good, "other", "content_filter"), _resp(good)])
        with _quiet():
            lines, _, _, _, outcome = r1.code_with_retry(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=3), prov)
        chk("an incomplete call that returned a finding is not retried",
            len(prov.seen) == 1 and outcome.startswith("incomplete"), outcome)

        # -- a windowed run retries only the window that failed --------------------------
        for f in td.glob("*.raw*.txt"):
            f.unlink()
        lsrc = td / "L_01.txt"
        lsrc.write_text(T_LONG, encoding="utf-8")
        k = len(r1.split_windows(T_LONG, 2000))
        prov = _Fake([_coding_reply, _resp("window two: not json"), _coding_reply],
                     default=_coding_reply)
        trace = {"windows": None, "retries": []}
        with _quiet():
            _, _, _, _, outcome = r1.code_one_windowed(
                lsrc, "L_01", "PL", "PROMPT", _args(out=td, retry_empty=2, window=2000),
                prov, None, 2000, trace=trace)
        chk.eq("only the empty window is asked again", len(prov.seen), k + 1)
        chk.eq("... and the retry is sent the same window",
               _sent_transcript(prov.seen[2]), _sent_transcript(prov.seen[1]))
        chk.eq("... recorded against that window",
               [(a["call"], a["attempt"]) for a in trace["retries"]],
               [(f"window 2/{k}", 1), (f"window 2/{k}", 2)])
        chk("... its raw response kept under the window's own name, not <id>.raw.txt",
            (td / "L_01.raw.w2.txt").exists() and not (td / "L_01.raw.txt").exists(),
            sorted(p.name for p in td.glob("*.raw*")))
        chk.eq("... and the interview completes", outcome, "complete")

        # -- and so does a scoped run -------------------------------------------------------
        # A record names a code, never a section: subq is the unit's first code,
        # which on a flat guide is the unit itself. Writing the unit id here once
        # hid that scope_filter dropped every record on a sectioned guide.
        units = [str(u) for u in prompt_mod._split_units(vc.STUDY)[0]][:2]
        code_in = lambda u: vc.GUIDE.codes_in(u)[0] if u in vc.GUIDE.sections else u
        unit_rec = lambda u: _resp(_rec(record_type="finding", subq=code_in(u),
                                        finding_id=f"R_01-{code_in(u)}-01", quote="q"))
        prov = _Fake([unit_rec(units[0]), _resp(""), unit_rec(units[1])])
        trace = {"windows": None, "retries": []}
        with _quiet():
            lines, _, _, _, outcome = r1.code_one_scoped(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=1), prov, None,
                [[units[0]], [units[1]]], trace=trace)
        chk("a scoped run retries only the scope that came back empty",
            len(prov.seen) == 3 and len(lines) == 2 and outcome == "complete",
            (len(prov.seen), lines, outcome))
        chk("... and records which scope it was",
            all(a["call"].startswith("scope 2/2") for a in trace["retries"]), trace["retries"])


def test_refusals(chk):
    def refused(**kw):
        try:
            r1.resolve_window(Namespace(**{"prompt": None, "scope": None, "window": None, **kw}))
        except SystemExit as e:
            return str(e)
        return None

    chk.eq("no --window is windows of 8000, the default", r1.resolve_window(
        Namespace(prompt=None, scope=None, window=None)), r1.DEFAULT_WINDOW_CHARS)
    chk.eq("... and the default is 8000", r1.DEFAULT_WINDOW_CHARS, 8000)
    chk.eq("--whole is one call per transcript", r1.resolve_window(
        Namespace(prompt=None, scope=None, window=None, whole=True)), None)
    chk("--whole with --window is refused, saying why",
        "contradict" in (refused(window=8000, whole=True) or ""))
    chk.eq("a run with --scope keeps one call per transcript, unrefused",
           r1.resolve_window(Namespace(prompt=None, scope="each", window=None)), None)
    chk.eq("... and so does a pinned --prompt",
           r1.resolve_window(Namespace(prompt=Path("p.md"), scope=None, window=None)), None)
    chk("--window with --prompt is refused, saying why",
        "--prompt" in (refused(window=8000, prompt=Path("p.md")) or ""))
    chk("--window with --scope is refused, saying why",
        "--scope" in (refused(window=8000, scope="each") or ""))
    chk("--window below 2000 is refused", "minimum" in (refused(window=1999) or ""))
    chk.eq("--window 2000 is accepted", r1.resolve_window(
        Namespace(prompt=None, scope=None, window=2000)), 2000)


# -------------------------------------------------------------- through main()

def _run_main(argv, prov, old_defaults=True):
    """Call code_interviews.main() in-process with a scripted provider and catalogue.

    Most tests that call this exercise one call per transcript with no gap
    round. With old_defaults, that shape is passed explicitly (--whole,
    --no-gaps) unless the test names a shape of its own, so each test tests
    only what it is about. The defaults themselves (windows of 8000, a gap
    round) are tested with old_defaults=False.
    """
    argv = list(argv)
    if old_defaults:
        if not {"--window", "--whole", "--scope", "--prompt", "--fill-gaps-only"} & set(argv):
            argv.append("--whole")
        if not {"--fill-gaps", "--fill-gaps-only", "--no-gaps", "--scope"} & set(argv):
            argv.append("--no-gaps")
    real = (pv.catalogue, pv.build, sys.argv)
    pv.catalogue = lambda *a, **k: {
        "vendor/live": {"context": 128000, "max_output": 8192, "prompt": 1.0,
                        "completion": 2.0, "name": "",
                        "parameters": ("temperature", "top_p", "seed")}}
    pv.build = lambda spec: prov
    sys.argv = ["code_interviews.py", *argv]
    buf, exc = io.StringIO(), None
    try:
        with contextlib.redirect_stdout(buf):
            r1.main()
    except SystemExit as e:
        exc = e
    finally:
        pv.catalogue, pv.build, sys.argv = real
    return buf.getvalue(), exc


def test_manifest_and_guards(chk):
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
    country = sorted(vc.VOCAB["country"])[0]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tdir = td / "prepared"
        tdir.mkdir()
        (tdir / "LONG_01.txt").write_text(T_LONG, encoding="utf-8")
        (tdir / "SHORT_02.txt").write_text(T_SHORT, encoding="utf-8")
        base = ["--transcripts", str(tdir), "--provider", "openrouter", "--model",
                "vendor/live", "--sleep", "0", "--country", country]
        if SCAFFOLD:
            # --all-studies runs this under the template config, which stage 1
            # refuses by design. The refusal is the thing to assert there.
            prov = _Fake()
            _, exc = _run_main(base + ["--out", str(td / "refused")], prov)
            chk("a run under the template study is refused before anything is written",
                exc is not None and "TEMPLATE config" in str(exc)
                and not (td / "refused").exists() and not prov.seen, str(exc)[:300])
            return
        k = len(r1.split_windows(T_LONG, 2000))

        # -- refusals cost nothing and write nothing ------------------------------
        for extra, word in ((["--window", "1500"], "minimum"),
                            (["--window", "3000", "--scope", "each"], "--scope"),
                            (["--window", "3000", "--prompt", str(tdir / "LONG_01.txt")],
                             "--prompt"),
                            (["--retry-empty", "-1"], "--retry-empty")):
            prov = _Fake()
            out_dir = td / "refused"
            _, exc = _run_main(base + ["--out", str(out_dir)] + extra, prov)
            chk(f"{' '.join(extra)} is refused before anything is written or sent",
                exc is not None and word in str(exc) and not out_dir.exists()
                and not prov.seen, str(exc)[:200])

        # -- no new flag: the manifest says so, and nothing else changes -------------
        plain = td / "plain"
        prov = _Fake(default=_coding_reply)
        out, exc = _run_main(base + ["--out", str(plain)], prov)
        man = json.loads((plain / "_run_manifest.json").read_text(encoding="utf-8"))
        chk.eq("without the flags, one call per interview", len(prov.seen), 2)
        chk.eq("... and the manifest records no windows and no retries",
               (man.get("window_chars", "absent"), man.get("retry_empty"),
                [(r["windows"], r["retries"]) for r in man["interviews"]]),
               (None, 0, [(None, None), (None, None)]))

        # -- windowed ---------------------------------------------------------------------
        coded = td / "windowed"
        prov = _Fake([_coding_reply, _resp("")], default=_coding_reply)
        out, exc = _run_main(base + ["--out", str(coded), "--window", "2000",
                                     "--retry-empty", "1"], prov)
        man = json.loads((coded / "_run_manifest.json").read_text(encoding="utf-8"))
        rows = {r["interview_id"]: r for r in man["interviews"]}
        chk.eq("the manifest records the window size and the retry allowance",
               (man["window_chars"], man["retry_empty"]), (2000, 1))
        chk.eq("each row records how many windows its interview had",
               (rows["LONG_01"]["windows"], rows["SHORT_02"]["windows"]), (k, 1))
        chk.eq("the retried call is on its interview's row, attempt by attempt",
               [(a["call"], a["attempt"]) for a in rows["LONG_01"]["retries"] or []],
               [(f"window 2/{k}", 1), (f"window 2/{k}", 2)])
        chk.eq("... and a row with no retry says None", rows["SHORT_02"]["retries"], None)
        chk.eq("the failed attempt's tokens are in the interview's total",
               rows["LONG_01"]["tokens"]["prompt"], 100 * k + 10)
        long_recs = [json.loads(l) for l in
                     (coded / "LONG_01.jsonl").read_text(encoding="utf-8").splitlines()]
        fids = [r["finding_id"] for r in long_recs if r["record_type"] == "finding"]
        chk("the windowed coding is written as complete, ids unique, one profile",
            rows["LONG_01"]["outcome"] == "complete" and len(fids) == len(set(fids))
            and sum(r["record_type"] == "profile" for r in long_recs) == 1, out[-600:])

        # -- the folder was windowed; a run without --window must say so -----------------
        prov = _Fake()
        out, exc = _run_main(base + ["--out", str(coded)], prov)
        chk("a different window size on a coded folder is warned about",
            "different window size (windows of ~2,000 characters vs whole transcripts)" in out,
            out[:800])
        chk("... and the skip line says the existing coding was windowed differently",
            "DIFFERENT WINDOW SIZE, so --window has no effect on it" in out, out[:1200])
        chk("... and nothing is sent", not prov.seen)
        prov = _Fake()
        out, exc = _run_main(base + ["--out", str(coded), "--window", "2000"], prov)
        chk("the same window size raises no warning", "window size" not in out, out[:600])

        # -- dry run --------------------------------------------------------------------------
        dry = td / "dry"
        prov = _Fake()
        out, exc = _run_main(base + ["--out", str(dry), "--window", "2000", "--dry-run"], prov)
        chk(f"--dry-run estimates the windowed calls ({k} for the long interview)",
            f"— {k} windowed call(s)" in out and "— 1 windowed call(s)" in out
            and not prov.seen and not dry.exists(), out[-900:])
        est = re.search(r"LONG_01\.jsonl.*\n\s+would send ~([\d,]+) tokens", out)
        whole = re.search(r"LONG_01\.jsonl.*\n\s+would send ~([\d,]+) tokens",
                          _run_main(base + ["--out", str(dry), "--dry-run"], _Fake())[0])
        chk("... and counts the prompt once per window",
            est and whole and int(est.group(1).replace(",", ""))
            > int(whole.group(1).replace(",", "")), (est and est.group(1),
                                                     whole and whole.group(1)))


# ------------------------------------------------------------------ gap round
#
# One invented interview whose first-round coding leaves three stretches of
# respondent speech uncoded: the second sentence of turn 002 (G01), and the
# sentences either side of the one quoted in turn 006 (G02, G03). Turn 004 and
# turn 008 are shorter than the default 40 tokens, so they are never listed.
# Every sentence is distinct, so every quote locates in exactly one place.

S_A = ("The committee first met in the church hall because the school gym was being "
       "repainted that spring.")
S_B = ("Nobody wanted to chair it, so we drew straws, and I lost, which is how I ended up "
       "running the whole thing for six years without a single day off.")
S_C = "The water butts were the real fight."
S_D1 = ("Every plot holder believed the butt nearest the gate belonged to them by right, and "
        "the arguments about it went on for weeks at every meeting we held.")
S_D2 = ("In the end the council sent a man with a clipboard who counted the plots and gave "
        "each butt a number painted in bright yellow on its lid.")
S_D3 = ("After that the complaints moved to the compost heaps instead, which smelled worse "
        "but at least nobody claimed to own them outright.")
S_E = "Thank you, it was lovely to talk, and do say hello to the recorder for me."

T_GAPS = (HEADER
          + "[001] Ada: Thank you for joining. How did the committee begin?\n"
          + f"[002] Bea: {S_A} {S_B}\n"
          + "[003] Ada: And the water?\n"
          + f"[004] Bea: {S_C}\n"
          + "[005] Ada: What happened next?\n"
          + f"[006] Bea: {S_D1} {S_D2} {S_D3}\n"
          + "[007] Ada: Thank you very much.\n"
          + f"[008] Bea: {S_E}\n")

# Fully covered by its coding: nothing to list.
T_FULL = (HEADER + "[001] Ada: How did it begin?\n" + f"[002] Bea: {S_A}\n"
          + "[003] Ada: Thank you.\n")

# Words that occur only in the invented speech, never in a prompt, a message
# template or an id — so finding one in a sidecar or a manifest means text leaked.
LEAK_WORDS = ("straws", "clipboard", "compost", "repainted", "outright", "meeting we held")


def _gaps_round1(iid):
    """The first-round coding of T_GAPS: a profile, two findings, a note."""
    a, b = vc.SUBQ[0], vc.SUBQ[1]
    return [_rec(record_type="profile", interview_id=iid),
            _rec(record_type="finding", interview_id=iid, finding_id=f"{iid}-{a}-01",
                 subq=a, quote=S_A, quote_loc="turn 002"),
            _rec(record_type="finding", interview_id=iid, finding_id=f"{iid}-{b}-01",
                 subq=b, quote=S_D2, quote_loc="turn 006"),
            _rec(record_type="note", interview_id=iid, subq="general", note="invented note")]


_LISTED = re.compile(r"(?m)^(G\d+) — turn \[(\d+)\], (?:from «(.*?)» to «.*?»|«(.*?)»)")


def _gap_model(first=None, again=None, extra=(), coding=None, p=40, o=15):
    """A scripted model: codes a transcript with `coding(req)`, answers a gap message by policy.

    `first` and `again` map a listed gap id to "code" (a finding quoting the
    stretch's opening words, which lie inside it) or "dismiss" (a gap_decision
    line); an id the policy leaves out gets no answer. `extra` lines are added
    to the first answer only.
    """
    def reply(req):
        last = req.messages[-1].content
        if "gap_decision" not in last:
            return coding(req)
        asked_again = prompt_mod.GAPS_REASK_LEAD in last
        iid = re.search(r"(?m)^interview_id: (\S+)", req.messages[0].content).group(1)
        policy = (again if asked_again else first) or {}
        out = []
        for gid, turn, head, whole in _LISTED.findall(last):
            if policy.get(gid) == "code":
                out.append(_rec(record_type="finding", interview_id=iid,
                                finding_id=f"{iid}-{vc.SUBQ[0]}-01", subq=vc.SUBQ[0],
                                quote=head or whole, quote_loc=f"turn {turn}"))
            elif policy.get(gid) == "dismiss":
                out.append(_rec(record_type="gap_decision", gap_id=gid,
                                decision="not_substantive"))
        if not asked_again:
            out += list(extra)
        return _resp("\n".join(out), p=p, o=o)
    return reply


def _fixed_coding(req):
    """The first round for whichever invented interview the request carries."""
    iid = re.search(r"(?m)^interview_id: (\S+)", req.messages[0].content).group(1)
    if "FULL" in iid:
        return _resp("\n".join([_rec(record_type="profile", interview_id=iid),
                                _rec(record_type="finding", interview_id=iid,
                                     finding_id=f"{iid}-{vc.SUBQ[0]}-01", subq=vc.SUBQ[0],
                                     quote=S_A, quote_loc="turn 002")]), p=100, o=50)
    return _resp("\n".join(_gaps_round1(iid)), p=100, o=50)


def test_gap_message(chk):
    turns = vc.parse_turns(T_GAPS)
    text_of = {t.number: t.text for t in turns}
    min_chars = r1.gap_min_chars(r1.DEFAULT_GAP_MIN_TOKENS)
    chk.eq("--gap-min-tokens is converted at the study's chars_per_token",
           min_chars, int(round(40 * r1.CHARS_PER_TOKEN)))
    findings = [json.loads(l) for l in _gaps_round1("G_01")
                if json.loads(l)["record_type"] == "finding"]
    gaps, cov = r1.find_gaps(turns, findings, min_chars)
    chk.eq("(fixture) three stretches are left uncoded, in turns 002, 006, 006",
           [(g.gap_id, g.turn) for g in gaps], [("G01", 2), ("G02", 6), ("G03", 6)])
    chk("gaps are numbered G01, G02... in transcript order",
        [(g.turn, g.start) for g in gaps] == sorted((g.turn, g.start) for g in gaps))
    chk.eq("(fixture) each gap is exactly the uncovered sentence, edges trimmed",
           [text_of[g.turn][g.start:g.end] for g in gaps],
           [S_B.rstrip("."), S_D1.rstrip("."), S_D3.rstrip(".")])
    chk("turns shorter than the minimum are never listed", all(g.turn not in (4, 8) for g in gaps))

    printed = r1.printed_turns(T_GAPS)
    lines = [r1.gap_line(g, text_of[g.turn], printed) for g in gaps]
    w = S_B.rstrip(".").split()
    chk.eq("a long stretch is shown by its first and last eight words, verbatim",
           lines[0], f"G01 — turn [002], from «{' '.join(w[:8])}» to «{' '.join(w[-8:])}» "
                     f"(about {gaps[0].chars} characters)")
    chk("... with the turn number as the transcript prints it", "turn [006]" in lines[1])

    short = r1.Gap("G07", 4, 0, len(S_C))
    chk.eq("a stretch of sixteen words or fewer is shown whole",
           r1.gap_line(short, text_of[4]), f"G07 — turn [004], «{S_C}»")
    sixteen = " ".join(f"w{i}" for i in range(16))
    seventeen = sixteen + " w16"
    chk("exactly sixteen words: whole",
        r1.gap_line(r1.Gap("G01", 1, 0, len(sixteen)), sixteen).endswith(f"«{sixteen}»"))
    line17 = r1.gap_line(r1.Gap("G01", 1, 0, len(seventeen)), seventeen)
    chk.eq("seventeen words: anchors of eight, none of the middle word",
           line17, "G01 — turn [001], from «w0 w1 w2 w3 w4 w5 w6 w7» to "
                   f"«w9 w10 w11 w12 w13 w14 w15 w16» (about {len(seventeen)} characters)")

    wrapped = "Первая строка ответа\nи её продолжение."
    chk.eq("a stretch across a line break stays on one line, in its own script",
           r1.gap_line(r1.Gap("G02", 3, 0, len(wrapped)), wrapped, {3: "0003"}),
           "G02 — turn [0003], «Первая строка ответа и её продолжение.»")
    cyr = " ".join(f"слово{i}" for i in range(30))
    got = r1.gap_line(r1.Gap("G03", 5, 0, len(cyr)), cyr)
    chk("Cyrillic anchors are the text's own first and last words",
        "from «слово0 слово1 слово2 слово3 слово4 слово5 слово6 слово7»" in got
        and "to «слово22 слово23 слово24 слово25 слово26 слово27 слово28 слово29»" in got, got)
    unspaced = "委員会は毎週火曜日に集まります" * 20
    got = r1.gap_line(r1.Gap("G04", 5, 0, len(unspaced)), unspaced)
    chk("a script without spaces is anchored by length, from its own characters",
        f"from «{unspaced[:r1.GAP_ANCHOR_MAX_CHARS]}» to "
        f"«{unspaced[-r1.GAP_ANCHOR_MAX_CHARS:]}»" in got, got)

    msg = prompt_mod.gaps_message(lines)
    chk("the message lists every stretch, one per line, in order",
        "\n".join(lines) in msg)
    chk("the example decision line names the first listed stretch",
        '{"record_type": "gap_decision", "gap_id": "G01", "decision": "not_substantive"}' in msg)
    for what, needle in (("says a stretch may be dismissed", "Dismiss it"),
                         ("says both answers are ordinary", "Both answers are ordinary"),
                         ("says being listed is no reason to code", "no reason to code it"),
                         ("asks for every stretch to be answered", "Answer every listed stretch"),
                         ("forbids re-emitting earlier records", "Do not repeat, revise or re-emit"),
                         ("forbids a profile", "emit no `profile` record"),
                         ("keeps the quote inside the stretch", "each quote lies inside that stretch"),
                         ("forbids splicing", "never spliced"),
                         ("continues the numbering", "after `-04` comes `-05`")):
        chk(f"the gap message {what}", needle in msg)
    chk("no placeholder survives, and the message names no study or dataset",
        "$" not in msg and not re.search(r"(?i)bologna|cycl|%", msg), msg)
    again = prompt_mod.gaps_message(lines[2:], reask=True)
    chk("the follow-up opens with its own lead and lists only what it is given",
        again.startswith(prompt_mod.GAPS_REASK_LEAD) and lines[2] in again
        and lines[0] not in again and '"gap_id": "G03"' in again)
    try:
        prompt_mod.gaps_message([])
        refused = False
    except ValueError:
        refused = True
    chk("an empty listing is refused rather than sent", refused)
    chk("(fixture) the coding prompt never says gap_decision, so the scripted model can "
        "tell a gap message from a coding call",
        "gap_decision" not in prompt_mod.assemble(vc.STUDY, {"interview_id": "X",
                                                             "country": "PL"}))


def test_next_command(chk):
    """The `next:` line every stage prints runs as printed."""
    import shlex
    keep_env, keep_name = os.environ.get("STUDY_CONFIG"), os.name
    try:
        os.environ["STUDY_CONFIG"] = "verification/studies/my study/study.json"
        out = Path("runs/w 8000")
        cmd = vc.next_command("validate.py", out, "--transcripts", "prepared",
                              "--merge", out / "all.csv")
        chk.eq("python3, the study it ran under, and a quoted folder",
               cmd, "STUDY_CONFIG='verification/studies/my study/study.json' python3 "
                    "validate.py 'runs/w 8000' --transcripts prepared "
                    "--merge 'runs/w 8000/all.csv'")
        chk.eq("... which the shell splits back into exactly those arguments",
               shlex.split(cmd), ["STUDY_CONFIG=verification/studies/my study/study.json",
                                  "python3", "validate.py", "runs/w 8000",
                                  "--transcripts", "prepared", "--merge",
                                  "runs/w 8000/all.csv"])
        del os.environ["STUDY_CONFIG"]
        chk.eq("no study set: none carried", vc.next_command("x.py", "a"), "python3 x.py a")
        os.environ["STUDY_CONFIG"] = "studies\\my study\\study.json"
        os.name = "nt"
        chk.eq("on Windows: PowerShell's way to set it, python, and single quotes",
               vc.next_command("validate.py", "w 8000", "--merge", "w 8000\\all.csv"),
               "$env:STUDY_CONFIG = 'studies\\my study\\study.json'; python "
               "validate.py 'w 8000' --merge 'w 8000\\all.csv'")
    finally:
        os.name = keep_name
        if keep_env is None:
            os.environ.pop("STUDY_CONFIG", None)
        else:
            os.environ["STUDY_CONFIG"] = keep_env
    src = Path(r1.__file__).read_text(encoding="utf-8")
    chk("stage 1's next line merges into the coded folder, not the working one",
        '"--merge", Path(args.out) / "all.csv"' in src and "--merge all.csv\")" not in src)


def test_pinned_prompt(chk):
    """Pinning a run's _prompt_used.md sends what that run's assembly sent.

    fill_overrides alone filled the OVERRIDES block and left the worked example,
    the example finding_id and the unnamed-interview rule on the placeholder: a
    pinned run then sent 11 tokens per interview fewer than the run it pinned,
    under the same prompt hash. Checked for every shipped study config, with
    invented ids.
    """
    import study as st
    roots = st.study_roots()
    cfgs = {}
    for root in roots:
        for cfg in sorted(root.glob("*/study.json")):
            # A draft is refused by the loader and codes nothing, so it has no
            # prompt to pin.
            if json.loads(cfg.read_text(encoding="utf-8")).get("review_status") != "draft":
                cfgs.setdefault(cfg.parent.name, cfg)
    earlier = lambda t: t.replace("\n", "\n(a line an earlier template had)\n", 1)
    for sid, cfg in sorted(cfgs.items()):
        s = st.load_study(cfg)
        blank = prompt_mod.assemble(s)
        for iid in ("T_07", "interview12"):
            ov = {"interview_id": iid, "country": sorted(s.vocab.get("country") or ["XX"])[0]}
            want = prompt_mod.assemble(s, ov)
            saved = r1.strip_prompt_note(blank + r1.PROMPT_FILE_NOTE)
            chk.eq(f"[{sid}] {iid}: a saved copy, note stripped, takes the id as assembly does",
                   prompt_mod.retarget_saved(saved, s, ov), want)
            chk.eq(f"[{sid}] {iid}: ... and so does one from an earlier template",
                   prompt_mod.retarget_saved(earlier(blank), s, ov), earlier(want))
        chk(f"[{sid}] the id appears in more than the overrides block",
            prompt_mod.assemble(s, {"interview_id": "T_07", "country": ""}).count("T_07") > 1)

    here = prompt_mod.assemble(vc.STUDY)
    other = next((st.load_study(c) for n, c in sorted(cfgs.items())
                  if n != vc.STUDY.id
                  and prompt_mod.per_interview_values(st.load_study(c))["example_block"]
                  != prompt_mod.per_interview_values(vc.STUDY)["example_block"]), None)
    args = Namespace(prompt=Path("pinned.md"))
    r1.PINNED_IDS_NOT_PLACED.clear()
    chk.eq("the run's own study: the pinned path equals the assembled one",
           r1.build_prompt(here, args, "T_07", "XX"),
           prompt_mod.assemble(vc.STUDY, {"interview_id": "T_07", "country": "XX"}))
    chk("... the start-of-run probe says so, and no interview is listed as a fallback",
        r1.pinned_ids_placed(here) is None and not r1.PINNED_IDS_NOT_PLACED)
    if other is not None:
        foreign = prompt_mod.assemble(other)
        with contextlib.redirect_stdout(io.StringIO()):
            sent = r1.build_prompt(foreign, args, "T_07", "XX")
        chk.eq("a prompt another study config wrote: only its overrides lines are filled",
               sent, r1.fill_overrides(foreign, "T_07", "XX"))
        chk("... the interview is listed for the manifest, and the probe gives the reason",
            r1.PINNED_IDS_NOT_PLACED == {"T_07"}
            and "is not the one" in (r1.pinned_ids_placed(foreign) or ""),
            r1.pinned_ids_placed(foreign))
    r1.PINNED_IDS_NOT_PLACED.clear()
    src = Path(r1.__file__).read_text(encoding="utf-8")
    chk("the dry-run estimate builds the prompt the run would send",
        "filled = build_prompt(prompt, args, interview_id, country)" in src)


def test_sa_sc_config(chk):
    """The software-architecture benchmark config: valid in everything but its
    review, and its long codes render with a gap before their field names."""
    import study as st
    src = st.find_study("sa-sc")
    if src is None:
        chk("[sa-sc] config present to check (skipped: not in this checkout)", True)
        return
    cfg = json.loads(src.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        copy = Path(td) / "sa-sc" / "study.json"
        copy.parent.mkdir()
        copy.write_text(json.dumps({**cfg, "review_status": "reviewed"}), encoding="utf-8")
        s = st.load_study(copy)
    chk.eq("[sa-sc] the published instrument: 22 questions in its four parts",
           (len(s.guide), s.guide.sections), (22, ["IQ1", "IQ2", "IQ3", "IQ4"]))
    chk("[sa-sc] every code is its section's id plus a number",
        all(c.startswith(s.guide.section_of(c) + ".") for c in s.guide.codes))
    lines = prompt_mod.guide_block(s).splitlines()
    chk("[sa-sc] a code as long as IQ2.1.3 is followed by a space, not run into DEFINITION",
        all(any(l.startswith(f"{c} ") and "DEFINITION" in l for l in lines)
            for c in s.guide.codes))
    mapped = {c for codes in s.reference.category_map.values() for c in codes}
    chk.eq("[sa-sc] the background part is outside the reference, and every other code "
           "answers to a category of the coder's",
           (s.reference.outside, [c for c in s.guide.codes if c not in mapped]),
           ([f"IQ1.{i}" for i in range(1, 7)], [f"IQ1.{i}" for i in range(1, 7)]))
    chk("[sa-sc] reviewed, or else refused as every unreviewed frame is",
        cfg.get("review_status") == "reviewed" or _refused(st, src))


def _refused(st, path) -> bool:
    try:
        st.load_study(path)
    except st.ConfigError:
        return True
    return False


def test_served_build(chk):
    """What an endpoint says served each call reaches that interview's manifest row.

    The host alone could not show it: one configuration on one host coded five
    points less of a corpus eight days apart, with nothing in the record to say
    whether the build behind the model id had changed.
    """
    def canned(prov, body):
        keep = pv._post
        pv._post = lambda *a, **k: body
        try:
            return prov.generate(pv.GenRequest([pv.Msg("user", "U")]))
        finally:
            pv._post = keep

    ok = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}}
    r = canned(pv.OpenAICompatible("vendor/live", api_key="k"),
               {**ok, "model": "vendor/live-0925", "system_fingerprint": "fp_1"})
    chk.eq("an OpenAI-compatible answer's model id and fingerprint are kept",
           (r.served_model, r.fingerprint, r1.served_build(r)),
           ("vendor/live-0925", "fp_1", "vendor/live-0925 [fp_1]"))
    r = canned(pv.OpenAICompatible("vendor/live", api_key="k"), ok)
    chk.eq("... one naming neither records nothing rather than a guess",
           (r.served_model, r.fingerprint, r1.served_build(r)), (None, None, None))
    g = canned(pv.GeminiNative("gemini-x", api_key="k"),
               {"candidates": [{"content": {"parts": [{"text": "x"}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {}, "modelVersion": "gemini-x-001"})
    chk.eq("Gemini's modelVersion is the build it names", r1.served_build(g), "gemini-x-001")

    if SCAFFOLD:
        return
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

    def built(name):
        def reply(req):
            resp = _coding_reply(req)
            resp.served_model = name
            return resp
        return reply

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tdir = td / "prepared"
        tdir.mkdir()
        (tdir / "LONG_01.txt").write_text(T_LONG, encoding="utf-8")
        (tdir / "SHORT_02.txt").write_text(T_SHORT, encoding="utf-8")
        prov = _Fake([built("vendor/live-0919"), built("vendor/live-0927")])
        _run_main(["--transcripts", str(tdir), "--provider", "openrouter", "--model",
                   "vendor/live", "--sleep", "0", "--country",
                   sorted(vc.VOCAB["country"])[0], "--out", str(td / "coded")], prov)
        man = json.loads((td / "coded" / "_run_manifest.json").read_text(encoding="utf-8"))
        chk.eq("each row names the build that answered for its own interview",
               {r["interview_id"]: r["served_model"] for r in man["interviews"]},
               {"LONG_01": ["vendor/live-0919"], "SHORT_02": ["vendor/live-0927"]})


def test_classify_gap_response(chk):
    turns = vc.parse_turns(T_GAPS)
    a, b, c = vc.SUBQ[0], vc.SUBQ[1], vc.SUBQ[2]
    round1 = [json.loads(l) for l in _gaps_round1("G_01") if '"finding"' in l]
    gaps, _ = r1.find_gaps(turns, round1, 120)
    existing = [(r["subq"], r1._span(r, turns), r1._quote_key(r)) for r in round1]
    f = lambda sq, q, fid="x": _rec(record_type="finding", finding_id=fid, subq=sq, quote=q)
    resp = [
        _rec(record_type="gap_decision", gap_id="G02", decision="not_substantive"),
        f(a, "Nobody wanted to chair it, so we drew straws"),              # inside G01
        f(a, S_C),                                                          # turn 004: no gap
        f(b, S_D2[:70]),                                                    # same claim as b-01
        f(c, S_D2[:70]),                                                    # other code: kept
        _rec(record_type="profile", interview_id="G_01"),
        _rec(record_type="note", subq="general", note="a new note"),
        _rec(record_type="gap_decision", gap_id="G99", decision="not_substantive"),
        _rec(record_type="gap_decision", gap_id="G03", decision="maybe"),
        f(a, "to chair it, so we drew straws, and I lost"),                 # dup of an earlier NEW one
        f(a, "words the respondent never said in any turn at all"),         # located nowhere
        _rec(record_type="coverage", subq=a),
    ]
    cl = r1.classify_gap_response(resp, gaps, turns, existing)
    chk.eq("a gap_decision is taken out and recorded as a dismissal",
           cl["decisions"], {"G02": "not_substantive"})
    chk("... and never kept as a record",
        all('"gap_decision"' not in l for l, _, _ in cl["findings"])
        and all('"gap_decision"' not in l for l in cl["notes"] + cl["other"]))
    chk.eq("a decision naming no listed stretch, or no known decision, is stray",
           cl["stray_decisions"], 2)
    chk.eq("a finding inside a listed stretch is attributed to it", cl["coded"], {"G01": 1})
    chk.eq("findings in no listed stretch — elsewhere, or not found at all — count as "
           "outside_gap", cl["outside_gap"], 3)
    chk.eq("a same-code finding on an existing finding's span is dropped as a duplicate, "
           "and so is one repeating an earlier NEW finding", cl["duplicates_dropped"], 2)
    kept = [json.loads(l)["quote"] for l, _, _ in cl["findings"]]
    chk.eq("the same span under ANOTHER code is kept, as the overlap rule allows",
           kept, ["Nobody wanted to chair it, so we drew straws", S_C, S_D2[:70],
                  "words the respondent never said in any turn at all"])
    chk.eq("a profile in the answer is dropped and counted", cl["profiles_dropped"], 1)
    left_out = _rec(record_type="finding", finding_id=f"G_01-{b}-07", quote=S_D2[:70])
    same = r1.classify_gap_response([left_out], gaps, turns, existing, "G_01")
    chk.eq("a finding that left subq out is the same claim again when its id names the "
           "code of an existing finding on that span", same["duplicates_dropped"], 1)
    blind = r1.classify_gap_response([left_out], gaps, turns, existing)
    chk.eq("... which, with no interview id to read the id under, it cannot be",
           blind["duplicates_dropped"], 0)
    chk.eq("a note is kept", [json.loads(l)["note"] for l in cl["notes"]], ["a new note"])
    chk.eq("any other record is passed through for stage 2 to report",
           [json.loads(l)["record_type"] for l in cl["other"]], ["coverage"])
    answered = set(cl["coded"]) | set(cl["decisions"])
    chk.eq("the stretch with neither answer is detected as unanswered",
           [g.gap_id for g in gaps if g.gap_id not in answered], ["G03"])

    whole = r1.classify_gap_response([f(a, f"{S_D1} {S_D2} {S_D3}")], gaps, turns, existing)
    chk.eq("one quote spanning two stretches answers both", whole["coded"], {"G02": 1, "G03": 1})
    both = r1.classify_gap_response(
        [f(a, S_B[:60]), _rec(record_type="gap_decision", gap_id="G01",
                              decision="not_substantive")], gaps, turns, existing)
    chk("a stretch both coded and dismissed counts as coded — the finding is evidence",
        both["coded"] == {"G01": 1})
    chk("an overlap of exactly half the shorter span is the same claim",
        r1._same_claim((6, 0, 10), (6, 5, 100)))
    chk("... and one character less is not", not r1._same_claim((6, 0, 10), (6, 6, 100)))
    chk("spans in different turns never collide", not r1._same_claim((2, 0, 50), (6, 0, 50)))
    nowhere = "a sentence nobody in this interview ever said"
    lost = r1.classify_gap_response([f(b, nowhere)], gaps, turns,
                                    existing + [(b, None, "another sentence nobody said")])
    chk.eq("a quote located nowhere is not a duplicate of another such quote, and is "
           "outside_gap",
           (lost["duplicates_dropped"], lost["outside_gap"], len(lost["findings"])), (0, 1, 1))
    again = r1.classify_gap_response([f(b, nowhere), f(b, f"  {nowhere.replace(' ', chr(10), 1)}"),
                                      f(c, nowhere)], gaps, turns, existing)
    chk.eq("... but one given twice in the same words under one code is: the second is "
           "dropped, whitespace aside, and the same words under another code are kept",
           (again["duplicates_dropped"], [r["subq"] for _, r, _ in again["findings"]]),
           (1, [b, c]))
    first = r1.classify_gap_response([f(b, nowhere)], gaps, turns,
                                     existing + [(b, None, r1._quote_key({"quote": nowhere}))])
    chk.eq("... and so is a repeat of one the coding already holds",
           first["duplicates_dropped"], 1)
    chk.eq("an empty quote is never the same words as another empty quote",
           r1.classify_gap_response([f(b, ""), f(b, " ")], gaps, turns, existing)
           ["duplicates_dropped"], 0)


def test_gap_ids_and_merge(chk):
    iid = "T_01"
    fr = lambda sq, fid, q="q": {"record_type": "finding", "subq": sq, "finding_id": fid,
                                 "quote": q}
    existing = [fr("1a", "T_01-1a-01"), fr("1a", "T_01-1a-03"), fr("1b", "T_01-1b-01"),
                fr("1c", "odd"), fr("1d", "T_01-1c-01")]
    quote = 'She said \\"no\\" — caf\\u00e9, a back\\\\slash'
    raw = lambda sq, fid: (f'{{"record_type": "finding", "finding_id": "{fid}", '
                           f'"subq": "{sq}", "quote": "{quote}"}}')
    new = [(raw("1a", "whatever-01"), None), (raw("1a", "T_01-1a-01"), None),
           (raw("1b", "T_01-1b-01"), None), (raw("1c", "T_01-1c-01"), None),
           (raw("2a", "T_01-2a-01"), None),
           ('{"record_type": "finding", "finding_id": "keep-me", "quote": "q"}', None)]
    new = [(l, json.loads(l)) for l, _ in new]
    got = r1.continue_ids(new, existing, iid)
    ids = [json.loads(l)["finding_id"] for l in got]
    chk.eq("new ids continue each sub-question from its highest existing number",
           ids[:3], ["T_01-1a-04", "T_01-1a-05", "T_01-1b-02"])
    chk.eq("an id already taken, even under another code, is stepped over", ids[3],
           "T_01-1c-02")
    chk.eq("a sub-question with no existing finding starts at 01", ids[4], "T_01-2a-01")
    chk.eq("a finding with no subq keeps its id", ids[5], "keep-me")
    chk("no new id repeats an existing one",
        not set(ids) & {r["finding_id"] for r in existing} and len(set(ids)) == len(ids))
    chk.eq("only finding_id changes: the quote's bytes, escapes and all, are the model's",
           got[0].replace("T_01-1a-04", "whatever-01"), new[0][0])
    chk("an id already right leaves the line byte-identical", got[4] == new[4][0])
    a = vc.SUBQ[0]
    ex2 = [fr(a, f"T_01-{a}-01"),
           {"record_type": "finding", "finding_id": f"T_01-{a}-04", "quote": "q"}]
    nl = _rec(record_type="finding", finding_id=f"T_01-{a}-01", quote="q")
    rec2 = json.loads(r1.continue_ids([(nl, json.loads(nl))], ex2, iid)[0])
    chk.eq("a new finding that left subq out is numbered under the code its id names, "
           "above an existing one that also left it out", rec2["finding_id"], f"T_01-{a}-05")
    chk("... and its subq field stays absent, for stage 2 to restore", "subq" not in rec2)
    keep = _rec(record_type="finding", finding_id=f"T_01-{a}-02", subq="", quote="q")
    fresh = _rec(record_type="finding", finding_id="whatever", subq=a, quote="q")
    got = r1.continue_ids([(keep, json.loads(keep)), (fresh, json.loads(fresh))],
                          [fr(a, f"T_01-{a}-01")], iid)
    chk.eq("a new finding kept under its own id reserves it: the next one steps over it",
           [json.loads(l)["finding_id"] for l in got], [f"T_01-{a}-02", f"T_01-{a}-03"])

    P, F1, F2, N1 = ('{"record_type": "profile"}', '{"record_type": "finding", "n": 1}',
                     '{"record_type": "finding", "n": 2}', '{"record_type": "note", "n": 1}')
    chk.eq("new findings follow the last finding, new notes the last note, the rest untouched",
           r1.merge_gap_records([P, F1, F2, N1, "{broken"], ["NEW_F"], ["NEW_N"], ["OTHER"]),
           [P, F1, F2, "NEW_F", N1, "NEW_N", "{broken", "OTHER"])
    chk.eq("with no finding yet, new findings follow the profile",
           r1.merge_gap_records([P, N1], ["NEW_F"], ["NEW_N"]), [P, "NEW_F", N1, "NEW_N"])
    chk.eq("with neither, they lead and notes close",
           r1.merge_gap_records([N1], ["NEW_F"], []), ["NEW_F", N1])
    chk.eq("nothing new leaves the coding exactly as it was",
           r1.merge_gap_records([P, F1, N1], [], []), [P, F1, N1])


def test_gap_round(chk):
    country = sorted(vc.VOCAB["country"])[0]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "G_01.txt"
        src.write_text(T_GAPS, encoding="utf-8")
        round1 = _gaps_round1("G_01")
        args = _args(out=td)

        # The coding call the gap call has to reproduce.
        coder = _Fake([_resp("\n".join(round1))])
        with _quiet():
            got1, _, _, _, _ = r1.code_with_retry(src, "G_01", country, "PROMPT", args, coder)
        chk.eq("(fixture) the first round is parsed back line for line", got1, round1)

        prov = _Fake(default=_gap_model(first={"G01": "code", "G02": "dismiss"},
                                        again={"G03": "dismiss"}))
        trace = {"windows": None, "retries": []}
        with _quiet() as out:
            lines, t_in, t_out, served, rep = r1.run_gap_round(
                src, "G_01", country, "PROMPT", args, prov, None, round1, None, 120,
                trace=trace)
        s = rep["summary"]
        chk.eq("one gap call, and one follow-up for the stretch left unanswered",
               len(prov.seen), 2)
        first, again = prov.seen
        chk.eq("the gap call is [user, model, user]", [m.role for m in first.messages],
               ["user", "assistant", "user"])
        chk("its first turn is byte for byte the first turn of the coding call",
            first.messages[0].content == coder.seen[0].messages[0].content)
        chk.eq("its model turn is that call's records, joined by newlines",
               first.messages[1].content, "\n".join(round1))
        turns = vc.parse_turns(T_GAPS)
        gaps, _ = r1.find_gaps(turns, r1._findings(round1), 120)
        text_of = {t.number: t.text for t in turns}
        listing = [r1.gap_line(g, text_of[g.turn], r1.printed_turns(T_GAPS)) for g in gaps]
        chk.eq("its last turn is the rendered gap message", first.messages[2].content,
               prompt_mod.gaps_message(listing))
        chk.eq("the follow-up continues the same conversation",
               [m.role for m in again.messages],
               ["user", "assistant", "user", "assistant", "user"])
        chk("... and lists only the stretch left unanswered",
            again.messages[-1].content == prompt_mod.gaps_message(listing[2:], reask=True))
        chk.eq("the summary counts every answer",
               {k: s[k] for k in ("listed", "coded", "dismissed", "unanswered",
                                  "findings_added", "outside_gap", "duplicates_dropped",
                                  "profiles_dropped", "min_chars", "outcome")},
               {"listed": 3, "coded": 1, "dismissed": 2, "unanswered": 0,
                "findings_added": 1, "outside_gap": 0, "duplicates_dropped": 0,
                "profiles_dropped": 0, "min_chars": 120, "outcome": "complete"})
        chk("coverage after the round is at least coverage before, and grew here",
            s["density_after"] > s["density_before"], (s["density_before"], s["density_after"]))
        new = json.loads(lines[3])
        chk.eq("the first round's lines are untouched and in place, the new finding after "
               "the last old one", lines[:3] + lines[4:], round1)
        chk.eq("the new finding's id continues its sub-question's numbering",
               new["finding_id"], f"G_01-{vc.SUBQ[0]}-02")
        chk("no gap_decision reaches the coding", all("gap_decision" not in l for l in lines))
        chk.eq("gap-call tokens are summed over both calls", (t_in, t_out), (80, 30))
        chk.eq("the per-gap rows carry offsets, an answer and a count, no text",
               [(g["gap_id"], g["turn"], g["answer"], g["findings_added"]) for g in rep["gaps"]],
               [("G01", 2, "coded", 1), ("G02", 6, "dismissed", 0), ("G03", 6, "dismissed", 0)])
        chk("one summary line is printed, counts and coverage only",
            "gap round: 3 listed — 1 coded, 2 dismissed, 0 unanswered; 1 finding(s) added; "
            "coverage 30% -> " in out.getvalue(), out.getvalue()[-400:])

        # -- asked once more, and no further -------------------------------------
        prov = _Fake(default=_gap_model(first={"G01": "dismiss"}, again={}))
        with _quiet():
            _, _, _, _, rep = r1.run_gap_round(src, "G_01", country, "PROMPT", args, prov,
                                               None, round1, None, 120)
        chk.eq("a stretch still unanswered after the follow-up is counted, not re-asked",
               (len(prov.seen), rep["summary"]["unanswered"], rep["summary"]["dismissed"]),
               (2, 2, 1))

        # -- a first answer with nothing in it -----------------------------------------
        prov = _Fake([_resp(""), _gap_model(first={"G01": "dismiss", "G02": "dismiss",
                                                   "G03": "dismiss"})])
        with _quiet():
            _, _, _, _, rep = r1.run_gap_round(src, "G_01", country, "PROMPT", args, prov,
                                               None, round1, None, 120)
        chk("an empty first answer is followed by the question as first asked — there is "
            "no answer to follow up on",
            [m.role for m in prov.seen[1].messages] == ["user", "assistant", "user"]
            and prov.seen[1].messages[-1].content == prompt_mod.gaps_message(listing)
            and rep["summary"]["dismissed"] == 3)

        # -- nothing to ask ----------------------------------------------------------------
        full = td / "FULL_02.txt"
        full.write_text(T_FULL, encoding="utf-8")
        prov = _Fake()
        whole = [_rec(record_type="finding", finding_id="FULL_02-1a-01", subq="1a", quote=S_A)]
        with _quiet() as out:
            got, t_in, _, _, rep = r1.run_gap_round(full, "FULL_02", country, "PROMPT", args,
                                                    prov, None, whole, None, 120)
        chk("a fully covered coding sends no gap call and is returned as it was",
            not prov.seen and got == whole and t_in is None and rep["summary"]["listed"] == 0
            and rep["summary"]["density_after"] == rep["summary"]["density_before"])

        # -- no coding to show: the gap message joins the first turn ------------------------
        prov = _Fake([_resp(_rec(record_type="gap_decision", gap_id="G01",
                                 decision="not_substantive"))])
        with _quiet():
            r1.code_with_retry(src, "G_01", country, "PROMPT", args, prov,
                               followup=r1.gap_followup([], "GAP MESSAGE"))
        chk("with no coding to show, the model turn is left out, not sent empty",
            [m.role for m in prov.seen[0].messages] == ["user"]
            and prov.seen[0].messages[0].content.endswith("\n\nGAP MESSAGE"))

        # -- the rest of the answer is sorted as classify_gap_response says -----------------
        extra = [_rec(record_type="profile"), _rec(record_type="finding", subq=vc.SUBQ[1],
                                                   finding_id="x", quote=S_D2[:80])]
        prov = _Fake(default=_gap_model(first={"G01": "dismiss", "G02": "dismiss",
                                               "G03": "dismiss"}, extra=extra))
        with _quiet() as out:
            lines, _, _, _, rep = r1.run_gap_round(src, "G_01", country, "PROMPT", args, prov,
                                                   None, round1, None, 120)
        chk.eq("a repeated profile and a duplicate finding are dropped, counted and said",
               (rep["summary"]["profiles_dropped"], rep["summary"]["duplicates_dropped"],
                lines), (1, 1, round1))
        chk("... with a '!' line each", "! 1 profile record(s)" in out.getvalue()
            and "! 1 new finding(s) repeated" in out.getvalue())

        # -- interrupted ------------------------------------------------------------------------
        prov = _Fake([KeyboardInterrupt()])
        with _quiet():
            lines, _, _, _, rep = r1.run_gap_round(src, "G_01", country, "PROMPT", args, prov,
                                                   None, round1, None, 120)
        chk("Ctrl-C keeps the first round and reports the round interrupted",
            lines == round1 and rep["interrupted"]
            and rep["summary"]["outcome"] == "interrupted at gap call 1 of 1"
            and rep["summary"]["unanswered"] == 3)

        # -- too long for the context: not sent, the coding kept ----------------------------
        prov = _Fake()
        with _quiet() as out:
            lines, _, _, _, rep = r1.run_gap_round(
                src, "G_01", country, "PROMPT", _args(out=td, max_tokens=100), prov,
                {"context": 1000}, round1, None, 120)
        chk("a gap call that cannot fit is not sent, and the finished coding survives it",
            not prov.seen and lines == round1 and rep["summary"]["unanswered"] == 3
            and "not sent" in rep["summary"]["outcome"], out.getvalue()[-300:])


def _distinct(tag, n):
    """n invented sentences, each unique, so every quote locates in one place only."""
    veg = ("leeks", "beans", "onions", "kale", "marrows", "carrots", "beets", "chard")
    return " ".join(f"In the {tag} bed, season {i + 1}, the {veg[i % 8]} on plot {tag}-{i + 1} "
                    f"needed {i + 3} watering cans each evening before the gate was locked."
                    for i in range(n))


T_WIN = (HEADER
         + "[001] Ada: Tell me about the north beds.\n"
         + f"[002] Bea: {_distinct('north', 8)}\n"
         + "[003] Ada: And the south?\n"
         + f"[004] Bea: {_distinct('south', 8)}\n"
         + "[005] Ada: And the east?\n"
         + f"[006] Bea: {_distinct('east', 12)}\n"
         + "[007] Ada: Thanks.\n")


def _first_sentence_coding(req):
    """A first round quoting only the first sentence of each respondent turn it was sent."""
    iid = re.search(r"(?m)^interview_id: (\S+)", req.messages[0].content).group(1)
    out = [_rec(record_type="profile", interview_id=iid)]
    for t in vc.parse_turns(_sent_transcript(req)):
        if t.role == "respondent":
            out.append(_rec(record_type="finding", interview_id=iid,
                            finding_id=f"{iid}-{vc.SUBQ[0]}-01", subq=vc.SUBQ[0],
                            quote=t.text.split(".")[0] + ".", quote_loc=f"turn {t.number:03d}"))
    return _resp("\n".join(out), p=100, o=50)


def test_gap_round_windowed(chk):
    country = sorted(vc.VOCAB["country"])[0]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "W_01.txt"
        src.write_text(T_WIN, encoding="utf-8")
        args = _args(out=td, window=2000)
        windows = r1.split_windows(T_WIN, 2000)
        chk("(fixture) the transcript is cut into several windows", len(windows) >= 2,
            len(windows))
        coder = _Fake(default=_first_sentence_coding)
        with _quiet():
            round1, _, _, _, oc = r1.code_one_windowed(src, "W_01", country, "PROMPT", args,
                                                       coder, None, 2000)
        prov = _Fake(default=_gap_model(first={f"G{i:02d}": "dismiss" for i in range(1, 40)}))
        with _quiet():
            lines, _, _, _, rep = r1.run_gap_round(src, "W_01", country, "PROMPT", args,
                                                   prov, None, round1, 2000, 120)
        turns = vc.parse_turns(T_WIN)
        gaps, _ = r1.find_gaps(turns, r1._findings(round1), 120)
        holding = [i for i, (_, a, b) in enumerate(windows) if any(a <= g.turn <= b for g in gaps)]
        chk.eq("one gap call per window that holds a gap, none asked again when all answered",
               len(prov.seen), len(holding))
        by_note = {re.search(r"call (\d+) of", r.messages[0].content).group(1): r
                   for r in coder.seen}
        ok_first, ok_prior, ok_listed = True, True, True
        for req, i in zip(prov.seen, holding):
            _, a, b = windows[i]
            ok_first &= req.messages[0].content == by_note[str(i + 1)].messages[0].content
            shown = [json.loads(l) for l in req.messages[1].content.splitlines()]
            ok_prior &= all(a <= int(re.search(r"\d+", r["quote_loc"]).group()) <= b
                            for r in shown if r["record_type"] == "finding")
            ok_prior &= (any(r["record_type"] == "profile" for r in shown) == (i == 0))
            ok_listed &= all(a <= int(t) <= b for _, t, _, _ in
                             _LISTED.findall(req.messages[-1].content))
        chk("each gap call re-sends exactly its window's first turn, note and excerpt",
            ok_first)
        chk("each shows the model only its own window's records, the profile in the first",
            ok_prior)
        chk("each lists only the stretches in its own window's turns", ok_listed)
        chk.eq("every stretch was answered, in whichever window it lies",
               (rep["summary"]["listed"], rep["summary"]["dismissed"]), (len(gaps), len(gaps)))
        chk.eq("dismissals alone leave the merged coding exactly as it was", lines, round1)
        chk("gap calls are labelled by window in their raw-file names",
            r1.plan_gap_calls(T_WIN, turns, round1, gaps, 2000)[-1].suffix
            == f".w{holding[-1] + 1}")
        one = r1.plan_gap_calls(T_WIN, turns, round1, gaps, 10 ** 6)
        chk("a transcript that fits in one window gets the unwindowed call",
            len(one) == 1 and one[0].text is None and one[0].window is None
            and one[0].prior == round1)


def test_gap_refusals(chk):
    ns = lambda **kw: Namespace(**{"fill_gaps": False, "fill_gaps_only": None,
                                   "gap_min_tokens": None, "scope": None, **kw})

    def refused(fn, *a):
        try:
            fn(*a)
        except SystemExit as e:
            return str(e)
        return None

    chk.eq("no gap flag is a gap round at 40 tokens, the default",
           r1.resolve_gaps(ns()), 40)
    chk.eq("... including for callers whose args lack the flags",
           r1.resolve_gaps(Namespace(scope=None)), 40)
    chk.eq("--no-gaps is no gap round", r1.resolve_gaps(ns(no_gaps=True)), None)
    chk.eq("a run with --scope has no gap round unless asked, and is not refused",
           r1.resolve_gaps(ns(scope="each")), None)
    chk("--no-gaps with --fill-gaps is refused",
        "contradicts" in (refused(r1.resolve_gaps, ns(no_gaps=True, fill_gaps=True)) or ""))
    chk("--no-gaps with --fill-gaps-only is refused",
        "--fill-gaps-only" in (refused(r1.resolve_gaps,
                                       ns(no_gaps=True, fill_gaps_only=Path("x"))) or ""))
    chk.eq("--fill-gaps defaults to 40 tokens", r1.resolve_gaps(ns(fill_gaps=True)), 40)
    chk.eq("--fill-gaps-only implies the round", r1.resolve_gaps(ns(fill_gaps_only=Path("x"))),
           40)
    chk.eq("--gap-min-tokens is taken as given", r1.resolve_gaps(ns(fill_gaps=True,
                                                                     gap_min_tokens=25)), 25)
    chk("--gap-min-tokens with --no-gaps is refused",
        "--no-gaps" in (refused(r1.resolve_gaps, ns(gap_min_tokens=25, no_gaps=True)) or ""))
    chk("--gap-min-tokens with --scope (no round) is refused",
        "--scope" in (refused(r1.resolve_gaps, ns(gap_min_tokens=25, scope="each")) or ""))
    chk("--gap-min-tokens 0 is refused",
        "1 or more" in (refused(r1.resolve_gaps, ns(fill_gaps=True, gap_min_tokens=0)) or ""))
    chk("--fill-gaps with --scope is refused, saying why",
        "--scope" in (refused(r1.resolve_gaps, ns(fill_gaps=True, scope="each")) or ""))

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        a = td / "coded"
        a.mkdir()
        for label, out in (("the same path", a),
                           ("the same folder spelled through ..", a / ".." / "coded"),
                           ("the same folder by a relative path",
                            Path(os.path.relpath(a, Path.cwd())))):
            msg = refused(r1.check_gap_source, a, out)
            chk(f"--fill-gaps-only refuses --out as {label}",
                msg is not None and "same folder" in msg and "--fill-gaps-only" in msg, msg)
        chk("... and a FROM_DIR that does not exist",
            "no such folder" in (refused(r1.check_gap_source, td / "nope", td / "b") or ""))
        chk.eq("a different --out is accepted", r1.check_gap_source(a, td / "b"), a)

        # What FROM_DIR's manifest says, and what is said when this run differs.
        (a / "_run_manifest.json").write_text(json.dumps(
            {"model": "vendor/other", "prompt_sha256": "a" * 64,
             "study_config_sha256": vc.STUDY.sha256, "window_chars": 8000}), encoding="utf-8")
        me = Namespace(name="openrouter", model="vendor/live")
        with _quiet() as out:
            got = r1.gap_source_provenance(a, me, "b" * 64, None)
        said = out.getvalue()
        chk.eq("derived_from records FROM_DIR's folder, model, prompt and study",
               got, {"folder": str(a), "model": "vendor/other", "prompt_sha256": "a" * 64,
                     "study_config_sha256": vc.STUDY.sha256})
        chk("a different model is warned about", "! " in said and "vendor/other" in said
            and "vendor/live" in said)
        chk("a different prompt is warned about, naming the file that pins the original",
            "different prompt" in said and "_prompt_used.md" in said)
        chk("the same study raises nothing", "different study" not in said)
        chk("a different window size is warned about", "windows of ~8,000 characters" in said)
        (a / "_run_manifest.json").unlink()
        with _quiet() as out:
            got = r1.gap_source_provenance(a, me, "b" * 64, None)
        chk("no manifest in FROM_DIR is said, and recorded as unknown",
            "no readable _run_manifest.json" in out.getvalue() and got["model"] is None)


def test_gap_round_through_main(chk):
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
    country = sorted(vc.VOCAB["country"])[0]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tdir = td / "prepared"
        tdir.mkdir()
        (tdir / "GAP_01.txt").write_text(T_GAPS, encoding="utf-8")
        (tdir / "FULL_02.txt").write_text(T_FULL, encoding="utf-8")
        base = ["--transcripts", str(tdir), "--provider", "openrouter", "--model",
                "vendor/live", "--sleep", "0", "--country", country]
        if SCAFFOLD:
            # --all-studies runs this under the template config, which stage 1
            # refuses by design. The refusal is the thing to assert there.
            prov = _Fake()
            _, exc = _run_main(base + ["--out", str(td / "refused")], prov)
            chk("a run under the template study is refused before anything is written",
                exc is not None and "TEMPLATE config" in str(exc)
                and not (td / "refused").exists() and not prov.seen, str(exc)[:300])
            return
        model = lambda: _Fake(default=_gap_model(first={"G01": "code", "G02": "dismiss"},
                                                 again={"G03": "dismiss"},
                                                 coding=_fixed_coding))

        # -- ON by default: windows of 8000 and a gap round ---------------------------
        dflt = td / "defaults"
        prov_d = model()
        out, exc = _run_main(base + ["--out", str(dflt)], prov_d, old_defaults=False)
        man = json.loads((dflt / "_run_manifest.json").read_text(encoding="utf-8"))
        chk.eq("with no flags at all: windows of 8000 and a gap round, recorded as such",
               (exc, man["window_chars"], man["fill_gaps"] is not None,
                all(r["gap_round"] for r in man["interviews"])),
               (None, 8000, True, True))
        chk("... and the gap round wrote its sidecar", bool(list(dflt.glob("*.gaps.json"))))

        # -- --no-gaps: no round ------------------------------------------------------
        plain = td / "plain"
        prov_plain = model()
        out, exc = _run_main(base + ["--out", str(plain)], prov_plain)
        man = json.loads((plain / "_run_manifest.json").read_text(encoding="utf-8"))
        chk.eq("with --no-gaps: one call per interview, no gap round, no sidecar",
               (len(prov_plain.seen), man["fill_gaps"], man["derived_from"],
                [r["gap_round"] for r in man["interviews"]], sorted(plain.glob("*.gaps.json"))),
               (2, None, None, [None, None], []))
        chk("... and no gap line is printed", "gap round" not in out and "gaps:" not in out)

        # -- refusals cost nothing and write nothing ---------------------------------------
        for extra, word in ((["--gap-min-tokens", "30", "--no-gaps"], "--no-gaps"),
                            (["--fill-gaps", "--scope", "each"], "--scope"),
                            (["--fill-gaps", "--gap-min-tokens", "0"], "1 or more")):
            prov = _Fake()
            _, exc = _run_main(base + ["--out", str(td / "refused")] + extra, prov)
            chk(f"{' '.join(extra)} is refused before anything is written or sent",
                exc is not None and word in str(exc) and not (td / "refused").exists()
                and not prov.seen, str(exc)[:200])

        # -- --fill-gaps -------------------------------------------------------------------
        filled = td / "filled"
        prov = prov_filled = model()
        out, exc = _run_main(base + ["--out", str(filled), "--fill-gaps"], prov)
        man = json.loads((filled / "_run_manifest.json").read_text(encoding="utf-8"))
        rows = {r["interview_id"]: r for r in man["interviews"]}
        gr = rows["GAP_01"]["gap_round"]
        chk.eq("the manifest records the gap round's setting", man["fill_gaps"],
               {"min_tokens": 40})
        chk.eq("each row carries its gap round's summary",
               set(gr), {"listed", "coded", "dismissed", "unanswered", "findings_added",
                         "outside_gap", "duplicates_dropped", "profiles_dropped",
                         "density_before", "density_after", "min_chars", "outcome"})
        chk.eq("... with the counts of what happened",
               (gr["listed"], gr["coded"], gr["dismissed"], gr["unanswered"],
                gr["findings_added"]), (3, 1, 2, 0, 1))
        chk("density_after >= density_before when findings are added",
            gr["density_after"] >= gr["density_before"] and gr["findings_added"] > 0)
        chk.eq("an interview with nothing uncovered lists nothing",
               rows["FULL_02"]["gap_round"]["listed"], 0)
        chk.eq("the coding call itself is byte-identical to the one sent without the flag",
               [[m.content for m in r.messages] for r in prov.seen
                if "gap_decision" not in r.messages[-1].content],
               [[m.content for m in r.messages] for r in prov_plain.seen])
        chk.eq("gap-call tokens are added to the interview's own total",
               rows["GAP_01"]["tokens"], {"prompt": 100 + 40 + 40, "output": 50 + 15 + 15})
        recs = [json.loads(l) for l in
                (filled / "GAP_01.jsonl").read_text(encoding="utf-8").splitlines()]
        fids = [r["finding_id"] for r in recs if r["record_type"] == "finding"]
        chk.eq("the coding on disk keeps its first-round ids and continues them",
               fids, [f"GAP_01-{vc.SUBQ[0]}-01", f"GAP_01-{vc.SUBQ[1]}-01",
                      f"GAP_01-{vc.SUBQ[0]}-02"])
        chk("... and holds no gap_decision", all(r["record_type"] != "gap_decision"
                                                 for r in recs))
        chk.eq("the row's counts describe the merged coding",
               (rows["GAP_01"]["records"], rows["GAP_01"]["findings"]), (5, 3))
        side_text = (filled / "GAP_01.gaps.json").read_text(encoding="utf-8")
        side = json.loads(side_text)
        turns = vc.parse_turns(T_GAPS)
        gaps, _ = r1.find_gaps(turns, r1._findings(_gaps_round1("GAP_01")), 120)
        chk.eq("the sidecar lists every stretch by offset",
               [(g["gap_id"], g["turn"], g["start"], g["end"], g["chars"]) for g in side["gaps"]],
               [(g.gap_id, g.turn, g.start, g.end, g.chars) for g in gaps])
        chk.eq("... each with exactly its answer and count beside the offsets",
               [set(g) for g in side["gaps"]],
               [{"gap_id", "turn", "start", "end", "chars", "answer", "findings_added"}] * 3)
        chk.eq("... and the same summary as the manifest row", side["summary"], gr)
        text_of = {t.number: t.text for t in turns}
        man_text = (filled / "_run_manifest.json").read_text(encoding="utf-8")
        leaked = [w for w in LEAK_WORDS if w in side_text or w in man_text]
        leaked += [g.gap_id for g in gaps if text_of[g.turn][g.start:g.end][:30] in side_text]
        chk("no transcript text reaches the sidecar or the manifest", not leaked, leaked)
        chk("a one-line gap summary is printed per interview",
            "gap round: 3 listed — 1 coded, 2 dismissed, 0 unanswered" in out
            and "gap round: no stretch" in out, out[-900:])

        # -- mixing gap-filled and not in one folder --------------------------------------
        prov = _Fake()
        out, exc = _run_main(base + ["--out", str(filled)], prov)
        chk("a folder gap-filled before is warned about when this run is not",
            "different gap round (a gap round listing stretches of 40+ tokens vs no gap "
            "round)" in out, out[:900])
        chk("... and the skip line says the existing coding had a different gap round",
            "DIFFERENT GAP ROUND, so --fill-gaps has no effect on it" in out, out[:1500])
        chk("... and nothing is sent", not prov.seen)
        prov = _Fake()
        out, exc = _run_main(base + ["--out", str(filled), "--fill-gaps"], prov)
        chk("the same gap round raises no warning", "different gap round" not in out)

        # -- a recode without the round takes its stale sidecar with it -----------------------
        recoded = td / "recoded"
        _run_main(base + ["--out", str(recoded), "--fill-gaps", "--only", "GAP_01"], model())
        chk("(fixture) the gap-filled folder has its sidecar", (recoded / "GAP_01.gaps.json").exists())
        out, exc = _run_main(base + ["--out", str(recoded), "--force", "--only", "GAP_01"],
                             model())
        chk("a --force recode without --fill-gaps removes the sidecar describing the old "
            "coding, and says so",
            not (recoded / "GAP_01.gaps.json").exists()
            and "removed GAP_01.gaps.json" in out, out[-600:])

        # -- a partial coding gets no gap round ------------------------------------------------
        part = td / "partial"
        cut = _resp(_rec(record_type="finding", subq=vc.SUBQ[0], finding_id="x-01",
                         quote=S_A), "other", "content_filter")
        prov = _Fake(default=_gap_model(coding=lambda req: cut))
        out, exc = _run_main(base + ["--out", str(part), "--fill-gaps", "--only", "GAP_01"],
                             prov)
        row = json.loads((part / "_run_manifest.json").read_text(encoding="utf-8"))["interviews"][0]
        chk("a coding that did not complete is not gap-filled, and the note says why",
            len(prov.seen) == 1 and "no gap round — the coding did not complete" in out
            and row["gap_round"] == {"skipped": f"the coding did not complete "
                                                f"({row['outcome']})"}
            and (part / "GAP_01.jsonl.incomplete").exists()
            and not (part / "GAP_01.gaps.json").exists(), out[-600:])

        # -- --fill-gaps-only ----------------------------------------------------------------
        (tdir / "NEW_03.txt").write_text(T_SHORT, encoding="utf-8")
        derived = td / "derived"
        prov = model()
        out, exc = _run_main(base + ["--out", str(derived), "--fill-gaps-only", str(plain)],
                             prov)
        chk("--fill-gaps-only sends gap calls and no coding call",
            prov.seen and all("gap_decision" in r.messages[-1].content for r in prov.seen))
        chk.eq("... and writes the same merged coding as --fill-gaps did in one run",
               (derived / "GAP_01.jsonl").read_text(encoding="utf-8"),
               (filled / "GAP_01.jsonl").read_text(encoding="utf-8"))
        chk.eq("... from the same gap-call messages, byte for byte",
               [[m.content for m in r.messages] for r in prov.seen],
               [[m.content for m in r.messages] for r in prov_filled.seen
                if "gap_decision" in r.messages[-1].content])
        chk("... leaving FROM_DIR's coding as it was",
            (plain / "GAP_01.jsonl").read_text(encoding="utf-8").count("\n") == 4)
        dman = json.loads((derived / "_run_manifest.json").read_text(encoding="utf-8"))
        pman = json.loads((plain / "_run_manifest.json").read_text(encoding="utf-8"))
        chk.eq("the manifest says what it was derived from",
               dman["derived_from"], {"folder": str(plain), "model": pman["model"],
                                      "prompt_sha256": pman["prompt_sha256"],
                                      "study_config_sha256": pman["study_config_sha256"]})
        drows = {r["interview_id"]: r for r in dman["interviews"]}
        chk.eq("its rows carry the gap round's own tokens only",
               drows["GAP_01"]["tokens"], {"prompt": 80, "output": 30})
        chk("an interview FROM_DIR holds no coding of is skipped with a note",
            "holds no finished coding of NEW_03" in out and "NEW_03" not in drows
            and not (derived / "NEW_03.jsonl").exists(), out[-800:])
        chk("the same model, prompt and study raise no warning",
            "was coded by" not in out and "different prompt" not in out)

        before = (plain / "_prompt_used.md").read_text(encoding="utf-8")
        prov = _Fake()
        _, exc = _run_main(base + ["--out", str(plain), "--fill-gaps-only", str(plain)], prov)
        chk("--fill-gaps-only into its own FROM_DIR is refused before anything is sent "
            "or rewritten",
            exc is not None and "same folder" in str(exc) and not prov.seen
            and (plain / "_prompt_used.md").read_text(encoding="utf-8") == before)

        dry = td / "dry"
        prov = _Fake()
        out, exc = _run_main(base + ["--out", str(dry), "--fill-gaps-only", str(plain),
                                     "--dry-run"], prov)
        chk("--fill-gaps-only --dry-run estimates the gap calls from the coding on disk",
            "would list 3 stretch(es) in 1 gap call(s)" in out
            and "would list 0 stretch(es) in 0 gap call(s)" in out
            and not prov.seen and not dry.exists(), out[-900:])


def test_analyze_passthrough(chk):
    import analyze as az
    names = ("load_settings", "study_config", "require_model", "guard_approvals",
             "out_root", "stage", "PREPARED", "REGISTER")
    saved = {n: getattr(az, n) for n in names}
    seen = []

    class _Stop(Exception):
        pass

    def fake_stage(args_list, **kw):
        seen.append([str(a) for a in args_list])
        raise _Stop

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        prep = td / "prepared"
        prep.mkdir()
        (prep / "X_01.txt").write_text("[001] Ada: invented.\n", encoding="utf-8")
        cfg = td / "study.json"
        cfg.write_text("{}", encoding="utf-8")
        try:
            az.load_settings = lambda: {"title": "t", "study_folder": "t"}
            az.study_config = lambda s: cfg
            az.require_model = lambda m: None
            az.guard_approvals = lambda s, c: None
            az.out_root = lambda s, m: td / "out"
            az.stage = fake_stage
            az.PREPARED, az.REGISTER = prep, td / "register.csv"

            def built(argv):
                seen.clear()
                with _quiet():
                    try:
                        # _main, the dispatcher: main() turns any exception into
                        # a plain-language message and a work/last_error.txt,
                        # which would swallow the _Stop this test raises.
                        az._main(argv)
                    except _Stop:
                        pass
                return seen[0] if seen else None

            # The stage-1 command cmd_run builds when none of the optional flags is given.
            today = ["code_interviews.py", "--transcripts", str(prep), "--out",
                     str(td / "out" / "coded"), "--register", str(td / "register.csv"),
                     "--profile", "m"]
            chk.eq("with no new flag, the stage-1 command is exactly today's",
                   built(["run", "--model", "m"]), today)
            chk.eq("... and so with the plain flags",
                   built(["run", "--model", "m", "--only", "X_01", "--scope", "each",
                          "--force"]),
                   today + ["--only", "X_01", "--scope", "each", "--force"])
            chk.eq("the flags are passed through, before --force",
                   built(["run", "--model", "m", "--window", "8000", "--fill-gaps",
                          "--gap-min-tokens", "30", "--retry-empty", "2", "--force"]),
                   today + ["--window", "8000", "--fill-gaps", "--gap-min-tokens", "30",
                            "--retry-empty", "2", "--force"])
            chk.eq("each is passed alone, and an explicit 0 is passed as given",
                   [built(["run", "--model", "m", "--fill-gaps"])[len(today):],
                    built(["run", "--model", "m", "--retry-empty", "0"])[len(today):],
                    built(["run", "--model", "m", "--window", "3000"])[len(today):]],
                   [["--fill-gaps"], ["--retry-empty", "0"], ["--window", "3000"]])
            seen.clear()
            _call_quiet(lambda: az.cmd_run(Namespace(model="m", only=None, scope=None,
                                                     force=False)), _Stop)
            chk.eq("a Namespace without the optional fields builds the plain command",
                   seen[0] if seen else None, today)
        finally:
            for n, v in saved.items():
                setattr(az, n, v)


def test_api_failure_retry(chk):
    """A call that fails at the endpoint is sent once more, unchanged.

    The Bologna example lost its longest interview this way: a 504 from the
    host on the first window, nothing re-asked it, and the interview was parked
    as .incomplete and left out of every later stage.
    """
    print("\nstage 1 — a call that fails at the endpoint is asked once more")
    chk("an aggregator's 504 in a 200 body is an API failure",
        r1.api_failure("incomplete: finish=NO_CHOICE 504 The operation was aborted"))
    chk("... so is an empty choices list", r1.api_failure(
        "incomplete: finish=NO_CHOICE no choices in response"))
    chk("... and a provider error after its own retries, 5xx or a dropped line",
        r1.api_failure("aborted after round 0: HTTP 503: upstream unavailable")
        and r1.api_failure("aborted after round 0: RemoteDisconnected: closed"))
    chk("a 4xx is not: credits, a wrong model id or a refusal fail the same way again",
        not r1.api_failure("incomplete: finish=NO_CHOICE 402 Insufficient credits")
        and not r1.api_failure("aborted after round 0: HTTP 404: no such model")
        and not r1.api_failure("aborted after round 2: HTTP 400: bad request"))
    chk("a rate limit (429) IS one: waiting mends it",
        r1.api_failure("aborted after round 0: HTTP 429: temporarily rate-limited upstream")
        and r1.rate_limited("aborted after round 0: HTTP 429: temporarily rate-limited")
        and r1.api_failure("incomplete: finish=NO_CHOICE 429 rate limited"))
    chk("... and is told apart from the 4xx that are not",
        not r1.rate_limited("aborted after round 0: HTTP 402: credits")
        and not r1.rate_limited("aborted after round 0: HTTP 503: unavailable"))
    chk("an answer that stopped for the model's own reasons is not",
        not r1.api_failure("incomplete: finish=length")
        and not r1.api_failure("incomplete: finish=REASONING_ONLY") and
        not r1.api_failure("complete"))

    good = _rec(record_type="finding", finding_id="R_01-1a-01", subq="1a", quote="q")
    fail504 = _resp("", "error", "NO_CHOICE 504 The operation was aborted", p=None, o=None)
    keep_wait, keep_rate = r1.API_RETRY_WAIT_S, r1.RATE_LIMIT_WAIT_S
    r1.API_RETRY_WAIT_S = r1.RATE_LIMIT_WAIT_S = 0
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "R_01.txt"
            src.write_text(T_SHORT, encoding="utf-8")

            prov = _Fake([fail504, _resp(good)])
            trace = {"windows": None, "retries": []}
            with _quiet() as out:
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td, seed=7), prov, trace=trace)
            chk.eq("a 504 is asked once more, with no --retry-empty, and the answer kept",
                   (lines, outcome, len(prov.seen)), ([good], "complete", 2))
            chk.eq("... the same request, the same seed: the failure was the host's",
                   ([r.seed for r in prov.seen],
                    prov.seen[0].messages[-1].content == prov.seen[1].messages[-1].content),
                   ([7, 7], True))
            chk.eq("... both attempts recorded, the first with why it was repeated",
                   [(a["attempt"], a.get("retried_because")) for a in trace["retries"]],
                   [(1, "api_failure"), (2, None)])
            chk("... and the log says it was the host, not the model",
                "failed at the endpoint" in out.getvalue(), out.getvalue())

            prov = _Fake([fail504, fail504])
            with _quiet() as out:
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td), prov)
            chk.eq("only once: a second failure is the outcome",
                   (lines, len(prov.seen), outcome.startswith("incomplete: finish=NO_CHOICE")),
                   ([], 2, True))
            chk("... and the log says to re-run that interview later",
                "failed again" in out.getvalue(), out.getvalue())

            prov = _Fake([_resp("", "error", "NO_CHOICE 402 Insufficient credits")])
            with _quiet():
                r1.code_with_retry(src, "R_01", "PL", "PROMPT", _args(out=td), prov)
            chk.eq("a 402 is not retried", len(prov.seen), 1)

            limited = pv.ProviderError("HTTP 429: temporarily rate-limited upstream")
            prov = _Fake([limited, limited, _resp(good)])
            trace = {"windows": None, "retries": []}
            with _quiet():
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td), prov, trace=trace)
            chk.eq("a rate-limited call is asked twice more, and the answer kept",
                   (lines, outcome, len(prov.seen),
                    [a.get("retried_because") for a in trace["retries"]]),
                   ([good], "complete", 3, ["rate_limit", "rate_limit", None]))
            prov = _Fake([limited, limited, limited])
            with _quiet():
                lines, _, _, _, _ = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td), prov)
            chk.eq("... and no more than twice", (lines, len(prov.seen)), ([], 3))

            prov = _Fake([pv.ProviderError("HTTP 503: upstream unavailable"), _resp(good)])
            with _quiet():
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td), prov)
            chk.eq("a provider error after its own retries is asked once more too",
                   (lines, outcome, len(prov.seen)), ([good], "complete", 2))

            prov = _Fake([_resp(good, "length"), pv.ProviderError("HTTP 503: gone")])
            with _quiet():
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td), prov)
            chk.eq("a call that returned findings before failing is NOT re-asked: what "
                   "it returned is kept and the coding stays incomplete",
                   (lines, len(prov.seen), outcome.startswith("aborted")), ([good], 2, True))

            prov = _Fake([fail504, _resp(""), _resp(good)])
            with _quiet():
                lines, _, _, _, outcome = r1.code_with_retry(
                    src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=1, seed=40), prov)
            chk.eq("the API retry is not counted against --retry-empty",
                   (lines, len(prov.seen), [r.seed for r in prov.seen]),
                   ([good], 3, [40, 40, 41]))

            lsrc = td / "L_01.txt"
            lsrc.write_text(T_LONG, encoding="utf-8")
            k = len(r1.split_windows(T_LONG, 2000))
            prov = _Fake([fail504], default=_coding_reply)
            with _quiet():
                _, _, _, _, outcome = r1.code_one_windowed(
                    lsrc, "L_01", "PL", "PROMPT", _args(out=td, window=2000), prov, None,
                    2000)
            chk.eq("a window lost to a 504 is asked again, and the interview completes",
                   (outcome, len(prov.seen)), ("complete", k + 1))
            chk.eq("... the retry is sent the same window",
                   _sent_transcript(prov.seen[1]), _sent_transcript(prov.seen[0]))
    finally:
        r1.API_RETRY_WAIT_S, r1.RATE_LIMIT_WAIT_S = keep_wait, keep_rate


def test_fail_fast(chk):
    """A host that refuses every request stops the run after two interviews.

    A degraded host that answers every call with a 400 must not let the run go
    on through all eight interviews of both replicates.
    """
    print("\nstage 1 — a dead endpoint stops the run")
    if SCAFFOLD:
        return
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
    country = sorted(vc.VOCAB["country"])[0]
    dead = pv.ProviderError("HTTP 400: The input is longer than the model's context length")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tdir = td / "prepared"
        tdir.mkdir()
        for name in ("A_01", "B_02", "C_03"):
            (tdir / f"{name}.txt").write_text(T_SHORT, encoding="utf-8")
        base = ["--transcripts", str(tdir), "--provider", "openrouter", "--model",
                "vendor/live", "--sleep", "0", "--country", country]

        prov = _Fake(default=dead)
        out, exc = _run_main(base + ["--out", str(td / "dead")], prov)
        man = json.loads((td / "dead" / "_run_manifest.json").read_text(encoding="utf-8"))
        chk("two interviews no request reached stop the run, with a non-zero exit",
            exc is not None and exc.code not in (0, None)
            and "2 interviews in a row" in str(exc), str(exc)[:300])
        chk.eq("... the third is never sent",
               sorted({_iid(r) for r in prov.seen}), ["A_01", "B_02"])
        chk.eq("... and the manifest already records the two that failed",
               [r["interview_id"] for r in man["interviews"]], ["A_01", "B_02"])
        chk("... and the message says it is the endpoint, not the transcripts",
            "endpoint refusing requests" in str(exc), str(exc)[:300])

        prov = _Fake([dead, _coding_reply, dead])
        out, exc = _run_main(base + ["--out", str(td / "flaky")], prov)
        chk("one failure between successes does not stop the run",
            exc is None and sorted({_iid(r) for r in prov.seen}) == ["A_01", "B_02", "C_03"],
            (str(exc)[:200], [_iid(r) for r in prov.seen]))

        prov = _Fake(default=_resp(""))
        out, exc = _run_main(base + ["--out", str(td / "empty")], prov)
        chk("a model that answers and codes nothing is not a dead endpoint",
            exc is None and len({_iid(r) for r in prov.seen}) == 3,
            (str(exc)[:200], len(prov.seen)))


def _iid(req) -> str:
    return re.search(r"(?m)^interview_id: (\S+)", req.messages[-1].content).group(1)


def test_retry_evidence_kept(chk):
    """Found in review: three ways --retry-empty lost or wasted what a failed call sent.

    Each case is checked against the default too, so the fix is seen to leave a
    run without --retry-empty exactly as it was.
    """
    good = _rec(record_type="finding", finding_id="R_01-1a-01", subq="1a", quote="q")
    capped = lambda: [_resp(_rec(record_type="profile"), "length"),
                      _resp("REASONING RAN TO THE CAP", "length")]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "R_01.txt"
        src.write_text(T_SHORT, encoding="utf-8")

        # -- a profile, then nothing: discarded as empty, so its raw must be kept --
        prov = _Fake([*capped(), _resp(good)])
        with _quiet():
            lines, _, _, _, outcome = r1.code_with_retry(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=1), prov)
        raw = td / "R_01.raw.txt"
        chk("(fixture) the capped attempt is retried and the retry kept",
            len(prov.seen) == 3 and lines == [good] and outcome == "complete",
            (len(prov.seen), outcome))
        chk("an attempt discarded as empty keeps its raw response even though it "
            "returned a profile — every round of it",
            raw.exists() and "REASONING RAN TO THE CAP" in raw.read_text(encoding="utf-8")
            and "round 1: content" in raw.read_text(encoding="utf-8"),
            sorted(p.name for p in td.glob("*raw*")))
        raw.unlink()
        prov = _Fake(capped())
        with _quiet():
            lines, _, _, _, outcome = r1.code_with_retry(src, "R_01", "PL", "PROMPT",
                                                         _args(out=td), prov)
        chk("... while without --retry-empty the same answer is kept as records, with no "
            "raw file, exactly as before",
            len(lines) == 1 and outcome.startswith("incomplete")
            and not list(td.glob("*raw*")), sorted(p.name for p in td.glob("*raw*")))
        prov = _Fake([_resp(good, "length"), _resp("CUT", "length")])
        with _quiet():
            r1.code_with_retry(src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=1), prov)
        chk("... and an attempt kept for its findings writes no raw file under the flag either",
            len(prov.seen) == 2 and not list(td.glob("*raw*")))

        # -- scopes: each empty scope's response under its own name ------------------
        # subq is a code in the unit, not the unit id; see the scoped run above.
        units = [str(u) for u in prompt_mod._split_units(vc.STUDY)[0]][:2]
        code_in = lambda u: vc.GUIDE.codes_in(u)[0] if u in vc.GUIDE.sections else u
        unit_rec = lambda u: _resp(_rec(record_type="finding", subq=code_in(u),
                                        finding_id=f"R_01-{code_in(u)}-01", quote="q"))
        prov = _Fake([_resp("scope one, first try"), unit_rec(units[0]),
                      _resp("scope two, first try"), unit_rec(units[1])])
        with _quiet():
            _, _, _, _, outcome = r1.code_one_scoped(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=1), prov, None,
                [[units[0]], [units[1]]])
        names = {p.name: p.read_text(encoding="utf-8") for p in td.glob("*raw*")}
        chk("under --retry-empty an empty scope's raw response is not overwritten by the "
            "next scope's",
            "scope one" in names.get("R_01.raw.s1.txt", "")
            and "scope two" in names.get("R_01.raw.s2.txt", "") and outcome == "complete",
            {k: v[:50] for k, v in names.items()})
        for p in td.glob("*raw*"):
            p.unlink()
        prov = _Fake([_resp("scope one, only try"), _resp("scope two, only try")])
        with _quiet():
            r1.code_one_scoped(src, "R_01", "PL", "PROMPT", _args(out=td), prov, None,
                               [[units[0]], [units[1]]])
        chk.eq("... while a scoped run without the flag names its raw file as it always did",
               sorted(p.name for p in td.glob("*raw*")), ["R_01.raw.txt"])

        # -- a gap call's dismissals are answers, not an empty call --------------------
        dec = _rec(record_type="gap_decision", gap_id="G01", decision="not_substantive")
        prov = _Fake([_resp(dec, "other", "content_filter"), _resp(good)])
        with _quiet():
            lines, _, _, _, outcome = r1.code_with_retry(
                src, "R_01", "PL", "PROMPT", _args(out=td, retry_empty=2), prov,
                followup=r1.gap_followup([good], "GAP MESSAGE"))
        chk("a gap call cut off after its dismissals is not retried, and they are kept",
            len(prov.seen) == 1 and lines == [dec] and outcome.startswith("incomplete"),
            (len(prov.seen), lines, outcome))
        chk("a gap_decision line counts as an answer only where a gap call asks for one",
            r1.empty_call([dec], "incomplete: finish=length")
            and not r1.empty_call([dec], "incomplete: finish=length",
                                  ("finding", "gap_decision")))


def _call_quiet(fn, stop):
    with _quiet():
        try:
            fn()
        except stop:
            pass


def run_all(chk):
    """Every test in this file, in order. fixtures_test.py calls this too, so
    `python3 fixtures_test.py` still covers the whole pipeline in one command."""
    test_split_windows(chk)
    test_window_prompt(chk)
    test_prompt_shas_unchanged(chk)
    test_merge_windows(chk)
    test_windowed_calls(chk)
    test_retry_empty(chk)
    test_retry_evidence_kept(chk)
    test_api_failure_retry(chk)
    test_fail_fast(chk)
    test_refusals(chk)
    test_manifest_and_guards(chk)
    test_gap_message(chk)
    test_next_command(chk)
    test_pinned_prompt(chk)
    test_sa_sc_config(chk)
    test_served_build(chk)
    test_classify_gap_response(chk)
    test_gap_ids_and_merge(chk)
    test_gap_round(chk)
    test_gap_round_windowed(chk)
    test_gap_refusals(chk)
    test_gap_round_through_main(chk)
    test_analyze_passthrough(chk)


def main():
    chk = Check()
    run_all(chk)
    print()
    if chk.failed:
        print(f"{len(chk.failed)} check(s) FAILED:")
        for n in chk.failed:
            print(f"  - {n}")
        sys.exit(1)
    print("all stage 1 window/retry/gap-round tests pass")


if __name__ == "__main__":
    main()
