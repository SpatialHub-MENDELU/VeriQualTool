#!/usr/bin/env python3
"""
fixtures_test_compare.py — tests for stage 2.5's scorecard and its three
comparison fixes.

Every transcript, quotation and span here is invented in this file. Nothing
reads a corpus, a coding or a reference from disk except the few temporary files
a test writes itself, and no pipeline stage is run: the functions are imported
and called.

What is covered:

  the scorecard     the 2x2 arithmetic, Q / odds ratio / specificity and their
                    undefined cases, alpha beside its chance value and ceiling,
                    the how-cut figures on a hand-worked interview, pooled
                    against averaged, the interview bootstrap
  content           adjusted mutual information against an exhaustive
                    enumeration, and its permutation null
  the three fixes   two findings sharing an id, a human segment in an
                    interviewer turn, and one that locates nowhere — or runs
                    across turns and is cut exactly at their boundaries
  the outputs       the --per-interview CSV, the printed report's order and
                    legend, and every key reference_stats returned before
  arms              --arm's statistics on invented numbers (the exact sign
                    test, the interview bootstrap, the pooled replicate SD, the
                    noise verdict with and without replicates), which interviews
                    are paired and why the rest are not, the command-line
                    refusals, the manifest warnings, and two arms of two
                    replicates each written to a temporary folder and read back
  the union         an arm's replicates read as one coding: which segments they
                    agree on finding, worked on paper, and the pooled coding
                    beside one run

    python3 fixtures_test_compare.py
"""

import contextlib
import csv
import io
import itertools
import json
import math
import os
import sys
import tempfile
from pathlib import Path

# The same study fixtures_test.py pins, and for the same reason: an unset
# STUDY_CONFIG resolves to the template config, which the stages refuse.
os.environ.setdefault("STUDY_CONFIG",
                      str(Path(__file__).resolve().parent / "studies" / "example" / "study.json"))

import core as vc
import compare as cmp
from fixtures_test import Check

# An invented interview. Only its shape matters: interviewer turns between
# respondent turns, and sentences long enough to quote.
TRANSCRIPT = """# respondent: R_01

[001] Interviewer: How did the change begin for your team?

[002] R_01: It began with one spreadsheet that nobody trusted, and then a second one that everybody copied.

[003] Interviewer: What happened after that?

[004] R_01: We argued for a month about which numbers were real, and in the end the finance office decided for us.

[005] Interviewer: And today?

[006] R_01: Today there is one shared table, and people complain about it far less than they used to.
"""

Q2 = "It began with one spreadsheet that nobody trusted"
Q4 = "We argued for a month about which numbers were real"
Q6 = "Today there is one shared table"

# The base keys of reference_stats' result. A caller written against the dict —
# the --csv writer, the JSON, anyone's notebook — relies on each of them.
PRE_EXISTING_KEYS = [
    "interviews_compared", "human_segments", "human_matched", "recall_pct",
    "model_findings", "model_matched", "precision_pct", "code_pairs", "code_agree",
    "code_agree_pct", "confusion", "human_text_chars", "model_text_chars",
    "shared_text_chars", "text_coverage_pct", "text_precision_pct",
    "mean_segment_coverage_pct", "segment_coverage", "median_human_segment_chars",
    "median_model_quote_chars", "spans_without_offsets", "alpha_continuum_chars",
    "alpha_human_chars", "alpha_model_chars", "alpha_shared_chars",
    "chance_precision_pct", "chance_coverage_pct", "alpha_chars", "ualpha_units",
    "alpha_by_category", "unmapped_categories", "mapped_categories_not_in_reference",
    "by_category",
]


# --------------------------------------------------------------------------- #
# Builders — everything in code
# --------------------------------------------------------------------------- #

def _turns():
    return vc.parse_turns(TRANSCRIPT)


def _finding(fid, code, quote, loc=""):
    return {"finding_id": fid, "subq": code, "quote": quote, "quote_loc": loc}


def _verified_run(turns, findings, iid="R_01", name="run_a"):
    """A Run whose one coding is verified the way load_run verifies it."""
    c = cmp.Coded(iid, findings, None, turns)
    c.verif, c.hits = cmp.verify_by_position(findings, turns)
    run = cmp.Run(name=name, path=Path(name), manifest={})
    run.codings[iid] = c
    return run


def _hit(turn, a, b, role="respondent"):
    return vc.QuoteHit("x" * (b - a), turn, "S", role, start=a, end=b)


def _seg(code, turn, a, b, role="respondent", category=""):
    s = cmp.RefSegment(ref_id="IV", code=code, label="", quote="q" * (b - a),
                       category=category)
    s.hit = _hit(turn, a, b, role)
    return s


def _hand_turns(lengths):
    """Turns alternating interviewer / respondent, of exactly these lengths."""
    out = []
    for i, n in enumerate(lengths, 1):
        role = "researcher" if i % 2 else "respondent"
        out.append(vc.Turn(i, "I" if role == "researcher" else "R", role, "w" * n))
    return out


def _hand_run(interviews):
    """A Run from {iid: (turns, [(code, turn, start, end)])}, hits placed by hand."""
    run = cmp.Run(name="hand", path=Path("hand"), manifest={})
    for iid, (turns, model) in interviews.items():
        findings = [_finding(f"{iid}-{i}", code, "unused") for i, (code, *_ ) in enumerate(model)]
        c = cmp.Coded(iid, findings, None, turns)
        c.hits = [_hit(t, a, b) for _, t, a, b in model]
        c.verif = [None] * len(findings)
        run.codings[iid] = c
    return run


# The hand-worked interview. Respondent turns 2 and 4, 100 characters each, so
# the continuum is 200. Worked out on paper:
#
#   human   A t2 0-50, B t2 30-80, A t2 40-60, C t4 0-10, A t4 10-20
#           union 80 + 20 = 100 chars, two merged units
#           in transcript order A B A C A: the 3rd and 5th reuse a code -> 2/5
#           t2: A covers 0-60, B 30-80, so 30-60 carries two codes; t4 C and A
#           only touch -> 30 of 100 coded characters -> 0.3
#           lengths 50 50 20 10 10 -> median 20
#   model   X t2 0-40, X t2 60-90, Y t4 5-15, X t4 50-70
#           union 70 + 30 = 100, four passages; X X Y X -> 2 of 4 reuse
#           no text under two codes; lengths 40 30 10 20 -> median 25
#   shared  t2: 0-40 and 60-80 = 60; t4: 5-15 = 10 -> 70
#   cells   a 70, b 30, c 30, d 70
HAND_HUMAN = [("C", 4, 0, 10), ("B", 2, 30, 80), ("A", 2, 0, 50),   # deliberately
              ("A", 4, 10, 20), ("A", 2, 40, 60)]                     # out of order
HAND_MODEL = [("X", 2, 0, 40), ("X", 2, 60, 90), ("Y", 4, 5, 15), ("X", 4, 50, 70)]


def _hand_case(extra_human=()):
    turns = _hand_turns([20, 100, 20, 100])
    run = _hand_run({"IV": (turns, HAND_MODEL)})
    segs = [_seg(c, t, a, b) for c, t, a, b in HAND_HUMAN] + list(extra_human)
    return run, {"IV": segs}


def _close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


# --------------------------------------------------------------------------- #
# The scorecard
# --------------------------------------------------------------------------- #

def test_scorecard_cells(chk):
    """The 2x2 table and the figures read off it, including where they do not exist."""
    print("\nscorecard — the 2x2 table over characters")
    n, h, m, s = 1000, 400, 300, 200
    w = cmp.where_figures(n, h, m, s)
    odds = (200.5 * 500.5) / (200.5 * 100.5)
    chk("odds ratio adds 0.5 to every cell", _close(w["odds_ratio"], odds), w)
    chk("log odds ratio is its natural log", _close(w["log_or"], math.log(odds)))
    chk("Yule's Q is (OR - 1) / (OR + 1)", _close(w["q"], (odds - 1) / (odds + 1)))
    chk("specificity is d / (N - h)", _close(w["specificity"], 500 / 600))
    f = cmp.card_figures({"respondent_chars": n, "human_chars": h, "model_chars": m,
                          "shared_chars": s})
    chk("cells: human only, model only, neither",
        (f["human_only_chars"], f["model_only_chars"], f["neither_chars"]) == (200, 100, 500), f)
    chk("shares and density error",
        _close(f["human_share"], 0.4) and _close(f["model_share"], 0.3)
        and _close(f["density_error"], -0.1), f)

    for label, args in (("the human marked nothing", (1000, 0, 300, 0)),
                        ("the human marked everything", (1000, 1000, 300, 300)),
                        ("the model marked nothing", (1000, 400, 0, 0)),
                        ("the model marked everything", (1000, 400, 1000, 400))):
        w = cmp.where_figures(*args)
        chk(f"Q, OR, log OR and specificity undefined when {label}",
            all(w[k] is None for k in ("q", "odds_ratio", "log_or", "specificity")), w)
    chk("no respondent speech: every figure undefined, not a division error",
        all(v is None for v in cmp.where_figures(0, 0, 0, 0).values()))
    w = cmp.where_figures(1000, 400, 200, 200)
    chk("one empty cell (the model wholly inside the human) still gives a finite Q",
        w["q"] is not None and 0.9 < w["q"] < 1.0, w)


def test_alpha_null_and_ceiling(chk):
    """Alpha's chance value and ceiling at unequal amounts, and the normalisation."""
    print("\nscorecard — alpha beside its chance value and ceiling")
    # The shares the Bologna audit measured, on an invented continuum.
    w = cmp.where_figures(10000, 8770, 5860, 5000)
    chk("alpha at chance is below zero when the amounts differ",
        w["alpha_null"] is not None and w["alpha_null"] < 0, w)
    chk("... about -0.11 at 87.7% against 58.6%", round(w["alpha_null"], 2) == -0.11, w)
    chk("... and the ceiling is about 0.26, not 1", round(w["alpha_max"], 2) == 0.26, w)
    eq = cmp.where_figures(10000, 3000, 3000, 900)
    chk("alpha at chance is ~0 when both sides mark the same amount",
        abs(eq["alpha_null"]) < 1e-3, eq)

    inside = cmp.where_figures(1000, 600, 200, 200)
    chk("a model wholly inside the human's text scores the ceiling: alpha_norm 1",
        _close(inside["alpha_norm"], 1.0) and 0 <= inside["alpha_norm"] <= 1, inside)
    part = cmp.where_figures(1000, 600, 200, 150)
    chk("a model partly inside scores alpha_norm strictly between 0 and 1",
        part["alpha_norm"] is not None and 0 < part["alpha_norm"] < 1, part)
    # Alpha is linear in the overlap, so the normalisation is the overlap's own
    # position between independence and the most the amounts allow.
    chk("alpha_norm = (s - hm/N) / (min(h, m) - hm/N)",
        _close(part["alpha_norm"], (150 - 120) / (200 - 120)), part)
    chk("alpha_norm undefined when chance and ceiling coincide (a side marked everything)",
        cmp.where_figures(1000, 1000, 200, 200)["alpha_norm"] is None)

    def closed_form(n_units, h, m, shared):
        n = 2 * n_units
        return 1 - (n - 1) * (h + m - 2 * shared) / ((n - h - m) * (h + m))
    chk("char_alpha takes a fractional overlap and agrees with the closed form",
        _close(cmp.char_alpha(1000, 400, 300, 400 * 300 / 1000),
               closed_form(1000, 400, 300, 120.0)))
    chk("char_alpha still refuses counts that cannot exist",
        _raises(lambda: cmp.char_alpha(1000, 100, 100, 150), ValueError))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def test_how_cut_hand_worked(chk):
    """Units, lengths, recurrence and multi-coding on the interview worked on paper."""
    print("\nscorecard — how cut, on a hand-worked interview")
    chk("recurrence: an item with no code is not an item",
        cmp._recurrence([((1, 0), "A"), ((1, 5), ""), ((2, 0), "A")]) == (1, 2))
    chk("recurrence: walked in transcript order, not list order",
        cmp._recurrence([((3, 0), "B"), ((1, 0), "A"), ((2, 0), "B")]) == (1, 3))
    chk("multi-coded: one code applied twice is one code",
        cmp._multi_coded([("A", 1, 0, 50), ("A", 1, 20, 60)]) == (0, 60))
    chk("multi-coded: spans that only touch share no character",
        cmp._multi_coded([("A", 1, 0, 10), ("B", 1, 10, 20)]) == (0, 20))

    run, by = _hand_case()
    r = cmp.reference_stats(run, by, 0.5, False)
    iv = r["scorecard"]["per_interview"][0]
    want = {"respondent_chars": 200, "human_chars": 100, "model_chars": 100,
            "shared_chars": 70, "human_only_chars": 30, "model_only_chars": 30,
            "neither_chars": 70, "human_units": 2, "model_passages": 4,
            "human_items": 5, "model_items": 4}
    chk("hand-worked counts", all(iv[k] == v for k, v in want.items()),
        {k: (iv[k], v) for k, v in want.items() if iv[k] != v})
    chk("units and passages per 1,000 respondent characters",
        (iv["human_units_per_1k"], iv["model_passages_per_1k"]) == (10.0, 20.0), iv)
    chk("median human segment and model quote length",
        (iv["median_human_segment_chars"], iv["median_model_quote_chars"]) == (20.0, 25.0), iv)
    chk("recurrence share: human 2 of 5, model 2 of 4",
        (iv["human_recurrence_share"], iv["model_recurrence_share"]) == (0.4, 0.5), iv)
    chk("multi-coded share: human 30 of 100 characters, model none",
        (iv["human_multi_coded_share"], iv["model_multi_coded_share"]) == (0.3, 0.0), iv)
    odds = (70.5 * 70.5) / (30.5 * 30.5)
    chk("Q and specificity on the hand-worked cells",
        _close(iv["q"], round((odds - 1) / (odds + 1), 4)) and iv["specificity"] == 0.7, iv)
    chk("alpha_norm on the hand-worked cells is (70 - 50) / (100 - 50)",
        _close(iv["alpha_norm"], 0.4, 1e-4), iv)
    # One is kept to 4 places and the other to 3; both round the same figure.
    raw_alpha = cmp.char_alpha(200, 100, 100, 70)
    chk("the scorecard's alpha is the diagnostics' alpha",
        iv["alpha"] == round(raw_alpha, 4) and r["alpha_chars"] == round(raw_alpha, 3),
        (iv["alpha"], r["alpha_chars"], raw_alpha))


def test_pooled_and_averaged(chk):
    """Pooled sums the counts first; the mean averages the per-interview figures."""
    print("\nscorecard — pooled against averaged over interviews")
    run, by = _hand_case()
    # A second, smaller interview the model coded nothing in.
    t2 = [vc.Turn(1, "R", "respondent", "w" * 100)]
    run2 = _hand_run({"IV2": (t2, [])})
    run.codings["IV2"] = run2.codings["IV2"]
    by["IV2"] = [cmp.RefSegment("IV2", "A", "", "q" * 50, hit=_hit(1, 0, 50))]
    card = cmp.reference_stats(run, by, 0.5, False)["scorecard"]
    p, mean = card["pooled"], card["mean_over_interviews"]
    chk("pooled shares come from summed counts",
        _close(p["human_share"], 0.5, 1e-4) and _close(p["model_share"], 0.3333, 1e-4)
        and _close(p["density_error"], -0.1667, 1e-4), p)
    chk("the mean averages each interview's own figure",
        _close(mean["model_share"], 0.25, 1e-4) and _close(mean["density_error"], -0.25, 1e-4)
        and _close(mean["mean_abs_density_error"], 0.25, 1e-4), mean)
    chk("an interview where Q is undefined is left out of its mean, and counted",
        mean["undefined"].get("q") == 1 and _close(mean["q"], card["per_interview"][0]["q"]),
        mean)
    ci = p["q_ci"]
    chk("pooled Q carries a 95% interview-bootstrap interval around it",
        ci is not None and ci[0] <= p["q"] <= ci[1], (p["q"], ci))
    chk("... and so does the density error", p["density_error_ci"] is not None
        and p["density_error_ci"][0] <= p["density_error"] <= p["density_error_ci"][1],
        (p["density_error"], p["density_error_ci"]))
    again = cmp.reference_stats(run, by, 0.5, False)["scorecard"]["pooled"]
    chk("the bootstrap is reproducible", (again["q_ci"], again["density_error_ci"])
        == (p["q_ci"], p["density_error_ci"]))
    one = cmp.bootstrap_ci([{"respondent_chars": 10, "human_chars": 5,
                            "model_chars": 5, "shared_chars": 3}])
    chk("one interview gives no interval — there is nothing to resample",
        one == {"q": None, "density_error": None}, one)


# --------------------------------------------------------------------------- #
# Content
# --------------------------------------------------------------------------- #

def test_adjusted_mutual_info(chk):
    """AMI against first principles, and its permutation null."""
    print("\ncontent — adjusted mutual information and its null")
    xs = list("aaabbbccdd") * 3
    chk("identical labellings: AMI 1", _close(cmp.adjusted_mutual_info(xs, xs), 1.0))
    renamed = [{"a": "p", "b": "q", "c": "r", "d": "s"}[x] for x in xs]
    chk("the same partition under other names: AMI 1",
        _close(cmp.adjusted_mutual_info(xs, renamed), 1.0))
    a = ["u", "u", "v", "v"] * 25
    b = ["x", "y", "x", "y"] * 25
    ind = cmp.adjusted_mutual_info(a, b)
    chk("independent labellings: AMI about 0", ind is not None and abs(ind) < 0.05, ind)
    chk("one label on either side: None, not a number",
        cmp.adjusted_mutual_info(["a"] * 5, list("abcab")) is None
        and cmp.adjusted_mutual_info(list("abcab"), ["z"] * 5) is None)

    # Expected MI checked by brute force: every labelling with these marginals is
    # a permutation of one of them, so their mean MI is the expectation.
    u = list("aaabbc")
    v = list("xxyyzz")
    perms = list(itertools.permutations(v))
    brute = sum(cmp._mutual_info(u, list(p)) for p in perms) / len(perms)
    emi = cmp._expected_mutual_info([3, 2, 1], [2, 2, 2], 6)
    chk("expected MI equals the mean over every permutation", _close(emi, brute, 1e-12),
        (emi, brute))

    rows = [(f"iv{i // 6}", "hl" + "abc"[i % 3], "ml" + "abc"[(i * 7) % 3 if i % 2 else i % 3])
            for i in range(60)]
    one, two = cmp.ami_with_null(rows), cmp.ami_with_null(rows)
    chk("the permutation null is reproducible", one == two)
    chk("... reports AMI, null mean, null 97.5th percentile and segments",
        one["ami"] is not None and one["null_mean"] is not None
        and one["null_p975"] >= one["null_mean"] and one["segments"] == 60
        and one["permutations"] == cmp.AMI_PERMUTATIONS, one)
    # One segment per interview: a shuffle WITHIN each interview can move nothing.
    lone = [(f"iv{i}", "hl" + "ab"[i % 2], "ml" + "ab"[i % 2]) for i in range(10)]
    got = cmp.ami_with_null(lone)
    chk("the null never moves a label across interviews",
        _close(got["null_mean"], got["ami"]) and _close(got["null_p975"], got["ami"]), got)
    chk("fewer than two labels: AMI None, segments still counted",
        cmp.ami_with_null([("iv", "a", "x"), ("iv", "b", "x")])
        == {"segments": 2, "human_labels": 2, "model_labels": 1, "ami": None,
            "null_mean": None, "null_p975": None, "permutations": 0})

    # Which model code a human segment gets.
    spans = {2: [(0, 40), (60, 90)]}
    hits = [({"subq": "X"}, _hit(2, 0, 40)), ({"subq": "Z"}, _hit(2, 60, 90))]
    chk("model label: the finding covering most of the segment",
        cmp._model_label([_hit(2, 0, 50)], hits, spans) == "X")
    chk("model label: none when model quotations cover under half of it",
        cmp._model_label([_hit(2, 40, 60)], hits, spans) is None)
    content = cmp.reference_stats(*_hand_case(), 0.5, False)["scorecard"]["pooled"]["content"]
    chk("content is reported by code when the reference has no categories",
        content["root"] is None and content["fine"]["segments"] == 4, content)


# --------------------------------------------------------------------------- #
# The three fixes
# --------------------------------------------------------------------------- #

def test_duplicate_finding_ids(chk):
    """Two findings sharing a finding_id are two findings."""
    print("\nfindings sharing a finding_id stay separate")
    turns = _turns()
    findings = [_finding("R_01-1", "X", Q2, "turn 002"),
                _finding("R_01-1", "Y", Q4, "turn 004")]
    verif, hits = cmp.verify_by_position(findings, turns)
    chk("both are verified, each on its own quotation",
        [v.status for v in verif] == ["verified", "verified"]
        and [h.turn for h in hits] == [2, 4], [(v.status, h and h.turn) for v, h in zip(verif, hits)])
    chk("each verdict carries the finding's real id back",
        [v.finding_id for v in verif] == ["R_01-1", "R_01-1"])
    chk("the verifier's verdict is otherwise what it would have been",
        verif[0] == vc.verify_findings([findings[0]], turns)["R_01-1"])

    run = _verified_run(turns, findings)
    st = cmp.run_stats(run, ["X", "Y"])
    chk("run_stats: two findings, two verified", (st["findings"], st["verified"]) == (2, 2), st)
    segs = [cmp.RefSegment("R_01", "X", "", Q2), cmp.RefSegment("R_01", "Y", "", Q4)]
    cmp.locate_segments(segs, turns)
    r = cmp.reference_stats(run, {"R_01": segs}, 0.5, True)
    chk("recall and precision count both", (r["human_matched"], r["model_matched"],
                                           r["model_findings"]) == (2, 2, 2), r)
    chk("coverage and alpha take in both quotations",
        r["alpha_model_chars"] == len(Q2) + len(Q4)
        and r["model_text_chars"] == len(Q2) + len(Q4), r["alpha_model_chars"])
    chk("code agreement pairs each with its own code", r["code_agree"] == 2, r["confusion"])

    # The warning at read time stays: stage 3 still keys findings by that id.
    from fixtures_test import _write_run, _fnd
    codes = list(vc.SUBQ)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "t").mkdir()
        (root / "t" / "R_01.txt").write_text(TRANSCRIPT, encoding="utf-8")
        _write_run(root / "coded", "model-x", {"R_01": [
            _fnd("R_01", "R_01-1", codes[0], Q2, "turn 002"),
            _fnd("R_01", "R_01-1", codes[1], Q4, "turn 004")]}, root / "t")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loaded = cmp.load_run(str(root / "coded"), None, {})
        c = loaded.codings["R_01"]
    chk("load_run: hits and verdicts are positional, one per finding",
        len(c.hits) == len(c.verif) == 2 and c.hits[0].turn == 2 and c.hits[1].turn == 4)
    chk("load_run: the duplicate id is still reported", "used more than once" in err.getvalue(),
        err.getvalue())


def test_interviewer_turn_segments(chk):
    """A human segment in an interviewer turn is counted, not charged to the model."""
    print("\nfix — human segments in interviewer turns leave the denominators")
    run, by = _hand_case()
    base = cmp.reference_stats(run, by, 0.5, False)
    run, by = _hand_case([_seg("A", 1, 0, 20, role="researcher"),
                          _seg("B", 3, 5, 15, role="researcher")])
    r = cmp.reference_stats(run, by, 0.5, False)
    chk("counted, with their characters",
        (r["human_segments_interviewer_turn"], r["human_interviewer_turn_chars"]) == (2, 30), r)
    same = [k for k in PRE_EXISTING_KEYS if k != "ualpha_units" and r[k] != base[k]]
    chk("recall, precision, coverage and alpha are what they are without them", not same,
        {k: (base[k], r[k]) for k in same})
    chk("and so is the scorecard", r["scorecard"]["pooled"]["human_chars"]
        == base["scorecard"]["pooled"]["human_chars"])

    stats = [{"label": "m", "key": "hand"}]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_reference_notes(stats, {"hand": r})
    text = out.getvalue()
    chk("a one-line note says the reference codes interviewer speech",
        text.count("\n") == 1 and "interviewer speech" in text and "forbidden to quote" in text,
        text)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_reference_notes(stats, {"hand": base})
    chk("... and nothing is printed when there are none", out.getvalue() == "")


def test_unlocated_and_split_segments(chk):
    """A segment that locates nowhere is counted; one across turns is cut exactly."""
    print("\nfix — unlocated human segments counted; segments across turns cut exactly")
    run, by = _hand_case([cmp.RefSegment("IV", "A", "", "z" * 60)])
    r = cmp.reference_stats(run, by, 0.5, False)
    total = sum(b - a for _, _, a, b in HAND_HUMAN) + 60
    chk("an unlocated segment is counted", r["human_segments_unlocated"] == 1, r)
    chk("... with its share of the characters the human quoted",
        r["human_unlocated_chars_pct"] == round(100 * 60 / total, 1),
        (r["human_unlocated_chars_pct"], round(100 * 60 / total, 1)))
    chk("... and it is in no denominator", r["human_segments"] == len(HAND_HUMAN))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_reference_notes([{"label": "m", "key": "k"}], {"k": r})
    chk("... and a warning is printed", "did not locate" in out.getvalue(), out.getvalue())
    # A reference row with no quotation at all: nothing to take a share of.
    run, by = _hand_case()
    by["IV"] = [cmp.RefSegment("IV", "A", "", "")]
    bare = cmp.reference_stats(run, by, 0.5, False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_reference_notes([{"label": "m", "key": "k"}], {"k": bare})
    chk("... with no quotation text to take a share of, the warning prints no 'None%'",
        bare["human_unlocated_chars_pct"] is None and "None" not in out.getvalue()
        and "1 human segment did not locate" in out.getvalue(), out.getvalue())

    turns = _turns()
    t3, t4 = next(t for t in turns if t.number == 3), next(t for t in turns if t.number == 4)
    question_answer = t3.text + "\n" + Q4
    chk("the case really does not locate as one quotation",
        vc.locate_quote(question_answer, turns) is None)
    cases = [("bare", question_answer),
             ("with the speaker label", f"{t3.text}\n{t4.speaker}: {Q4}"),
             ("as the prepared transcript numbers it", f"{t3.text}\n\n[004] {t4.speaker}: {Q4}")]
    for how, quote in cases:
        parts = cmp.split_across_turns(quote, turns)
        chk(f"question + answer, {how}: cut into one part per turn",
            [(p.turn, p.role) for p in parts] == [(3, "researcher"), (4, "respondent")],
            [(p.turn, p.role, p.start, p.end) for p in parts])
        chk(f"question + answer, {how}: every part is its turn's own text at its offsets",
            all(p.verbatim == next(t for t in turns if t.number == p.turn).text[p.start:p.end]
                for p in parts))
        chk(f"question + answer, {how}: the answer part starts the turn and ends where the "
            f"quotation does", parts and (parts[-1].start, parts[-1].end) == (0, len(Q4)))

    skipped = f"{next(t for t in turns if t.number == 2).text}\n{Q4}"
    chk("refused: a selection that skips a turn is an elision, not a stretch",
        cmp.split_across_turns(skipped, turns) == [])
    chk("refused: a paraphrase", cmp.split_across_turns(
        "They fought about the figures until finance chose", turns) == [])
    doubled = vc.parse_turns(TRANSCRIPT + "\n[007] Interviewer: What happened after that?\n\n"
                             "[008] R_01: We argued for a month about which numbers were real.\n")
    chk("refused: a selection that occurs twice — which one the coder meant is unknowable",
        cmp.split_across_turns("What happened after that?\n" + Q4, doubled) == [])

    segs = [cmp.RefSegment("R_01", "B", "", question_answer),
            cmp.RefSegment("R_01", "C", "", "Nobody in this interview ever said this sentence."),
            cmp.RefSegment("R_01", "A", "", Q2)]
    cmp.locate_segments(segs, turns)
    chk("locate_segments: a located quotation keeps its hit and no parts",
        segs[2].hit is not None and segs[2].parts == [])
    chk("locate_segments: the one across turns gets parts, not a hit",
        segs[0].hit is None and len(segs[0].parts) == 2)
    run = _verified_run(turns, [_finding("R_01-1", "B", Q4, "turn 004")])
    r = cmp.reference_stats(run, {"R_01": segs}, 0.5, True)
    chk("a split segment is one segment, compared through its respondent part",
        (r["human_segments"], r["human_segments_split_across_turns"], r["human_matched"])
        == (2, 1, 1), r)
    chk("... and only its respondent text enters coverage",
        r["human_text_chars"] == len(Q2) + len(Q4), r["human_text_chars"])
    chk("... while the paraphrase is counted as unlocated", r["human_segments_unlocated"] == 1)


def test_reference_edge_marks(chk):
    """A human quotation framed by the coder's own marks still locates — and says so.

    AI-ImpactSK's second wave wraps every quotation in a mark the transcript
    does not have; none located as written, 209 of 391 once the marks were off.
    The allowance is marks and whitespace at the two ends only, never a word,
    and it is counted wherever it is used. A model's quotation never gets it.
    """
    import tempfile
    print("\nhuman quotations framed by the coder's marks")
    turns = vc.parse_turns(TRANSCRIPT)
    framed = ["\u201e" + Q2 + "\u201c", "\u2026" + Q2, '"' + Q2 + '."',
              "(" + Q2 + ")", "\u2013 " + Q2 + " \u2013", "\u2026 " + Q2 + " \u2026"]
    for q in framed:
        hit, marks = cmp.locate_reference_quote(q, turns)
        chk(f"located, framed as {q[:2]!r}...{q[-2:]!r}", hit is not None, q)
        chk("... and counted as needing the marks off exactly when it did not locate "
            "as written", marks == (vc.locate_quote(q, turns) is None))
    hit, marks = cmp.locate_reference_quote(Q2, turns)
    chk("a quotation that locates as written is never counted as framed",
        hit is not None and not marks)
    chk("a paraphrase in quotation marks stays unlocated",
        cmp.locate_reference_quote("\u201eNobody in this interview ever said this "
                                   "sentence.\u201c", turns)[0] is None)
    stub = Q2[:8].strip()
    chk("a remnant shorter than a piece does not anchor, however framed",
        cmp.locate_reference_quote("\u201e" + stub + "\u201c", turns)[0] is None
        or vc.locate_quote("\u201e" + stub + "\u201c", turns) is not None)
    chk("words are never trimmed: one extra word inside the marks stays unlocated",
        cmp.locate_reference_quote("\u201eIndeed " + Q2 + "\u201c", turns)[0] is None)

    segs = [cmp.RefSegment("R_01", "A", "", "\u201e" + Q2 + "\u201c"),
            cmp.RefSegment("R_01", "A", "", Q2)]
    cmp.locate_segments(segs, turns)
    chk("locate_segments marks the framed one and only that one",
        [s.marks_removed for s in segs] == [vc.locate_quote(segs[0].quote, turns) is None,
                                            False]
        and all(s.hit is not None for s in segs))
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "R_01.txt").write_text(TRANSCRIPT, encoding="utf-8")
        res = cmp.reference_locatability(segs, [Path(td)], [], [], False)
    v = res["variants"][0]
    chk("--reference-only counts the framed quotation as located, and separately",
        v["located"] == 2
        and v["located_after_marks"] == (1 if vc.locate_quote(segs[0].quote, turns) is None
                                         else 0), v)


def test_edited_reference_quotations(chk):
    """A human quotation the coder edited is anchored at its verbatim runs — and
    a paraphrase, a far-fetched join or an ambiguous one is not.

    AI-ImpactSK's coders typed their quotations into a spreadsheet and edited
    them: 272 of 629 located nowhere, and the text under them was counted as
    text the coder had left unmarked. The runs are transcript, in order, and the
    runs are all that is marked. A model's quotation never gets this.
    """
    import tempfile
    print("\nhuman quotations the coder edited")
    turns = _turns()
    t2, t4 = (next(t for t in turns if t.number == n) for n in (2, 4))
    own = lambda parts: all(
        p.verbatim == next(t for t in turns if t.number == p.turn).text[p.start:p.end]
        for p in parts)

    head, tail = "It began with one spreadsheet", "a second one that everybody copied"
    elided = f"{head} \u2026 {tail}."
    chk("the case does not locate as one quotation, nor across turns",
        vc.locate_quote(elided, turns) is None
        and cmp.split_across_turns(elided, turns) == [])
    parts = cmp.anchor_pieces(elided, turns)
    chk("an elision inside one answer: two parts, the cut left out",
        [(p.turn, p.role, p.verbatim) for p in parts]
        == [(2, "respondent", head), (2, "respondent", tail)],
        [(p.turn, p.start, p.end, p.verbatim) for p in parts])
    chk("... each part its turn's own text at its offsets", own(parts))
    chk("... and framed by the coder's marks it anchors the same way",
        [(p.turn, p.start, p.end) for p in cmp.anchor_pieces("\u201e" + elided + "\u201c", turns)]
        == [(p.turn, p.start, p.end) for p in parts])

    dropped = "We argued for a month about which numbers were real, and the finance office decided for us"
    parts = cmp.anchor_pieces(dropped, turns)
    chk("a dropped filler: the two runs are one passage, joined into one part",
        [(p.turn, p.start, p.end) for p in parts]
        == [(4, 0, t4.text.index("decided for us") + len("decided for us"))],
        [(p.turn, p.start, p.end) for p in parts])
    chk("... which is transcript, the filler included", own(parts))

    across = "and then a second one that everybody copied. " + Q4
    chk("an interviewer's turn cut out of the middle is not 'across turns'",
        cmp.split_across_turns(across, turns) == [])
    parts = cmp.anchor_pieces(across, turns)
    chk("... it is two runs, one in each answer",
        [(p.turn, p.role) for p in parts] == [(2, "respondent"), (4, "respondent")]
        and own(parts), [(p.turn, p.start, p.end) for p in parts])

    opened = "Indeed " + Q2
    parts = cmp.anchor_pieces(opened, turns)
    chk("a word of the coder's own at the opening: the run behind it anchors",
        [(p.turn, p.verbatim) for p in parts] == [(2, Q2)], parts)

    chk("refused: a paraphrase", cmp.anchor_pieces(
        "Nobody in this interview ever said this sentence.", turns) == [])
    chk("refused: real words covering under %d%% of it" % (100 * cmp.ANCHOR_MIN_COVER),
        cmp.anchor_pieces("The team told us that in the end the finance office decided "
                          "more or less everything about it", turns) == [])
    chk("refused: two answers joined from too far apart to be one reading",
        cmp.anchor_pieces(f"{Q2} \u2026 {Q6}", turns) == [])
    chk("refused: shorter than one run", cmp.anchor_pieces("It began", turns) == [])
    chk("nothing to anchor in", cmp.anchor_pieces(elided, []) == [])

    doubled = vc.parse_turns(TRANSCRIPT + "\n[007] Interviewer: What happened after that?\n\n"
                             "[008] R_01: We argued for a month about which numbers were real.\n")
    chk("refused: the run occurs twice and nothing says which was meant",
        cmp.anchor_pieces("So: " + Q4, doubled) == [])
    parts = cmp.anchor_pieces(f"{Q4} \u2026 the finance office decided for us", doubled)
    chk("... but placed where the rest of the quotation is, when only one place has it",
        parts and {p.turn for p in parts} == {4}, [(p.turn, p.start, p.end) for p in parts])

    # One segment, matched whole: a model quotation that takes in a short run
    # has not quoted half of the quotation.
    seg = cmp.RefSegment("IV", "A", "", "q" * 72)
    seg.parts, seg.pieced = [_hit(2, 0, 12), _hit(2, 40, 100)], True
    chk("an edited segment is matched on all its parts together: 12 of 30 is not half",
        abs(cmp.segment_overlap(seg, seg.parts, _hit(2, 0, 30)) - 0.4) < 1e-9)
    seg.pieced = False
    chk("... where a segment split across turns is matched part by part, as before",
        cmp.segment_overlap(seg, seg.parts, _hit(2, 0, 30)) == 1.0)

    segs = [cmp.RefSegment("R_01", "B", "", elided),
            cmp.RefSegment("R_01", "C", "", "Nobody in this interview ever said this sentence."),
            cmp.RefSegment("R_01", "A", "", Q6)]
    cmp.locate_segments(segs, turns)
    chk("locate_segments: the edited one gets parts and is marked as edited, only it",
        [(s.hit is None, len(s.parts), s.pieced) for s in segs]
        == [(True, 2, True), (True, 0, False), (False, 0, False)])
    run = _verified_run(turns, [_finding("R_01-1", "B", tail, "turn 002"),
                                _finding("R_01-2", "B", elided, "turn 002")])
    chk("the same edited quotation from a MODEL is still not evidence",
        [v.status for v in run.codings["R_01"].verif] == ["verified", "not_found"],
        [v.status for v in run.codings["R_01"].verif])
    r = cmp.reference_stats(run, {"R_01": segs}, 0.5, True)
    chk("an edited segment is one segment, in the figures, and counted as edited",
        (r["human_segments"], r["human_segments_edited"],
         r["human_segments_split_across_turns"], r["human_segments_unlocated"],
         r["human_matched"], r["code_agree"]) == (2, 1, 0, 1, 1, 1), r)
    chk("... only its runs are marked: the cut is not the coder's text",
        r["human_text_chars"] == len(head) + len(tail) + len(Q6), r["human_text_chars"])
    chk("... and the per-interview row says so",
        r["scorecard"]["per_interview"][0]["human_segments_edited"] == 1
        and r["scorecard"]["pooled"]["human_segments_edited"] == 1)

    cmp.locate_segments(segs, turns, False)
    exact = cmp.reference_stats(run, {"R_01": segs}, 0.5, True)
    chk("--exact-reference: it is unlocated again, as it was before",
        (exact["human_segments"], exact["human_segments_edited"],
         exact["human_segments_unlocated"], exact["human_text_chars"])
        == (1, 0, 2, len(Q6)), exact)
    chk("... and the flag is documented",
        "--exact-reference" in cmp.build_parser().format_help())

    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "R_01.txt").write_text(TRANSCRIPT, encoding="utf-8")
        t3 = next(t for t in turns if t.number == 3)
        probe = segs + [cmp.RefSegment("R_01", "B", "", t3.text + "\n" + Q4)]
        res = cmp.reference_locatability(probe, [Path(td)], [], [], False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmp.print_locatability(res, "invented")
    v = res["variants"][0]
    chk("--reference-only counts them beside 'located', which stays one passage each",
        (v["located"], v["split_across_turns"], v["anchored_at_runs"]) == (1, 1, 1), v)
    chk("... and says how many stay unlocated, with no quotation text",
        "1 run across turns" in out.getvalue() and "1 are edited quotations" in out.getvalue()
        and "1 stay unlocated" in out.getvalue() and head not in out.getvalue(),
        out.getvalue())


def test_findings_without_a_quotation(chk):
    """A finding that quotes nothing is counted beside 'not found', never in it.

    On AI-ImpactSK 23-30 findings a run recorded that a code was NOT discussed:
    an empty quote, or one word found nowhere. They are not evidence either way,
    but 'the model misquoted' and 'the model quoted nothing' are different
    failures, and the yield table must not add them together.

    A quote that is only a MARK is the same case. A full stop is a substring of
    nearly every turn, so a verifier would 'locate' it and admit the finding. The
    verifier refuses any quote with no letter or digit (vc.has_words), and this
    stage counts it with the empty ones.
    """
    print("\nfindings that quote nothing")
    turns = _turns()
    findings = [_finding("R_01-1", "A", Q2, "turn 002"),
                _finding("R_01-2", "B", "", ""),
                _finding("R_01-3", "B", " \u2013 ", ""),
                _finding("R_01-4", "C", "Unmentioned", ""),
                _finding("R_01-5", "C", "It began with two spreadsheets that nobody trusted", ""),
                _finding("R_01-6", "B", ".", ""),
                _finding("R_01-7", "C", "Xylophone", "")]
    run = _verified_run(turns, findings)
    statuses = [v.status for v in run.codings["R_01"].verif]
    chk("a full stop IS in the transcript, and a quote of one is still not evidence",
        "." in next(t for t in turns if t.number == 2).text
        and statuses == ["verified", "not_found", "not_found", "not_found", "not_found",
                         "not_found", "not_found"], statuses)
    chk("... nor is it located by anything else that asks where a quote lies",
        vc.locate_quote(".", turns) is None and vc.locate_quote("\u2026", turns) is None
        and run.codings["R_01"].hits[5] is None)
    st = cmp.run_stats(run, ["A", "B", "C"])
    chk("nothing, and marks only, are 'no quotation'; a word is a quotation",
        [cmp.has_quotation(f["quote"]) for f in findings]
        == [True, False, False, True, True, False, True] and not cmp.has_quotation(None))
    chk("a word recording absence is a placeholder, whatever its case and marks",
        [cmp.is_placeholder(q) for q in ("Unmentioned", "[unspecified]", "N/A.",
                                         "not  mentioned", "Xylophone", "none of them")]
        == [True, True, True, True, False, False])
    chk("counted apart from 'not found', by code, placeholders with the empty ones",
        (st["not_found"], st["no_quotation"], st["no_quotation_by_code"])
        == (2, 4, {"B": 3, "C": 1}), st)
    chk("every finding is in exactly one column",
        st["verified"] + st["interviewer_turn"] + st["not_found"] + st["no_quotation"]
        == st["checked"] == 7)
    chk("verified% is still of every finding checked: quoting nothing is not evidence",
        (st["verified"], st["verified_pct"]) == (1, 14.3), st["verified_pct"])
    chk("only what was looked for is diagnosed",
        [f["finding_id"] for f in st["fabrications"]] == ["R_01-5", "R_01-7"])
    diag = {f["finding_id"]: f["diagnosis"] for f in st["fabrications"]}
    chk("one word found nowhere is 'no close passage', not an edit of anything",
        diag["R_01-7"] == "no close passage", diag)
    chk("... while a word changed among many is still 'word edits'",
        diag["R_01-5"] == "word edits", diag)

    st.update(label="model-x", cost="", determinism="")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_report([st], {}, ["A", "B", "C"], {}, None, 0.5)
    text = out.getvalue()
    flat = " ".join(text.split())
    chk("the yield table has the column and says what it is",
        "no quote" in text.split("=== findings per code")[0]
        and "nothing to look for" in flat)
    chk("... and a note gives the share verified among the findings that do quote",
        "4 findings quote nothing at all (B×3, C×1)" in flat
        and "Of the 3 that do quote, 33.3% verified" in flat, flat[:1200])
    chk("no quotation text is printed", "Unmentioned" not in text and Q2 not in text)
    clean = cmp.run_stats(_verified_run(turns, findings[:1]), ["A", "B", "C"])
    clean.update(label="model-y", cost="", determinism="")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_report([clean], {}, ["A", "B", "C"], {}, None, 0.5)
    chk("a run where every finding quotes gets no note",
        clean["no_quotation"] == 0 and "quote nothing" not in out.getvalue())


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #

def test_per_interview_csv(chk):
    """One row per (run, interview), under a header the help documents."""
    print("\noutputs — the --per-interview CSV")
    run, by = _hand_case()
    t2 = [vc.Turn(1, "R", "respondent", "w" * 100)]
    run.codings["IV2"] = _hand_run({"IV2": (t2, [])}).codings["IV2"]
    by["IV2"] = [cmp.RefSegment("IV2", "A", "", "q" * 50, hit=_hit(1, 0, 50))]
    refs = {"hand": cmp.reference_stats(run, by, 0.5, False)}
    stats = [{"run": "hand", "label": "model-h", "key": "hand"},
             {"run": "other", "label": "model-o", "key": "missing"}]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "per_interview.csv"
        n = cmp.write_per_interview_csv(path, stats, refs)
        rows = list(csv.reader(path.open(encoding="utf-8")))
    chk("header is the documented column list",
        rows[0] == cmp.PER_INTERVIEW_COLUMNS, rows[0])
    chk("the header leads with run, label, interview_id",
        rows[0][:3] == ["run", "label", "interview_id"])
    chk("one row per (run, interview); a run with no reference writes none",
        n == 2 and len(rows) == 3, n)
    body = {r[2]: dict(zip(rows[0], r)) for r in rows[1:]}
    chk("figures land in their columns",
        body["IV"]["human_share"] == "0.5" and body["IV"]["q"] != ""
        and body["IV"]["human_recurrence_share"] == "0.4", body.get("IV"))
    chk("an undefined figure is an empty cell", body["IV2"]["q"] == "", body.get("IV2"))
    chk("every per-interview field is a column",
        set(refs["hand"]["scorecard"]["per_interview"][0]) == set(cmp.SCORECARD_FIELDS))
    helptext = " ".join(cmp.build_parser().format_help().split())
    chk("the --per-interview help lists the columns in order",
        ", ".join(cmp.PER_INTERVIEW_COLUMNS) in helptext)
    chk("--per-interview is off unless asked for",
        cmp.build_parser().parse_args(["somewhere"]).per_interview is None)


def test_reference_stats_keys(chk):
    """Every base key of reference_stats' result is present."""
    print("\noutputs — reference_stats keeps its base keys")
    run, by = _hand_case()
    r = cmp.reference_stats(run, by, 0.5, False)
    missing = [k for k in PRE_EXISTING_KEYS if k not in r]
    chk("every base key is returned", not missing, missing)
    chk("new keys: the scorecard and the reference's gaps",
        all(k in r for k in ("scorecard", "human_segments_interviewer_turn",
                             "human_interviewer_turn_chars", "human_segments_unlocated",
                             "human_unlocated_chars_pct", "human_segments_split_across_turns")))
    chk("the scorecard is pooled, averaged, and per interview",
        set(r["scorecard"]) == {"pooled", "mean_over_interviews", "per_interview"})
    empty = cmp.reference_stats(cmp.Run("none", Path("none"), {}), {}, 0.5, False)
    chk("with no interview in common nothing divides by zero",
        empty["scorecard"]["per_interview"] == [] and empty["scorecard"]["pooled"]["q"] is None
        and empty["human_segments_unlocated"] == 0)


def test_printed_report(chk):
    """The scorecard comes first; the diagnostics say what they are."""
    print("\noutputs — the printed report")
    run, by = _hand_case([_seg("A", 1, 0, 20, role="researcher")])
    r = cmp.reference_stats(run, by, 0.5, False)
    # A run that quoted nothing: its Q is undefined and must print as such.
    blank = _hand_run({"IV": (_hand_turns([20, 100, 20, 100]), [])})
    blank.name, blank.path = "blank", Path("blank")
    rb = cmp.reference_stats(blank, by, 0.5, False)
    base = {"interviews": 1, "findings": 4, "per_interview": 4.0, "verified": 4, "checked": 4,
            "verified_pct": 100.0, "interviewer_turn": 0, "not_found": 0, "locator_errors": 0,
            "codes_covered": 0, "codes_total": 0, "no_transcript": 0, "off_frame_codes": {},
            "per_code": {}, "max_per_code": 0, "fabrications": [], "served_by": "",
            "coded_on_disk": 1, "attested": 1, "cost": "", "determinism": ""}
    stats = [dict(base, run="hand", key="hand", label="model-h"),
             dict(base, run="blank", key="blank", label="model-b")]
    meta = {"label": "invented", "segments": 6, "interviews": 1, "located": 6,
            "located_pct": 100.0, "split_across_turns": 0, "same_frame": False, "per_code": {}}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_report(stats, {"hand": r, "blank": rb}, [], {}, meta, 0.5)
    text = out.getvalue()
    order = [text.find(x) for x in ("=== scorecard: model-h", "=== diagnostics",
                                    "recall    —", "how much of the human-marked text")]
    chk("the scorecard is printed before recall and coverage",
        -1 not in order and order == sorted(order), order)
    chk("the diagnostics block says they rise with the amount coded",
        "these rise with the amount of text coded" in text)
    chk("the interviewer-turn note is printed", "forbidden to quote" in text)
    chk("an undefined figure prints as 'undefined'", "undefined" in
        text[text.find("=== scorecard: model-b"):text.find("=== diagnostics")])
    flat = " ".join(text.split())
    chk("the alpha legend no longer claims 0 is chance at any amounts",
        "0 is what random marking of the same amounts would give" not in flat
        and "ONLY when both sides mark the same amount" in flat
        and "alpha_null" in flat and "alpha_norm" in flat)
    chk("coverage is shown beside its chance value",
        "chance       — the same share for the same amount marked at random" in text)


# --------------------------------------------------------------------------- #
# Arms: replicates of one configuration, compared per interview
# --------------------------------------------------------------------------- #

def _arm_args(*argv):
    return cmp.build_parser().parse_args(list(argv))


def _arm_refusal(*argv):
    """The message parse_arms refuses these arguments with, or None."""
    try:
        cmp.parse_arms(_arm_args(*argv))
    except ValueError as e:
        return str(e)
    return None


def test_arm_sign_test(chk):
    """The exact two-sided sign test, ties dropped."""
    print("\narms — the exact sign test")
    chk("8 of 8 above: p = 2 / 2^8 = 0.0078125", cmp.sign_test([0.1] * 8) == 0.0078125,
        cmp.sign_test([0.1] * 8))
    chk("8 of 8 below: the same p — the test is two-sided",
        cmp.sign_test([-0.4] * 8) == 0.0078125)
    chk("7 of 8: p = 2 (1 + 8) / 256 = 0.0703125",
        cmp.sign_test([0.2] * 7 + [-0.1]) == 0.0703125, cmp.sign_test([0.2] * 7 + [-0.1]))
    ten_of_twelve = 2 * (1 + 12 + 66) / 4096
    chk("10 of 12: p = 2 (1 + 12 + 66) / 4096",
        cmp.sign_test([1] * 10 + [-1] * 2) == ten_of_twelve)
    chk("an even split is p = 1, never above it",
        cmp.sign_test([1, -1] * 4) == 1.0 and cmp.sign_test([3.0]) == 1.0)
    chk("ties are dropped: 3 above and 2 ties is 3 of 3, p = 0.25",
        cmp.sign_test([0.1, 0.2, 0.3, 0.0, 0.0]) == 0.25)
    chk("a difference of float rounding is a tie, not a direction",
        cmp.sign_test([1e-12, -1e-12, 0.5]) == 1.0)
    chk("every difference a tie, or none at all: no p, not p = 1",
        cmp.sign_test([0.0, 0.0]) is None and cmp.sign_test([]) is None)


def test_arm_bootstrap_ci(chk):
    """The interview bootstrap of a mean difference."""
    print("\narms — the interview-bootstrap interval")
    diffs = [0.12, 0.05, 0.20, -0.03, 0.09, 0.15, 0.02, 0.11]
    mean = sum(diffs) / len(diffs)
    ci = cmp.mean_ci(diffs)
    chk("the interval contains the mean", ci is not None and ci[0] <= mean <= ci[1],
        (ci, mean))
    chk("... is an interval, inside the range of the differences",
        min(diffs) <= ci[0] < ci[1] <= max(diffs), ci)
    chk("... and is the same every time: random.Random(0)", cmp.mean_ci(diffs) == ci)
    chk("another seed gives another interval", cmp.mean_ci(diffs, seed=1) != ci)
    chk("resamples of one interview are no interval",
        cmp.mean_ci([0.3]) is None and cmp.mean_ci([]) is None)
    flat = cmp.mean_ci([0.1] * 5)
    chk("differences that never vary: an interval of width zero",
        _close(flat[0], 0.1) and _close(flat[1], 0.1), flat)
    base = cmp.replicate_stats({f"iv{i}": [0.0] for i in range(len(diffs))})
    other = cmp.replicate_stats({f"iv{i}": [d] for i, d in enumerate(diffs)})
    pair = cmp.paired_comparison(base, other)
    chk("the paired comparison's interval is this interval",
        pair["ci"] == ci and _close(pair["mean_diff"], mean), pair)


def test_arm_pooled_sd(chk):
    """Replicate means, per-interview variance and the pooled replicate SD."""
    print("\narms — the pooled replicate SD")
    # Worked on paper:
    #   iv1  0.5 0.7       mean 0.6  variance (0.01 + 0.01) / 1         = 0.02
    #   iv2  0.2 0.2 0.5   mean 0.3  variance (0.01 + 0.01 + 0.04) / 2  = 0.03
    #   pooled SD = sqrt((0.02 + 0.03) / 2) = sqrt(0.025)
    st = cmp.replicate_stats({"iv1": [0.5, 0.7], "iv2": [0.2, 0.2, 0.5]})
    chk("each interview's replicate mean",
        _close(st["means"]["iv1"], 0.6) and _close(st["means"]["iv2"], 0.3), st["means"])
    chk("the arm's mean is the mean of those", _close(st["mean"], 0.45), st["mean"])
    chk("per-interview SD is the sample SD between replicates (n - 1)",
        _close(st["sd_by_interview"]["iv1"], math.sqrt(0.02))
        and _close(st["sd_by_interview"]["iv2"], math.sqrt(0.03)), st["sd_by_interview"])
    chk("pooled replicate SD = sqrt(mean variance) = sqrt(0.025)",
        _close(st["sd"], math.sqrt(0.025)), st["sd"])
    chk("pooled, not averaged: sqrt of the mean variance, not the mean SD",
        not _close(st["sd"], (math.sqrt(0.02) + math.sqrt(0.03)) / 2))

    gap = cmp.replicate_stats({"iv1": [0.5, 0.7], "iv2": [0.4, None]})
    chk("an interview whose figure is missing in one replicate is out, and counted",
        list(gap["means"]) == ["iv1"] and gap["undefined"] == 1 and gap["n"] == 1
        and _close(gap["sd"], math.sqrt(0.02)), gap)
    once = cmp.replicate_stats({"iv1": [0.5], "iv2": [0.3]})
    chk("one replicate: means, but no SD — not an SD of zero",
        once["sd"] is None and once["n"] == 2 and once["replicates"] == 1, once)
    same = cmp.replicate_stats({"iv1": [0.4, 0.4], "iv2": [0.1, 0.1]})
    chk("replicates that agree exactly: an SD of zero, which is a measurement",
        same["sd"] == 0.0, same)
    chk("no interview at all: no mean, no SD",
        cmp.replicate_stats({})["mean"] is None and cmp.replicate_stats({})["sd"] is None)
    chk("pooled_sd of nothing is None; of one variance, its root",
        cmp.pooled_sd([]) is None and _close(cmp.pooled_sd([0.04]), 0.2))
    chk("σ of two arms is the root mean square of their SDs",
        _close(cmp.combined_sigma([0.3, 0.4]), math.sqrt((0.09 + 0.16) / 2)))
    chk("... an arm run once adds nothing, rather than a zero",
        _close(cmp.combined_sigma([0.1, None]), 0.1)
        and cmp.combined_sigma([None, None]) is None)


def test_arm_noise_verdict(chk):
    """Minimum detectable effect and verdict, with replicates and without."""
    print("\narms — the noise verdict")
    # The audit's figures: replicate SD about 12 points of density.
    mde19, v = cmp.noise_verdict(0.10, 0.12, 19)
    chk("19 interviews at 12 points of noise detect about 7.7 points",
        _close(mde19, 2.8 * 0.12 / math.sqrt(19)) and round(100 * mde19, 1) == 7.7, mde19)
    chk("... so a 10-point difference exceeds the noise", v == cmp.VERDICT_EXCEEDS, v)
    chk("... and a 5-point one is within it",
        cmp.noise_verdict(0.05, 0.12, 19)[1] == cmp.VERDICT_WITHIN)
    chk("... in either direction",
        cmp.noise_verdict(-0.10, 0.12, 19)[1] == cmp.VERDICT_EXCEEDS)
    mde1, v1 = cmp.noise_verdict(0.30, 0.12, 1)
    chk("one interview detects only about 34 points: 30 is within the noise",
        round(100 * mde1) == 34 and v1 == cmp.VERDICT_WITHIN, (mde1, v1))
    chk("a difference exactly at the MDE is not above it",
        cmp.noise_verdict(1.4, 1.0, 4) == (1.4, cmp.VERDICT_WITHIN),
        cmp.noise_verdict(1.4, 1.0, 4))
    chk("replicates that agree exactly: any difference exceeds, none does not",
        cmp.noise_verdict(0.01, 0.0, 5)[1] == cmp.VERDICT_EXCEEDS
        and cmp.noise_verdict(0.0, 0.0, 5)[1] == cmp.VERDICT_WITHIN)
    chk("no σ: no MDE and no verdict",
        cmp.noise_verdict(0.5, None, 19) == (None, None))
    chk("no interview: no MDE and no verdict",
        cmp.noise_verdict(None, 0.1, 0) == (None, None))

    # Paired, one replicate each: everything but the noise floor is still there.
    base = cmp.replicate_stats({"a": [0.2], "b": [0.3], "c": [0.1]})
    arm = cmp.replicate_stats({"a": [0.5], "b": [0.6], "c": [0.4]})
    p = cmp.paired_comparison(base, arm)
    chk("without replicates: difference, interval and sign test, but no σ, MDE or verdict",
        _close(p["mean_diff"], 0.3) and p["ci"] is not None and p["sign_p"] == 0.25
        and (p["sigma"], p["mde"], p["verdict"]) == (None, None, None), p)
    twice = cmp.replicate_stats({"a": [0.1, 0.3], "b": [0.3, 0.3], "c": [0.0, 0.2]})
    p = cmp.paired_comparison(twice, arm)
    chk("with replicates in the baseline only, σ is the baseline's SD",
        _close(p["sigma"], twice["sd"]) and p["verdict"] is not None, p)


def _arm_values():
    """Two arms of two replicates and one of one, on four invented interviews.

    share, worked on paper:
      plain  iv1 .40 .50  iv2 .30 .30  iv3 .60 .50  iv4 .20 .40
             means .45 .30 .55 .30, variances .005 0 .005 .02 -> SD sqrt(.0075)
      hints  iv1 .60 .70  iv2 .50 .40  iv3 .70 .80  iv4 .45 .55
             means .65 .45 .75 .50, variances .005 each      -> SD sqrt(.005)
      differences .20 .15 .20 .20 -> mean .1875, 4 of 4 above, p = 0.125
      σ = sqrt((.0075 + .005) / 2), MDE = 2.8 σ / 2
    """
    share = {
        "plain": {"iv1": [.40, .50], "iv2": [.30, .30], "iv3": [.60, .50], "iv4": [.20, .40]},
        "hints": {"iv1": [.60, .70], "iv2": [.50, .40], "iv3": [.70, .80], "iv4": [.45, .55]},
        "once": {"iv1": [.50], "iv2": [.30], "iv3": [.50], "iv4": [.35]},
    }
    q = {
        "plain": {i: [.5, .5] for i in ("iv1", "iv2", "iv3", "iv4")},
        "hints": {"iv1": [.6, .6], "iv2": [.6, .6], "iv3": [.6, .6], "iv4": [.6, None]},
        "once": {i: [.5] for i in ("iv1", "iv2", "iv3", "iv4")},
    }
    return {arm: {"model_share": share[arm], "q": q[arm]} for arm in share}


def test_arm_paired_table(chk):
    """compare_arms: every arm's summary, every other arm paired with the baseline."""
    print("\narms — the paired table")
    res = cmp.compare_arms(_arm_values(), "plain", ["model_share", "q"])
    plain = res["per_arm"]["plain"]["model_share"]
    chk("per arm: the mean of the replicate means, and the pooled SD",
        _close(plain["mean"], 0.4) and _close(plain["sd"], math.sqrt(0.0075)), plain)
    chk("the baseline is not compared with itself; the others keep their order",
        list(res["pairs"]) == ["hints", "once"])
    r = res["pairs"]["hints"]["model_share"]
    sigma = math.sqrt((0.0075 + 0.005) / 2)
    chk("hints - plain: n 4, mean difference 0.1875",
        r["n"] == 4 and _close(r["mean_diff"], 0.1875), r)
    chk("... every interview above, sign p = 0.125",
        (r["above"], r["below"]) == (4, 0) and r["sign_p"] == 0.125, r)
    chk("... σ is the RMS of the two arms' SDs, MDE is 2.8 σ / √4",
        _close(r["sigma"], sigma) and _close(r["mde"], 2.8 * sigma / 2), r)
    chk("... and 0.1875 exceeds an MDE of about 0.111", r["verdict"] == cmp.VERDICT_EXCEEDS)
    chk("... per interview, the differences it averaged",
        all(_close(r["differences"][i], d) for i, d in
            (("iv1", .20), ("iv2", .15), ("iv3", .20), ("iv4", .20))), r["differences"])
    q = res["pairs"]["hints"]["q"]
    chk("a figure missing in one replicate drops that interview from that figure only",
        q["n"] == 3 and res["per_arm"]["hints"]["q"]["undefined"] == 1
        and "iv4" not in q["differences"], q)
    once = res["pairs"]["once"]["model_share"]
    chk("an arm run once is compared, with the baseline's SD as the noise",
        once["n"] == 4 and _close(once["sigma"], plain["sd"]), once)
    flipped = cmp.compare_arms(_arm_values(), "hints", ["model_share"])
    chk("another baseline flips the sign, not the size",
        _close(flipped["pairs"]["plain"]["model_share"]["mean_diff"], -0.1875)
        and flipped["pairs"]["plain"]["model_share"]["sign_p"] == 0.125)
    single = cmp.compare_arms({"plain": _arm_values()["plain"]}, "plain", ["model_share"])
    chk("one arm: its summary, and no pairs", single["pairs"] == {}
        and _close(single["per_arm"]["plain"]["model_share"]["sd"], math.sqrt(0.0075)))


def test_arm_interview_intersection(chk):
    """Which interviews are paired, and why each other one is not."""
    print("\narms — the interviews every folder of every arm coded")
    coded = {"A [p1]": {"R_1", "R_2", "R_10"}, "A [p2]": {"R_1", "R_2", "R_3", "R_10"},
             "B [h1]": {"R_1", "R_10"}}
    on_disk = {"B [h1]": {"R_1", "R_2", "R_10"}}
    got = cmp.common_interviews(coded, on_disk)
    chk("compared: the interviews in every folder, in natural order",
        got["interviews"] == ["R_1", "R_10"], got)
    chk("left out: every other interview any folder coded",
        got["left_out"] == ["R_2", "R_3"], got)
    chk("why: never coded in a folder",
        got["no_coding"] == {"A [p1]": ["R_3"], "B [h1]": ["R_3"]}, got["no_coding"])
    chk("why: coded, but with no finding — a different gap",
        got["no_finding"] == {"B [h1]": ["R_2"]}, got["no_finding"])
    chk("natural order: R_2 before R_10",
        cmp.common_interviews({"x": {"R_10", "R_2"}})["interviews"] == ["R_2", "R_10"])
    chk("folders with nothing in common: nothing to pair",
        cmp.common_interviews({"x": {"R_1"}, "y": {"R_2"}})["interviews"] == [])
    chk("no folders: nothing", cmp.common_interviews({})["interviews"] == [])

    turns = _hand_turns([20, 100])
    a1 = _hand_run({"R_1": (turns, [("X", 2, 0, 10)]), "R_2": (turns, [("X", 2, 0, 10)])})
    a2 = _hand_run({"R_1": (turns, [("X", 2, 0, 20)])})
    a2.name, a2.path = "hand2", Path("hand2")
    arm_runs = [("A", [a1]), ("B", [a2])]
    labels = cmp.arm_labels(arm_runs)
    chk("labels lead with the arm", labels == ["A [hand]", "B [hand2]"], labels)
    common = cmp.restrict_arms(arm_runs, labels)
    chk("restrict_arms keeps only the paired interviews in every folder",
        list(a1.codings) == ["R_1"] and list(a2.codings) == ["R_1"]
        and common["no_coding"] == {"B [hand2]": ["R_2"]}, common)
    twin = cmp.Run("hand", Path("elsewhere/hand"), {})
    chk("two folders of one basename in one arm do not share a label",
        cmp.arm_labels([("A", [a1, twin])]) == ["A [hand]", "A [hand] (2)"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_arm_interviews(got)
    text = out.getvalue()
    chk("the console says how many were compared, which were left out, and why",
        "on the 2 interview(s)" in text and "left out: R_2, R_3" in text
        and "A [p1] has no coding for R_3" in text
        and "B [h1] coded R_2 but found nothing" in text, text)


def test_arm_parse_refusals(chk):
    """--arm, --baseline and --arms-csv: what is read, and what is refused."""
    print("\narms — the command line, parsed and refused")
    args = _arm_args("coded_a")
    chk("off by default: no --arm, no --baseline, no --arms-csv",
        (args.arm, args.baseline, args.arms_csv) == ([], None, None))
    chk("... and parse_arms then has nothing to do", cmp.parse_arms(args) == ([], None))
    got = cmp.parse_arms(_arm_args("--arm", "plain=a,b", "--arm", "hints = c , d"))
    chk("each arm is a label and its folders; the baseline is the first arm",
        got == ([("plain", ["a", "b"]), ("hints", ["c", "d"])], "plain"), got)
    chk("--baseline picks another",
        cmp.parse_arms(_arm_args("--arm", "p=a", "--arm", "h=b", "--baseline", "h"))[1] == "h")
    chk("--arm goes with --reference",
        _arm_refusal("--arm", "p=a", "--arm", "h=b", "--reference") is None)

    msg = _arm_refusal("coded_a", "--arm", "plain=b,c")
    chk("refused: positional folders mixed with --arm",
        msg is not None and "not both" in msg and "--arm NAME=coded_a" in msg, msg)
    for spec in ("plain", "=a", "plain=", "plain=,"):
        msg = _arm_refusal("--arm", spec)
        chk(f"refused: --arm {spec!r} is not LABEL=FOLDER[,FOLDER...]",
            msg is not None and "LABEL=FOLDER" in msg, msg)
    msg = _arm_refusal("--arm", "p=a", "--arm", "p=b")
    chk("refused: one label given twice, with the one --arm that was meant",
        msg is not None and "--arm p=a,b" in msg, msg)
    msg = _arm_refusal("--arm", "p=a", "--arm", "h=a")
    chk("refused: one folder in two arms",
        msg is not None and "in arm 'p' and in arm 'h'" in msg, msg)
    msg = _arm_refusal("--arm", "p=a,./a")
    chk("refused: one folder twice in an arm, however it is spelled",
        msg is not None and "twice in arm 'p'" in msg, msg)
    msg = _arm_refusal("--arm", "p=a", "--baseline", "q")
    chk("refused: a --baseline that names no arm",
        msg is not None and "names no arm" in msg and "p" in msg, msg)
    for flags in (("coded_a", "--baseline", "p"), ("coded_a", "--arms-csv", "x.csv")):
        msg = _arm_refusal(*flags)
        chk(f"refused: {flags[1]} without --arm", msg is not None and "--arm" in msg, msg)
    msg = _arm_refusal("--arm", "p=a", "--reference-only")
    chk("refused: --arm with --reference-only", msg is not None and "reads no codings" in msg)
    msg = _arm_refusal("--arm", "p=a", "--all-interviews")
    chk("refused: --arm with --all-interviews",
        msg is not None and "every folder of every arm" in msg, msg)

    helptext = " ".join(cmp.build_parser().format_help().split())
    chk("the --arms-csv help lists its columns in order",
        ", ".join(cmp.ARMS_CSV_COLUMNS) in helptext)
    chk("every reference figure an arm is compared on is a --per-interview column",
        all(k in cmp.SCORECARD_FIELDS for k, _, _, ref in cmp.ARM_METRICS if ref))


def test_arm_manifest_warnings(chk):
    """An arm whose folders are not one configuration is warned about, not refused."""
    print("\narms — are an arm's folders replicates?")
    def man(model="m-x", prompt="a" * 64, study="s" * 64, row_prompt=None):
        return {"model": model, "prompt_sha256": prompt, "study_config_sha256": study,
                "interviews": [{"interview_id": "R_1", "prompt_sha256": row_prompt or prompt,
                                "study_config_sha256": study}]}
    def run(name, manifest):
        return cmp.Run(name, Path(name), manifest)
    chk("replicates that agree: nothing to say",
        cmp.arm_manifest_warnings("p", [run("r1", man()), run("r2", man())]) == [])
    w = cmp.arm_manifest_warnings("p", [run("r1", man()), run("r2", man(prompt="b" * 64))])
    chk("two prompts: one warning, naming each folder's prompt",
        len(w) == 1 and "prompt" in w[0] and "r1 aaaaaaaaaaaa" in w[0]
        and "r2 bbbbbbbbbbbb" in w[0] and "noise" in w[0], w)
    w = cmp.arm_manifest_warnings("p", [run("r1", man()), run("r2", man(model="m-y"))])
    chk("two models: warned", len(w) == 1 and "model" in w[0] and "m-y" in w[0], w)
    w = cmp.arm_manifest_warnings("p", [run("r1", man()), run("r2", man(study="t" * 64))])
    chk("two study configs: warned", len(w) == 1 and "study config" in w[0], w)
    w = cmp.arm_manifest_warnings("p", [run("r1", man()),
                                        run("r2", man(row_prompt="c" * 64))])
    chk("a folder resumed under another prompt is caught by its rows",
        len(w) == 1 and "cccccccccccc" in w[0], w)
    older = man()
    del older["study_config_sha256"]
    for r in older["interviews"]:
        del r["study_config_sha256"]
    chk("a key one manifest never recorded is not a disagreement",
        cmp.arm_manifest_warnings("p", [run("r1", man()), run("r2", older)]) == [])
    w = cmp.arm_manifest_warnings("p", [run("r1", man()), run("r2", {})])
    chk("a replicate with no manifest: warned", len(w) == 1 and "no run manifest in r2" in w[0], w)
    chk("... but an arm of one folder has no replicate to be one of",
        cmp.arm_manifest_warnings("p", [run("r1", {})]) == [])


def test_arm_folder_metrics(chk):
    """The per-interview figures an arm is compared on, for one folder."""
    print("\narms — one folder's figures per interview")
    turns = _turns()
    findings = [_finding("R_01-1", "X", Q2, "turn 002"), _finding("R_01-2", "Y", Q4, "turn 004"),
                _finding("R_01-3", "Y", "How did the change begin for your team?", "turn 001")]
    run = _verified_run(turns, findings)
    got = cmp.folder_metrics(run, None)
    cov = vc.respondent_coverage(findings, turns)
    chk("share of speech is vc.respondent_coverage's density",
        _close(got["model_share"]["R_01"], cov["density"]), (got["model_share"], cov))
    chk("a quotation of the interviewer covers nothing, but is a finding",
        got["findings"]["R_01"] == 3.0 and cov["outside_respondent"] == 1)
    chk("passages per 1,000 respondent characters",
        _close(got["model_passages_per_1k"]["R_01"], 2000 / cov["respondent_chars"]))
    chk("median quote length", got["median_model_quote_chars"]["R_01"]
        == (len(Q2) + len(Q4)) / 2)
    chk("without a reference, no reference figure",
        all(got[k]["R_01"] is None for k, _, _, ref in cmp.ARM_METRICS if ref))

    segs = [cmp.RefSegment("R_01", "A", "", Q2), cmp.RefSegment("R_01", "B", "", Q6)]
    cmp.locate_segments(segs, turns)
    ref = cmp.reference_stats(run, {"R_01": segs}, 0.5, False)
    row = ref["scorecard"]["per_interview"][0]
    got = cmp.folder_metrics(run, ref)
    chk("with a reference, each figure is the run's own scorecard figure",
        all(got[k]["R_01"] == row[k] for k, _, _, r in cmp.ARM_METRICS if r),
        {k: (got[k]["R_01"], row[k]) for k, _, _, r in cmp.ARM_METRICS if r})
    chk("... and the share of speech is the scorecard's, before rounding",
        _close(round(got["model_share"]["R_01"], 4), row["model_share"]))
    blind = cmp.Coded("R_09", [_finding("R_09-1", "X", Q2)], None, [])
    blind.verif, blind.hits = cmp.verify_by_position(blind.findings, [])
    run.codings["R_09"] = blind
    got = cmp.folder_metrics(run, ref)
    chk("an interview with no transcript: no share, but its findings count",
        got["model_share"]["R_09"] is None and got["findings"]["R_09"] == 1.0
        and got["q"]["R_09"] is None, {k: v.get("R_09") for k, v in got.items()})


def _arm_folders(root):
    """Two arms of two replicates in `root`, coded from invented transcripts.

      plain p1  R_01 Q2        R_02 Q2           R_03 Q2
            p2  R_01 Q2 Q4     R_02 Q2           (no R_03)
      hints h1  R_01 Q2 Q4 Q6  R_02 Q2 Q4 Q6     R_03 Q2
            h2  R_01 Q2 Q4     R_02 Q2 Q4 Q6     R_03 a note, no finding
    """
    from fixtures_test import _write_run, _fnd
    code = list(vc.SUBQ)[0]
    tdir = root / "t"
    tdir.mkdir()
    for iid in ("R_01", "R_02", "R_03"):
        (tdir / f"{iid}.txt").write_text(TRANSCRIPT.replace("R_01", iid), encoding="utf-8")
    locs = {Q2: "turn 002", Q4: "turn 004", Q6: "turn 006"}

    def coding(plan):
        return {iid: [_fnd(iid, f"{iid}-{n}", code, q, locs[q]) for n, q in enumerate(qs, 1)]
                for iid, qs in plan.items()}
    plans = {"p1": {"R_01": [Q2], "R_02": [Q2], "R_03": [Q2]},
             "p2": {"R_01": [Q2, Q4], "R_02": [Q2]},
             "h1": {"R_01": [Q2, Q4, Q6], "R_02": [Q2, Q4, Q6], "R_03": [Q2]},
             "h2": {"R_01": [Q2, Q4], "R_02": [Q2, Q4, Q6]}}
    for name, plan in plans.items():
        _write_run(root / name, "model-x", coding(plan), tdir)
    (root / "h2" / "R_03.jsonl").write_text(json.dumps(
        {"schema": vc.SCHEMA, "record_type": "note", "interview_id": "R_03",
         "note": "nothing to code"}) + "\n", encoding="utf-8")
    return {name: str(root / name) for name in plans}


def test_arm_report_end_to_end(chk):
    """Two arms of two replicates, written to disk, read back, compared and written."""
    print("\narms — two arms of two replicates, end to end")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        f = _arm_folders(root)
        arms, baseline = cmp.parse_arms(_arm_args(
            "--arm", f"plain={f['p1']},{f['p2']}", "--arm", f"hints={f['h1']},{f['h2']}"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            arm_runs = cmp.load_arms(arms, None, {}, False)
        labels = cmp.arm_labels(arm_runs)
        common = cmp.restrict_arms(arm_runs, labels)
        chk("paired on the interviews every replicate coded with a finding",
            common["interviews"] == ["R_01", "R_02"] and common["left_out"] == ["R_03"],
            common)
        chk("... and says why R_03 is out: one replicate never coded it, one found nothing",
            common["no_coding"] == {"plain [p2]": ["R_03"]}
            and common["no_finding"] == {"hints [h2]": ["R_03"]}, common)
        chk("every folder now holds exactly those interviews",
            all(sorted(r.codings) == ["R_01", "R_02"] for _, rs in arm_runs for r in rs))
        chk("the fixture's replicates agree on model and prompt: no warning",
            all(cmp.arm_manifest_warnings(a, rs) == [] for a, rs in arm_runs))

        result = cmp.arms_report(arm_runs, {}, common, baseline, False)
        chk("without a reference, only the reference-free figures",
            result["metrics"] == [k for k, _, _, ref in cmp.ARM_METRICS if not ref],
            result["metrics"])
        # findings: plain R_01 1,2 -> 1.5, R_02 1,1 -> 1; hints R_01 3,2 -> 2.5, R_02 3,3
        # -> 3. Differences 1 and 2, mean 1.5. Each arm's variances 0.5 and 0, so both
        # SDs are 0.5, σ = 0.5 and the MDE 2.8 * 0.5 / √2 ≈ 0.99.
        r = result["pairs"]["hints"]["findings"]
        chk("findings per interview: +1.5, above the MDE of about 0.99",
            _close(r["mean_diff"], 1.5) and _close(r["sigma"], 0.5)
            and _close(r["mde"], 2.8 * 0.5 / math.sqrt(2))
            and r["verdict"] == cmp.VERDICT_EXCEEDS, r)
        chk("... 2 of 2 interviews above: sign p = 0.5", r["sign_p"] == 0.5, r)
        share = result["pairs"]["hints"]["model_share"]
        chk("the arm that quotes more covers more speech in every interview",
            share["above"] == 2 and share["mean_diff"] > 0, share)
        chk("the roster: replicates, model and short prompt per arm",
            [(a["label"], a["replicates"], a["model"], a["prompt_sha256"])
             for a in result["arms"]] == [("plain", 2, "model-x", "deadbeef"),
                                          ("hints", 2, "model-x", "deadbeef")],
            result["arms"])
        chk("the whole result goes into --json as it is", bool(json.dumps(result)))

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmp.print_arms(result)
        text = out.getvalue()
        chk("printed: the arms, each arm's replicate SD, and the paired table",
            "=== arms" in text and "plain (baseline)" in text and "rep. SD" in text
            and "hints - plain, paired interview by interview" in text, text)
        chk("... with the MDE, a verdict, and no 'unknown noise floor'",
            "MDE" in text and cmp.VERDICT_EXCEEDS in text and cmp.NO_NOISE_FLOOR not in text)
        chk("... over the interviews it paired", "over the 2 interviews" in text)

        path = root / "arms.csv"
        n = cmp.write_arms_csv(path, result)
        rows = list(csv.reader(path.open(encoding="utf-8")))
    chk("--arms-csv: the documented header", rows[0] == cmp.ARMS_CSV_COLUMNS, rows[0])
    chk("... one row per (arm, metric) against the baseline",
        n == len(result["metrics"]) == len(rows) - 1, (n, len(rows)))
    body = {r[2]: dict(zip(rows[0], r)) for r in rows[1:]}
    chk("... figures land in their columns",
        body["findings"]["arm"] == "hints" and body["findings"]["baseline"] == "plain"
        and body["findings"]["n"] == "2" and body["findings"]["mean_diff"] == "1.5"
        and body["findings"]["sign_p"] == "0.5"
        and body["findings"]["verdict"] == cmp.VERDICT_EXCEEDS, body.get("findings"))


def test_arm_without_replicates(chk):
    """Arms run once each: every figure but the noise floor, and no verdict."""
    print("\narms — arms run once each")
    values = {"plain": {"model_share": {"iv1": [.4], "iv2": [.3]}},
              "hints": {"model_share": {"iv1": [.6], "iv2": [.5]}}}
    res = cmp.compare_arms(values, "plain", ["model_share"])
    res.update(arms=[{"label": a, "folders": [a], "names": [a], "replicates": 1,
                      "model": "m", "prompt_sha256": "p"} for a in values],
               interviews=["iv1", "iv2"])
    r = res["pairs"]["hints"]["model_share"]
    chk("a difference, but no σ, MDE or verdict",
        _close(r["mean_diff"], 0.2) and (r["sigma"], r["mde"], r["verdict"]) == (None, None, None))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_arms(res)
    text = out.getvalue()
    chk("printed: 'noise floor unknown — run each arm at least twice'",
        "! noise floor unknown — run each arm at least twice" in text, text)
    table = text[text.find("hints - plain"):text.find("! noise floor")]
    chk("... and no verdict in the table",
        cmp.VERDICT_EXCEEDS not in table and cmp.VERDICT_WITHIN not in table, table)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "arms.csv"
        cmp.write_arms_csv(path, res)
        row = dict(zip(*list(csv.reader(path.open(encoding="utf-8")))))
    chk("--arms-csv: empty σ, MDE and verdict, not zeros",
        (row["sigma"], row["mde"], row["verdict"]) == ("", "", ""), row)

    single = cmp.compare_arms({"plain": {"model_share": {"iv1": [.4, .5]}}}, "plain",
                              ["model_share"])
    single.update(arms=[{"label": "plain", "folders": ["a", "b"], "names": ["a", "b"],
                         "replicates": 2, "model": "m", "prompt_sha256": "p"}],
                  interviews=["iv1"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_arms(single)
    chk("one arm: its noise, and a note that there is nothing to compare",
        "nothing to compare it with" in out.getvalue(), out.getvalue())


def test_specificity_above_chance(chk):
    """Specificity less its value at random placement, per interview and pooled."""
    print("\nscorecard — specificity above chance")
    w = cmp.where_figures(1000, 400, 300, 200)
    chk("specificity 500/600 less the 700/1000 left unmarked anywhere",
        _close(w["specificity_above_chance"], 500 / 600 - 0.7), w)
    rand = cmp.where_figures(1000, 400, 300, 120)
    more = cmp.where_figures(1000, 400, 600, 240)
    chk("random placement scores 0 at any amount ...",
        _close(rand["specificity_above_chance"], 0.0)
        and _close(more["specificity_above_chance"], 0.0), (rand, more))
    chk("... while specificity itself falls from 0.7 to 0.4 as the model marks more",
        _close(rand["specificity"], 0.7) and _close(more["specificity"], 0.4))
    chk("undefined where specificity is: a side that marked nothing or everything",
        cmp.where_figures(1000, 400, 0, 0)["specificity_above_chance"] is None
        and cmp.where_figures(1000, 1000, 300, 300)["specificity_above_chance"] is None)
    chk("a --per-interview column, appended after the ones before it",
        cmp.SCORECARD_FIELDS[-2:] == ["specificity_above_chance", "human_segments_edited"]
        and cmp.PER_INTERVIEW_COLUMNS[-2:] == ["specificity_above_chance",
                                               "human_segments_edited"])
    card = cmp.build_scorecard([{"interview_id": "a", "respondent_chars": 1000,
                                 "human_chars": 400, "model_chars": 300,
                                 "shared_chars": 200}], [], False, False)
    chk("in the pooled scorecard, the mean over interviews and each interview's row",
        _close(card["pooled"]["specificity_above_chance"], round(500 / 600 - 0.7, 4))
        and _close(card["mean_over_interviews"]["specificity_above_chance"],
                   round(500 / 600 - 0.7, 4))
        and "specificity_above_chance" in card["per_interview"][0], card["pooled"])
    chk("... and an arm is compared on it",
        "specificity_above_chance" in [k for k, *_ in cmp.ARM_METRICS])


def test_arm_verdict_spread(chk):
    """Above the MDE is not enough: the interval over interviews must leave out 0."""
    print("\narms — a difference larger than noise, in no one direction")
    mde, v = cmp.noise_verdict(0.10, 0.12, 19, [0.01, 0.20])
    chk("above the MDE, interval clear of zero: exceeds noise",
        v == cmp.VERDICT_EXCEEDS and _close(mde, 2.8 * 0.12 / math.sqrt(19)), (mde, v))
    chk("above the MDE, interval taking in zero: varies by interview",
        cmp.noise_verdict(0.10, 0.12, 19, [-0.02, 0.20])[1] == cmp.VERDICT_SPREAD)
    chk("... an interval that ends at zero takes it in",
        cmp.noise_verdict(0.10, 0.12, 19, [0.0, 0.20])[1] == cmp.VERDICT_SPREAD
        and cmp.noise_verdict(-0.10, 0.12, 19, [-0.2, 0.0])[1] == cmp.VERDICT_SPREAD)
    chk("below the MDE stays within noise, whatever the interval",
        cmp.noise_verdict(0.05, 0.12, 19, [0.01, 0.09])[1] == cmp.VERDICT_WITHIN
        and cmp.noise_verdict(0.05, 0.12, 19, [-0.1, 0.2])[1] == cmp.VERDICT_WITHIN)
    chk("no interval (one interview): the MDE alone, as before",
        cmp.noise_verdict(0.5, 0.12, 1, None)[1] == cmp.VERDICT_EXCEEDS)
    chk("no σ: still no verdict, interval or not",
        cmp.noise_verdict(0.5, None, 19, [0.1, 0.9]) == (None, None))

    # Six interviews, replicates 0.02 apart: the noise is tiny. Three rise by 0.4
    # and three fall by 0.3 — a mean of +0.05, far above an MDE of about 0.016,
    # and no direction at all.
    ids = [f"iv{i}" for i in range(6)]
    shift = [0.4, 0.4, 0.4, -0.3, -0.3, -0.3]
    base = cmp.replicate_stats({i: [0.5, 0.52] for i in ids})
    arm = cmp.replicate_stats({i: [0.5 + d, 0.52 + d] for i, d in zip(ids, shift)})
    r = cmp.paired_comparison(base, arm)
    chk("interviews moving both ways by more than the noise: varies by interview",
        _close(r["mean_diff"], 0.05) and r["mde"] < 0.05 and r["ci"][0] < 0 < r["ci"][1]
        and (r["above"], r["below"]) == (3, 3) and r["verdict"] == cmp.VERDICT_SPREAD, r)
    same = cmp.replicate_stats({i: [0.6, 0.62] for i in ids})
    r = cmp.paired_comparison(base, same)
    chk("every interview up by the same 0.1: exceeds noise",
        _close(r["mean_diff"], 0.1) and r["verdict"] == cmp.VERDICT_EXCEEDS, r)


def test_arm_pooled(chk):
    """Q and specificity above chance from summed characters, paired by interview."""
    print("\narms — the pooled figures")
    cells = [(1000.0, 800.0, 300.0, 280.0), (2000.0, 1800.0, 900.0, 850.0)]
    got = cmp.pooled_figures(cells)
    w = cmp.where_figures(3000, 2600, 1200, 1130)
    chk("the cells are summed first, and the figures read once off the sum",
        _close(got["q_pooled"], w["q"])
        and _close(got["specificity_above_chance_pooled"], w["specificity_above_chance"]),
        (got, w))
    chk("no interview: no figure", cmp.pooled_figures([])["q_pooled"] is None)
    per = [{"iv1": (1000.0, 800.0, 300.0, 280.0), "iv2": (500.0, 400.0, 100.0, 90.0)},
           {"iv1": (1000.0, 800.0, 500.0, 440.0)}]
    got = cmp.arm_cells(per, ["iv1", "iv2", "iv3"])
    chk("an arm's cells are its replicates' means, where every replicate has them",
        got == {"iv1": (1000.0, 800.0, 400.0, 360.0)}, got)

    base = {f"iv{i}": (1000.0 + 100 * i, 850.0 + 90 * i, 300.0, 270.0 - 5 * i)
            for i in range(6)}
    r = cmp.pooled_comparison(base, dict(base))
    chk("an arm identical to the baseline differs by 0 in every draw — the draws "
        "are paired", all(_close(r[k]["mean_diff"], 0.0) and r[k]["ci"] == [0.0, 0.0]
                          and r[k]["verdict"] == cmp.VERDICT_WITHIN for k in r), r)
    better = {i: (n, h, m, min(m, s + 25)) for i, (n, h, m, s) in base.items()}
    r = cmp.pooled_comparison(base, better)
    q = r["q_pooled"]
    want = (cmp.pooled_figures(list(better.values()))["q_pooled"]
            - cmp.pooled_figures(list(base.values()))["q_pooled"])
    chk("the difference is the two pooled figures' difference",
        _close(q["mean_diff"], want), (q, want))
    chk("more overlap in every interview: an interval clear of 0, exceeds noise",
        q["ci"][0] > 0 and q["verdict"] == cmp.VERDICT_EXCEEDS, q)
    chk("... with no sign test, σ or MDE: a pooled figure has no replicate SD",
        (q["sign_p"], q["above"], q["sigma"], q["mde"]) == (None, None, None, None), q)
    chk("the same draw every time: random.Random(0)",
        cmp.pooled_comparison(base, better) == r)
    one = cmp.pooled_comparison({"iv0": base["iv0"]}, {"iv0": better["iv0"]})
    chk("one interview: a difference, but no interval and no verdict",
        one["q_pooled"]["mean_diff"] is not None and one["q_pooled"]["ci"] is None
        and one["q_pooled"]["verdict"] is None, one)


def test_arm_pooled_report(chk):
    """With a reference, the pooled rows join the table and --arms-csv."""
    print("\narms — pooled rows through the report")
    turns = _hand_turns([20, 100])
    ids = ["R_1", "R_2", "R_3"]
    arm_runs = []
    for arm, reps in (("plain", ("p1", "p2")), ("wide", ("w1", "w2"))):
        runs = []
        for name in reps:
            run = _hand_run({i: (turns, [("X", 2, 0, 10)]) for i in ids})
            run.name, run.path = name, Path(name)
            runs.append(run)
        arm_runs.append((arm, runs))
    marked = {"p1": 300, "p2": 320, "w1": 500, "w2": 520}
    refs = {}
    for _, runs in arm_runs:
        for run in runs:
            m = marked[run.name]
            rows = []
            for k, i in enumerate(ids):
                raw = {"respondent_chars": 1000 + 100 * k, "human_chars": 800 + 50 * k,
                       "model_chars": m, "shared_chars": int(m * (0.8 + 0.02 * k))}
                rows.append({"interview_id": i, **raw, **cmp.card_figures(raw)})
            refs[str(run.path)] = {"scorecard": {"per_interview": rows}}
    common = cmp.restrict_arms(arm_runs, cmp.arm_labels(arm_runs))
    result = cmp.arms_report(arm_runs, refs, common, "plain", True)
    pooled = [k for k, *_ in cmp.ARM_POOLED]
    chk("with a reference, the pooled figures come last in the metrics",
        result["metrics"][-len(pooled):] == pooled, result["metrics"])
    cells = cmp.arm_cells([cmp.folder_cells(r, refs[str(r.path)]) for r in arm_runs[1][1]],
                          ids)
    chk("each arm's pooled Q is read off its replicate-mean cells",
        _close(result["per_arm"]["wide"]["q_pooled"]["mean"],
               cmp.pooled_figures(list(cells.values()))["q_pooled"])
        and result["per_arm"]["wide"]["q_pooled"]["sd"] is None, result["per_arm"]["wide"])
    pair = result["pairs"]["wide"]["q_pooled"]
    chk("... and paired against the baseline over the same interviews",
        pair["n"] == 3 and pair["mean_diff"] is not None and pair["verdict"] is not None, pair)
    without = cmp.arms_report(arm_runs, {}, common, "plain", False)
    chk("without a reference, no pooled figure",
        not set(pooled) & set(without["metrics"]), without["metrics"])

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_arms(result)
    text = out.getvalue()
    chk("printed: the pooled rows, and specificity above chance",
        "Yule's Q, pooled" in text and "specificity above chance, pooled" in text
        and "specificity above chance " in text, text)
    chk("... explained, with the new verdict",
        "pooled       —" in text and "above chance —" in text and cmp.VERDICT_SPREAD in text,
        text)
    chk("... and a pooled row is never listed as having no noise floor",
        "no noise floor for" not in text, text)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "arms.csv"
        n = cmp.write_arms_csv(path, result)
        rows = list(csv.reader(path.open(encoding="utf-8")))
    body = {r[2]: dict(zip(rows[0], r)) for r in rows[1:]}
    chk("--arms-csv: one row per metric, the pooled ones included, header unchanged",
        n == len(result["metrics"]) and rows[0] == cmp.ARMS_CSV_COLUMNS
        and set(pooled) <= set(body), (n, list(body)))
    chk("... a pooled row has a difference, an interval and a verdict, and empty sign "
        "p, σ and MDE", body["q_pooled"]["mean_diff"] != "" and body["q_pooled"]["ci_lo"] != ""
        and body["q_pooled"]["verdict"] != ""
        and (body["q_pooled"]["sign_p"], body["q_pooled"]["sigma"], body["q_pooled"]["mde"])
        == ("", "", ""), body["q_pooled"])


def test_gap_selectivity(chk):
    """Whether a gap round dismissed what the human left unmarked."""
    print("\ngap round — its dismissals against the human coding")
    turns = _hand_turns([20, 100, 20, 100])
    human = {2: [(0, 50)], 4: [(0, 100)]}
    gaps = [{"gap_id": "G01", "turn": 2, "start": 0, "end": 40, "answer": "dismissed"},
            {"gap_id": "G02", "turn": 2, "start": 60, "end": 100, "answer": "dismissed"},
            {"gap_id": "G03", "turn": 4, "start": 10, "end": 60, "answer": "coded"},
            {"gap_id": "G04", "turn": 4, "start": 70, "end": 90, "answer": "unanswered"},
            {"gap_id": "G05", "turn": 3, "start": 0, "end": 10, "answer": "dismissed"},
            {"gap_id": "G06", "turn": 2, "start": 90, "end": 120, "answer": "coded"},
            {"gap_id": "G07", "turn": 4, "start": 0, "end": 5, "answer": "maybe"}]
    row = cmp.gap_selectivity_row("R_1", gaps, turns, human)
    chk("per answer: stretches, their characters, and the characters the human marked",
        row["dismissed"] == {"stretches": 2, "chars": 80, "human_chars": 40}
        and row["coded"] == {"stretches": 1, "chars": 50, "human_chars": 50}
        and row["unanswered"] == {"stretches": 1, "chars": 20, "human_chars": 20}, row)
    chk("a stretch in an interviewer turn, past its turn's end, or with an unknown "
        "answer is unread, not measured", row["unread"] == 3, row)
    g = cmp.gap_selectivity([row])
    chk("the summary: shares by answer, and all listed as the base rate",
        _close(g["by_answer"]["coded"]["human_share"], 1.0)
        and _close(g["by_answer"]["dismissed"]["human_share"], 0.5)
        and g["listed"]["stretches"] == 4 and _close(g["listed"]["human_share"], 110 / 150), g)
    chk("coded - dismissed is the selectivity; one interview has no interval",
        _close(g["coded_minus_dismissed"], 0.5) and g["ci"] is None, g)

    def iv(coded, dismissed):
        r = {"interview_id": "x", "unread": 0,
             "unanswered": {"stretches": 0, "chars": 0, "human_chars": 0}}
        for a, share in (("coded", coded), ("dismissed", dismissed)):
            r[a] = {"stretches": 1, "chars": 100, "human_chars": int(100 * share)}
        return r
    sel = cmp.gap_selectivity([iv(0.9, 0.3)] * 5)
    chk("a round that dismisses what the coder left unmarked: +60 points, clear of 0",
        _close(sel["coded_minus_dismissed"], 0.6) and sel["ci"][0] > 0, sel)
    blind = cmp.gap_selectivity([iv(0.8, 0.8), iv(0.9, 0.9), iv(0.7, 0.7)])
    chk("a round blind to the coder: 0", _close(blind["coded_minus_dismissed"], 0.0), blind)
    none = dict(iv(0.9, 0.3), coded={"stretches": 0, "chars": 0, "human_chars": 0})
    chk("a round that coded nothing has no selectivity",
        cmp.gap_selectivity([none])["coded_minus_dismissed"] is None)
    chk("no gap round: nothing", cmp.gap_selectivity([]) is None)

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        chk("no sidecar: no gap round", cmp.gap_stretches(folder, "R_01") is None)
        (folder / "R_01.gaps.json").write_text(json.dumps(
            {"interview_id": "R_01", "gaps": gaps[:2], "summary": {}}), encoding="utf-8")
        chk("the sidecar's stretches are read", cmp.gap_stretches(folder, "R_01") == gaps[:2])
        (folder / "R_02.gaps.json").write_text(json.dumps(
            {"interview_id": "R_09", "gaps": gaps[:2]}), encoding="utf-8")
        (folder / "R_03.gaps.json").write_text("{not json", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            other = cmp.gap_stretches(folder, "R_02")
            broken = cmp.gap_stretches(folder, "R_03")
        chk("a sidecar naming another interview, or not JSON, is left out and said so",
            other is None and broken is None and "R_09" in err.getvalue()
            and "unreadable" in err.getvalue(), err.getvalue())

    # Through reference_stats, on the invented interview: the human marked Q2.
    turns = _turns()
    run = _verified_run(turns, [_finding("R_01-1", "X", Q4, "turn 004")])
    segs = [cmp.RefSegment("R_01", "A", "", Q2)]
    cmp.locate_segments(segs, turns)
    h = segs[0].hit
    six = next(t for t in turns if t.number == 6)
    run.codings["R_01"].gaps = [
        {"turn": h.turn, "start": h.start, "end": h.end, "answer": "dismissed"},
        {"turn": 6, "start": 0, "end": len(six.text), "answer": "coded"}]
    ref = cmp.reference_stats(run, {"R_01": segs}, 0.5, False)
    g = ref["gap_round"]
    chk("reference_stats measures each stretch against the located human spans",
        g["by_answer"]["dismissed"]["human_chars"] == h.end - h.start
        and g["by_answer"]["coded"]["human_chars"] == 0
        and _close(g["coded_minus_dismissed"], -1.0), g)
    chk("... and has no gap round for a folder without one",
        cmp.reference_stats(_verified_run(turns, [_finding("R_01-1", "X", Q4)]),
                            {"R_01": segs}, 0.5, False)["gap_round"] is None)
    stats = [{"key": "k", "label": "gaps-r1"}]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_gap_round(stats, {"k": ref})
    text = out.getvalue()
    chk("printed: the table, the selectivity and what it means",
        "=== gap round" in text and "dismissed" in text and "all listed" in text
        and "coded - dismissed -100.0 points" in text and "base rate" in text, text)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_gap_round(stats, {"k": {"gap_round": None}})
    chk("... and nothing at all without a gap round", out.getvalue() == "", out.getvalue())
    chk("the sidecar carries no text: every stretch is offsets and an answer",
        all(set(x) <= {"gap_id", "turn", "start", "end", "chars", "answer",
                       "findings_added"} for x in gaps))


def test_chance_corrected_identity(chk):
    """Specificity above chance and α normalised are one excess, two ceilings."""
    print("\nscorecard — what the chance-corrected figures are")
    for n, h, m, sh in ((1000, 877, 400, 371), (1000, 877, 700, 638), (1000, 300, 600, 250)):
        w = cmp.where_figures(n, h, m, sh)
        excess = sh - h * m / n
        chk(f"n={n} h={h} m={m}: above chance is the excess over the human-unmarked text",
            _close(w["specificity_above_chance"], excess / (n - h)), w)
        chk("... and α normalised the same excess over the most the amounts allow",
            _close(w["alpha_norm"], excess / (min(h, m) - h * m / n)), w)
    lo, hi = cmp.where_figures(1000, 877, 400, 371), cmp.where_figures(1000, 877, 700, 638)
    chk("while the model marks less than the human: above chance = α normalised × its share",
        _close(lo["specificity_above_chance"], lo["alpha_norm"] * 0.4)
        and _close(hi["specificity_above_chance"], hi["alpha_norm"] * 0.7))
    chk("... so marking more at LOWER purity can still raise it — why it is read beside "
        "the amount, and placement on Q",
        hi["alpha_norm"] < lo["alpha_norm"]
        and hi["specificity_above_chance"] > lo["specificity_above_chance"], (lo, hi))
    pure = cmp.where_figures(1000, 877, 400, 400)
    chk("α normalised is purity: every model character inside the human's scores 1",
        _close(pure["alpha_norm"], 1.0) and _close(pure["specificity_above_chance"], 0.4), pure)


def _labels(plan):
    """{(interview, segment): (code, category, model code)} from {interview: [(category,
    model code)]}, the code being the category and the segment's position."""
    return {(iv, k): (f"{cat}{k % 3}", cat, lab)
            for iv, segs in plan.items() for k, (cat, lab) in enumerate(segs)}


def test_ami_shared_segments(chk):
    """AMI compared on the segments every run labelled, not on each run's own."""
    print("\narms — AMI on the segments every folder labelled")
    good = [("A", "Q1"), ("B", "Q2")] * 3
    base = _labels({iv: good for iv in ("iv1", "iv2", "iv3")})
    # The same labels on the same segments, plus segments only this arm reached,
    # labelled against the grain: the scorecard's AMI over its own set falls.
    wide = dict(base)
    wide.update({(iv, 10 + j): ("C0", "C", "Q1" if j % 2 else "Q2")
                 for iv in ("iv1", "iv2", "iv3") for j in range(4)})
    wide.update({(iv, 20 + j): ("A1", "A", "Q2") for iv in ("iv1", "iv2") for j in range(3)})
    own = lambda d, side: cmp._content_ami(d, sorted(d), side)
    chk("(fixture) over its own segments the wider run scores lower",
        own(wide, "category") < own(base, "category"), (own(wide, "category"), own(base, "category")))
    res = cmp.compare_content({"base": [base, dict(base)], "wide": [wide, dict(wide)]}, "base")
    chk.eq("shared: the segments every folder of every arm labelled",
           (res["shared"]["segments"], res["shared"]["interviews"],
            res["shared"]["with_category"], res["shared"]["with_code"]), (18, 3, 18, 18))
    r = res["pairs"]["wide"]["ami_category_shared"]
    chk("on the shared segments the two arms agree exactly: 0, in every draw",
        _close(r["mean_diff"], 0.0) and r["ci"] == [0.0, 0.0] and r["verdict"] == cmp.VERDICT_WITHIN, r)
    chk("... each arm's figure the mean of its replicates' AMI over those segments",
        _close(res["per_arm"]["base"]["ami_category_shared"]["mean"],
               cmp._content_ami(base, sorted(base), "category")), res["per_arm"]["base"])

    worse = _labels({iv: [("A", "Q1"), ("B", "Q1"), ("A", "Q2"), ("B", "Q2"), ("A", "Q1"),
                          ("B", "Q2")] for iv in ("iv1", "iv2", "iv3")})
    res = cmp.compare_content({"base": [base, base], "worse": [worse, worse]}, "base")
    r = res["pairs"]["worse"]["ami_category_shared"]
    chk("labels that track the human less on the same segments: below, clear of 0",
        r["mean_diff"] < 0 and r["ci"][1] < 0 and r["verdict"] == cmp.VERDICT_EXCEEDS, r)
    chk("... one value per run: no sign test, σ or MDE",
        (r["sign_p"], r["above"], r["sigma"], r["mde"]) == (None, None, None, None), r)
    chk("the same draw every time", cmp.compare_content(
        {"base": [base, base], "worse": [worse, worse]}, "base") == res)
    none = cmp.compare_content({"base": [base], "other": [{}]}, "base")
    chk("no segment labelled by every folder: nothing shared, no figure",
        none["shared"]["segments"] == 0
        and none["per_arm"]["base"]["ami_category_shared"]["mean"] is None, none["shared"])


def test_ami_shared_report(chk):
    """reference_stats keys each label to its segment, and the arms table carries it."""
    print("\narms — shared-segment AMI through the report")
    turns = _turns()
    run = _verified_run(turns, [_finding("R_01-1", "X", Q2, "turn 002"),
                                _finding("R_01-2", "Y", Q4, "turn 004")])
    segs = [cmp.RefSegment("R_01", "c1", "", Q6, category="later"),
            cmp.RefSegment("R_01", "c2", "", Q2, category="start"),
            cmp.RefSegment("R_01", "c3", "", Q4, category="middle")]
    cmp.locate_segments(segs, turns)
    ref = cmp.reference_stats(run, {"R_01": segs}, 0.5, False)
    chk.eq("each label is keyed by its segment's position in the reference",
           sorted(ref["content_labels"]),
           [("R_01", 1, "c2", "start", "X"), ("R_01", 2, "c3", "middle", "Y")])

    hand = _hand_turns([20, 100])
    ids = ["R_1", "R_2", "R_3"]
    arm_runs, refs = [], {}
    plans = {"p1": good_plan(), "p2": good_plan(), "w1": good_plan(extra=True),
             "w2": good_plan(extra=True)}
    for arm, reps in (("plain", ("p1", "p2")), ("wide", ("w1", "w2"))):
        runs = []
        for name in reps:
            r = _hand_run({i: (hand, [("X", 2, 0, 10)]) for i in ids})
            r.name, r.path = name, Path(name)
            runs.append(r)
            raw = {"respondent_chars": 1000, "human_chars": 800, "model_chars": 400,
                   "shared_chars": 360}
            refs[name] = {"scorecard": {"per_interview": [
                {"interview_id": i, **raw, **cmp.card_figures(raw)} for i in ids]},
                "content_labels": plans[name]}
        arm_runs.append((arm, runs))
    common = cmp.restrict_arms(arm_runs, cmp.arm_labels(arm_runs))
    result = cmp.arms_report(arm_runs, refs, common, "plain", True)
    keys = [k for k, *_ in cmp.ARM_CONTENT]
    chk("with labels, both AMI rows come last in the metrics",
        result["metrics"][-2:] == keys, result["metrics"])
    chk("... over the segments both arms labelled",
        result["content_shared"]["segments"] == 12, result["content_shared"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_arms(result)
    text = out.getvalue()
    chk("printed: the rows, how many segments, and what 'shared' means",
        "AMI by category, shared segments" in text and "AMI rows: over the 12 human" in text
        and "shared       —" in text and "no noise floor for" not in text, text)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "arms.csv"
        cmp.write_arms_csv(path, result)
        body = {r[2]: r for r in list(csv.reader(path.open(encoding="utf-8")))[1:]}
    chk("--arms-csv carries them", set(keys) <= set(body), list(body))

    # A gap arm against the coding it was run on: its shared labels are that
    # coding's own, so the row compares a coding with itself.
    chk.eq("folders that are not gap rounds have no parent", result["parents"], {})
    for r, parent in zip(arm_runs[1][1], ("p1", "p2")):
        r.manifest = {**(r.manifest or {}), "derived_from": {"folder": parent}}
    derived = cmp.arms_report(arm_runs, refs, common, "plain", True)
    chk.eq("every folder a gap round of a baseline folder: the arm's parent is the baseline",
           derived["parents"], {"wide": "plain"})
    chk.eq("... its shared AMI rows say 'inherited', not a verdict",
           [derived["pairs"]["wide"][k]["verdict"] for k in keys],
           [cmp.VERDICT_INHERITED] * len(keys))
    chk("... and no other row changes",
        all(derived["pairs"]["wide"][m]["verdict"] == result["pairs"]["wide"][m]["verdict"]
            for m in result["metrics"] if m not in keys))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_arms(derived)
    text = out.getvalue()
    chk("printed: which arm repeats which, and what 'inherited' means",
        "! wide is a gap round of plain" in text and "inherited    —" in text, text[-1500:])
    flipped = cmp.arms_report(arm_runs, refs, common, "wide", True)
    chk.eq("the gap arm as baseline: the parent's rows against it are inherited too",
           [flipped["pairs"]["plain"][k]["verdict"] for k in keys],
           [cmp.VERDICT_INHERITED] * len(keys))
    arm_runs[1][1][1].manifest = {**arm_runs[1][1][1].manifest, "derived_from": {}}
    chk.eq("one folder not derived: no parent, and the verdicts stand",
           cmp.arm_parents(arm_runs), {})
    for r in arm_runs[1][1]:
        r.manifest.pop("derived_from", None)

    for r in refs.values():
        r.pop("content_labels")
    bare = cmp.arms_report(arm_runs, refs, common, "plain", True)
    chk("a reference with no labels to compare adds no AMI row",
        not set(keys) & set(bare["metrics"]) and bare["content_shared"] is None, bare["metrics"])


def good_plan(extra=False):
    """content_labels for three interviews: four segments each labelled with the
    grain, and with `extra` two more only this run reached."""
    out = []
    for iv in ("R_1", "R_2", "R_3"):
        for k, (cat, lab) in enumerate([("A", "Q1"), ("B", "Q2"), ("A", "Q1"), ("B", "Q2")]):
            out.append((iv, k, f"{cat}{k}", cat, lab))
        if extra:
            out += [(iv, 9, "C9", "C", "Q1"), (iv, 8, "C8", "C", "Q2")]
    return out


def test_first_run_readouts(chk):
    """Three misreadings found on the first real run of the scorecard."""
    print("\nfixes — what the first real run of the report got wrong")
    from fixtures_test import _write_run, _fnd
    codes = list(vc.SUBQ)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "t").mkdir()
        for iid in ("R_01", "R_02"):
            (root / "t" / f"{iid}.txt").write_text(TRANSCRIPT, encoding="utf-8")
        profile = {"schema": vc.SCHEMA, "record_type": "profile", "interview_id": "R_02"}
        _write_run(root / "coded", "model-x", {
            "R_01": [_fnd("R_01", "", codes[0], Q2, "turn 002"),
                     _fnd("R_01", "", codes[1], Q4, "turn 004")],
            "R_02": [profile]}, root / "t")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            run = cmp.load_run(str(root / "coded"), None, {})
    # 1. An id repeated because it is EMPTY printed as '()', naming nothing.
    chk("a repeated empty finding_id is named as empty, not as nothing",
        "(empty)" in err.getvalue() and "()" not in err.getvalue(), err.getvalue())
    chk("a coding with no finding is remembered as such, not silently skipped",
        run.no_finding == ["R_02"] and list(run.codings) == ["R_01"], run.no_finding)

    # 2. The provenance note put every missing interview down to 'no finding',
    # including those left out only because another run had not coded them.
    turns = _hand_turns([20, 100])
    a = _hand_run({"R_1": (turns, [("X", 2, 0, 10)]), "R_2": (turns, [("X", 2, 0, 10)])})
    b = _hand_run({"R_1": (turns, [("X", 2, 0, 20)])})
    b.name, b.path = "hand2", Path("hand2")
    cmp.restrict_arms([("A", [a]), ("B", [b])], ["A [hand]", "B [hand2]"])
    chk("an interview dropped for the pairing is recorded as left out",
        a.left_out == ["R_2"] and b.left_out == [], (a.left_out, b.left_out))
    a.no_finding = ["R_3"]
    st = cmp.run_stats(a, ["X"])
    chk("run_stats carries both reasons",
        (st["left_out"], st["no_finding"]) == (["R_2"], ["R_3"]), st)
    base = {"interviews": 1, "findings": 1, "per_interview": 1.0, "verified": 1, "checked": 1,
            "verified_pct": 100.0, "interviewer_turn": 0, "not_found": 0, "locator_errors": 0,
            "codes_covered": 0, "codes_total": 0, "no_transcript": 0, "off_frame_codes": {},
            "per_code": {}, "max_per_code": 0, "fabrications": [], "served_by": "",
            "coded_on_disk": 3, "attested": 3, "cost": "", "determinism": "",
            "left_out": ["R_2"], "no_finding": ["R_3"]}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_report([dict(base, run="a", key="a", label="model-a")], {}, [], {}, None, 0.5)
    flat = " ".join(out.getvalue().split())
    chk("the provenance note gives each reason its own count",
        "1 left out because not every run in this comparison coded them" in flat
        and "1 carry no finding" in flat, flat[flat.find("note"):][:300])

    # 3. Code reuse is fixed by the size of each side's code list, so across two
    # frames it compares frames, not coders.
    run, by = _hand_case()
    r = cmp.reference_stats(run, by, 0.5, False)
    stats = [dict(base, run="hand", key="hand", label="model-h", coded_on_disk=1,
                  left_out=[], no_finding=[])]
    shown = {}
    for same in (False, True):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmp.print_scorecard(stats, {"hand": r}, same)
        shown[same] = out.getvalue()
    chk("across frames the reuse row is not printed, and the legend says why",
        "items whose code was used before" not in shown[False]
        and "size of each" in shown[False], shown[False][-600:])
    chk("in one frame it is printed", "items whose code was used before" in shown[True])
    chk("either way the figure stays in the scorecard for the JSON",
        "human_recurrence_share" in r["scorecard"]["pooled"])


def test_served_build_provenance(chk):
    """The model builds an endpoint named: counted per interview, and flagged when
    one model id was answered by two. Invented folders and ids."""
    import compare as cmp
    print("\nserved build — which build answered, and when one model id had two")
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "coded_syn"
        f.mkdir()
        for i in ("SYN_01", "SYN_02", "SYN_03"):
            (f / f"{i}.jsonl").write_text("", encoding="utf-8")
        rows = [{"interview_id": "SYN_01", "served_model": ["m-0919"], "served_by": ["H"]},
                {"interview_id": "SYN_02", "served_model": ["m-0927"], "served_by": ["H"]},
                {"interview_id": "SYN_03", "served_by": ["H"]}]
        att = cmp.Run("coded_syn", f, {"model": "vendor/m", "interviews": rows}).attestation()
        chk.eq("builds are counted per interview; a row naming none is not a third build",
               att["per_build"], {"m-0919": 1, "m-0927": 1})

    def warned(stats):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            cmp.check_comparable(stats)
        return err.getvalue()

    base = {"study_id": vc.STUDY.id, "prompt_sha256": "p", "run": "r", "unattested": []}
    chk("one model id answered by two builds is flagged",
        "DIFFERENT builds" in warned([{**base, "model": "vendor/m", "per_build": {"m-0919": 19}},
                                      {**base, "model": "vendor/m", "per_build": {"m-0927": 19}}]))
    chk("two models naming a build each are not",
        "builds" not in warned([{**base, "model": "vendor/m", "per_build": {"m-0919": 19}},
                                {**base, "model": "vendor/n", "per_build": {"n-1": 19}}]))
    chk("a run recorded before builds were kept is not a different build",
        "builds" not in warned([{**base, "model": "vendor/m", "per_build": {}},
                                {**base, "model": "vendor/m", "per_build": {"m-0919": 19}}]))


def test_per_code_heads(chk):
    """Per-code column heads say which run each column is. Invented labels."""
    import compare as cmp
    print("\nper-code heads — every column identifiable")
    runs = [f"{arm} [gemma-{arm}-r{r}]" for arm in ("whole", "w8000") for r in (1, 2)]
    heads, key = cmp.per_code_heads(runs)
    chk.eq("labels too long to fit are numbered, not shortened", heads, ["#1", "#2", "#3", "#4"])
    chk.eq("... and the key under the table carries each full label",
           key, [f"#{i}  {l}" for i, l in enumerate(runs, 1)])
    chk.eq("short labels are used as they are",
           cmp.per_code_heads(["model-a", "model-b"]), (["model-a", "model-b"], []))
    chk.eq("two runs sharing one short label are numbered too",
           cmp.per_code_heads(["model-a", "model-a"])[0], ["#1", "#2"])


# --------------------------------------------------------------------------- #
# The union of an arm's replicates
# --------------------------------------------------------------------------- #

# Two interviews, each with respondent turns 2 and 4 of 100 characters, and four
# human segments: A t2 0-40, B t2 50-90, C t4 0-40, D t4 50-90. Worked on paper:
#
#   run 1   X t2 0-40, Y t4 0-40              finds A, C        recall 2/4
#   run 2   X t2 0-40, Z t2 50-90, W t4 0-40  finds A, B, C     recall 3/4
#   per interview: both A and C, one B, neither D -> over two interviews 4, 2, 2
#   A carries X in both runs; C carries Y in one and W in the other -> 2 of 4
#   union recall 6/8; the runs allow 0.75 (same misses) to 1 - 0.5 * 0.25
#   one run misses 8 - 5 = 3 on average, 2 of them in every run -> 2/3
#   characters per interview: human 160; run 1 80, run 2 120, union 120, all
#   inside the human's -> one run marks 100 of 200, the union 120
UNION_HUMAN = [("A", 2, 0, 40), ("B", 2, 50, 90), ("C", 4, 0, 40), ("D", 4, 50, 90)]
UNION_RUNS = {"p1": [("X", 2, 0, 40), ("Y", 4, 0, 40)],
              "p2": [("X", 2, 0, 40), ("Z", 2, 50, 90), ("W", 4, 0, 40)]}
UNION_IDS = ["R_1", "R_2"]


def _union_case(turns_by_run=None):
    """(arm_runs, refs, by_iid): arm `plain` with UNION_RUNS as its replicates and
    arm `once` with one run, against UNION_HUMAN in every interview."""
    shared = _hand_turns([20, 100, 20, 100])
    by = {i: [_seg(c, t, a, b) for c, t, a, b in UNION_HUMAN] for i in UNION_IDS}
    arm_runs, refs = [], {}
    for arm, names in (("plain", ("p1", "p2")), ("once", ("p1",))):
        runs = []
        for name in names:
            turns = (turns_by_run or {}).get(name, shared)
            run = _hand_run({i: (turns, UNION_RUNS[name]) for i in UNION_IDS})
            run.name = f"{arm}-{name}"
            run.path = Path(run.name)
            refs[str(run.path)] = cmp.reference_stats(run, by, 0.5, False)
            runs.append(run)
        arm_runs.append((arm, runs))
    return arm_runs, refs, by


def test_union_stability(chk):
    """Which segments an arm's replicates agree on finding, on invented records."""
    print("\nunion — which segments the replicates agree on")
    run, by = _hand_case()
    r = cmp.reference_stats(run, by, 0.5, False)
    chk("reference_stats lists every comparable segment, found or not",
        len(r["segment_matches"]) == r["human_segments"]
        and sum(1 for *_, hit, _ in r["segment_matches"] if hit) == r["human_matched"],
        r["segment_matches"])
    chk("... by its position in the reference, with the matching finding's code",
        sorted(k for _, k, *_ in r["segment_matches"]) == list(range(len(HAND_HUMAN)))
        and all((code != "") == hit for *_, hit, code in r["segment_matches"]),
        r["segment_matches"])

    arm_runs, refs, _ = _union_case()
    st = cmp.union_stability([refs[str(run.path)]["segment_matches"]
                              for run in arm_runs[0][1]])
    chk.eq("found by neither, one, both", st["found_by"], [2, 2, 4])
    chk("each run's recall, their mean, and the union's",
        st["recalls"] == [0.5, 0.75] and _close(st["recall_one_run"], 0.625)
        and _close(st["recall_union"], 0.75), st)
    chk("the union lies between the same misses and independent ones",
        _close(st["recall_if_same_misses"], 0.75)
        and _close(st["recall_if_independent"], 0.875), st)
    chk("of the 3 segments one run misses on average, 2 are missed by both",
        _close(st["misses_shared"], 2 / 3), st["misses_shared"])
    chk("one code in both runs on 2 of the 4 segments both found",
        (st["same_code"], st["found_by_every"]) == (2, 4), st)
    chk("the gain, and its interval over identical interviews",
        _close(st["gain"], 0.125) and all(_close(x, 0.125) for x in st["gain_ci"]), st)
    chk("the same draw every time: random.Random(0)",
        cmp.union_stability([refs[str(run.path)]["segment_matches"]
                             for run in arm_runs[0][1]]) == st)

    rec = lambda hits: [("IV", k, h, "X" if h else "") for k, h in enumerate(hits)]
    three = cmp.union_stability([rec([1, 1, 0, 0]), rec([1, 0, 1, 0]), rec([1, 0, 0, 0])])
    chk.eq("three replicates: found by 0, 1, 2 and 3 of them", three["found_by"], [1, 2, 0, 1])
    chk("one interview: a gain and no interval",
        _close(three["gain"], 0.75 - 5 / 12) and three["gain_ci"] is None, three)
    same = cmp.union_stability([rec([1, 0]), rec([1, 0])])
    chk("two runs that found the same segments: no gain, every miss shared",
        _close(same["gain"], 0.0) and _close(same["misses_shared"], 1.0), same)
    full = cmp.union_stability([rec([1, 1]), rec([1, 1])])
    chk("no run missed anything: no share of misses to give",
        full["misses_shared"] is None and _close(full["recall_union"], 1.0), full)
    none = cmp.union_stability([[], []])
    chk("no segment: nothing divides by zero",
        none["segments"] == 0 and none["recall_union"] is None and none["found_by"] == [0, 0, 0])
    chk("what found_by is called, from every run down to none",
        cmp._found_by_names(2) == ["both runs", "one run", "neither"]
        and cmp._found_by_names(3) == ["all 3 runs", "2 of 3", "1 of 3", "none"])


def test_union_report(chk):
    """An arm's replicates pooled into one coding, beside one run."""
    print("\nunion — the pooled coding beside one run")
    arm_runs, refs, by = _union_case()
    merged, differ = cmp.union_run("plain", arm_runs[0][1])
    chk("the union holds every replicate's findings, spans beside them",
        differ == [] and all(len(c.findings) == 5 and len(c.hits) == 5
                             for c in merged.codings.values()))
    pooled = cmp.reference_stats(merged, by, 0.5, False)
    result = cmp.union_report(arm_runs, refs, by, 0.5, False)
    e = result["arms"]["plain"]
    chk("found by any replicate is found by the pooled coding: the same count",
        pooled["human_matched"] == 6
        and pooled["human_matched"] == sum(e["stability"]["found_by"][1:]), pooled)
    chk("recall: one run 5/8, the union 6/8",
        _close(e["one_run"]["recall"], 0.625) and _close(e["union"]["recall"], 0.75), e)
    chk("share of speech coded: 100 of 200 in one run, 120 in the union",
        _close(e["one_run"]["model_share"], 0.5) and _close(e["union"]["model_share"], 0.6), e)
    chk("the human's 160 characters: 100 also marked in one run, 120 in the union",
        _close(e["one_run"]["text_coverage"], 0.625)
        and _close(e["union"]["text_coverage"], 0.75), e)
    w = cmp.where_figures(400, 320, 240, 240)
    chk("the union's Q is read off its own cells, summed over interviews",
        _close(e["union"]["q_pooled"], w["q"]), (e["union"], w))
    d = e["difference"]
    chk("the differences are the union less one run, with an interval",
        _close(d["recall"]["mean_diff"], 0.125) and _close(d["model_share"]["mean_diff"], 0.1)
        and all(_close(x, 0.1) for x in d["model_share"]["ci"]), d)
    chk("a label figure has no difference row: one value per run",
        "ami_code" not in d and "code_agreement" not in d, list(d))
    once = result["arms"]["once"]
    chk("an arm run once has its one run and no union",
        once["union"] is None and once["stability"] is None
        and _close(once["one_run"]["recall"], 0.5), once)
    json.dumps(result)          # goes into --json as it is

    same = cmp.union_report(arm_runs, refs, by, 0.5, True)["arms"]["plain"]
    chk("frames the same: the human's code against the best-overlapping finding's",
        same["union"]["code_agreement"] is not None
        and e["union"]["code_agreement"] is None, same["union"])

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_union(result)
    text = out.getvalue()
    chk("printed: the found-by table and both recalls",
        all(x in text for x in ("found by", "both runs", "neither", "recall of one run",
                                "62.5%", "recall of the union", "75.0%", "+12.5 points")),
        text)
    chk("... the two bounds and the shared misses",
        "87.5% had each missed" in text and "66.7% are missed" in text, text)
    chk("... one run beside the union, and their difference",
        "union of 2" in text and "share of speech coded, %" in text
        and "the union - one run" in text, text)
    chk("... with no row for a figure nobody has", "AMI by category" not in text, text)
    chk("... and the legend says a union can only add text",
        "only add text" in text and "no replicate SD" in text, text)

    arm_runs[1][1][0].manifest = {"derived_from": {"folder": str(arm_runs[0][1][0].path)}}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_union(cmp.union_report(arm_runs, refs, by, 0.5, False))
    chk("a gap arm is named beside its parent's union",
        "once is a gap round of plain" in out.getvalue(), out.getvalue())

    other = _hand_turns([20, 100, 20, 101])
    arm_runs, refs, by = _union_case({"p2": other})
    merged, differ = cmp.union_run("plain", arm_runs[0][1])
    chk("replicates read against different transcripts are not pooled",
        merged is None and differ == UNION_IDS, differ)
    result = cmp.union_report(arm_runs, refs, by, 0.5, False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_union(result)
    chk("... the arm has no union, and the report says why",
        result["arms"]["plain"]["union"] is None
        and "checked against different transcripts" in out.getvalue(), out.getvalue())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cmp.print_union(cmp.union_report(arm_runs[1:], refs, by, 0.5, False))
    chk("no arm with replicates: nothing is printed", out.getvalue() == "", out.getvalue())


def run_all(chk):
    """Every test in this file, in order. fixtures_test.py calls this too, so
    `python3 fixtures_test.py` still covers the whole pipeline in one command."""
    test_scorecard_cells(chk)
    test_alpha_null_and_ceiling(chk)
    test_how_cut_hand_worked(chk)
    test_pooled_and_averaged(chk)
    test_adjusted_mutual_info(chk)
    test_duplicate_finding_ids(chk)
    test_interviewer_turn_segments(chk)
    test_unlocated_and_split_segments(chk)
    test_per_interview_csv(chk)
    test_reference_stats_keys(chk)
    test_printed_report(chk)
    test_arm_sign_test(chk)
    test_arm_bootstrap_ci(chk)
    test_arm_pooled_sd(chk)
    test_arm_noise_verdict(chk)
    test_arm_paired_table(chk)
    test_arm_interview_intersection(chk)
    test_arm_parse_refusals(chk)
    test_arm_manifest_warnings(chk)
    test_arm_folder_metrics(chk)
    test_arm_report_end_to_end(chk)
    test_arm_without_replicates(chk)
    test_specificity_above_chance(chk)
    test_arm_verdict_spread(chk)
    test_arm_pooled(chk)
    test_arm_pooled_report(chk)
    test_gap_selectivity(chk)
    test_chance_corrected_identity(chk)
    test_ami_shared_segments(chk)
    test_ami_shared_report(chk)
    test_union_stability(chk)
    test_union_report(chk)
    test_first_run_readouts(chk)
    test_served_build_provenance(chk)
    test_per_code_heads(chk)
    test_reference_edge_marks(chk)
    test_edited_reference_quotations(chk)
    test_findings_without_a_quotation(chk)
    test_canonical_codes(chk)


def test_canonical_codes(chk):
    """gpt-oss wrote Q3b for the guide's Q3B: one code, compared as undefined."""
    print("\nfinding codes matched to the guide ignoring case")
    # A guide of its own: the study the suite runs under may have no letters in
    # its codes at all (the test study's are 1 to 4).
    saved = vc.SUBQ
    vc.SUBQ = ["Q3B", "Q3C", "x", "X"]
    try:
        fs = [{"subq": "Q3b"}, {"subq": " Q3B "}, {"subq": "Q3B"},
              {"subq": "nonsense"}, {}, {"subq": "x"}, {"subq": " X "}]
        changed = cmp.canonical_codes(fs)
    finally:
        vc.SUBQ = saved
    chk("a code differing only in case or space is given the guide's code",
        [f.get("subq") for f in fs][:5] == ["Q3B", "Q3B", "Q3B", "nonsense", None], fs)
    chk("... two guide codes differing only in case are kept apart, not guessed",
        [f.get("subq") for f in fs][5:] == ["x", " X "], fs)
    chk("... the rest are left as they were, and the changes are counted",
        changed == {"Q3b→Q3B": 1, " Q3B →Q3B": 1}, changed)


def main():
    chk = Check()
    run_all(chk)
    print()
    if chk.failed:
        print(f"{len(chk.failed)} check(s) FAILED:")
        for n in chk.failed:
            print(f"  - {n}")
        sys.exit(1)
    print("all compare tests pass")


if __name__ == "__main__":
    main()
