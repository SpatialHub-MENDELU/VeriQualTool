#!/usr/bin/env python3
"""
validate.py — check, repair, verify, compare and merge coded interview
JSONL files (schema veriqualtool-1).

    python3 validate.py PL_1.jsonl
    python3 validate.py ./coded --merge ./coded/all.csv
    python3 validate.py ./coded --transcripts ./transcripts --merge ./coded/all.csv
    python3 validate.py --compare run1.jsonl run2.jsonl

Writes <name>.repaired.jsonl when repairs were possible, prints a report, and exits
non-zero if the model's file has an error, repaired or not. Repairs are
conservative: unescaped double quotes inside string values, hard-wrapped
records, an interview id the model invented, a `subq` a finding left out when
its own finding_id names the code and its `unit` agrees, a finding_id another
finding already holds, and — with --transcripts — a `quote` replaced by the exact
transcript substring it matched and a `quote_loc` corrected to the turn it was
actually found in. Every repair is
printed, and the model's original file is kept beside the repaired one; an error
a repair settles is still reported, because it describes what the model wrote.
Everything else is reported, never silently changed.

--transcripts turns on the check that matters most
--------------------------------------------------
Without it, the checks here are internal: schema, vocabularies, arithmetic, and
whether `actors`/`programmes_laws`/`figures` appear in the quote. None of them can
tell you whether the QUOTE itself is real. With a folder of prepared transcripts
(see prepare.py) every quote is searched for in the source file, and two
failures become visible that are otherwise invisible:

  * a quote that is not in the transcript at all — the finding rests on nothing;
  * a quote that is in the transcript but only in an interviewer turn — prompt
    rule 5 says the interviewer's words are never data, and this is the only way
    to know the rule was kept.

The same transcripts give one more figure that no per-quote check can: how much of
what each respondent said the coding takes in at all. It is printed as a table
after the per-file reports and written, numbers and ids only, to
<folder>/_coverage_density.json. It describes; it does not judge a level — see
'Coverage of respondent speech' below.

--compare runs the same interview twice through the model and reports where the two
codings disagree. Use it as a reproducibility check on a sample of interviews.
"""

import os
import re
import sys
import json
import csv
import math
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, Optional

import core as vc
from core import SCHEMA, SUBQ, FIELDS, VOCAB, LIST_VOCAB, cov_for, contains, norm

# A year, for the figures-must-not-hold-dates check: four digits from 1900 to
# 2099 standing as a number of their own. Matching any figure CONTAINING "19" or
# "20" would flag '220', '200 euro' and '1,200 books' as dates.
DATE_LIKE = re.compile(r"(?<![\d.,])(19|20)\d\d(?![\d.,]?\d)")


def _h(v):
    """`v` as a set member or dict key. A model can write a list where one value
    belongs — a finding_id, a subq — and hashing it raised TypeError, which took
    every other interview's report down with it. The record is reported by the
    check that owns the field; this only keeps the bookkeeping standing. Text for
    everything, so a set of them can still be sorted into a message."""
    return v if isinstance(v, str) else repr(v)


def enforce_interview_id(records, expected):
    """The interview id is assigned by code. Repair any record that invented one.

    Stage 1 fills the OPTIONAL OVERRIDES block with the id from the register — and
    the same prompt shows a worked example carrying a different one. A model given
    an instruction and a demonstration that disagree follows the demonstration;
    a real run did exactly that, nine mentions of the
    example id against one of the real one.

    The id decides which transcript a coding is verified against and which
    respondent every count belongs to. It is not the model's to choose, any more
    than section ids are in stage -1, so it is repaired here rather than trusted.
    """
    wrong = sorted({_h(r.get("interview_id")) for _, r in records
                    if r.get("interview_id") and r.get("interview_id") != expected})
    if not wrong:
        return 0, []
    n = 0
    for _, r in records:
        old = r.get("interview_id")
        if not old or old == expected:
            continue
        r["interview_id"] = expected
        n += 1
        fid = r.get("finding_id")
        if isinstance(fid, str) and isinstance(old, str) and fid.startswith(old + "-"):
            r["finding_id"] = expected + fid[len(old):]
        if r.get("record_type") == "profile":
            # It said 'constructed' because it did construct one. The id it should
            # have used was supplied, so the source is the overrides.
            r["interview_id_source"] = "from_overrides"
    return n, wrong


def check(path, turns=None):
    """Run every check over one file. `turns` enables transcript verification."""
    records, lines, errors, warnings, n_repairs = vc.load(path)
    verifications = []

    for n, r in records:
        rt = r.get("record_type")
        if rt not in FIELDS:
            errors.append(f"line {n}: unknown record_type {rt!r}")
            continue
        if r.get("schema") != SCHEMA:
            warnings.append(f"line {n}: schema is {r.get('schema')!r}, expected {SCHEMA!r}")
        missing = [f for f in FIELDS[rt] if f not in r]
        extra = [f for f in r if f not in FIELDS[rt]]
        if missing:
            errors.append(f"line {n} ({rt}): missing field(s) {missing}")
        if extra:
            warnings.append(f"line {n} ({rt}): unexpected field(s) {extra}")
        if not missing and not extra and list(r.keys()) != FIELDS[rt]:
            warnings.append(f"line {n} ({rt}): fields out of schema order")

        for f, allowed in VOCAB.items():
            if f not in r:
                continue
            # A model that answers a single-value field with a list — several
            # stances, several claim types — would crash the whole validation
            # here ('unhashable type: list') and take every other interview's
            # report with it. It is an error in THAT record, and said so.
            if isinstance(r[f], (list, dict)):
                errors.append(f"line {n} ({rt}): {f} must be one value, got a "
                              f"{type(r[f]).__name__} {r[f]!r}")
            elif r[f] not in allowed:
                errors.append(f"line {n} ({rt}): {f}={r[f]!r} not in vocabulary")
        for f, allowed in LIST_VOCAB.items():
            if f in r:
                if not isinstance(r[f], list):
                    errors.append(f"line {n} ({rt}): {f} must be a list")
                elif f == "time_frames" and not r[f]:
                    errors.append(f"line {n} ({rt}): time_frames must not be empty")
                else:
                    bad = [v for v in r[f] if v not in allowed]
                    if bad:
                        errors.append(f"line {n} ({rt}): {f} has invalid value(s) {bad}")
        if "subq" in r and r["subq"] not in SUBQ and not (rt == "note" and r["subq"] == "general"):
            errors.append(f"line {n} ({rt}): subq={r['subq']!r} is not a valid code")

        if rt == "finding":
            fid = r.get("finding_id")
            if fid is not None and not isinstance(fid, str):
                errors.append(f"line {n} ({rt}): finding_id must be text, got a "
                              f"{type(fid).__name__} {fid!r}")
            # The parent is looked up, never taken from the code's first character.
            # That derivation is wrong for any section id longer than one character
            # and silently mis-attributes every finding under it.
            sq = r.get("subq")
            want_unit = vc.GUIDE.section_of(sq) if isinstance(sq, str) else None
            if want_unit is not None and r.get("unit") != want_unit:
                errors.append(f"line {n}: unit {r.get('unit')!r} does not match subq "
                              f"{r.get('subq')!r} (expected {want_unit!r})")
            for f in ("quote", "quote_en", "finding"):
                if not str(r.get(f, "")).strip():
                    errors.append(f"line {n} ({fid}): empty {f}")
            if not isinstance(r.get("is_solution"), bool):
                errors.append(f"line {n} ({fid}): is_solution must be true/false")
            q = str(r.get("quote", ""))
            if "..." in q or "…" in q:
                warnings.append(f"line {n} ({fid}): quote contains an ellipsis — check it is not spliced")
            if q.rstrip().endswith("?"):
                warnings.append(f"line {n} ({fid}): quote ends in a question mark — check it is not an interviewer turn")
            for f in ("actors", "programmes_laws", "figures"):
                for v in r.get(f, []) or []:
                    if not contains(q, v):
                        warnings.append(f"line {n} ({fid}): {f} value {v!r} does not appear verbatim in quote")
            for val in r.get("figures", []) or []:
                if DATE_LIKE.search(str(val)):
                    warnings.append(f"line {n} ({fid}): figures value {val!r} looks like a date")
            overlap = set(map(str, r.get("figures") or [])) & set(map(str, r.get("programmes_laws") or []))
            if overlap:
                warnings.append(f"line {n} ({fid}): {sorted(overlap)} appears in both figures and "
                                f"programmes_laws — a named programme is not a quantity")
            if bool(r.get("figures")) != ("figures_given" in (r.get("flags") or [])):
                warnings.append(f"line {n} ({fid}): figures and the figures_given flag disagree")

    if not records or not lines or not lines[-1].rstrip().endswith("}"):
        errors.append("output appears TRUNCATED: the file does not end with a complete record. "
                      "Check the finish reason, lower the thinking budget, or run the interview in "
                      "unit-sized chunks and concatenate.")

    # ----------------------------------------------------------------- quotes
    findings = vc.findings_of(records)
    if turns:
        # Entry i is the verdict on findings[i]. Keyed by finding_id, two findings
        # sharing an id would come back as one verdict: the other would be reported
        # under it, and the repair would write its transcript text into both.
        verifications = vc.verify_in_order(findings, turns)
        # Each verdict is named by its finding's LINE as well as its id: two findings
        # may share an id, and stage 2 may give one of them a new id, so the id alone
        # can point at the other finding in the repaired file.
        at = [n for n, r in records if r.get("record_type") == "finding"]
        for n, v in zip(at, verifications):
            who = f"line {n} ({v.finding_id})"
            if v.status == "not_found":
                # The folding diagnostic is computed by verify_findings and reported
                # here. A study whose script this build does not fold
                # — Cyrillic, Arabic, Greek — would see every quotation reported as
                # having no evidence, which reads as a model that fabricates
                # everything. It is a text.fold_scripts setting, and saying so
                # here is the difference between a one-line config change and
                # abandoning the corpus.
                hint = (" — but it WOULD match if this script's diacritics were "
                        "folded. That is a text.fold_scripts setting in the study "
                        "config, not a fabrication." if v.folding_hint else
                        " — the finding has no evidence behind it")
                errors.append(f"{who}: quote does not occur in the transcript"
                              f"{hint}")
            elif v.status == "interviewer_turn":
                errors.append(f"{who}: quote occurs only in a turn by {v.speaker!r} "
                              f"(turn {v.turn}) — an interviewer turn is never data (rule 5)")
            elif v.status == "verified_redacted":
                warnings.append(f"{who}: quote matches turn {v.turn:03d} only once the "
                                f"[bracketed] redactions are treated as gaps — anonymisation "
                                f"applied per rule 9; confirm nothing identifying survives")
            elif v.loc_ok is False:
                warnings.append(f"{who}: quote_loc says {v.loc_stated!r} but the quote "
                                f"is in turn {v.turn:03d} — corrected in the repaired file")
            elif v.loc_ok is None and v.turn is not None:
                warnings.append(f"{who}: quote_loc is {v.loc_stated!r} but the quote "
                                f"was located in turn {v.turn:03d} — filled in in the repaired file")
        n_hint = sum(1 for v in verifications if v.folding_hint)
        if n_hint:
            warnings.append(
                f"{n_hint} quotation(s) would match under a fold this study does not "
                f"apply. Check text.fold_scripts in the study config against the "
                f"script the transcripts are written in — recall lost to a folding "
                f"decision looks exactly like a model that invents quotations.")
        n_ok = sum(1 for v in verifications if v.ok)
        if findings:
            print(f"  quotes verified against transcript: {n_ok}/{len(findings)}")
    else:
        locs = [str(r.get("quote_loc", "")) for r in findings]
        nums = [int("".join(c for c in l if c.isdigit()) or -1) for l in locs]
        nums = [x for x in nums if x >= 0]
        if nums and nums != sorted(nums):
            warnings.append("quote_loc values are not ascending — findings are out of transcript order, "
                            "or the locators were invented; check them against the transcript")
        if nums and len(nums) == len(locs) and all(l.startswith("turn") for l in locs):
            warnings.append("every finding carries a turn number — confirm your transcript really is "
                            "turn-numbered; if it is not, these were fabricated")
        if findings:
            warnings.append("no transcript given: quotes were not checked against the source. "
                            "Pass --transcripts DIR to verify them")

    for n, r in records:
        if r.get("record_type") == "note" and r.get("note_type") == "sensitive":
            if str(r.get("quote", "")).strip() or str(r.get("quote_en", "")).strip():
                errors.append(f"line {n}: a sensitive note carries a quote — it may reproduce the very "
                              f"detail redacted elsewhere; empty both quote fields and check the text")

    # .get throughout the block below: a record whose record_type, finding_id or
    # subq is missing has ALREADY been reported as an error above, and the point of
    # this pass is to finish the report rather than die on the same malformed
    # record. Subscripting here would raise KeyError and lose every check that
    # follows — the file you most need a full report on is the broken one.
    by_type = Counter(r.get("record_type", "") for _, r in records)
    if by_type["profile"] != 1:
        errors.append(f"expected exactly 1 profile record, found {by_type['profile']}")
    # No coverage records is the expected state, not a warning: the prompt tells
    # the model to emit none, because this stage generates them from the findings.
    if by_type["coverage"] and by_type["coverage"] != len(SUBQ):
        errors.append(f"expected 0 or {len(SUBQ)} coverage records for study "
                      f"{vc.STUDY.id!r} (config sha {vc.STUDY.sha256[:12]}), "
                      f"found {by_type['coverage']} — this file may have been coded "
                      f"under a different guide")

    order = [r.get("record_type", "") for _, r in records]
    expected = ["profile"] + ["finding"] * by_type["finding"] + \
               ["note"] * by_type["note"] + ["coverage"] * by_type["coverage"]
    if order != expected:
        warnings.append("records are not in the order profile -> finding -> note -> coverage")

    ids = {_h(r["interview_id"]) for _, r in records if "interview_id" in r}
    if len(ids) > 1:
        errors.append(f"more than one interview_id in the file: {sorted(ids)}")

    fids = [_h(r["finding_id"]) for r in findings if r.get("finding_id")]
    dupes = [f for f, c in Counter(fids).items() if c > 1]
    if dupes:
        errors.append(f"duplicate finding_id(s): {dupes}")
    # The interview is the FILE's, as everywhere else in this stage. With two ids
    # in the file — the model invented one on a single record — taking whichever
    # the set yielded first held every correct finding id against the invented
    # one and warned about all of them.
    iid = vc.base_id(Path(path).stem)
    if iid not in ids and ids:
        iid = Counter(_h(r["interview_id"]) for _, r in records
                      if "interview_id" in r).most_common(1)[0][0]
    for r in findings:
        if r.get("subq") in (None, ""):
            # Already an error above, and there is no code to hold the id against:
            # the warning would compare it with the text 'None'.
            continue
        want = f"{iid}-{r.get('subq')}-"
        if not str(r.get("finding_id", "")).startswith(want):
            warnings.append(f"finding_id {r.get('finding_id')!r} does not follow "
                            f"<interview_id>-<subq>-NN")

    actual = Counter(_h(r.get("subq")) for r in findings)
    seen = []
    for _, r in records:
        if r.get("record_type") != "coverage":
            continue
        sq = _h(r.get("subq"))
        seen.append(sq)
        n = actual.get(sq, 0)
        if r.get("n_findings") != n:
            errors.append(f"coverage {sq}: n_findings={r.get('n_findings')} but {n} finding(s) present")
        if r.get("coverage") != cov_for(n):
            errors.append(f"coverage {sq}: coverage={r.get('coverage')!r} but {n} finding(s) "
                          f"means {cov_for(n)!r}")
    if seen:
        for sq in SUBQ:
            if sq not in seen:
                errors.append(f"missing coverage record for {sq}")
    if seen and seen != [s for s in SUBQ if s in seen]:
        warnings.append(f"coverage records are not in the order {SUBQ[0]}...{SUBQ[-1]}")

    return records, lines, errors, warnings, n_repairs, verifications


def make_coverage(records):
    """Build one coverage record per sub-question, from the findings present."""
    prof = vc.profile_of(records)
    iid = prof.get("interview_id") or next(
        (r["interview_id"] for _, r in records if "interview_id" in r), "UNKNOWN")
    country = prof.get("country") or next(
        (r.get("country") for _, r in records if r.get("country")), "unspecified")
    counts = Counter(_h(r.get("subq")) for r in vc.findings_of(records))
    out = []
    for sq in SUBQ:
        n = counts.get(sq, 0)
        out.append({"schema": SCHEMA, "record_type": "coverage", "interview_id": iid,
                    "country": country, "subq": sq, "coverage": cov_for(n), "n_findings": n})
    return out


def apply_verification(records, verifications) -> dict:
    """Rewrite verified findings with the exact transcript substring and the true
    turn number. Only findings whose quote was located are touched; a quote that
    could not be found is left exactly as the model wrote it, so the repaired file
    never launders an unverifiable claim into a verified-looking one.

    Counted in three kinds, not one. A quote replaced because the model's text
    did not match the transcript and a locator rewritten from '002' to
    'turn 002' are not the same event, and reporting them as one number would
    tell a researcher whose model got every quote and every turn right that it
    had made twenty-five corrections.

    `verifications` is check()'s list, entry i for the file's i-th finding. A
    dict keyed by finding_id would, in a file where two findings share an
    id, write the second one's transcript text into the first — a quote
    the first finding never cited, marked as verified.
    """
    n = {"quote": 0, "loc": 0, "loc_format": 0}
    findings = vc.findings_of(records)
    if len(findings) != len(verifications):
        raise ValueError(f"{len(verifications)} verdict(s) for {len(findings)} finding(s): "
                         f"they must come from check() on these same records")
    for r, v in zip(findings, verifications):
        if not v or v.turn is None:
            continue
        if r.get("quote") != v.verbatim:
            r["quote"] = v.verbatim
            n["quote"] += 1
        loc = f"turn {v.turn:03d}"
        if r.get("quote_loc") != loc:
            was = re.search(r"\d+", str(r.get("quote_loc") or ""))
            n["loc_format" if was and int(was.group()) == v.turn else "loc"] += 1
            r["quote_loc"] = loc
    return n


def _put(rec: dict, key: str, value) -> None:
    """Set `key` on a finding where the schema has it, keeping the dict itself.

    A key the record already holds keeps its place. A new one goes before the
    first key the schema puts after it, so a repaired record is not reported
    out of schema order for a field this stage added. The same dict object is
    kept, because check()'s findings and its verdicts refer to it.
    """
    order = FIELDS["finding"]
    if key in rec or key not in order:
        rec[key] = value
        return
    at = order.index(key)
    items = list(rec.items())
    rec.clear()
    for k, v in items:
        if key not in rec and k in order and order.index(k) > at:
            rec[key] = value
        rec[k] = v
    rec.setdefault(key, value)


def restore_constant_fields(records) -> Dict[str, int]:
    """Put back the fields that have one right value per file, where a record left
    them out. Returns {field: records repaired}.

    `schema` is the study's record schema, the same on every record. `country` is
    the interview's, which its profile record states. Gemma left `schema` off the
    five findings of one gap-round call on the Bologna example: the findings were
    sound and verified, but every later check reported them as malformed. Neither
    field is the model's to choose, so neither is a judgement being overridden.
    A value the model DID write is left as it is, right or wrong: that is a
    finding about the coding and stays visible.
    """
    country = next((r.get("country") for _, r in records
                    if r.get("record_type") == "profile" and r.get("country")), None)
    fixed = Counter()
    for i, (n, r) in enumerate(records):
        rt = r.get("record_type")
        if rt not in FIELDS:
            continue
        fields = FIELDS[rt]
        put = {}
        if "schema" in fields and "schema" not in r:
            put["schema"] = SCHEMA
        if "country" in fields and "country" not in r and country:
            put["country"] = country
        if not put:
            continue
        # In schema order, so a repaired record is not then reported as out of order.
        merged = {**r, **put}
        rebuilt = {f: merged[f] for f in fields if f in merged}
        rebuilt.update({k: v for k, v in merged.items() if k not in rebuilt})
        r.clear()
        r.update(rebuilt)
        fixed.update(put.keys())
    return dict(fixed)


def restore_subq(records, interview_id) -> list:
    """Put back the `subq` a finding left out, where the finding's own id names it.

    Returns [(line, code)] in file order.

    Without its code a finding belongs to no sub-question: the coverage records,
    the merged table and every per-code figure count it nowhere, while its
    quote still counts as coded speech. Models do drop the field: gemma, coding
    some excerpts of windowed interviews, wrote `unit` and a finding_id naming
    the code, and left `subq` itself out.

    Only a field that is ABSENT is restored. `"subq": ""` or null is the model
    saying it has no code, and a code that is not on the list is the model
    naming a wrong one; both stay errors. The code is read from a whole id
    under this interview's name (vc.subq_named_by_id) — the reading stage 1
    numbered the finding by — and the finding's `unit` must be that code's
    section. On a guide with one section every code's section is the same, so
    there the unit rules nothing out and the id decides alone. With no unit,
    or one that disagrees, the finding is left as written.
    """
    out = []
    for n, f in records:
        if f.get("record_type") != "finding" or "subq" in f:
            continue
        code = vc.subq_named_by_id(f.get("finding_id"), interview_id)
        if code is None or "unit" not in f or f["unit"] != vc.GUIDE.section_of(code):
            continue
        _put(f, "subq", code)
        out.append((n, code))
    return out


def number_duplicate_ids(records, interview_id) -> list:
    """Give each finding whose id an earlier finding already holds an id of its own.

    Returns [(line, old_id, new_id)] in file order; old_id is None or "" for a
    finding that had no id.

    Stage 3 keys quote verification by finding_id, so it admits neither of two
    findings that share one. The first holder keeps the id. Each later one, and
    a finding with no id at all, gets <interview_id>-<subq>-NN, NN one above the
    highest number any finding of that sub-question ends in, skipping every id
    already in the file — the rule stage 1's gap round numbers new findings by
    (code_interviews.continue_ids). Nothing but finding_id changes. A finding with no
    valid `subq` has no id to be given, keeps its own, and the duplicate stays
    an error.
    """
    findings = [(n, f) for n, f in records if f.get("record_type") == "finding"]
    taken = {_h(f.get("finding_id")) for _, f in findings if f.get("finding_id")}
    top = {}
    for _, f in findings:
        m = re.search(r"(\d+)\s*$", str(f.get("finding_id") or ""))
        if f.get("subq") in SUBQ and m:
            top[f["subq"]] = max(top.get(f["subq"], 0), int(m.group(1)))
    seen, out = set(), []
    for n, f in findings:
        old = f.get("finding_id")
        if old and _h(old) not in seen:
            seen.add(_h(old))
            continue
        sq = f.get("subq")
        if sq not in SUBQ:
            continue
        k = top.get(sq, 0) + 1
        while f"{interview_id}-{sq}-{k:02d}" in taken:
            k += 1
        new = f"{interview_id}-{sq}-{k:02d}"
        top[sq] = k
        taken.add(new)
        seen.add(new)
        _put(f, "finding_id", new)
        out.append((n, old, new))
    return out


def repaired_body(records, lines, drop_coverage: bool = False) -> list:
    """The repaired file's lines: every record as it now stands, in its place.

    `lines` is vc.load's: each record's line, and each line that would not parse
    kept as written. Re-serialising `records` alone would drop those, and with them
    the warning later stages give about them — a repaired file must not look
    cleaner than the model's for a reason nobody was told. The two lists are in
    step because vc.load appends to both for every line that parses, and only to
    `lines` for one that does not.
    """
    recs = iter(records)
    out = []
    for line in lines:
        try:
            json.loads(line)
        except json.JSONDecodeError:
            out.append(line)
            continue
        _, r = next(recs)
        if drop_coverage and isinstance(r, dict) and r.get("record_type") == "coverage":
            continue
        out.append(json.dumps(r, ensure_ascii=False))
    return out


# --------------------------------------------------------------------------- #
# Coverage of respondent speech
#
# Verification says whether each quote is real. It cannot say how much of the
# interview the quotes, together, take in — and that is where a model and a human
# coder were measured to differ most. On the Bologna benchmark the human coded
# 88% of respondent speech in every interview, long or short (coefficient of
# variation 0.06). Gemini's coverage fell with interview length: Spearman -0.75
# between an interview's respondent characters and the share of them its quotes
# covered. It writes about the same amount per call whatever it is given, so a
# long interview gets no more coding than a short one and loses the difference.
# Every quote in such a coding can verify, and nothing in the per-file reports
# would have shown it.
#
# No human reference is needed, so every study with transcripts sees it. No
# target is set, and none should be: a coder working to a narrow frame codes far
# less than 88% and is right to. The only fair target for the LEVEL is a human
# coder's own on the same interviews, which is compare.py's job. What can be
# judged without one is the GRADIENT — coverage that falls as interviews get
# longer is a property of the model's output budget, not of the interviews, and
# that is the one thing warned about here.
# --------------------------------------------------------------------------- #

COVERAGE_FILE = "_coverage_density.json"

# Below five interviews a rank correlation is mostly noise: with four, a perfect
# -1 turns up once in every 24 random orderings. The table is still printed; only
# the correlation is withheld.
MIN_RHO_N = 5

# At or below this, coverage falling with length is warned about. -0.5 is the
# conventional line for a strong correlation, and no study-specific figure went
# into it: a coder who works to a steady level, as the human reference did, has
# no reason to show any gradient at all.
GRADIENT_RHO = -0.5

COVERAGE_WHAT = (
    "Per interview, the share of the respondent's own speech (characters in "
    "respondent turns) that the coding's quotes take in, each passage counted once "
    "however many findings quote it. Quotes not found in the transcript, or found "
    "only in an interviewer turn, cover nothing. It describes how much of each "
    "interview the coding draws on; it is not a quality score and has no target — "
    "a selective coder codes less and may be right to. Judge the level against a "
    "human coder's on the same interviews (compare.py). spearman_rho ranks "
    "respondent characters against density over the interviews with respondent "
    "speech, and is null below 5 of them; strongly negative means coverage falls as "
    "interviews get longer, which is what a model writing a fixed amount per call "
    "looks like.")


def coverage_row(interview_id, findings, turns) -> dict:
    """One interview's coverage of respondent speech, in numbers and the id only.

    The measuring is vc.respondent_coverage's — the same union stage 1's gap round
    is driven by — so the two can never disagree on what counts. No quote text is
    carried: this row is written to a file that sits beside the codings and may be
    shared as a run summary.
    """
    cov = vc.respondent_coverage(findings, turns)
    return {"interview_id": interview_id,
            "respondent_chars": cov["respondent_chars"],
            "coded_chars": cov["coded_chars"],
            "density": cov["density"],
            "findings": len(findings),
            "located": cov["located"],
            "outside_respondent": cov["outside_respondent"],
            "unlocated": cov["unlocated"]}


def _ranks(xs) -> list:
    """Ranks from 1, tied values sharing the average of the ranks they span."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs, ys):
    """Spearman's rank correlation: Pearson's r over average ranks.

    Computed as a correlation of ranks rather than by the 1 - 6*sum(d^2) shortcut,
    because the shortcut is exact only without ties — and two interviews of the
    same length, or two coded to the same share, are ordinary. None when it is
    undefined: fewer than two pairs, or every value of one side tied, where there
    is no order to correlate with.
    """
    n = len(xs)
    if n != len(ys) or n < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if not sxx or not syy:
        return None
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def coverage_summary(rows) -> dict:
    """The corpus figures over per-interview rows.

    `pooled` is all coded characters over all respondent characters, so a long
    interview weighs by its length; `mean` weighs every interview alike. The two
    differ exactly when coverage depends on length, which is why both are shown.
    An interview with no respondent speech has no density (None, never 0) and is
    left out of the mean, the range and the correlation, though it is counted.
    """
    measured = [r for r in rows if r["density"] is not None]
    resp = sum(r["respondent_chars"] for r in rows)
    coded = sum(r["coded_chars"] for r in rows)
    dens = [r["density"] for r in measured]
    lo = min(measured, key=lambda r: r["density"]) if measured else None
    hi = max(measured, key=lambda r: r["density"]) if measured else None
    rho = None
    if len(measured) >= MIN_RHO_N:
        rho = spearman([r["respondent_chars"] for r in measured], dens)
    return {"interviews": len(rows),
            "measured": len(measured),
            "respondent_chars": resp,
            "coded_chars": coded,
            "pooled": (coded / resp) if resp else None,
            "mean": (sum(dens) / len(dens)) if dens else None,
            "min": lo["density"] if lo else None,
            "min_interview": lo["interview_id"] if lo else None,
            "max": hi["density"] if hi else None,
            "max_interview": hi["interview_id"] if hi else None,
            "spearman_rho": rho,
            "spearman_n": len(measured),
            "length_gradient": rho is not None and rho <= GRADIENT_RHO}


def _pct(x) -> str:
    return "—" if x is None else f"{x:.1%}"


def stage1_settings(folder) -> Optional[dict]:
    """How stage 1 made the codings in `folder`, as its _run_manifest.json says:
    {"folder", "window_chars", "fill_gaps"}, or None with no readable manifest.

    Read so the gradient warning recommends what the folder was NOT already made
    with, rather than --window and --fill-gaps to every folder alike, the
    windowed and gap-filled ones included, as though neither had been tried.
    """
    try:
        doc = json.loads((Path(folder) / "_run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    return {"folder": str(folder), "window_chars": doc.get("window_chars") or None,
            "fill_gaps": bool(doc.get("fill_gaps"))}


def _gradient_remedy(made_with: Optional[dict]) -> str:
    """What stage 1 can still do about a length gradient, given what it already did."""
    both = ("Stage 1 can take in more — code_interviews.py --window CHARS codes a long "
            "interview in windows of that size, and --fill-gaps goes back for the "
            "stretches no quote covers.")
    if not made_with:
        return both
    w, gaps = made_with["window_chars"], made_with["fill_gaps"]
    size = f"~{w:,} characters" if isinstance(w, int) else str(w)
    if w and gaps:
        return (f"This folder was already coded in windows of {size}, with a gap round "
                f"after, so what is left is a smaller window: code_interviews.py --window with "
                f"fewer characters than that, into a new --out.")
    if w:
        return (f"This folder was already coded in windows of {size}. A gap round goes "
                f"back for the stretches no quote covers — code_interviews.py --window {w} "
                f"--fill-gaps-only {made_with['folder']} --out NEW_FOLDER — and a smaller "
                f"--window takes in more of each interview per call.")
    if gaps:
        return ("This folder already had a gap round, so what is left is windows: "
                "code_interviews.py --window CHARS --fill-gaps codes a long interview in windows "
                "of that size and then goes back for what no quote covers, into a new --out.")
    return both


def coverage_lines(rows, summary, skipped=0, made_with=None) -> list:
    """The table, the corpus line, and the gradient warning when it is due.
    `made_with` is stage1_settings() for the folder, which the warning's remedy
    depends on."""
    w = max([len("interview")] + [len(str(r["interview_id"])) for r in rows])
    out = ["", "=== Coverage of respondent speech ===",
           f"{'interview':<{w}}  {'respondent chars':>16}  {'coded chars':>11}  "
           f"{'coverage':>8}"]
    for r in rows:
        out.append(f"{r['interview_id']:<{w}}  {r['respondent_chars']:>16}  "
                   f"{r['coded_chars']:>11}  {_pct(r['density']):>8}"
                   + ("   (no respondent speech)" if r["density"] is None else ""))
    s = summary
    line = (f"corpus: {_pct(s['pooled'])} of {s['respondent_chars']} respondent "
            f"characters pooled | mean {_pct(s['mean'])}")
    if s["measured"]:
        line += (f" | min {_pct(s['min'])} ({s['min_interview']}) - "
                 f"max {_pct(s['max'])} ({s['max_interview']})")
    if s["spearman_rho"] is not None:
        line += (f" | Spearman rho {s['spearman_rho']:+.2f} between respondent "
                 f"characters and coverage (n={s['spearman_n']})")
    elif s["measured"] < MIN_RHO_N:
        line += (f" | no rank correlation below {MIN_RHO_N} interviews "
                 f"(n={s['measured']})")
    else:
        line += " | no rank correlation: every interview ties on length or on coverage"
    out.append(line)

    aside = sum(r["outside_respondent"] + r["unlocated"] for r in rows)
    if aside:
        out.append(f"  ({aside} quote(s) not in the transcript, or only in an "
                   f"interviewer turn, cover nothing here — see the errors above)")
    if skipped:
        out.append(f"  ({skipped} interview(s) with no usable transcript are not "
                   f"in this table)")
    if s["length_gradient"]:
        out.append(
            f"  ! coverage falls as interviews get longer (Spearman rho "
            f"{s['spearman_rho']:+.2f} over {s['spearman_n']} interviews). That is "
            f"what a model writing about the same amount per call looks like, "
            f"whatever it is given: a long interview gets no more coding than a "
            f"short one, so less of it is taken in. {_gradient_remedy(made_with)} "
            f"The level itself is not judged here: a human coder's own, on the same "
            f"interviews, is the only fair target (compare.py against a "
            f"reference).")
    return out


def coverage_payload(rows, summary) -> dict:
    """What _coverage_density.json holds: numbers and ids, never quote text."""
    def r4(x):
        return None if x is None else round(x, 4)
    return {"_what": COVERAGE_WHAT,
            "study": vc.STUDY.id,
            "study_sha": vc.STUDY.sha256[:12],
            "interviews": [{**r, "density": r4(r["density"])} for r in rows],
            "corpus": {**summary, **{k: r4(summary[k]) for k in
                                     ("pooled", "mean", "min", "max", "spearman_rho")}}}


def coverage_folder(paths) -> Path:
    """Where _coverage_density.json goes: the folder the validated files are in.

    A folder run and a single-file run both name one folder. Files from several
    folders get their deepest common one, so the summary sits above everything it
    describes; a mix that has none (absolute and relative paths, two drives) falls
    back to the first file's folder rather than failing the run over a summary.
    """
    parents = sorted({str(Path(p).parent) for p in paths})
    if len(parents) == 1:
        return Path(parents[0])
    try:
        return Path(os.path.commonpath(parents) or ".")
    except ValueError:
        return Path(paths[0]).parent


def report_coverage(rows, folder, transcripts_given, skipped=0):
    """Print the coverage section and write the file. Returns the path written.

    Nothing is written without transcripts: coverage cannot be measured then,
    and a file of blanks would read as a coding that took in nothing. A file left
    by an earlier run is overwritten, never merged — it describes one run.

    A folder that cannot be written to — codings validated where they were
    published, read-only — costs the summary file and nothing else. Before this
    section existed such a run finished with its report and exit code 0; a
    PermissionError here would have turned it into a traceback and exit 1 over a
    file that only restates the table just printed.
    """
    if not transcripts_given:
        print("\ncoverage of respondent speech: not measured — it needs "
              "--transcripts DIR")
        return None
    if not rows:
        print("\ncoverage of respondent speech: no interview had a usable "
              "transcript to measure it against — nothing written")
        return None
    summary = coverage_summary(rows)
    for line in coverage_lines(rows, summary, skipped, stage1_settings(folder)):
        print(line)
    out = Path(folder) / COVERAGE_FILE
    try:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(coverage_payload(rows, summary), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    except OSError as e:
        print(f"  ! could not write {out} ({e.strerror or e}) — the table above is "
              f"the whole coverage summary for this run")
        return None
    print(f"  wrote {out}")
    return out


def compare(a, b):
    ra = vc.findings_of(vc.load(a)[0])
    rb = vc.findings_of(vc.load(b)[0])
    print(f"\n=== reproducibility: {a} vs {b} ===")
    print(f"findings: {len(ra)} vs {len(rb)}   (delta {len(rb)-len(ra):+d})")

    ca, cb = Counter(r.get("subq") for r in ra), Counter(r.get("subq") for r in rb)
    rows = [(sq, ca.get(sq, 0), cb.get(sq, 0)) for sq in SUBQ]
    diff = [r for r in rows if r[1] != r[2]]
    print(f"sub-questions with the same count: {len(rows)-len(diff)}/{len(SUBQ)}")
    for sq, x, y in diff:
        print(f"  {sq}: {x} -> {y}")

    pa = {sq for sq in SUBQ if ca.get(sq, 0)}
    pb = {sq for sq in SUBQ if cb.get(sq, 0)}
    if pa ^ pb:
        print(f"  presence/absence differs on: {sorted(pa ^ pb)}  <-- this is the one that matters")
    else:
        print(f"  presence/absence identical on all {len(vc.SUBQ)} sub-questions")

    for f in ("claim_type", "stance", "level_referred", "is_solution"):
        da, db = Counter(str(r.get(f)) for r in ra), Counter(str(r.get(f)) for r in rb)
        if da != db:
            print(f"  {f} distribution differs: {dict(da)} vs {dict(db)}")

    sa = {" ".join(norm(r.get("quote") or "")[:12]) for r in ra}
    sb = {" ".join(norm(r.get("quote") or "")[:12]) for r in rb}
    print(f"quote overlap: {len(sa & sb)} shared, {len(sa - sb)} only in first, {len(sb - sa)} only in second")


def _few(items, n: int = 6) -> str:
    items = list(items)
    return ", ".join(items[:n]) + (f", ... ({len(items) - n} more)" if len(items) > n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--merge", metavar="OUT.csv")
    ap.add_argument("--compare", nargs=2, metavar=("A.jsonl", "B.jsonl"))
    ap.add_argument("--transcripts", type=Path,
                    help="folder of prepared, turn-numbered transcripts; enables "
                         "verbatim verification of every quote")
    args = ap.parse_args()
    # After parsing, so --help still works with no study selected.
    vc.refuse_scaffold("validate coded records")

    if args.compare:
        compare(*args.compare)
        return

    left_incomplete = vc.incomplete_codings(args.files)
    args.files = vc.expand(args.files)

    all_findings, failed = [], False
    cov_rows, cov_skipped = [], 0
    for path in args.files:
        # base_id: a repaired file named on the command line is still its
        # interview's coding. Its bare stem, 'IV_01.repaired', would find no transcript
        # and would be written into every record as the "real" interview id.
        iid = vc.base_id(Path(path).stem)
        turns = None
        if args.transcripts:
            tpath = vc.find_transcript(iid, args.transcripts)
            if tpath:
                turns = vc.parse_turns(vc.read_transcript(tpath))
                if not turns:
                    print(f"  ! {tpath.name} has no numbered turns — run prepare.py on it")
                    turns = None
            else:
                print(f"  ! no transcript found for {iid} in {args.transcripts}")

        print(f"\n=== {path} ===")
        records, lines, errors, warnings, n_repairs, verifications = check(path, turns)
        n_id, invented = enforce_interview_id(records, iid)
        if n_id:
            warnings.insert(0, f"interview_id in the coding is {', '.join(map(repr, invented))}, "
                               f"not {iid!r} — the model invented an id although the override "
                               f"named one. Corrected in {n_id} record(s), and finding ids "
                               f"renumbered to match.")
        # After the interview id, whose prefix the code is read under, so a restored
        # finding is counted in the coverage records, the merged table and the
        # density figure below like any other.
        restored = restore_subq(records, iid)
        constants = restore_constant_fields(records)
        n_find = len(vc.findings_of(records))
        print(f"{len(records)} records | {n_find} findings | {n_repairs} quote repair(s)")
        for w in warnings:
            print(f"  WARN  {w}")
        for e in errors:
            print(f"  ERROR {e}")
        if not errors and not warnings:
            print("  clean")

        fixes = apply_verification(records, verifications) if verifications else {}
        n_fixed = sum(fixes.values())
        # After the verdicts are applied, which go by position and so do not care
        # which id a finding holds, and after restore_subq, whose codes it numbers by.
        renumbered = number_duplicate_ids(records, iid)
        has_cov = any(r.get("record_type") == "coverage" for _, r in records)
        # Coverage records the model wrote itself counted the findings as it wrote
        # them. A restored code moves a finding into one, so they are rebuilt, not
        # left to contradict the file they sit in.
        regen_cov = bool(restored) and has_cov
        needs_cov = not has_cov or regen_cov
        if (n_repairs or needs_cov or n_fixed or n_id or restored or renumbered
                or constants or any("rejoined" in w for w in warnings)):
            if n_fixed or n_id or restored or renumbered or constants:
                body = repaired_body(records, lines, drop_coverage=regen_cov)
                if fixes.get("quote"):
                    print(f"  replaced {fixes['quote']} quote(s) with the exact "
                          f"transcript text")
                if fixes.get("loc"):
                    print(f"  corrected {fixes['loc']} locator(s) to the turn the "
                          f"quote is actually in")
                if fixes.get("loc_format"):
                    print(f"  normalised {fixes['loc_format']} locator(s) the model "
                          f"had right but wrote differently")
                if n_id:
                    print(f"  rewrote the interview id on {n_id} record(s)")
                for field, n in sorted(constants.items()):
                    print(f"  restored the {field} field on {n} record(s) that left it out"
                          f" ({'the study' if field == 'schema' else 'the profile'}'s "
                          f"value, the only one it can have)")
                if restored:
                    print(f"  restored the subq that {len(restored)} finding(s) left out, "
                          f"read from each one's own finding_id, with its unit agreeing: "
                          + _few(f"line {n} -> {code}" for n, code in restored))
                dup = [(n, o, w) for n, o, w in renumbered if o]
                bare = [(n, w) for n, o, w in renumbered if not o]
                if dup:
                    print(f"  gave {len(dup)} finding(s) whose finding_id an earlier "
                          f"finding holds an id of their own: "
                          + _few(f"line {n} {o} -> {w}" for n, o, w in dup))
                if bare:
                    print(f"  gave {len(bare)} finding(s) that had no finding_id one: "
                          + _few(f"line {n} -> {w}" for n, w in bare))
            else:
                body = list(lines)
            if needs_cov and records:
                body += [json.dumps(c, ensure_ascii=False) for c in make_coverage(records)]
                print(f"  {'regenerated' if regen_cov else 'generated'} {len(vc.SUBQ)} "
                      f"coverage records"
                      + (", replacing the model's: the restored code(s) change their counts"
                         if regen_cov else ""))
            out = path.rsplit(".", 1)[0] + ".repaired.jsonl"
            with open(out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(body) + "\n")
            print(f"  wrote {out}")
        failed |= bool(errors)
        all_findings += vc.findings_of(records)
        # Measured on the records as they stand now — after apply_verification,
        # with the exact transcript text and the true turn in place. They are
        # what .repaired.jsonl was just written from (or, with nothing to fix,
        # the same findings as the original), and the repaired file is the one
        # compare.py and every later stage prefer, so this figure describes
        # the coding they will read.
        if turns:
            cov_rows.append(coverage_row(iid, vc.findings_of(records), turns))
        elif args.transcripts:
            cov_skipped += 1

    if args.merge and all_findings:
        cols = FIELDS["finding"]
        with open(args.merge, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in all_findings:
                w.writerow({c: ("|".join(map(str, r[c])) if isinstance(r.get(c), list) else r.get(c, ""))
                            for c in cols})
        print(f"\nmerged {len(all_findings)} findings -> {args.merge}")

    # Last, after every existing output: a summary must never cost the run its
    # merge, and the per-file reports above read exactly as they did before it.
    # It does not touch the exit code — coverage is described, not judged.
    report_coverage(cov_rows, coverage_folder(args.files), bool(args.transcripts),
                    cov_skipped)

    # Last of all, where it is read: an interview whose coding never finished is
    # in no file above, and would otherwise be noticed only by counting.
    if left_incomplete:
        print("\n" + vc.incomplete_warning(
            left_incomplete, len({vc.base_id(Path(f).stem) for f in args.files})))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
