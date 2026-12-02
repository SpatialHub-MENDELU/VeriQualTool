#!/usr/bin/env python3
"""
prompt.py — assemble the coding prompt from a methodology template plus the study.

The coding prompt is two things welded together. Most of it is METHOD: the pass
structure, the segmentation and no-splicing rules, the output discipline, the
anonymisation rules, the record schemas, the final check. That text transferred
between two studies essentially unchanged and would transfer again. The rest is
CONTENT: this study's coding frame, its vocabularies, its worked example.

Splitting them removes a duplication that has already cost this project. The
coding frame lived in two places — the labels in `core.py`, the
DEFINITION lines in the prompt `.md` — maintained by hand, with nothing checking
they agreed. Here the frame exists once, in the study config, and the prompt is
generated from it.

Mechanism: `string.Template`, from the standard library.

  * not f-strings or str.format: the prompt contains literal braces in its JSONL
    example, so every one would have to be doubled — an error-prone edit to the
    most fragile part of the file;
  * not jinja2: a dependency, and far more power than substituting six blocks;
  * `$name` is collision-free because the prompt contains no `$` at all;
  * `substitute()`, never `safe_substitute()`, so a typo in a placeholder fails
    at assembly time rather than reaching the model as literal `$guide_block`.

The correctness gate is a pin: the SHA-256 of every shipped study's assembled
prompt is recorded in prompt_shas.json, and selfcheck.py fails when one moves.
A change to the template or to a shared default is then a decision made on
purpose, never a side effect.
"""

import json
from pathlib import Path
from string import Template
from typing import Dict, List, NamedTuple, Optional

import locale_packs as _lp

# The coding prompt is English whatever language the reports are written in, so
# the number words here come from the English pack explicitly rather than from
# whichever locale the study happens to report in.
_EN = _lp.load("en")

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "prompt_tmpl" / "method.md.tmpl"

# Column layout of the sub-question blocks: code, then the field name, then text.
CODE_W = 4
FIELD_W = 12

# The vocabulary table's display column, and the order it is presented in. Both
# are presentation, not data: the values come from the study, but which name the
# model is shown ('id_source' for interview_id_source, one 'consent' row for the
# two consent fields) and the order they appear in are fixed by the method.
VOCAB_W = 17
VOCAB_WRAP = 110   # 109-112 all reproduce the original; 110 is the midpoint
VOCAB_ROWS = [
    ("country",         "country",             None),
    ("transcript_lang", "transcript_lang",     None),
    ("id_source",       "interview_id_source", None),
    ("claim_type",      "claim_type",          None),
    ("stance",          "stance",              None),
    ("level_referred",  "level_referred",      None),
    ("time_frames",     "time_frames",         "   (array, one or more)"),
    ("groups",          "groups",              None),
    ("flags",           "flags",               None),
    ("coverage",        "coverage",            None),
    ("note_type",       "note_type",           None),
    ("consent",         "consent_recording",   None),
]


def _wrap_values(label: str, values: List[str], suffix: Optional[str]) -> List[str]:
    """One vocabulary row: name, then values joined by ' | ', wrapped and indented."""
    out, line = [], label.ljust(VOCAB_W)
    for i, v in enumerate(values):
        piece = v + (" |" if i < len(values) - 1 else "")
        if len(line) + len(piece) + 1 > VOCAB_WRAP and line.strip() != label.strip():
            out.append(line.rstrip())
            line = " " * VOCAB_W
        line += piece + " "
    line = line.rstrip()
    if suffix:
        line += suffix
    out.append(line)
    return out


def vocabularies_block(study) -> str:
    """The closed-vocabulary table exactly as the model is shown it."""
    lines = []
    for label, source, suffix in VOCAB_ROWS:
        vals = study.vocab.get(source) or study.list_vocab.get(source)
        if vals is None:
            continue
        lines += _wrap_values(label, study.vocab_order(source, vals), suffix)
    return "\n".join(lines)


def guide_block(study) -> str:
    """The coding frame: a heading, a fenced block and any notes, per section."""
    g = study.guide
    # The code column fits the longest code with a space to spare. Fixed at
    # CODE_W, a code as long as `IQ2.1.3` ran into its field name
    # ('IQ2.1.3DEFINITION'); every code up to three characters keeps CODE_W, so
    # the prompts already pinned are unchanged.
    cw = max([CODE_W] + [len(str(c)) + 1 for c in g.codes])
    out = []
    if g.intro:
        out += [g.intro, ""]
    for i, sec in enumerate(g.sections):
        if g.renders_sections:
            out += [f"### {g.prompt_heading(sec)}", ""]
        out.append("```")
        pre = g.section_as_asked(sec)
        if pre:
            out.append(f"{'':<{cw}}{'AS ASKED (unit preamble)'}  {pre}")
            out.append("")
        codes = g.codes_in(sec)
        for j, code in enumerate(codes):
            out.append(f"{code:<{cw}}{'DEFINITION':<{FIELD_W}}{g.definition(code) or g.label(code)}")
            asked = g.as_asked(code)
            if asked:
                out.append(f"{'':<{cw}}{'AS ASKED':<{FIELD_W}}{asked}")
            # The boundary rules, where the study wrote them. These decide which of
            # two adjacent questions a passage belongs to, which is the single
            # judgement a coding model gets wrong most often.
            for field, text in (("INCLUDE", g.include(code)), ("EXCLUDE", g.exclude(code))):
                if text:
                    out.append(f"{'':<{cw}}{field:<{FIELD_W}}{text}")
            if j < len(codes) - 1:
                out.append("")
        out.append("```")
        for note in g.notes(sec):
            out += ["", note]
        if i < len(g.sections) - 1:
            out.append("")
    return "\n".join(out)


def overrides_block(overrides: Optional[Dict[str, str]] = None) -> str:
    """The per-interview overrides.

    Values are supplied as a block of their own rather than found by regex inside
    the Markdown, which would make the code depend on prose in a file the
    researcher is invited to edit.
    """
    o = overrides or {}
    return "\n".join(f"{k}: {o.get(k, '')}".rstrip() for k in ("interview_id", "country"))


def unit_rule(study) -> str:
    """The `unit` field's rule, stated in this study's own section ids.

    A fixed sentence such as 'the digit of subq as a string, "1", "2", "3", "4"'
    fits only a guide whose units are numbered. Under any other guide it would
    instruct the model to emit a value the validator rejects on every finding
    record — and stage 1 sends no schema, so nothing else constrains it.
    """
    secs = list(study.guide.sections)
    kind = "the digit of `subq`" if all(s.isdigit() for s in secs) else "the section of `subq`"
    shown = ", ".join('`"%s"`' % s for s in secs)
    return f"{kind} as a string — {shown}."


def the_sections(study) -> str:
    """'the four thematic units' — this study's own noun, and its own count."""
    n = len(study.guide.sections)
    return f"the {_EN.word(n)} thematic {study.section_noun}{'' if n == 1 else 's'}"


def _split_units(study):
    """What a long interview is split BY, for this guide's shape.

    Sections, normally. But a `questions_only` guide has exactly one section and
    it is the synthetic `_` — so naming it produced `` `_` then `` ``, an empty
    second half and an instruction to split by a level the guide does not have.
    A flat guide splits by code, which is the only division it actually has.

    This is the shape research/questions.txt produces, and it is the one shape no
    shipped study had, so nothing exercised it end to end.
    """
    secs = list(study.guide.sections)
    if len(secs) > 1:
        return secs, study.section_noun
    return list(study.guide.codes), "sub-question"


def first_section(study) -> str:
    """'unit 1' — where the profile record belongs when a run is split."""
    units, noun = _split_units(study)
    return f"{noun} {units[0]}"


def profile_run(study) -> str:
    """'unit-1' — the run the profile record belongs in, as an adjective.

    A literal `unit-1` in the template would tell a model to put the profile
    record in a unit that a study with sections A to H does not have. Renders
    `unit-1` for a guide of units.
    """
    units, noun = _split_units(study)
    return f"{noun}-{units[0]}"


def subset_example(study) -> str:
    """'`1,2` then `3,4`' — a plausible split of THIS guide's own divisions."""
    units, _ = _split_units(study)
    half = max(1, len(units) // 2)
    first, second = units[:half], units[half:]
    if not second:
        # One division and nothing to split: say so rather than offering a split
        # that cannot be made.
        return f"`{first[0]}`"
    return f"`{','.join(first)}` then `{','.join(second)}`"


# The generic half of each tie-break, used when a study supplies none of its own.
# The vocabulary values are listed so the model is at least told what may appear;
# what is lost without a study-written rule is the guidance on which to prefer.
_TIEBREAK_FALLBACK = {
    "level_referred": "`level_referred` — the level the statement is *about*, which is often not "
                      "the level the respondent works at. When a statement covers several levels, "
                      "choose the highest one named. Permitted values: {v}.",
    "time_frames": "`time_frames` — an array. Include every period the passage covers. Use "
                   "`unspecified` alone only when no period can be determined. Permitted "
                   "values: {v}.",
    "groups": "`groups` — include a group **only if the respondent names it in the quoted "
              "passage**. Do not infer from context. Permitted values: {v}.",
    "actors": "`actors`, `programmes_laws` — record only what the passage actually names, and "
              "only if it is named in that passage. Give the **base (dictionary) form** of the "
              "term, not the inflected form as spoken. Never add an institution or law the "
              "respondent did not name, however obvious it seems.",
    "figures": "`figures` — **quantities only**: budgets, headcounts, percentages, durations. "
               "A programme or product whose name happens to contain a number is not a quantity. "
               "Never calendar dates or years; those belong in `time_frames`. Every string in "
               "`figures` must appear in `quote`.",
}

_TIEBREAK_VOCAB = {"level_referred": "level_referred", "time_frames": "time_frames",
                   "groups": "groups"}


def tiebreak(study, key: str) -> str:
    """One tie-break line: the study's own, or one generated from its vocabulary."""
    own = study.tiebreaks.get(key)
    if own:
        return own
    field = _TIEBREAK_VOCAB.get(key)
    values = sorted(study.vocab.get(field) or study.list_vocab.get(field) or ()) if field else []
    return _TIEBREAK_FALLBACK[key].format(v=", ".join(f"`{v}`" for v in values))


def finding_id_example(study, overrides: Optional[Dict[str, str]] = None) -> str:
    """A worked finding_id, in this study's own site codes and question codes."""
    if study.finding_id_example:
        want = (overrides or {}).get("interview_id")
        if want and study.example_interview_id:
            return study.finding_id_example.replace(study.example_interview_id, want)
        return study.finding_id_example
    # The generated fallback, for a config that supplies none — which is every
    # config normalize_guide writes. The generated WORKED EXAMPLE uses
    # `{site}_01`, so the FINDING_ID rule uses the same shape: otherwise the rule
    # and the demonstration would name two different interviews, three lines
    # apart. Both come from one function, and both are retargeted to the run's
    # real id.
    iid = (overrides or {}).get("interview_id") or _generated_example_id(study)
    return f"{iid}-{study.guide.codes[0]}-02"


def example_for(study, overrides: Optional[Dict[str, str]] = None) -> str:
    """The worked example, carrying THIS interview's id rather than a placeholder.

    The prompt states the interview id once, as an instruction, and demonstrates a
    different one several times in the example. Asked to choose, a model follows
    the demonstration — the first real run of this pipeline emitted the example's
    id on every record and marked the source 'constructed', with the correct id
    sitting filled in six lines above. Stage 2 repairs that, but the cheaper fix
    is for the two never to disagree.
    """
    block = study.example_block or generated_example(study)
    block = _retarget(block, study, overrides)
    return block


def _retarget(text: str, study, overrides) -> str:
    """Rewrite the example's interview id to the one this run is actually coding."""
    want = (overrides or {}).get("interview_id")
    example_id = study.example_interview_id or _generated_example_id(study)
    return text.replace(example_id, want) if (text and want and example_id) else text


def _generated_example_id(study) -> str:
    site = sorted(study.vocab.get("country") or ["XX"])[0]
    return f"{site}_01"


def generated_example(study) -> str:
    """A worked example built from the study's own frame, when it supplies none.

    Fires ONLY when `prompt.example_block` is empty, which is what a config
    generated by `normalize_guide.py` looks like: the EXAMPLE OUTPUT heading was
    emitted with nothing beneath it, so the section of the prompt that teaches by
    demonstration taught nothing. Models follow a demonstration over a rule, and
    the absence of one is not neutral — it leaves the record shape to be inferred
    from prose.

    Every value here comes from this study's own vocabularies and codes, so the
    example cannot instruct a model to emit something its own validator rejects.
    The content is deliberately flat and obviously illustrative; the heading
    above it in the template already says so.

    `selfcheck.py` asserts that no SHIPPED study reaches this function. A worked
    example is part of a coding frame, and a generated stand-in must never be
    silently in play for published work.
    """
    iid = _generated_example_id(study)
    site = sorted(study.vocab.get("country") or ["XX"])[0]

    def pick(field, n=1):
        allowed = study.list_vocab.get(field) or study.vocab.get(field) or set()
        vals = sorted(allowed)
        return vals[:n] or ["unspecified"]

    def fill(record_type, **known):
        rec = {}
        for f in study.fields[record_type]:
            if f in known:
                rec[f] = known[f]
            elif f == "schema":
                rec[f] = study.record_schema
            elif f == "record_type":
                rec[f] = record_type
            elif f == "interview_id":
                rec[f] = iid
            elif f in study.list_vocab:
                rec[f] = pick(f)
            elif f in study.vocab:
                rec[f] = pick(f)[0]
            else:
                rec[f] = ""
        return rec

    codes = list(study.guide.codes)
    # A one-code guide has first == last, and two findings under one code have
    # to be numbered 01 and 02 — otherwise the example would show the same
    # finding_id twice, which is precisely the collision report refuses as evidence.
    first, last = codes[0], codes[-1]
    seq = {}

    def finding(code, _n, text, quote, loc):
        seq[code] = seq.get(code, 0) + 1
        return fill("finding", country=site,
                    finding_id=f"{iid}-{code}-{seq[code]:02d}",
                    unit=study.guide.section_of(code) or "", subq=code,
                    finding=text, quote=quote, quote_en=quote, quote_loc=loc,
                    actors=[], programmes_laws=[], figures=[], flags=[],
                    is_solution=False)

    records = [
        fill("profile", interview_id_source="from_document",
             settings_uncertain=[],
             settings_derivation="the respondent code appears in the file header",
             years_experience="about ten", work_share_stated="not stated",
             position_description="one non-identifying sentence about the role",
             transcript_quality="clean, complete, no audibility gaps"),
        finding(first, 1,
                "One sentence in your own words saying what the respondent said here.",
                "the respondent's own words, copied exactly from the transcript",
                "turn 012"),
        finding(last, 1,
                "A second finding, on a different sub-question.",
                "a second verbatim quotation from a respondent turn",
                "turn 031"),
        fill("note", note_type=sorted(study.vocab.get("note_type") or ["other"])[0],
             subq="general",
             note="Something the research team should see that no sub-question covers.",
             quote="", quote_en="", quote_loc=""),
    ]
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in records)


def generated_role(study) -> str:
    """A ROLE paragraph when the study supplies none.

    Same rule as the worked example: a fallback, never a substitute. The ROLE
    section is what tells the model what it is reading, and an empty one leaves
    it to infer the domain from the guide — which it will do, confidently. A
    study that means to be published writes its own; selfcheck asserts that every
    shipped one does.
    """
    return (f"You are coding expert interviews for a study of "
            f"{study.topic}. Code exactly what the respondent says, attach every "
            f"finding to the sub-question it answers, and quote the transcript "
            f"verbatim. You are extracting evidence for human analysts: you are "
            f"not writing a report and not drawing conclusions.")


def constructed_id_shape(study, overrides=None) -> str:
    """What to call an interview the transcript does not name.

    A literal such as `<COUNTRY>-XX (e.g. PL-XX)` would tell every study, whatever
    its ids look like, to invent a Polish-shaped one. That is not a cosmetic
    defect: the run's OVERRIDES block gives the real id one line away, and a model
    that meets an example and an instruction disagreeing about the id follows the
    example. It has been observed inventing exactly this shape.
    """
    real = (overrides or {}).get("interview_id")
    if real:
        # The id IS known for this run — it is in the OVERRIDES block a few lines
        # below. Teaching a placeholder here as well is how a model ends up with
        # two answers to the same question, and it resolves that by inventing one.
        return f"`{real}`, the id given in OPTIONAL OVERRIDES below"
    if study.constructed_id_shape:
        return study.constructed_id_shape
    sites = sorted(study.vocab.get("country") or ())
    if len(sites) == 1:
        return f"`{sites[0]}-XX`"
    listed = ", ".join(f"`{s}`" for s in sites) if sites else "the site code"
    return f"`<SITE>-XX`, where `<SITE>` is one of {listed}"


def completeness_floor(study) -> str:
    """What the completeness sweep requires, as the prompt states it.

    The default wording is the pinned one (prompt_shas.json). It states a floor — "at least one finding for that code" — and a
    floor stated to a model that must also decide when to stop is read as a
    target: llama-3.3-70b returned exactly one finding per question, ten times
    out of ten, and scored 100% verified for it.

    The alternative names no quantity at all. It cannot be satisfied by counting,
    only by reading, which leaves the standing "be exhaustive over the
    transcript" as the operative instruction. Neither wording mentions any
    study's subject matter.
    """
    if study.sufficiency_hints:
        return "there must be at least one `finding` for that code"
    return ("that code must carry a `finding` for every passage in which the "
            "respondent addressed it, not merely one")


def coverage_provenance(study) -> str:
    """How the prompt accounts for coverage records.

    The model is FORBIDDEN to emit coverage records — the same paragraph says so
    — yet the default wording hands it the thresholds anyway, of which the
    operative one reads "3 or more is full". That is a sufficiency number the
    model has no use for, in a paragraph about a record type it must not write.
    The alternative keeps the explanation and drops the arithmetic.
    """
    if study.sufficiency_hints:
        return ("which counts the findings and applies the rule "
                + study.describe_coverage_rule(arrows=True))
    return "which derives them from the findings you emit"


def recurrence_rule(study) -> str:
    """Whether a point the respondent returns to is coded once or every time.

    The default is the pinned wording (prompt_shas.json). It tells the model that a later passage making a point already made is
    not a finding unless it adds something new — a rule written to cut
    run-to-run variance, which it does.

    What it also cuts is recurrence. Measured against the Bologna human coding:
    279 of 874 segments (32% of the corpus, and 48 of 96 in the most densely
    coded interview) re-use a code already used in that interview, at a median
    distance of 1,086 characters, 37% of them more than 2,000 apart. Those are
    separated passages, not a coder splitting one passage in two, and under the
    default wording they are exactly what a model is told to drop.

    Every qualitative tradition treats recurrence as evidence — a theme the
    respondent keeps returning to is a finding about the respondent, not one
    finding recorded twice. The alternative keeps the guard against literal
    duplicates and drops the guard against recurrence. Neither wording mentions
    any study's subject matter.
    """
    if study.deduplication:
        return ("If two separated passages make the same point, emit the earlier one, "
                "and emit the later one as its own finding only if it adds something new.")
    return ("If two separated passages make the same point, emit both. A point the "
            "respondent returns to is not one finding recorded twice: that they "
            "returned to it is itself evidence, and keeping only the first passage "
            "discards it. Two records are a duplicate only when they quote the same "
            "span of text, which rule 4 already forbids.")


def overlap_rule(study) -> str:
    """Whether one passage may be coded under two sub-questions.

    The default forbids any two findings' quotes from overlapping. It is aimed
    at a model emitting one claim twice under one code — a real failure, and in
    the Bologna human coding it occurs twice in 874 segments.

    The same rule forbids 270 other things the coder did deliberately: of 272
    overlapping adjacent human spans, 176 are two codes from one category on one
    passage and 94 are two codes from different categories, with 160 fully
    nested. Coding one passage under two questions is ordinary practice, and a
    prompt that forbids it loses a finding every time a respondent answers two
    questions in one breath.

    The alternative keeps the guard where the duplication actually happens —
    same code, overlapping span — and permits it across codes.
    """
    if study.deduplication:
        return ("Do not merge several claims into one record, and do not let one "
                "record's quote overlap another's.")
    return ("Do not merge several claims into one record. Two findings under the "
            "**same** sub-question code must never quote overlapping spans: if they "
            "would, they are one claim and not two. Two findings under **different** "
            "codes may, including where one quote lies wholly inside the other — one "
            "passage can answer two sub-questions, and coding it under both is correct.")


def profile_expectation(study) -> str:
    """Whether the prompt says what shape a finished coding should have.

    Empty by default, so the pinned prompts are unchanged.

    Pass 4 walks the codes one at a time asking whether each was answered. A
    model that must also decide when to stop reads that as a budget per code and
    returns a flat profile: on the Bologna benchmark gemini-3.1-pro used 10 of
    10 codes with at most 5 findings in any one of them, while the human coder
    used 6 of 16 and put 34 in a single category. Across all 19 interviews the
    single largest category holds a mean 45% of that interview's coding.

    Real interviews are lopsided, because people talk at length about some
    things and not others. The sweep is a check for missed material; the
    alternative wording says so, and says that an uneven result is the expected
    one. It names no quantity, and no study's subject matter.
    """
    if study.deduplication:
        return ""
    return (" Read this sweep as a check for material you missed, never as a quota. "
            "Sub-question codes are not owed comparable treatment: interviews are "
            "lopsided, and a transcript where one code carries many findings while "
            "others carry none is the ordinary case, not a gap in coverage. Follow "
            "the transcript's own distribution rather than an even one.")


def run_scope_line(study, scope=None) -> str:
    """The value of `units:` in the RUN SCOPE block.

    `all` unless a subset was asked for, so an unsplit run's prompt is the pinned
    one. The unit names come from
    _split_units, so a flat guide splits by code and a sectioned one by section
    — the division each shape actually has.
    """
    if not scope:
        return "all"
    units, _ = _split_units(study)
    known = {str(u) for u in units}
    wanted = [s.strip() for s in scope] if isinstance(scope, (list, tuple)) else [scope]
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise ValueError(
            f"unknown unit(s) {', '.join(unknown)} — this guide's units are "
            f"{', '.join(sorted(known))}")
    return ", ".join(wanted)


class Window(NamedTuple):
    """One excerpt of a transcript, coded in a call of its own (code_interviews --window).

    Turn numbers are carried as the transcript PRINTS them — "007", not 7 — so
    the prompt names the same `[007]` the model reads in front of each turn, and
    the one it will write into `quote_loc`. A number reformatted here would be a
    second spelling of the same locator, one line away from the first.
    """
    first: str              # the excerpt's first turn
    last: str               # the excerpt's last turn
    interview_first: str    # the whole transcript's first turn
    interview_last: str     # the whole transcript's last turn
    index: int              # 1-based position of this excerpt
    count: int              # how many excerpts the interview was split into


def window_scope_line(window: Optional[Window] = None) -> str:
    """The `turns:` line under `units:` in RUN SCOPE, or nothing.

    Empty unless the transcript was split, so an unsplit prompt is unchanged —
    the same contract run_scope_line keeps for `units: all`.
    """
    if window is None:
        return ""
    return (f"\nturns: [{window.first}]-[{window.last}] of "
            f"[{window.interview_first}]-[{window.interview_last}] "
            f"(call {window.index} of {window.count})")


def window_note(study, window: Optional[Window] = None) -> str:
    """What a model coding one excerpt has to be told that a whole-transcript call is not.

    Empty unless the transcript was split. Three rules in the rest of the prompt
    were written for a model that sees the whole interview, and each misfires on
    an excerpt:

      * Pass 4 asks, code by code, whether each question was answered. Asked of
        an excerpt, the honest answer for most codes is "not in these turns", and
        a model told that silence is a gap reaches for something to fill it. The
        sweep has to be confined to the excerpt, and the reason given — another
        call covers the rest — so an absent code reads as expected rather than
        as a miss;
      * the `profile` record is asked for in any run covering the first unit,
        and with `units: all` every excerpt covers it. Left alone, K calls write
        K profiles, each derived from a fraction of the interview. The one that
        saw the opening — where an interview says who is speaking — keeps it;
      * nothing else in the prompt says the transcript is incomplete, so a model
        would otherwise read turns [041]-[078] as the interview.

    "Code every substantive respondent passage" is said outright because it is
    the point of splitting: the model writes about the same amount per call
    whatever it is given, so its coverage of a long transcript thins out — on
    the Bologna benchmark, Gemini covered 88% of the human-coded text on the
    shortest interviews and 45% on the longest third. And since windows do not
    overlap, a passage this call passes over is one no call codes.

    It names no quantity and no study's subject matter.
    """
    if window is None:
        return ""
    begins = window.first == window.interview_first
    profile = ("this one does, so emit it as usual" if begins else
               f"this one does not, so this call emits no `profile` record, even "
               f"though its units include {first_section(study)}")
    return (f" This interview is split by turns across {window.count} calls, and this is "
            f"call {window.index} of {window.count}: the transcript below is an excerpt "
            f"holding only turns [{window.first}]-[{window.last}] of "
            f"[{window.interview_first}]-[{window.interview_last}]. Code every "
            f"substantive respondent passage in those turns; no other call sees "
            f"them. The Pass 4 completeness sweep "
            f"applies to this excerpt only: a sub-question these turns do not touch gets "
            f"no finding here, because another call covers the rest of the interview. "
            f"Emit the `profile` record only if the excerpt begins at the interview's "
            f"first turn, [{window.interview_first}] — {profile}.")


def assemble(study, overrides: Optional[Dict[str, str]] = None,
             template: Optional[Path] = None, scope=None,
             window: Optional[Window] = None) -> str:
    tmpl = Template((template or TEMPLATE).read_text(encoding="utf-8"))
    return tmpl.substitute(
        title=study.prompt_title,
        schema=study.record_schema,
        role=study.role_paragraph or generated_role(study),
        guide_block=guide_block(study),
        vocabularies_block=vocabularies_block(study),
        code_count=len(study.guide),
        section_count=len(study.guide.sections),
        unit_rule=unit_rule(study),
        the_sections=the_sections(study),
        first_section=first_section(study),
        profile_run=profile_run(study),
        record_schema=study.record_schema,
        completeness_floor=completeness_floor(study),
        coverage_provenance=coverage_provenance(study),
        recurrence_rule=recurrence_rule(study),
        overlap_rule=overlap_rule(study),
        profile_expectation=profile_expectation(study),
        run_scope=run_scope_line(study, scope),
        window_scope=window_scope_line(window),
        window_note=window_note(study, window),
        subset_example=subset_example(study),
        **per_interview_values(study, overrides),
        **{f"tiebreak_{k}": tiebreak(study, k) for k in _TIEBREAK_FALLBACK},
    )


def per_interview_values(study, overrides: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The template values that name the interview being coded.

    Everything else assemble() renders is the same for every interview of a
    study. Listed once, here, and spread into assemble() itself, so the
    pinned-prompt path (retarget_saved) cannot fall behind when another value
    starts to carry the interview's id.
    """
    return {"overrides_block": overrides_block(overrides),
            "example_block": example_for(study, overrides),
            "finding_id_example": finding_id_example(study, overrides),
            "constructed_id_shape": constructed_id_shape(study, overrides)}


class NotRetargetable(ValueError):
    """A saved prompt this study's per-interview values cannot be placed in exactly."""


def retarget_saved(text: str, study, overrides: Dict[str, str]) -> str:
    """A saved prompt as assemble() would have sent it for this interview.

    `text` is a prompt assembled with no overrides — a run's _prompt_used.md
    with its note stripped — perhaps from a different template. assemble() puts
    the interview's id in four places, and filling only the OPTIONAL OVERRIDES
    block sends a prompt no run ever assembled: its worked example and its rule
    for an unnamed interview still teach the placeholder, which is the
    disagreement example_for() says a model settles by copying the example.

    Each per-interview value is swapped from its blank rendering to this
    interview's, longest first, in step on `text` and on this study's own blank
    prompt. The swap must find each value as often in the one as in the other,
    and must turn the blank prompt into exactly assemble(study, overrides) —
    the proof that swapping by text reproduces assembly for this study. Either
    failing raises NotRetargetable: a value placed by guesswork would send a
    prompt no run assembled, which is the failure this function exists to end.
    """
    blank = per_interview_values(study)
    filled = per_interview_values(study, overrides)
    ref, want = assemble(study), assemble(study, overrides)
    if text == ref:
        return want
    out = text
    for key in sorted(blank, key=lambda k: -len(blank[k])):
        old, new = blank[key], filled[key]
        if old == new:
            continue
        n = ref.count(old)
        if not n or out.count(old) != n:
            raise NotRetargetable(f"its {key.replace('_', ' ')} is not the one the "
                                  f"study config '{study.id}' renders")
        out, ref = out.replace(old, new), ref.replace(old, new)
    if ref != want:
        raise NotRetargetable(f"the per-interview values of the study config "
                              f"'{study.id}' cannot be placed by swapping text")
    return out


# --------------------------------------------------------------- gap round

GAPS_TEMPLATE = HERE / "prompt_tmpl" / "gaps.md.tmpl"

# The opening of the gap message (code_interviews --fill-gaps), and of the one
# follow-up that lists only the stretches the first answer left without either
# answer. Kept here rather than in the template because the template has no
# conditionals, and the two differ in their first sentence only.
GAPS_LEAD = ("The stretches of respondent speech listed below lie outside every quote "
             "you have emitted. Each is given by an id, the turn it is in, and its "
             "opening and closing words — or its whole text, when it is short.")
GAPS_REASK_LEAD = ("Your answer left the stretches below with neither answer: no new "
                   "finding lies in them and no `gap_decision` line names them. They "
                   "are listed again, and only they.")


def gaps_message(listing: List[str], reask: bool = False) -> str:
    """The message a gap-round call sends after the model's own coding.

    `listing` is one line per stretch, already rendered by the caller in the
    transcript's own words (code_interviews.gap_line); the example decision line names
    the first of them, so the one id the model is shown is a real one. English,
    whatever language the transcript is in, like the coding prompt it follows.

    What it has to make ordinary is DISMISSING a stretch. A model handed a
    passage tends to code it, and coding everything drives chance-corrected
    agreement below zero — the reference coder leaves text uncoded on purpose.
    So both answers are given equal standing, the dismissal is one fixed line
    rather than an explanation to compose, and the message says outright that
    being listed is no reason to code.

    `substitute()`, never `safe_substitute()`, for the reason assemble() gives.
    """
    if not listing:
        raise ValueError("a gap message needs at least one stretch to list")
    first_id = listing[0].split(" ", 1)[0]
    text = Template(GAPS_TEMPLATE.read_text(encoding="utf-8")).substitute(
        lead=GAPS_REASK_LEAD if reask else GAPS_LEAD,
        gap_list="\n".join(listing),
        example_id=first_id)
    return text.rstrip("\n")
