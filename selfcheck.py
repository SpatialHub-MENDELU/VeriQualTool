#!/usr/bin/env python3
"""
selfcheck.py — assert that every independent copy of the record shape agrees.

The record shape is currently declared in five places that are maintained by
hand and are not checked against each other:

  1. core.FIELDS          the canonical field lists, order-enforced by
                                  validate.py
  2. report.FINDING_COLS    the workbook's finding columns, with positions
                                  computed by .index()
  3. report.py              the Profiles sheet, taken as FIELDS["profile"][2:]
                                  — a POSITIONAL slice
  4. synthesize.need        the workbook columns stage 4 requires, enforced
                                  with a hard ValueError
  5. the prompt's RECORD SCHEMAS  the copy the MODEL reads, and the only one that
                                  determines what actually gets emitted

Nothing keeps them in sync, and the failure modes are quiet: reordering
FINDING_COLS restyles the wrong columns; inserting a field at position 0 or 1
silently shifts the Profiles sheet; a prompt whose field list drifts from FIELDS
produces records the validator rejects for every interview in a paid batch.

There is a sixth, subtler channel. Stage 3 writes an English verification string
into a spreadsheet cell and stage 4 re-parses it with `==` to decide what may
enter the Results section. That contract is carried by display text, in one
language, with an em dash in it.

This script reads only source files and the prompt. It never opens a transcript,
a coded file or a workbook.

    python3 selfcheck.py                        # the loaded study and its assembled prompt
    python3 selfcheck.py --prompt my_prompt.md  # and a prompt file, against that study
"""

import argparse
import hashlib
import io
import json
import re
import os
import sys
from pathlib import Path

# A test suite has to run against a REAL study. An unset $STUDY_CONFIG
# resolves to the template config, which every coding stage refuses to run under
# — correctly — so a bare `python3 selfcheck.py` would fail for a reason that
# has nothing to do with what it is testing. Name one here, before the first
# import that loads a study at module scope. setdefault, so --all-studies and an
# explicit environment both still win.
os.environ.setdefault("STUDY_CONFIG",
                      str(Path(__file__).resolve().parent / "studies" / "example" / "study.json"))

import core as vc
import study as st
import prompt as prompt_mod
import providers as pv
import code_interviews as r1
import prepare as prep
import report as rep
import synthesize as syn
import locale_packs as lp
import normalize_guide as ng
import ignore_rules as ig
# NOT `import bootstrap_study`: importing it RUNS it, and running it sets
# $STUDY_CONFIG. This file is one of the two the assertion below exists to
# keep out. The scaffold is read through study.DEFAULT_STUDY, which is the
# same file by construction.

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Which studies ship, and where they live.
#
# `studies/` is the working tree. Each benchmark corpus keeps its configs in its
# own folder, `verification/<corpus>/studies/`, beside its data. All of them are
# shipped and all must pass every suite under this file.
#
# The inventory is written out by name rather than discovered, because the
# failure it guards against is a study going MISSING. Globbing
# `studies/*/study.json` would let a study moved one directory silently drop
# out of `--all-studies`: every check that would have run against it simply does
# not run, and the suite still reports all-pass. A name listed here and not found
# is a failure with the study named.
# ---------------------------------------------------------------------------
STUDY_ROOTS = tuple(p.relative_to(st.HERE).as_posix() for p in st.study_roots())
SHIPPED_STUDIES = ("_scaffold", "ai-impactsk", "ai-impactsk-protocol",
                   "bologna-ah", "example", "sa-sc")

PROMPT_SHAS = HERE / "prompt_shas.json"


def shipped_studies():
    """Every shipped study.json, by folder name, first root wins."""
    found = {}
    for root in STUDY_ROOTS:
        for cfg in sorted((HERE / root).glob("*/study.json")):
            found.setdefault(cfg.parent.name, cfg)
    return found


def missing_studies(found=None):
    found = shipped_studies() if found is None else found
    return [n for n in SHIPPED_STUDIES if n not in found]


def study_configs():
    """The shipped configs, in a stable order, for the per-study loops.

    SHIPPED_STUDIES, not everything the glob finds. After a researcher runs
    `analyze.py questions`, studies/ holds their own generated frame alongside
    the shipped ones, and it legitimately breaks two shipped-only rules: it has
    no entry in prompt_shas.json (a pin can only exist for a prompt that ships)
    and it uses the generated example_block (which is what the fallback is FOR
    — the guard exists so no *shipped* study relies on it silently). Sweeping it
    in turned a green suite red on the machine of anyone following the
    documented workflow.
    """
    found = shipped_studies()
    return [found[n] for n in SHIPPED_STUDIES if n in found]


def local_studies():
    """Studies present under STUDY_ROOTS that this repository does not ship."""
    return sorted(n for n in shipped_studies() if n not in SHIPPED_STUDIES)


def prompt_sha(study) -> str:
    return hashlib.sha256(prompt_mod.assemble(study).encode("utf-8")).hexdigest()


def load_prompt_shas() -> dict:
    if not PROMPT_SHAS.exists():
        return {}
    return json.loads(PROMPT_SHAS.read_text(encoding="utf-8")).get("shas", {})


def update_prompt_shas() -> int:
    """Rewrite prompt_shas.json from the current assembly. Deliberate, never automatic."""
    doc = json.loads(PROMPT_SHAS.read_text(encoding="utf-8"))
    before = dict(doc.get("shas", {}))
    after = {}
    for cfg in study_configs():
        study = st.load_study(cfg)
        after[study.id] = prompt_sha(study)
    doc["shas"] = dict(sorted(after.items()))
    PROMPT_SHAS.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    moved = [k for k in after if before.get(k) not in (None, after[k])]
    added = [k for k in after if k not in before]
    gone = [k for k in before if k not in after]
    for tag, names in (("changed", moved), ("added", added), ("removed", gone)):
        if names:
            print(f"  {tag}: {', '.join(sorted(names))}")
    if moved:
        print("\nRuns made before this change used a different prompt and are "
              "not comparable with runs made after it. Say so where it matters.")
    if not (moved or added or gone):
        print("  no change")
    return 0

# Columns the workbook adds that no record carries: stage 3 computes them, each
# placed immediately after a named schema field. This is the layout rule, not a
# copy of the column list — the list itself is derived from it below.
# Read the layout rule from report rather than restating it: the point of
# the exercise is that there is ONE statement of it.
DERIVED_AFTER = dict(rep.DERIVED_AFTER)
DROPPED_COLS = set(rep.DROPPED_COLS)


def statuses_ref():
    """The five Verification.status literals, from the dataclass docstring."""
    return {"verified", "verified_redacted", "interviewer_turn", "not_found", "no_transcript"}


class Check:
    def __init__(self):
        self.failed = []

    def __call__(self, name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            if detail:
                for line in str(detail).splitlines():
                    print(f"          {line}")
            self.failed.append(name)
        return ok


def prompt_schema_blocks(text):
    """Field lists from the prompt's RECORD SCHEMAS section, per record type.

    Each is a fenced block of comma-separated names following a '### <type>'
    heading. Returns {record_type: [field, ...]}.
    """
    out = {}
    for rt in ("profile", "finding", "note"):
        m = re.search(rf"^###\s+{rt}\b.*?^```\n(.*?)^```", text, re.S | re.M)
        if not m:
            continue
        out[rt] = [f.strip() for f in m.group(1).replace("\n", " ").split(",") if f.strip()]
    return out


def check_prompt(chk, path, study=None):
    """Check a literal prompt FILE against the study that produced it.

    Against `study`, never against whatever study happens to be the default. A
    prompt file is one study's artefact: scanning it for another study's codes
    asks whether one study's file mentions another study's questions, which is a
    question with no useful answer. The point of these checks is that a config
    still reproduces its OWN prompt.
    """
    study = study or vc.STUDY
    codes = list(study.guide.codes)
    vocabs = list(study.vocab.items()) + list(study.list_vocab.items())
    fields = study.fields
    text = path.read_text(encoding="utf-8")
    name = path.name
    blocks = prompt_schema_blocks(text)

    chk(f"[{name}] RECORD SCHEMAS has profile/finding/note",
        set(blocks) == {"profile", "finding", "note"},
        f"found: {sorted(blocks)}")

    for rt, got in blocks.items():
        chk(f"[{name}] {rt} field list matches FIELDS[{rt!r}] exactly, in order",
            got == fields[rt],
            f"prompt: {got}\nFIELDS: {fields[rt]}")

    # Every sub-question code the code knows must be documented to the model.
    missing = [c for c in codes if not re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", text)]
    chk(f"[{name}] all {len(codes)} sub-question codes appear in the prompt",
        not missing, f"absent: {missing}")

    # Closed vocabularies the validator enforces must be the ones the model is given.
    for field, allowed in vocabs:
        absent = [v for v in sorted(allowed) if v not in text]
        chk(f"[{name}] every permitted {field} value appears in the prompt",
            not absent, f"absent: {absent}")

    chk(f"[{name}] schema id {vc.SCHEMA!r} is stated in the prompt",
        vc.SCHEMA in text)

    # code_interviews rewrites these two lines by regex and exits if they are absent.
    for key in ("interview_id", "country"):
        chk(f"[{name}] OVERRIDES block carries a '{key}:' line for code_interviews to rewrite",
            re.search(rf"(?m)^{key}:", text) is not None)


def _check_quiet(path):
    """normalize_guide --check, without its report on stdout."""
    buf, keep = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        return ng.check(path)
    finally:
        sys.stdout = keep


def _refuses_fold(overrides):
    try:
        st.TextPolicy({"fold_overrides": overrides})
        return False
    except st.ConfigError:
        return True


def _scoped_fold():
    with vc.folding_scripts(frozenset({"CYRILLIC"})):
        pass
    return True


# --------------------------------------------------------------------------- #
# FROZEN. These are the English literals of report.py and synthesize.py, pinned
# as the exact text the reports are written in. The en pack must render them
# exactly.
#
# Do not edit an entry here to make a check pass. An entry changing means the
# English output changed, which is a decision about the documents, not about the
# tests.
# --------------------------------------------------------------------------- #

FROZEN_EN = {
    "verification.verified": "verified — respondent turn",
    "verification.verified_redacted": "verified — respondent turn, anonymised",
    "verification.interviewer_turn": "\u26a0 INTERVIEWER TURN — not data",
    "verification.not_found": "\u26a0 NOT IN TRANSCRIPT — no evidence",
    "verification.no_transcript": "unchecked — no transcript supplied",
    "report.profile.missing": "No profile record in this file.",
    "report.profile.heading": "Profile",
    "report.profile.consent_recording": "Consent — recording",
    "report.profile.not_stated": "not stated",
    "report.finding.solution": "   [proposed or applied solution]",
    "report.finding.not_found":
        "\u26a0 QUOTE NOT IN TRANSCRIPT — this finding has no verifiable evidence "
        "behind it and must not be cited. The model's text is shown below for "
        "inspection only.",
    "report.finding.redacted":
        "   [anonymised — bracketed spans replace identifying detail present "
        "in the transcript]",
    "report.loc.not_located": "not located",
    "report.legend.unchecked":
        "NO TRANSCRIPT WAS SUPPLIED for this interview, so no quotation on this page has "
        "been checked against a source. Every quote below is the model's own reproduction. "
        "Re-run with --transcripts before using any of this as evidence.",
    "report.not_raised":
        "Not raised in this interview. No answer is inferred from surrounding material.",
    "report.notes.heading": "Notes for the research team",
    "report.integrity.heading": "File integrity",
    "results.heading": "Results",
    "results.group.other": "Other / mixed responses",
    "results.verified_note":
        "All counts are computed directly from the coded data, not written by a language "
        "model. Every quotation reproduced here was located in the source transcript and "
        "confirmed to fall inside a respondent turn; material that failed either check is "
        "excluded from this section and accounted for in Appendix C.",
    "results.appendix_a.heading": "Appendix A: Proposed and applied solutions",
    "results.appendix_a.none": "No finding in the corpus was coded as a solution.",
    "results.appendix_b.heading": "Appendix B: Coverage and coding profile",
    "results.appendix_c.heading": "Appendix C: Evidence audit",
    "results.excluded.heading": "Findings excluded from the Results section:",
    "results.excluded.none":
        "No finding was excluded: every quotation in the corpus was located "
        "in its transcript inside a respondent turn.",
    "results.respondents.heading": "Respondents",
    "quantifier.nearly_all": "nearly all",
    "quantifier.a_small_number": "a small number",
}

FROZEN_EN_TEMPLATED = {
    # key -> (variables, the string the pack must render with them)
    "report.integrity.error": ({"msg": "x"}, "ERROR  x"),
    "report.integrity.warn": ({"msg": "x"}, "WARN  x"),
    "report.loc.turn": ({"turn": "003"}, "turn 003"),
    "report.header": ({"coded": "A.jsonl", "transcript": "A.txt", "generated": "T"},
                      "Coded file: A.jsonl    |    Transcript: A.txt    |    Generated: T"),
    "results.header": ({"source": "S.xlsx", "model": "M", "generated": "T"},
                       "Source: S.xlsx    |    Grouping model: M    |    Generated: T"),
    "report.profile.work_share": ({"topic": "migration"}, "Share of work on migration"),
    "report.coverage.excluded": ({"n": 3}, "; 3 excluded, see below"),
    "results.coverage.silent": ({"n": 3}, "; it was not raised with 3"),
    "results.none_addressed": ({"total": 15},
                               "None of the 15 respondents addressed this sub-question. "
                               "No position is inferred from adjacent material."),
    "results.group.single": ({"id": "PL_1"}, "One respondent (PL_1) took this position."),
    "results.excluded.item": ({"n": 4, "state": "not_found"}, "4 — not_found"),
    "table.unit": ({"id": "2"}, "Unit 2"),
    "quantifier.all": ({"n": 15}, "all 15"),
    "quantifier.phrase": ({"word": "most", "n": 11, "base": 15}, "most (11 of 15)"),
}

# A site name no study's country vocabulary contains, so "the instruction names no
# site the corpus did not supply" is a real test rather than a coincidence.
PROBE_SITE = "Atlantis"


def synthesis_spans(study, site):
    """The study-specific spans stage 4's instruction must restore from the config.

    Derived from the study rather than written out. Spelling out one project
    and one country here would weld the test to a single study, and the test
    would then only pass for the study it was written against.
    """
    return [f"'{study.title}' ({study.short_name})",
            f"a scientific journal article on {study.synthesis_field} in {site}"]


def message_keys_used():
    """Every literal L.t()/L.n() key named in the two document modules.

    Literal only. Three lookups build their key at run time — 'field.' + field,
    'verification.' + status, and the two intro variants — and a static scan
    cannot resolve them, so they are listed here rather than half-detected.
    """
    keys = {f"field.{f}" for f in ("stance", "claim_type", "level_referred")}
    keys |= {f"verification.{k}" for k in statuses_ref()}
    keys |= {"results.intro", "results.intro_flat"}
    for f in ("report.py", "synthesize.py"):
        src = (HERE / f).read_text(encoding="utf-8")
        for k in re.findall(r'L\.(?:t|n)\(\s*"([a-z0-9_.]+)"', src):
            if not k.endswith("."):
                keys.add(k)
        keys |= {f"quantifier.{q}" for q in
                 re.findall(r'L\.quantifier\(\s*"([a-z_]+)"', src)}
        keys |= {f"quantifier.{q}" for _, q in
                 re.findall(r'\((0\.\d+), "([a-z_]+)"\)', src)}
    return keys


def check_ignore_rules(chk):
    """The data safety net, evaluated without a repository.

    A .gitignore rule with an internal slash — `studies/*/reference*.csv`,
    `data/*` — is anchored to the repository root, so it stops matching the
    moment a benchmark corpus moves deeper, under verification/. The file the
    first one protects holds a human coder's verbatim interviewee quotations,
    released for anonymised academic citation only.

    That class of bug is invisible by reading and unrecoverable once pushed, so
    it is asserted here rather than trusted. The assertions run over a path list,
    not over the working tree alone, so they hold for folder layouts that do not
    exist yet — which is the case that actually breaks.
    """
    print("\n.gitignore — the data safety net")
    rules = ig.load(HERE / ".gitignore")

    IGNORED = [
        # the two references, at the depth they will sit at after the move
        "verification/studies/bologna-ah/reference_gtm.csv",
        "verification/data/thematic_coding.csv",
        "verification/data/transcripts_clean/INT_01.txt",
        # comparison outputs quote the human coder's spans beside the model's
        "compare_bologna_0.3.csv",
        "verification/compare_bologna_models_0.5.json",
        "verification/ualpha_bologna.csv",
        # the researcher's own study, and the wrapper's output tree
        "research/questions.txt",
        "research/study_settings.json",
        "analysis/cz-labour/gemini-vertex-pro/coded/CZ01.jsonl",
        "analysis/cz-labour/gemini-vertex-pro/results/Results.docx",
        "archive/coded_bologna_unattested_gemma/INT_01.jsonl",
        # the drop folder, wherever it lands
        "transcripts/CZ01.docx",
        "verification/raw_bologna/INT_01.docx",
        "some/nested/path/transcripts/CZ02.txt",
        # a fixture __pycache__ is not a fixture
        "fixtures/__pycache__/helper.cpython-313.pyc",
        # A folder called 'fixtures' somewhere in a deposit is NOT this project's
        # fixture corpus. A depth-free `!fixtures/` would re-include any such
        # folder — git strips the trailing slash before testing for an internal
        # one — so git would descend into it, and a .txt transcript inside would
        # match no rule at all. The rule is anchored; these keep it so.
        "data/fixtures/interview01.txt",
        "data/fixtures/deeper/still/interview02.txt",
        "verification/data/fixtures/reference_spans.csv",
        "research/fixtures/study_settings.json",
        "raw_bologna/fixtures/codebook.docx",
        # QDA projects keep the documents they code inside them; an ATLAS.ti
        # bundle is a folder of extensionless files no other pattern sees
        "somewhere/Study.atlasti/documents/8E30A1B2",
        "somewhere/Study.atlasti/project.aprx",
        "exports/study.nvpx",
        "exports/study.mx24",
        "exports/study.atlproj23",
        # per-user Claude Code settings
        ".claude/settings.local.json",
        # the software-architecture deposit, and what comes out of importing it
        "verification/Complementary_Material/Interview Transcripts/Interview Transcript_IP1.docx",
        "verification/Complementary_Material/sa.qdpx",
        "verification/Complementary_Material/notes.txt",
        "verification/raw_sa/IP1.txt",
        "verification/prepared_sa/IP1.txt",
        "verification/studies/sa-sc/reference_gt.csv",
        "verification/register_sa.csv",
        # one folder per benchmark corpus
        "verification/bologna/studies/bologna-ah/reference_gtm.csv",
        "verification/bologna/raw/INT_01.docx",
        "verification/bologna/prepared/INT_01.txt",
        "verification/bologna/register.csv",
        "verification/bologna/Analysis_GTM/Analysis_GTM.qda/data.qda",
        "verification/bologna/Analysis_GTM/Interview_transcripts/INT_01.txt",
        "verification/sa-sc/Complementary_Material/sa.qdpx",
        "verification/sa-sc/raw/IP1.txt",
        "verification/sa-sc/prepared/IP1.txt",
        "verification/sa-sc/register.csv",
        "verification/sa-sc/studies/sa-sc/reference_gt.csv",
        "verification/ai-impactsk/data/thematic_coding.csv",
        "verification/ai-impactsk/data/transcripts_clean/INT_01.txt",
        "verification/ai-impactsk/prepared/INT_01.txt",
        "verification/ai-impactsk/register.csv",
        "verification/ai-impactsk/pilot/raw/INT_01.txt",
        "verification/ai-impactsk/pilot/prepared/INT_01.txt",
        "verification/ai-impactsk/pilot/register.csv",
        # API keys, where analyze.py reads them from
        "api_keys.env",
        ".env",
    ]
    COMMITTABLE = [
        # configuration and documentation, which is what the repository IS
        "studies/example/study.json",
        "verification/bologna/studies/bologna-ah/study.json",
        "verification/sa-sc/studies/sa-sc/study.json",
        "verification/ai-impactsk/studies/ai-impactsk/study.json",
        "verification/ai-impactsk/data/README.md",
        "verification/ai-impactsk/data/codebook.json",
        "verification/README.md",
        "verification/bologna/README.md",
        "verification/sa-sc/README.md",
        "verification/sa-sc/benchmark.json",
        "verification/benchmark.py",
        "api_keys.example.env",
        "model_configs/gemini-vertex-pro.json",
        "model_configs/README.md",
        "research/README.md",
        "research/study_settings.example.json",
        "prompt_shas.json",
        "data/README.md",
        "data/codebook.json",
        # the invented corpus, the only thing CI can run against
        "fixtures/coding/golden.jsonl",
        "fixtures/transcripts_in/INT_01.txt",
        "LICENSE",
    ]
    bad = [q for q in IGNORED if not ig.is_ignored(rules, q)]
    chk("every data-bearing path is ignored, at every depth it can appear at",
        not bad, "COMMITTABLE:\n  " + "\n  ".join(bad))
    bad = [q for q in COMMITTABLE if ig.is_ignored(rules, q)]
    chk("configuration, documentation and fixtures stay committable",
        not bad, "wrongly ignored:\n  " + "\n  ".join(bad))

    # The matcher must be able to FAIL, or the two checks above prove nothing.
    # Rules with the anchoring defect: the reference CSV pattern is root-anchored.
    PRE_FIX = "\n".join(("raw*/", "prepared*/", "coded*/", "reports*/", "results*/",
                         "all*.csv", "register*.csv", "transcripts/", "data/*",
                         "!data/README.md", "studies/*/reference*.csv",
                         "*.jsonl", "*.xlsx", "*.docx", "!fixtures/", "!fixtures/**"))
    chk("the matcher reports the anchoring bug these rules were written to fix",
        not ig.is_ignored(ig.parse(PRE_FIX),
                          "verification/studies/bologna-ah/reference_gtm.csv"),
        "the unsafe rules appear to cover the reference CSV, so this check "
        "cannot distinguish a working safety net from a broken one")

    # The same, for the depth-free re-inclusion. Both halves of the safety net
    # have to be able to report a failure, or neither proves anything.
    loose = ig.parse("**/data/*\n!data/README.md\nresearch/*\n!fixtures/\n!fixtures/**")
    chk("... and the depth-free re-inclusion bug, which reported the tree clean",
        not ig.is_ignored(loose, "data/fixtures/interview01.txt"),
        "an unanchored '!fixtures/' does not look like a hole, so this check "
        "cannot tell an anchored rule from a depth-free one")

    # A pattern the translator would have to guess at is refused, not guessed at.
    for bad in ("reference**.csv", "prepared**/*.txt"):
        try:
            ig.parse(bad)
            refused = False
        except ValueError:
            refused = True
        chk(f"a '**' that git reads as a plain '*' is refused, not accepted ({bad})",
            refused, "git does not give this pattern the coverage it appears to have")

    # And the live tree, which is the case that matters today.
    live = list(ig.scan(HERE, rules))
    chk("no data-bearing file in the working tree is committable",
        not live, "\n  ".join(f"{rel}  ({why})" for rel, why in live[:20]))


def check_locales(chk):
    print("\nlocale — the en pack reproduces the frozen English")
    en = lp.load("en")
    # The frozen strings call their sections "units". That word is the STUDY's,
    # supplied as a pack default — so reproducing the frozen text means loading
    # those nouns here, not hard-coding "unit" into the pack.
    en.defaults = {"section_noun": "unit", "section_nouns": "units",
                   "Section_noun": "Unit"}
    bad = {k: en.t(k) for k, want in FROZEN_EN.items() if en.t(k) != want}
    chk(f"{len(FROZEN_EN)} frozen strings render byte for byte", not bad,
        "\n".join(f"{k}:\n  got  {v!r}\n  want {FROZEN_EN[k]!r}" for k, v in bad.items()))
    bad = {k: en.t(k, **v) for k, (v, want) in FROZEN_EN_TEMPLATED.items()
           if en.t(k, **v) != want}
    chk(f"{len(FROZEN_EN_TEMPLATED)} templated strings render byte for byte", not bad,
        "\n".join(f"{k}: got {v!r}" for k, v in bad.items()))
    chk("the plural of one and of many render as pinned",
        (en.n("results.interviews", 1), en.n("results.interviews", 15))
        == ("1 expert interview", "15 expert interviews"))

    print("\nlocale — a pack cannot silently go missing a key")
    # A key guarded by L.has() is allowed to be absent — that is how a message
    # exists in one pack only. 'synthesis.output_language' is exactly that case:
    # an English report must add no line asking for English.
    guarded = set()
    for f in ("report.py", "synthesize.py"):
        guarded |= set(re.findall(r'L\.has\(\s*"([a-z0-9_.]+)"',
                                  (HERE / f).read_text(encoding="utf-8")))
    missing = sorted(k for k in message_keys_used() if not en.has(k) and k not in guarded)
    chk("every unguarded key the report modules ask for exists in the en pack",
        not missing, missing)
    chk("a guarded key really is optional, and en really does omit it",
        guarded and all(not en.has(k) for k in guarded), sorted(guarded))
    chk("no key is looked up with safe_substitute — a typo must raise",
        ".safe_substitute(" not in (HERE / "locale_packs.py").read_text(encoding="utf-8"))

    print("\nlocale — the Czech pack, as proof the layer carries a real language")
    cs = lp.load("cs")
    chk("cs translates every key en defines", not lp.untranslated("cs"),
        lp.untranslated("cs")[:6])
    chk("cs declares a plural family English does not have",
        cs.plural_rule == "czech" and cs.plural_rule != en.plural_rule)
    chk("1 / 2 / 5 take three different Czech forms",
        len({cs.n("results.interviews", n) for n in (1, 2, 5)}) == 3,
        [cs.n("results.interviews", n) for n in (1, 2, 5)])
    chk("cs asks the model to write its output in Czech",
        cs.has("synthesis.output_language") and "Czech" in cs.t("synthesis.output_language"))

    print("\nlocale — what a pack may NOT reach")
    chk("workbook column names are not localised",
        all(not c.startswith("$") for c in rep.FINDING_COLS)
        and "verification_code" in rep.FINDING_COLS)
    chk("the quantifier CUTS are in code, not in any pack",
        syn.QUANTIFIER_CUTS == ((0.85, "nearly_all"), (0.60, "most"), (0.40, "about_half"),
                                (0.20, "several"), (0.08, "a_few")))
    # The cuts appear in en.json ONCE, in a comment saying they are not here to
    # be changed. What must never happen is a cut inside a MESSAGE, where a pack
    # would be deciding what counts as 'most'.
    leaked = [(loc, k) for loc in ("en", "cs")
              for k, v in lp.load(loc)._msg.items()
              if isinstance(v, str) and re.search(r"0\.\d\d", v)]
    chk("no message in any pack carries a threshold", not leaked, leaked)

    print("\nlocale — stage 4's model instruction")
    inst = syn.synthesis_instruction(PROBE_SITE)
    for span in synthesis_spans(vc.STUDY, PROBE_SITE):
        chk(f"restored verbatim: {span[:44]}...", span in inst)
    chk("the instruction names no site the corpus did not supply",
        PROBE_SITE not in syn.synthesis_instruction(), syn.synthesis_instruction()[:150])
    chk("no placeholder survives assembly", "$" not in inst)
    chk("an English report adds no output-language line",
        inst.endswith("otherwise an empty string.\n\nReturn ONLY JSON conforming to the schema."))



def all_studies() -> int:
    """Re-run this file, and the fixture suite, once per shipped study.

    Both suites assert some things that are true of whichever study happens to be
    loaded — the frozen English strings, the record shapes, the worked example.
    Run under one study they pass, and a knob that only the OTHER study turns is
    never exercised: the generalisation is asserted rather than tested. This is
    the only place that difference shows up, so it has to be one command.
    """
    import subprocess
    found = shipped_studies()
    missing = missing_studies(found)
    studies = study_configs()
    bad, failed_runs = [], []
    if missing:
        # Not "no studies to check". A study listed in SHIPPED_STUDIES and not
        # found has been moved or deleted, and every check that would have run
        # against it is now not running — which a glob reports as success.
        for name in missing:
            print(f"  FAIL  {name} — listed in SHIPPED_STUDIES, found under none of "
                  f"{', '.join(STUDY_ROOTS)}")
            bad.append(name)
    local = local_studies()
    if local:
        # Named, not silently skipped: "your own study is not being tested here"
        # is a different statement from "everything passed".
        print(f"  note  not a shipped study, so the shipped-only rules do not "
              f"apply: {', '.join(local)}")
        found = shipped_studies()
        where = sorted({found[n].parent.parent.relative_to(HERE).as_posix()
                        for n in local if n in found}) or ["studies"]
        print(f"        check one with: python3 normalize_guide.py --check "
              f"{'|'.join(where)}/<name>/study.json")
    if not studies:
        print("no studies to check")
        return 1 if bad else 0
    for cfg in studies:
        env = {**os.environ, "STUDY_CONFIG": str(cfg)}
        for suite in ("selfcheck.py", "fixtures_test.py"):
            r = subprocess.run([sys.executable, str(HERE / suite)],
                               env=env, capture_output=True, text=True)
            tag = f"{cfg.parent.name} / {suite}"
            if r.returncode:
                failed_runs.append(tag)
                print(f"  FAIL  {tag}")
                named = [l.strip() for l in (r.stdout + r.stderr).splitlines()
                         if l.strip().startswith(("FAIL", "-"))]
                for line in named:
                    print(f"          {line}")
                if not named:
                    # A suite that CRASHED prints no FAIL lines, and filtering
                    # for them threw the traceback away — leaving a bare
                    # "FAIL <study> / <suite>" with nothing to act on and no
                    # way to reproduce it without re-running by hand.
                    tail = (r.stdout + r.stderr).strip().splitlines()[-12:]
                    print(f"          (no FAIL lines — the suite did not finish; "
                          f"exit {r.returncode}, last output:)")
                    for line in tail:
                        print(f"          | {line}")
                    print(f"          reproduce: STUDY_CONFIG={cfg} "
                          f"{Path(sys.executable).name} {suite}")
            else:
                print(f"  PASS  {tag}")
    print(f"\n{len(studies) * 2 - len(failed_runs)} of {len(studies) * 2} suite runs pass")
    return 1 if (bad or failed_runs) else 0


def main():
    if "--all-studies" in sys.argv:
        sys.exit(all_studies())
    if "--update-prompt-shas" in sys.argv:
        print("rewriting prompt_shas.json from the current assembly")
        sys.exit(update_prompt_shas())
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-studies", action="store_true",
                    help="re-run this file and fixtures_test.py once per shipped study")
    ap.add_argument("--update-prompt-shas", action="store_true",
                    help="rewrite prompt_shas.json from the current assembly — "
                         "only when the prompt change is intended")
    ap.add_argument("--prompt", type=Path, action="append",
                    help="prompt file to check against the loaded study (repeatable)")
    args = ap.parse_args()

    chk = Check()

    print("record shape — FIELDS vs the workbook")
    # State the workbook layout as a RULE over the schema rather than a second
    # copy of the list: the finding fields, minus the two the workbook drops,
    # with each derived column inserted at a named anchor. Any drift on either
    # side then fails, including a pure reorder — which a set comparison misses
    # and which would break both report's .index() styling and the
    # "differs only by added columns" gate.
    expected = [f for f in vc.FIELDS["finding"] if f not in DROPPED_COLS]
    for col, after in rep.DERIVED_AFTER:
        expected.insert(expected.index(after) + 1, col)
    chk("FINDING_COLS is exactly the schema's finding fields plus the derived columns",
        rep.FINDING_COLS == expected,
        f"workbook: {rep.FINDING_COLS}\nexpected: {expected}")
    chk("FINDING_COLS has no duplicates",
        len(rep.FINDING_COLS) == len(set(rep.FINDING_COLS)))

    print("\nProfiles sheet — the positional slice")
    chk("FIELDS['profile'] still begins schema, record_type",
        vc.FIELDS["profile"][:2] == ["schema", "record_type"],
        f"begins: {vc.FIELDS['profile'][:2]}  —  the [2:] slice in report "
        f"would silently drop the wrong columns")

    print("\nstage 3 -> stage 4 contract")
    import inspect, re as _re
    src = inspect.getsource(syn.load_findings)
    need = _re.findall(r'"([a-z_]+)"', src.split("need = [", 1)[1].split("]", 1)[0])
    chk("every column stage 4 requires is written by stage 3",
        set(need) <= set(rep.FINDING_COLS),
        f"absent from the workbook: {sorted(set(need) - set(rep.FINDING_COLS))}")
    chk("stage 3 writes a MACHINE verification column, not only display text",
        "verification_code" in rep.FINDING_COLS)
    chk("stage 4 reads the machine column",
        "verification_code" in src)
    chk("the machine column carries raw status tokens, not prose",
        set(rep.VERIF_TEXT) == statuses_ref())

    statuses = statuses_ref()
    chk("VERIF_TEXT covers every Verification.status",
        set(rep.VERIF_TEXT) == statuses,
        f"VERIF_TEXT: {sorted(rep.VERIF_TEXT)}\nstatuses:   {sorted(statuses)}")

    print("\nstudy config")
    chk("core is driven by a study config",
        vc.STUDY is not None and vc.STUDY.source is not None, "no STUDY loaded")
    chk("the config reproduces the coding frame it declares",
        vc.SUBQ == list(vc.GUIDE.codes) and set(vc.SUBQ_LABEL) == set(vc.SUBQ))
    chk("every code's parent is an explicit lookup, not its first character",
        all(vc.GUIDE.section_of(c) in vc.UNIT_TITLE for c in vc.SUBQ),
        [c for c in vc.SUBQ if vc.GUIDE.section_of(c) not in vc.UNIT_TITLE])
    chk("codes_in() partitions the codes exactly once",
        sorted(c for s in vc.GUIDE.sections for c in vc.GUIDE.codes_in(s)) == sorted(vc.SUBQ))
    chk("method vocabularies are the frozen ones",
        all(vc.VOCAB[k] == v for k, v in st.METHOD_VOCAB.items()),
        [k for k, v in st.METHOD_VOCAB.items() if vc.VOCAB.get(k) != v])
    chk("every method flag survives in this study",
        st.METHOD_FLAGS <= vc.LIST_VOCAB["flags"],
        sorted(st.METHOD_FLAGS - vc.LIST_VOCAB["flags"]))
    chk("cov_for agrees with the config's own stated rule",
        [vc.cov_for(n) for n in (0, 1, 2, 3, 9)] ==
        [vc.STUDY.cov_for(n) for n in (0, 1, 2, 3, 9)])

    print("\nprompt assembly")
    asm = prompt_mod.assemble(vc.STUDY)
    chk("no placeholder survives substitution",
        "$" not in asm, [l for l in asm.split(chr(10)) if "$" in l][:3])
    blocks = prompt_schema_blocks(asm)
    for rt, fields in blocks.items():
        chk(f"assembled prompt states FIELDS[{rt!r}] correctly", fields == vc.FIELDS[rt])
    missing = [c for c in vc.SUBQ if c not in asm]
    chk("every code of THIS study reaches the assembled prompt", not missing, missing)
    chk("assembly is deterministic", prompt_mod.assemble(vc.STUDY) == asm)
    ov = prompt_mod.assemble(vc.STUDY, {"interview_id": "X_9", "country": "PL"})
    chk("overrides are rendered, not regex-substituted",
        "interview_id: X_9" in ov and "country: PL" in ov)

    print("\nprovider layer")
    G = pv.GeminiNative("m")
    c = [{"role": "user", "parts": [{"text": "T"}]}]
    import json as _j
    chk("stage 1 request body is byte-identical to the Gemini provider's body",
        _j.dumps(r1.build_body(c, 65536, 40960)) == _j.dumps(G.build_body(
            pv.GenRequest([pv.Msg("user", "T")], max_output_tokens=65536,
                          reasoning=pv.Reasoning(budget=40960)))))
    chk("stage 4 request body keeps systemInstruction and omits maxOutputTokens",
        _j.dumps(G.build_body(pv.GenRequest([pv.Msg("user", "U")], system="S",
                                            json_schema=syn.RESPONSE_SCHEMA))) ==
        _j.dumps({"systemInstruction": {"parts": [{"text": "S"}]},
                  "contents": [{"role": "user", "parts": [{"text": "U"}]}],
                  "generationConfig": {"temperature": 0, "topP": 1,
                                       "responseMimeType": "application/json",
                                       "responseSchema": syn.RESPONSE_SCHEMA}}))
    chk("an unreported token count stays None rather than becoming zero",
        pv.Usage().billable_output is None)
    chk("cost is refused when the provider reported nothing",
        "cannot be computed" in pv.cost_line("openai", "local", pv.Usage()))
    chk("cost is refused for a model with no price on file",
        "cost unknown" in pv.cost_line("openai", "mystery", pv.Usage(prompt=1, output=1)))
    chk("the real measured run still prices correctly",
        "$0.43" in pv.cost_line("gemini", "gemini-3.1-pro-preview",
                                pv.Usage(prompt=16289, output=9000, reasoning=23798)))
    chk("the two providers do NOT claim the same determinism basis",
        G.capabilities().determinism_basis != pv.OpenAICompatible("m").capabilities().determinism_basis)
    chk("only Gemini claims a reasoning budget",
        G.capabilities().supports_reasoning_budget
        and not pv.OpenAICompatible("m").capabilities().supports_reasoning_budget)
    chk("a keyless local endpoint sends no Authorization header",
        "Authorization" not in pv.GeminiNative("m", "")._headers())
    chk("bearer auth is available for a secured deployment",
        "Authorization" in pv.GeminiNative("m", "k", auth_mode="bearer")._headers())

    # Continuation on truncation is pipeline logic and must key off the NORMALISED
    # finish reason. Testing a provider's own token instead works on Gemini and
    # silently ends an OpenAI-compatible interview half-coded, with a written file
    # and nothing in the log to say so. Guarded at the source level because the
    # regression is one string literal and produces no error.
    stage1 = (HERE / "code_interviews.py").read_text(encoding="utf-8")
    branches = re.findall(r"(?:[=!]=|\bin\b)\s*\(?[\"'](?:MAX_TOKENS|STOP|OK)[\"']",
                          stage1)
    chk("stage 1 does not branch on a provider's own finish token", not branches,
        branches)

    # Every stage that calls a model must go through pv.build, so that "--profile
    # openrouter-gpt-6-astra" means the same thing everywhere. A stage that
    # constructs GeminiNative by hand would leave a researcher holding one
    # vendor's key able to code a whole corpus but not to write it up. That
    # is invisible until someone without a Gemini key tries it, so it is guarded
    # at the source level.
    for f in ("code_interviews.py", "synthesize.py", "normalize_guide.py"):
        src = (HERE / f).read_text(encoding="utf-8")
        direct = re.findall(r"pv\.(?:GeminiNative|OpenAICompatible)\s*\(", src)
        chk(f"[{f}] constructs its provider through pv.build, not by naming a class",
            not direct, direct)

    # The run manifest is a contract between stage 1 and stage 2.5, and nothing
    # enforced it. Stage 2.5 reads a key by name; if stage 1 renames or drops it,
    # the comparison reports "(not recorded)" for a run whose manifest is sitting
    # right there, and the reader takes that as a fact about the run.
    stage1 = (HERE / "code_interviews.py").read_text(encoding="utf-8")
    cmp_src = (HERE / "compare.py").read_text(encoding="utf-8")
    def _slice(src, start, end, what):
        """A source span between two markers, or "" and a FAIL naming the marker.

        index() raises ValueError on a marker that an innocent edit moved, and
        nothing here catches it — one stale marker would abort selfcheck with a
        traceback and take the 39 checks below it down unseen.
        """
        for m in (start, end):
            if src.count(m) != 1:
                chk(f"selfcheck can still find {what}", False,
                    f"marker {m!r} appears {src.count(m)} times, expected once")
                return ""
        return src[src.index(start):src.index(end)]

    # The three places a manifest key can be born: the run-constant block, the
    # fields that change mid-run, and the ones derived from the rows.
    builders = "".join(
        _slice(stage1, m, e, what)
        for m, e, what in (
            ("def run_state(", "def _write_json_atomic(", "the mid-run fields"),
            ("def manifest_doc(", "def main():", "the manifest builder"),
            ("manifest_base = {", "    total_in = total_out = None",
             "the run-constant block")))
    written = set(re.findall(r'"([a-z_0-9]+)":', builders))
    read = set(re.findall(r'manifest\.get\("([a-z_0-9]+)"\)', cmp_src))
    chk("every manifest key stage 2.5 reads is one stage 1 writes",
        read <= written, sorted(read - written))

    # There are two write sites — after each interview, and once at the end — and both
    # must build the document the same way, or a folder's provenance depends on
    # whether its last run finished.
    writes = re.findall(r"_write_json_atomic\(manifest_path,\s*(\w+)", stage1)
    chk("every manifest write builds its document through manifest_doc",
        writes and all(w in ("doc", "manifest_doc") for w in writes), writes)
    # NOT "    for path in files:" — that appears twice, and index() returns the
    # first, which is a thousand lines above the interview loop. The slice then
    # spanned the module-level helpers and this check could never fail.
    loop = _slice(stage1, "    coded: list = []", "        time.sleep(args.sleep)",
                  "the interview loop")
    chk("the manifest is written inside the interview loop, not only after it",
        "_write_json_atomic" in loop,
        "an interrupted run would leave codings with no provenance row")

    print("\nevery shipped study assembles a prompt that describes ITSELF")
    # The check whose absence let one study's prompt text reach a different study.
    # Everything the prompt states about the frame must be derived from that
    # study, because stage 1 sends no schema: a stale sentence here is not caught
    # until the validator rejects every record, one API bill later.
    FIELD_WORDS = {"level_referred", "time_frames", "groups", "actors", "figures",
                   "programmes_laws", "quote", "subq", "unspecified", "current",
                   "future", "finding", "quote_en", "time_frame"}
    pinned = load_prompt_shas()
    for cfg in study_configs():
        study = st.load_study(cfg)
        sid = study.id
        asm = prompt_mod.assemble(study)

        # The prompt IS the specification — stage 1 sends no schema — so an
        # unintended change to prompt.py or prompt_tmpl/ makes two runs
        # incomparable while both still succeed. Every shipped study is pinned.
        chk(f"[{sid}] the assembled prompt matches its pin in prompt_shas.json",
            pinned.get(sid) == hashlib.sha256(asm.encode("utf-8")).hexdigest(),
            f"pinned  {pinned.get(sid)}\n"
            f"current {hashlib.sha256(asm.encode('utf-8')).hexdigest()}\n"
            f"If the change was intended: python3 selfcheck.py --update-prompt-shas")
        chk(f"[{sid}] no placeholder survives assembly", "$" not in asm,
            [l for l in asm.splitlines() if "$" in l][:3])

        # The `unit` rule must name exactly this study's sections. Getting this
        # wrong makes validate reject every finding record it ever sees.
        unit_line = next((l for l in asm.splitlines() if l.startswith("- `unit`")), "")
        named = re.findall(r'`"([^"]+)"`', unit_line)
        chk(f"[{sid}] the prompt's `unit` rule lists exactly this guide's sections",
            named == list(study.guide.sections), f"{named} vs {list(study.guide.sections)}")

        chk(f"[{sid}] the prompt states this study's own code count",
            f"all {len(study.guide)} sub-question codes" in asm
            and f"one of the {len(study.guide)} codes" in asm)
        chk(f"[{sid}] the prompt states this study's own section count",
            f"the {lp.load('en').word(len(study.guide.sections))} thematic " in asm)

        # A tie-break that names a value this study forbids instructs the model to
        # produce something the validator rejects.
        for field in ("level_referred", "time_frames", "groups"):
            allowed = set(study.vocab.get(field) or study.list_vocab.get(field) or ())
            line = next((l for l in asm.splitlines()
                         if l.startswith(f"- `{field}`")), "")
            tokens = {t for t in re.findall(r"`([a-z][a-z0-9_]{2,})`", line)}
            bad = sorted(t for t in tokens - allowed - FIELD_WORDS)
            chk(f"[{sid}] the `{field}` tie-break names only values this study permits",
                not bad, f"not in vocabulary: {bad}")

        # The worked example teaches by demonstration. A forbidden value in it is
        # worth more to the model than any rule that contradicts it.
        for line in (study.example_block or "").splitlines():
            if not line.strip():
                continue
            rec = _j.loads(line)
            rt = rec.get("record_type")
            chk(f"[{sid}] example {rt} record has exactly its schema's fields, in order",
                list(rec) == vc.FIELDS.get(rt), f"{list(rec)}")
            for field, val in rec.items():
                allowed = study.vocab.get(field) or study.list_vocab.get(field)
                if not allowed:
                    continue
                vals = val if isinstance(val, list) else [val]
                bad = [v for v in vals if v not in allowed]
                chk(f"[{sid}] example record's {field} is in this study's vocabulary",
                    not bad, f"{bad} not in {sorted(allowed)}")
            # The same rule stage 2 enforces (validate.check). An example
            # note with subq 'unspecified' while the prompt says 'general' was
            # followed by the model in 4 of 18 interviews, each one a stage-2 error.
            if "subq" in rec:
                ok = (rec["subq"] in study.guide.codes
                      or (rt == "note" and rec["subq"] == "general"))
                chk(f"[{sid}] example {rt} record's subq is a code of this study"
                    + (" or 'general'" if rt == "note" else ""),
                    ok, f"subq={rec['subq']!r}")
            if rt == "finding":
                chk(f"[{sid}] example finding's unit is the section of its subq",
                    rec["unit"] == study.guide.section_of(rec["subq"]),
                    f"unit {rec['unit']!r} vs section_of({rec['subq']!r})="
                    f"{study.guide.section_of(rec['subq'])!r}")

    print("\nrun profiles")
    profiles = sorted(r1.PROFILE_DIR.glob("*.json"))
    chk("run profiles are present", bool(profiles), str(r1.PROFILE_DIR))
    # Every profile must be reachable by the name its own availability listing
    # prints. Model names carry version dots, and Path.suffix reads a version
    # number as a file extension.
    import argparse as _ap
    for path in profiles:
        a = _ap.Namespace(profile=Path(path.stem), provider=None, model=None,
                          base_url=None, structured=None, max_tokens=None,
                          thinking_budget=None, max_continuations=None, sleep=None,
                          seed=None, top_p=None, no_top_p=False,
                          temperature=None, no_temperature=False)
        needs_env = ""
        try:
            r1.resolve_profile(a)
            ok = True
        except SystemExit as e:
            # A config whose base_url names environment variables is reachable
            # and well-formed; what is missing is the environment, and CI has no
            # GCP project. Distinguish that from a config that cannot be found
            # or cannot be parsed — the thing this check is actually for.
            msg = str(e)
            ok = "environment variable(s) that are not set" in msg
            needs_env = msg.splitlines()[0] if ok else ""
        chk(f"[{path.stem}] is reachable as --profile {path.stem}", ok)
        if needs_env:
            print(f"        (needs environment: {needs_env.split(': ', 2)[-1]})")
    for path in profiles:
        raw = _j.loads(path.read_text(encoding="utf-8"))
        spec = {k: v for k, v in raw.items() if not k.startswith("_")}
        kind = spec.get("provider", "gemini")
        chk(f"[{path.stem}] names a provider this build can construct",
            kind == "gemini" or kind in pv.OPENAI_KINDS, kind)
        # A run profile is meant to be committed and cited. A key in one is a key
        # in the repository, so the profile names the VARIABLE and never the value.
        leaked = [k for k in spec if k in ("api_key", "key", "token", "authorization")]
        chk(f"[{path.stem}] carries the name of a key variable, never a key", not leaked,
            leaked)
        # One list, in providers.PROFILE_KEYS, documented in model_configs/README.md.
        unknown = sorted(set(spec) - set(pv.PROFILE_KEYS))
        chk(f"[{path.stem}] every key is one resolve_spec or the provider reads",
            not unknown, f"{unknown} — add it to providers.PROFILE_KEYS and "
                         f"document it in model_configs/README.md, or remove it")

    # Requirement: the key schema is documented, not only asserted. A key that
    # exists in code and nowhere in prose is a key no researcher can use, and
    # the assertion above checks the keys, and only the README explains them.
    doc = HERE / "model_configs" / "README.md"
    chk("the model configs carry a README", doc.exists(), str(doc))
    if doc.exists():
        text = doc.read_text(encoding="utf-8")
        undocumented = [k for k in pv.PROFILE_KEYS if f"`{k}`" not in text]
        chk("every key a model config may carry is documented in model_configs/README.md",
            not undocumented, f"undocumented: {undocumented}")
        chk("... including what a null sampling value means",
            "null" in text and "three" in text.lower())
        chk("... and how to verify a new config without spending anything",
            "--check-profiles" in text)

    # A Vertex endpoint embeds a GCP project id. The shipped config names the
    # variables instead, which is the only reason it can be committed at all —
    # so assert the placeholders survive in the FILE and resolve at load time.
    for path in profiles:
        raw = _j.loads(path.read_text(encoding="utf-8"))
        if "$" not in str(raw.get("base_url", "")):
            continue
        names = sorted(set(re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)",
                                      raw["base_url"])))
        saved = {n: os.environ.pop(n, None) for n in names}
        try:
            try:
                pv.load_profile(path)
                refused = False
            except pv.ProviderError as e:
                refused = all(n in str(e) for n in names)
            chk(f"[{path.stem}] refuses to load with its variables unset, naming them",
                refused, f"expected a ProviderError naming {names}")
            for n in names:
                os.environ[n] = f"probe-{n.lower()}"
            spec, _ = pv.load_profile(path)
            chk(f"[{path.stem}] expands every variable in base_url",
                "$" not in spec["base_url"]
                and all(f"probe-{n.lower()}" in spec["base_url"] for n in names),
                spec["base_url"])
            chk(f"[{path.stem}] composes the endpoint the provider will call",
                pv.build({**spec, "api_key": ""}).base_url == spec["base_url"].rstrip("/"))
        finally:
            for n, v in saved.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v

    # The wrapper states the transcript extensions itself, because it must be
    # runnable before a study exists and importing core loads one. Two
    # statements of one fact drift; this is the check that they have not.
    az = (HERE / "analyze.py").read_text(encoding="utf-8")
    m = re.search(r"^TRANSCRIPT_EXTS = \(([^)]*)\)", az, re.M)
    chk("the wrapper's transcript extensions match core's",
        m is not None and tuple(re.findall(r'"([^"]+)"', m.group(1))) == vc.TRANSCRIPT_EXTS,
        f"analyze.py: {m.group(1) if m else 'not found'}\n"
        f"core: {vc.TRANSCRIPT_EXTS}")
    for verb in ("check", "questions", "approve", "prepare", "speakers",
                 "estimate", "run", "status"):
        chk(f"the wrapper has a '{verb}' command", f'sub.add_parser("{verb}"' in az)
    chk("the wrapper runs stages as subprocesses, never as imports",
        "import code_interviews" not in az and "import prepare" not in az
        and "subprocess.run" in az,
        "importing a stage would bind study-derived constants at import time, "
        "which is the reason the subcommands exist at all")

    print("\nresearch/study_settings.json — the form a researcher fills in")
    import settings as _settings
    ex = HERE / "research" / "study_settings.example.json"
    chk("the template a first run copies in exists", ex.exists(), str(ex))
    if ex.exists():
        raw = _j.loads(ex.read_text(encoding="utf-8"))
        keys = {k for k in raw if not k.startswith("_")}
        unknown = sorted(keys - set(_settings.KNOWN))
        chk("every key in the template is one the loader reads",
            not unknown, f"{unknown} — the template would be refused by its own loader")
        undocumented = [k for k in _settings.KNOWN if f"_{k}" not in raw]
        chk("every setting the loader knows is explained in the template",
            not undocumented,
            f"no '_{undocumented[0] if undocumented else ''}' comment: {undocumented}")
        missing = [k for k in _settings.REQUIRED if k not in raw]
        chk("the template carries every REQUIRED setting, ready to be edited",
            not missing, missing)
        # A template that its own loader accepts is a template someone can run
        # a whole study against without filling anything in.
        try:
            _settings.load(ex)
            refused = False
        except _settings.SettingsError:
            refused = True
        chk("the unedited template is REFUSED, so it cannot be coded against",
            refused, "settings.load() accepted the placeholder values")
        doc = (HERE / "research" / "README.md")
        chk("research/README.md explains what an empty list means",
            doc.exists() and "[]" in doc.read_text(encoding="utf-8"))

    print("\ndocumentation — every command in it is a command that exists")
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    for doc in ("METHODS.md", "STAGES.md", "model_configs/README.md",
                "research/README.md", "verification/README.md"):
        chk(f"{doc} exists and the README points at it",
            (HERE / doc).exists() and doc in readme, doc)
    # Every `analyze.py <verb>` the README tells a reader to type must be a verb
    # the wrapper actually has. A quickstart that names a command that does not
    # exist is worse than no quickstart.
    named = sorted(set(re.findall(r"analyze\.py\s+([a-z-]+)", readme)))
    have = sorted(set(re.findall(r'sub\.add_parser\("([a-z-]+)"', az)))
    chk("every analyze.py command the README names exists",
        set(named) <= set(have), f"named but absent: {sorted(set(named) - set(have))}")
    chk("... and every command the wrapper has is documented",
        set(have) <= set(named), f"undocumented: {sorted(set(have) - set(named))}")
    chk("the wrapper test drives the README's own quickstart",
        (HERE / "wrapper_test.py").exists()
        and "wrapper_test.py" in readme)

    print("\nguide shape")
    chk("every sub-question code has a label",
        set(vc.SUBQ) == set(vc.SUBQ_LABEL),
        f"unlabelled: {sorted(set(vc.SUBQ) - set(vc.SUBQ_LABEL))}")
    # section_of, NOT c[0]. The first character IS the section only when section
    # ids are one character long — which is true of the three shipped studies and
    # of neither a questions_only guide (whose synthetic section is "_") nor any
    # guide with two-character section ids. Deriving it here is the same defect
    # the project removed from three other modules, and it fails in the direction
    # that reports a perfectly valid config as broken.
    orphans = [c for c in vc.SUBQ if vc.GUIDE.section_of(c) not in vc.UNIT_TITLE]
    chk("every sub-question belongs to a declared section", not orphans,
        f"orphans: {orphans}")
    chk("no unit id is a prefix of another (startswith grouping would double-count)",
        not [(a, b) for a in vc.UNIT_TITLE for b in vc.UNIT_TITLE if a != b and b.startswith(a)],
        f"colliding: {[(a, b) for a in vc.UNIT_TITLE for b in vc.UNIT_TITLE if a != b and b.startswith(a)]}")
    chk("sub-question codes are unique", len(vc.SUBQ) == len(set(vc.SUBQ)))
    chk("'general' is not a sub-question code (validate reserves it for notes)",
        "general" not in vc.SUBQ)

    print("\ncoverage rule")
    chk("cov_for implements 0 -> none, 1-2 -> partial, 3+ -> full",
        [vc.cov_for(n) for n in (0, 1, 2, 3, 9)] ==
        ["none", "partial", "partial", "full", "full"],
        [vc.cov_for(n) for n in (0, 1, 2, 3, 9)])

    print("\nverbatim machinery — the invariant the whole method rests on")
    probe = ("Změnilo se toho hodně… a pak... konec ĚŠČŘŽ ﬁ ß ½ „x“ – — "
             "ąćęłńóśźż áéíóöőúüű ĺľŕô  multiple   spaces")
    n, im = vc.norm_map(probe)
    chk("norm_map keeps one index per normalised character",
        len(n) == len(im), f"{len(n)} chars vs {len(im)} indices")
    chk("index map is strictly increasing and in range",
        all(im[i] < im[i + 1] for i in range(len(im) - 1)) and all(0 <= i < len(probe) for i in im))
    chk("recover_verbatim returns a real substring of the source",
        (lambda g: g is not None and g in probe)(
            vc.recover_verbatim("zmenilo se toho hodne. a pak. konec", probe, n, im)))
    # A mark is a substring of nearly every turn. A quote that is ONLY marks must
    # never be located, or a finding quoting '…' is admitted as evidence.
    marks = vc.parse_turns("[001] Interviewer: And then?\n"
                           "[002] R_01: Well\u2026 we waited - a year, maybe. Then it ended.\n")
    wordless = ["", " ", ".", ",", "\u2026", "...", " \u2026 ", "-", "\u2013", "?", "\u201e\u201c"]
    chk("a quotation with no letter or digit is never located, whatever turn has the mark",
        all(vc.locate_quote(q, marks) is None for q in wordless),
        [q for q in wordless if vc.locate_quote(q, marks) is not None])
    chk("... and never verified",
        all(v.status == "not_found" and not v.ok and not v.folding_hint
            for v in vc.verify_in_order([{"finding_id": str(i), "quote": q}
                                         for i, q in enumerate(wordless)], marks)))
    chk("... while one letter or digit is enough to be looked for, in any script",
        vc.locate_quote("a year", marks) is not None and vc.has_words("1")
        and vc.has_words("\u305d\u3046") and vc.has_words("\u0434\u0430")
        and not vc.has_words(None))

    print("\nlanguage and script")
    chk("the fold gate can only tighten: an unlisted script keeps its marks",
        vc.norm_map("\u0439\u0451")[0] == "\u0439\u0451" or "CYRILLIC" in vc.FOLD_SCRIPTS,
        f"fold_scripts = {sorted(vc.FOLD_SCRIPTS)}")
    chk("Latin folding is on by default",
        vc.norm_map("\u0179R\u00d3D\u0141O")[0] == "zrodlo")
    chk("a fold override that is not one character to one is refused at load",
        _refuses_fold({"\u00df": "ss"}))
    chk("every fold in the tables emits at most one character",
        all(len(vc._fold(c)) <= 1 for c in
            vc._QUOTES + vc._DASHES + vc._DOTS + "".join(vc._NO_DECOMPOSITION)))
    chk("the ellipsis spellings all normalise to the same string",
        len({vc.norm_map(x)[0] for x in ("a\u2026b", "a...b", "a\u2025b", "a\u22efb")}) == 1)
    chk("the tokenizer is one of the declared strategies",
        vc.TOKENIZER in st.TOKENIZERS)
    chk("the transcript decoder has no codec that cannot fail",
        "latin-1" not in vc.STUDY.text.legacy_encodings
        and "iso-8859-1" not in vc.STUDY.text.legacy_encodings,
        "latin-1 decodes ANY byte string, so it can only ever succeed — a silent "
        "mojibake fallback that makes 100% of quotations unverifiable")
    chk("the turn and inline patterns accept a fullwidth colon on both sides",
        vc.TURN_RE.match("[001] \u805e\u304d\u624b\uff1a\u306f\u3044") is not None
        and prep.INLINE_RE.match("\u805e\u304d\u624b\uff1a\u306f\u3044") is not None)
    chk("the speaker class excludes the fullwidth colon too",
        vc.TURN_RE.match("[001] \u805e\u304d\u624b\uff1a\u306f\u3044").group(2)
        == "\u805e\u304d\u624b")
    chk("folding state is restored after a scoped change",
        (lambda before: _scoped_fold() and vc.FOLD_SCRIPTS == before)(vc.FOLD_SCRIPTS))

    check_locales(chk)
    check_ignore_rules(chk)

    print("\nstage -1 — the guide normaliser")
    chk("every shipped config round-trips through --check",
        all(_check_quiet(cfg) == 0 for cfg in study_configs()),
        [cfg.parent.name for cfg in study_configs() if _check_quiet(cfg) != 0])
    chk("every study named in SHIPPED_STUDIES was found",
        not missing_studies(),
        f"missing: {missing_studies()} — looked under {', '.join(STUDY_ROOTS)}")
    chk("the draft marker the writer sets is the one the loader refuses",
        ng.DRAFT_STATUS.lower().startswith("draft"))

    # bootstrap_study sets $STUDY_CONFIG at import time so the tool that WRITES
    # the first config can import core, which loads a study at module
    # scope. One importer is a bootstrap; two is a module quietly changing the
    # study another module already chose — and --all-studies passes a different
    # one per run, which a second importer could clobber in silence.
    importers = sorted(f.name for f in HERE.glob("*.py")
                       if f.name != "bootstrap_study.py"
                       and re.search(r"^\s*import bootstrap_study\b|"
                                     r"^\s*from bootstrap_study\b",
                                     f.read_text(encoding="utf-8"), re.M))
    chk("bootstrap_study is imported by normalize_guide.py and by nothing else",
        importers == ["normalize_guide.py"],
        f"also imported by: {[i for i in importers if i != 'normalize_guide.py']}")
    chk("... and it comes before core there, or it is too late to matter",
        (lambda t: t.index("import bootstrap_study") < t.index("import core"))(
            (HERE / "normalize_guide.py").read_text(encoding="utf-8")))
    chk("the template study the bootstrap points at is the default study",
        "studies/_scaffold/study.json" in st.DEFAULT_STUDY.as_posix()
        and 'SCAFFOLD = _study.HERE / "studies" / "_scaffold" / "study.json"'
            in (HERE / "bootstrap_study.py").read_text(encoding="utf-8"),
        str(st.DEFAULT_STUDY))
    chk("... and it exists and is not itself a draft",
        st.DEFAULT_STUDY.exists()
        and not str(_j.loads(st.DEFAULT_STUDY.read_text(encoding="utf-8"))
                    .get("review_status", "")).lower().startswith("draft"),
        str(st.DEFAULT_STUDY))
    chk("... and the bootstrap only sets the variable when nothing valid is selected",
        "if current and _selected_is_usable(current):"
        in (HERE / "bootstrap_study.py").read_text(encoding="utf-8"),
        "an unconditional mutation would clobber the per-study value "
        "--all-studies passes, in silence")
    chk("... and every coding stage refuses to run under it",
        all(re.search(r"vc\.refuse_scaffold\(",
                      (HERE / f).read_text(encoding="utf-8"))
            for f in ("prepare.py", "code_interviews.py", "validate.py",
                      "compare.py", "report.py", "synthesize.py")),
        [f for f in ("prepare.py", "code_interviews.py", "validate.py",
                     "compare.py", "report.py", "synthesize.py")
         if "vc.refuse_scaffold(" not in (HERE / f).read_text(encoding="utf-8")])
    chk("the model schema offers nowhere to put an id",
        "id" not in json.dumps(ng.RESPONSE_SCHEMA["properties"]["sections"]))
    chk("the instruction forbids paraphrasing a question wording",
        "Do not paraphrase" in ng.INSTRUCTION)
    chk("and forbids the model assigning identifiers",
        "Do not assign any identifier" in ng.INSTRUCTION)
    chk("vocabulary proposals are named as proposals, not decisions",
        "not decisions" in ng.INSTRUCTION)


    # --prompt is given as the user typed it. Comparing a relative Path against
    # an absolute one never matched, so naming a prompt file checked NOTHING and
    # still printed "all checks pass".
    asked = {f.resolve() for f in (args.prompt or [])}
    checked = set()
    for f in args.prompt or []:
        if f.resolve() in checked:
            continue
        if not f.exists():
            chk(f"--prompt {f} exists", False, "no such file")
            continue
        print(f"\nprompt: {f.name}  (against the loaded study {vc.STUDY.id})")
        check_prompt(chk, f)
        checked.add(f.resolve())
    chk("every file named with --prompt was actually checked",
        not (asked - checked), f"never checked: {sorted(str(x) for x in asked - checked)}")

    print()
    if chk.failed:
        print(f"{len(chk.failed)} check(s) FAILED:")
        for name in chk.failed:
            print(f"  - {name}")
        sys.exit(1)
    print("all checks pass")


if __name__ == "__main__":
    main()
