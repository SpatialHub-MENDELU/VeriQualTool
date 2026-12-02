#!/usr/bin/env python3
"""
ignore_rules.py — read .gitignore and answer "would this path be committable?"

Why this exists
---------------
The patterns in .gitignore are the only thing standing between confidential
interview material and a public repository, and a pattern can silently stop
matching: `studies/*/reference*.csv` and `data/*` both contain an internal slash,
which anchors a pattern to the repository root, so either stops matching the
moment the folders it names are moved deeper. The file such a pattern protects
can hold a human coder's verbatim interviewee quotations.

A bug of that shape is invisible by inspection and catastrophic once committed.
It needs a test. `git check-ignore` would be the obvious tool, but it needs a
git repository to answer against. This module evaluates the rules directly, so
the guarantee is testable anywhere, in CI, before or after the first commit,
without ever shelling out.

Scope and honesty about it
--------------------------
This implements the subset of gitignore syntax this project's file uses:

    blank lines and `#` comments        ignored
    `!pattern`                          negation
    trailing `/`                        matches directories only
    leading `/` or an internal `/`      anchored to the repository root
    no slash at all                     matches the basename at any depth
    `**/` leading, `/**` trailing       depth-free prefix / everything below
    `*` `?` `[...]`                     glob, `*` never crossing a `/`

It does NOT implement: backslash escapes, `[!...]` classes written with `!`
rather than `^`, or per-directory nested .gitignore files. `parse()` raises on
a pattern using a construct it does not understand, so an unsupported rule is a
loud failure rather than a silently permissive answer — the only safe direction
for a file like this one.

The directory rule is the subtle part, and it is implemented rather than
approximated: git does not descend into an excluded directory, so a negation
beneath one can never re-include anything. `is_ignored` therefore tests every
ancestor first and stops at the first excluded one. That is exactly why
.gitignore says `**/data/*` and not `data/`.
"""

import re
from pathlib import Path
from typing import List, NamedTuple, Optional

HERE = Path(__file__).resolve().parent

# Constructs that exist in gitignore but are not implemented here. Meeting one
# means the answer would be a guess, and a guess in the permissive direction is
# how transcript text reaches a public remote.
_UNSUPPORTED = re.compile(r"\\|\[!")

# Git gives `**` its cross-directory meaning ONLY as a whole path component —
# `**/x`, `x/**`, `a/**/b`. Written anywhere else, as in `reference**.csv`, git
# reads it as an ordinary `*`, which does NOT cross a slash. A translator that
# treated it as depth-free would quietly claim coverage git does not give, so a
# pattern like that is refused rather than guessed at.
_LOOSE_STARSTAR = re.compile(r"(?<!^)(?<!/)\*\*|\*\*(?!$)(?!/)")


class Rule(NamedTuple):
    pattern: str        # as written, for error messages
    negated: bool       # a leading '!'
    dir_only: bool      # a trailing '/'
    regex: "re.Pattern"


def _translate(pat: str) -> str:
    """Glob -> regex for one gitignore pattern body (slashes already resolved)."""
    out, i, n = [], 0, len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if pat[i:i + 3] == "**/":          # leading/interior '**/': any depth
                out.append(r"(?:[^/]+/)*")
                i += 3
                continue
            if pat[i:i + 2] == "**":           # trailing '**': everything below
                out.append(r".*")
                i += 2
                continue
            out.append(r"[^/]*")               # plain '*' never crosses a slash
            i += 1
        elif c == "?":
            out.append(r"[^/]")
            i += 1
        elif c == "[":
            j = pat.index("]", i)              # parse() rejected '[!', so '^' only
            out.append(pat[i:j + 1])
            i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def parse(text: str) -> List[Rule]:
    rules: List[Rule] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if _UNSUPPORTED.search(line):
            raise ValueError(
                f"ignore_rules.py does not implement this pattern: {line!r}. "
                "Extend the translator rather than leaving it unchecked — an "
                "unevaluated rule in this file is an unprotected transcript.")
        body_for_check = line.lstrip("!")
        if _LOOSE_STARSTAR.search(body_for_check):
            raise ValueError(
                f"{line!r}: '**' only means 'any depth' as a whole path component "
                f"('**/name', 'dir/**', 'a/**/b'). Git reads it as a plain '*' "
                f"here, which does not cross a '/', so this rule protects less "
                f"than it looks like it does. Write '**/{body_for_check.replace('**', '*')}' "
                f"if depth-free matching was meant.")
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        dir_only = line.endswith("/")
        if dir_only:
            line = line[:-1]
        anchored = "/" in line
        if line.startswith("/"):
            line = line[1:]
        body = _translate(line)
        # A pattern with no slash matches the basename at any depth; one with a
        # slash is relative to the repository root. That single asymmetry is the
        # trap this module exists to catch, so it is spelled out here.
        rx = re.compile(rf"^{body}$" if anchored else rf"^(?:.*/)?{body}$")
        rules.append(Rule(raw.strip(), negated, dir_only, rx))
    return rules


def _decide(rules: List[Rule], relpath: str, is_dir: bool) -> Optional[bool]:
    """True ignored, False explicitly re-included, None no rule had an opinion."""
    verdict = None
    for r in rules:
        if r.dir_only and not is_dir:
            continue
        if r.regex.match(relpath):
            verdict = not r.negated       # last matching rule wins
    return verdict


def is_ignored(rules: List[Rule], relpath: str, is_dir: bool = False) -> bool:
    relpath = relpath.strip("/")
    parts = relpath.split("/")
    for i in range(1, len(parts)):
        if _decide(rules, "/".join(parts[:i]), True) is True:
            return True                   # git never descends; negations below are dead
    return _decide(rules, relpath, is_dir) is True


def load(path: Path = None) -> List[Rule]:
    return parse((path or (HERE / ".gitignore")).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# What must never be committable, stated as patterns over the path itself.
#
# This is the standing invariant, kept beside the matcher rather than inside a
# test, because `analyze.py check` reports it to the researcher too: any file
# whose NAME says it holds interview material must come back ignored, wherever
# in the tree it sits and however the folders are rearranged later.
# ---------------------------------------------------------------------------
DATA_BEARING = [
    ("reference*.csv",   "a human coder's verbatim quotations"),
    ("compare_*.csv",    "model and human spans side by side"),
    ("compare_*.json",   "model and human spans side by side"),
    ("ualpha*.csv",      "unattested-quotation spans"),
    ("all_*.csv",        "a flat export of coded findings"),
    ("register*.csv",    "the interview register"),
    ("*.jsonl",          "coded output"),
    ("*.xlsx",           "a results workbook"),
    ("*.docx",           "a transcript or a results document"),
    # QDA projects hold the documents they code. The folder-shaped ones — a
    # QualCoder .qda, an ATLAS.ti .atlasti bundle — are in DATA_BEARING_DIRS.
    ("*.qdpx",           "a REFI-QDA project, documents inside"),
    ("*.atlproj*",       "an ATLAS.ti project, documents inside"),
    ("*.hpr[0-9]",       "an ATLAS.ti project, documents inside"),
    ("*.nvp",            "an NVivo project, documents inside"),
    ("*.nvpx",           "an NVivo project, documents inside"),
    ("*.mx[0-9][0-9]",   "a MAXQDA project, documents inside"),
    ("*.mex",            "a MAXQDA project, documents inside"),
    # Not interview material, but no safer to publish: a key in a public
    # repository is spent by strangers within minutes.
    ("api_keys.env",     "your API keys"),
    (".env",             "API keys"),
]

# Files named here would be exempt from the data-bearing check. None is: every
# .docx is treated as interview material. The fixture corpus, which is invented
# end to end, is exempted by its folder instead.
DATA_BEARING_EXCEPTIONS: tuple = ()

# Matching on FILENAME alone is not enough, and the gap is the project's own
# transcript format: a .txt carries no extension this list could key on, and
# `*.txt` cannot be added because requirements.txt and data/MANIFEST.txt are
# ordinary repository files. So the second rule is by FOLDER — everything below
# a directory whose name says it holds corpus material must be ignored, whatever
# the file is called. This is what catches a transcript re-included through a
# hole in the pattern ordering.
# (folder glob, what it holds, the basenames .gitignore deliberately re-includes)
DATA_BEARING_DIRS = [
    ("transcripts",          "a transcript folder", ()),
    ("transcripts_clean",    "a transcript folder", ()),
    ("transcripts_verbatim", "a transcript folder", ()),
    ("raw*",                 "raw transcripts", ()),
    ("prepared*",            "prepared transcripts", ()),
    ("coded*",               "coded output", ()),
    ("reports*",             "per-interview reports", ()),
    ("results*",             "a Results document folder", ()),
    ("analysis",             "the wrapper's output tree", ()),
    ("archive",              "retired runs", ()),
    ("*.qda",                "a QualCoder project, documents inside", ()),
    ("*.atlasti",            "an ATLAS.ti project bundle, documents inside", ()),
    ("Complementary_Material", "the software-architecture benchmark's deposit", ()),
    ("Analysis_GTM",         "the Bologna benchmark's deposit", ()),
    # The deposit and the researcher's own study: everything below them is
    # corpus or unpublished research design, EXCEPT the handful of files
    # .gitignore re-includes by name. Those exceptions are listed here too, so
    # this check and the ignore rules state the same policy rather than two
    # policies that agree today.
    ("data",                 "the published deposit",
     ("README.md", "MANIFEST.txt", "codebook.json", "datapackage.json", "CITATION.cff")),
    ("research",             "the researcher's own study",
     ("README.md", "study_settings.example.json")),
]


def scan(root: Path = None, rules: List[Rule] = None):
    """Yield (relpath, why) for every data-bearing file that is NOT ignored."""
    root = root or HERE
    rules = rules if rules is not None else load(root / ".gitignore")
    import fnmatch
    for p in sorted(root.rglob("*")):
        if p.is_dir() or ".git" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("fixtures/") or p.name in DATA_BEARING_EXCEPTIONS:
            continue
        why = None
        for pat, reason in DATA_BEARING:
            if fnmatch.fnmatch(p.name, pat):
                why = reason
                break
        if why is None:
            parts = p.relative_to(root).parts[:-1]
            for pat, reason, exempt in DATA_BEARING_DIRS:
                if any(fnmatch.fnmatch(d, pat) for d in parts):
                    # The exemption is for a DIRECT child of the matched folder,
                    # at any depth — which is exactly what `!**/data/README.md`
                    # says. Anchoring it to the project root instead would flag
                    # verification/data/README.md the moment the deposit moved,
                    # and that file is deliberately committable.
                    if exempt and p.name in exempt and fnmatch.fnmatch(parts[-1], pat):
                        break
                    why = f"a file under {reason}"
                    break
        if why is not None and not is_ignored(rules, rel):
            yield rel, why


if __name__ == "__main__":
    import sys
    bad = list(scan())
    for rel, why in bad:
        print(f"COMMITTABLE  {rel}\n             {why}")
    if bad:
        print(f"\n{len(bad)} data-bearing file(s) are not ignored.")
        sys.exit(1)
    print("no data-bearing file in this tree is committable")
