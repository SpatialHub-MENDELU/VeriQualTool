#!/usr/bin/env python3
"""
bootstrap_study.py — let the tool that WRITES a study config run before one exists.

The cycle
---------
`normalize_guide.py` builds a study config. To do its job it needs
`core`, for `read_transcript` and `recover_verbatim` — the same
index-preserving recovery that checks quotations against a transcript is what
checks a question wording against the guide document it was read from.

`core` runs `STUDY = study.load_study()` at module scope. It has to:
twelve module-level names are derived from the study, and `selfcheck.py`,
`fixtures_test.py` and every stage read them as plain values.

So the tool that writes the first config cannot be imported until a valid config
already exists. That is the bootstrap, and without this module `research/questions.txt`
would have no path to a study.

The fix, and why it is this small
---------------------------------
Point `$STUDY_CONFIG` at the template study for the duration — a real, valid,
entirely invented config that loads, assembles a prompt and passes every check,
and that the coding stages refuse to run under. Importing this module first is
enough.

**The mutation is conditional, and that is the load-bearing part.**
`selfcheck.py` and `fixtures_test.py` both import `normalize_guide`, and
`selfcheck --all-studies` runs each suite with `$STUDY_CONFIG` set to a
particular study. An unconditional `os.environ[...] = scaffold` would clobber
that value at import time, so the suite that guards the config loader would
quietly be checking a different study than the one it reported. The variable is
therefore set only when it is unset, when it names a file that is not there, or
when it names a DRAFT — the three cases where nothing valid is selected anyway.

Imported by `normalize_guide.py` and by nothing else. `selfcheck.py` asserts
that, because a second importer would be a module quietly changing the study
another module already chose.
"""

import json
import os
import sys
from pathlib import Path

import study as _study      # defines names only; loads no config at import time

SCAFFOLD = _study.HERE / "studies" / "_scaffold" / "study.json"


def _selected_is_usable(value: str) -> bool:
    """True when $STUDY_CONFIG already names a config that will load."""
    p = Path(value)
    if not p.exists():
        return False
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    # A draft is refused by load_study, so it cannot serve as the bootstrap —
    # and re-running the normaliser over your own draft is an ordinary thing to
    # want to do.
    return not str(raw.get("review_status", "")).lower().startswith("draft")


def apply() -> None:
    current = os.environ.get(_study.ENV_VAR)
    if current and _selected_is_usable(current):
        return
    if not SCAFFOLD.exists():
        return                                  # let the real error surface
    if current:
        print(f"note: {_study.ENV_VAR}={current} is not a config that loads "
              f"(missing, unreadable, or still a draft). Reading the guide under "
              f"the template study instead; it affects nothing this stage writes.",
              file=sys.stderr)
    os.environ[_study.ENV_VAR] = str(SCAFFOLD)


apply()
