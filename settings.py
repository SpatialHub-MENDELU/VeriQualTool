#!/usr/bin/env python3
"""
settings.py — research/study_settings.json, the short form a researcher fills in.

What this file is for
---------------------
A list of research questions is enough to build a coding frame. It is not enough
to build a STUDY. Four vocabularies — `country`, `transcript_lang`, `groups`,
`time_frames` — are closed, mandatory, and enforced on every record the model
emits. They are the buckets every count in the paper falls into. No amount of
reading the questions tells you what they should be, because they are research
design, not text processing.

Nor can they be defaulted. A generic one-value placeholder does not error
anywhere: it validates, it codes, it reports, and it produces a workbook whose
group and time-frame columns hold the same value in every row — present,
populated and meaningless, and indistinguishable from a measured column to
anyone reading the spreadsheet.

So they are asked for, once, in a file of about fifteen lines, before anything is
spent. That file is this module's subject.

Three decisions worth stating, because each could reasonably go the other way
-----------------------------------------------------------------------------
**The keys are `study.json`'s own key names, not friendlier ones.** A second
vocabulary of names is exactly the drift `study.py` exists to prevent, and it
would mean the word in the error message, in the manifest, in the workbook column
header and in the README stopped being the same word. The plain language lives in
`_`-prefixed sibling keys instead — a convention the config loader already strips.

**`id_pattern` is declared here rather than inferred from the transcripts.**
Stage 0 treats a code-shaped match as evidence of who the respondent is only when
the study DECLARED the shape, because an all-caps interviewer label such as
`MODERADOR` matches a generic pattern exactly as well as `CZ01` does. Inferring
the pattern from the files would be deriving the safeguard from the thing it is
meant to police. The researcher knows what their codes look like; they say so.

**An empty list is a real answer.** `"groups": []` means *this study has no group
axis*, and is recorded as such: the generated config still carries
`["unspecified"]`, because the record field is mandatory and the model has to put
something there, but the axis is named in `vocabularies.axes_not_in_use` and the
workbook then reports the column as declared-absent rather than as a constant
that nobody noticed. What is refused is the middle case — a list whose only
member is `"unspecified"` — because that is the same column with nobody having
decided anything.
"""

import contextlib
import difflib
import json
import re
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE / "research" / "study_settings.json"
EXAMPLE_PATH = HERE / "research" / "study_settings.example.json"

# Axes a study may declare absent with []. level_referred has a generic default
# and is optional; the other two are required and may be declared absent.
OPTIONAL_AXES = ("groups", "time_frames", "level_referred")

REQUIRED = ("country", "transcript_lang", "groups", "time_frames", "about", "title")
KNOWN = REQUIRED + ("level_referred", "id_pattern", "topic", "locale",
                    "study_folder")

# Values that mean "I have not filled this in yet". Refused by name rather than
# coded against: a corpus coded under "XX" is a corpus that has to be re-coded.
# Two lists, because a two-letter code is not an English word. 'NA' is Namibia
# and 'na' is Nauruan; refusing them as "not applicable" would refuse a real
# study outright, and a researcher with no way to say what they mean has a worse
# problem than one who left a placeholder in.
CODE_PLACEHOLDERS = {"", "...", "\u2026", "xx", "x", "yy", "zz", "??", "-", "_"}
TEXT_PLACEHOLDERS = CODE_PLACEHOLDERS | {
    "changeme", "change_me", "todo", "tbd", "n/a", "none", "your study",
    "your-study", "your country", "placeholder", "example", "string",
    "lorem ipsum", "title", "about",
}

# Which list each setting is checked against. A vocabulary of short codes gets
# the short list; prose a person writes gets the long one.
CODE_KEYS = {"country", "transcript_lang", "groups", "time_frames",
             "level_referred", "study_folder"}


class SettingsError(ValueError):
    pass


@contextlib.contextmanager
def _collecting(problems: List[str]):
    """Record a problem with one setting and carry on to the next.

    The file is about fifteen lines and the person editing it is not a
    programmer. Stopping at the first mistake means finding the second one only
    after fixing the first, and the third after that — six runs to fill in one
    form. Everything that can be judged independently is judged in one pass.

    Structural failures are NOT collected: a file that is not valid JSON, or
    that names a setting nothing reads, makes every later message a guess.
    """
    try:
        yield
    except SettingsError as e:
        problems.append(str(e))


def _placeholder(v, key: str = "") -> bool:
    if not isinstance(v, str):
        return False
    return v.strip().lower() in (CODE_PLACEHOLDERS if key in CODE_KEYS
                                 else TEXT_PLACEHOLDERS)


def _as_list(name: str, v, may_be_empty: bool = False) -> List[str]:
    if isinstance(v, str):
        raise SettingsError(
            f"{name} must be a list, even with one value: [\"{v}\"], not \"{v}\"")
    if not isinstance(v, list):
        raise SettingsError(f"{name} must be a list of strings, got {type(v).__name__}")
    out = []
    for item in v:
        if not isinstance(item, str):
            raise SettingsError(f"{name} must hold strings; found {item!r}")
        if _placeholder(item, name):
            raise SettingsError(
                f"{name} still contains the template value {item!r}. Replace it with "
                + ("the real value, or — if this study has no such axis — set it to []"
                   if may_be_empty else "the real value."))
        out.append(item.strip())
    return out


def load(path=None) -> dict:
    """Read and validate the settings file. Raises SettingsError with a fix in it."""
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise SettingsError(
            f"no settings file at {p}\n\n"
            f"Copy the template and fill it in:\n"
            f"    cp {EXAMPLE_PATH.relative_to(HERE)} {p.relative_to(HERE) if p.is_relative_to(HERE) else p}")
    try:
        # utf-8-sig: Windows Notepad has saved UTF-8 with a byte-order mark for
        # most of its history, and plain utf-8 turns that into "Unexpected UTF-8
        # BOM" — reported below as a JSON syntax error the researcher cannot see
        # anywhere in the file.
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError:
        raise SettingsError(
            f"{p}: not saved as UTF-8. Open it in your editor and save it again "
            f"choosing 'UTF-8' as the encoding.")
    except json.JSONDecodeError as e:
        line = ""
        try:
            line = p.read_text(encoding="utf-8-sig").splitlines()[e.lineno - 1].strip()
        except (OSError, IndexError, UnicodeDecodeError):
            pass
        raise SettingsError(
            f"{p}: not valid JSON — {e.msg}, on line {e.lineno}"
            + (f":\n\n    {line}\n" if line else ".\n")
            + "\nThe usual causes are a missing comma at the end of the line before "
            "this one, a comma after the last item of a list, a missing closing "
            "quote, or a curly quote (“ ”) pasted from a word processor — JSON needs "
            "straight quotes (\").")
    if not isinstance(raw, dict):
        raise SettingsError(f"{p}: the file must be a JSON object, got {type(raw).__name__}")

    cfg = {k: v for k, v in raw.items() if not k.startswith("_")}

    unknown = [k for k in cfg if k not in KNOWN]
    if unknown:
        hints = []
        for k in unknown:
            near = difflib.get_close_matches(k, KNOWN, n=1, cutoff=0.7)
            hints.append(f"{k!r}" + (f" (did you mean {near[0]!r}?)" if near else ""))
        raise SettingsError(
            f"{p}: unknown setting(s): {', '.join(hints)}. Nothing reads them, so "
            f"whatever they were meant to set is not set. Known settings: "
            f"{', '.join(KNOWN)}. Prefix a key with '_' to keep it as a note.")

    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise SettingsError(
            f"{p}: missing required setting(s): {', '.join(missing)}. "
            f"See the comments in {EXAMPLE_PATH.name} for what each one decides.")

    out: Dict[str, object] = {}
    absent: List[str] = []
    problems: List[str] = []

    for name in ("country", "transcript_lang"):
        with _collecting(problems):
            vals = _as_list(name, cfg[name])
            if not vals:
                raise SettingsError(
                    f"{name} cannot be empty: every record carries one, and there is no "
                    f"study without it. Give at least one value, for example "
                    f"{'[\"CZ\"]' if name == 'country' else '[\"cs\"]'}.")
            out[name] = vals

    for name in ("groups", "time_frames"):
        with _collecting(problems):
            vals = _as_list(name, cfg[name], may_be_empty=True)
            if vals and set(v.lower() for v in vals) == {"unspecified"}:
                raise SettingsError(
                    f'{name} is ["unspecified"] and nothing else, which gives every '
                    f'finding in the corpus the same value — a column that looks like a '
                    f'measurement and is not.\n\n'
                    f'Either list the real categories, for example\n'
                    f'    "{name}": ["managers", "frontline_staff", "unspecified"]\n'
                    f'or, if this study genuinely has no such axis, say so:\n'
                    f'    "{name}": []\n'
                    f'An empty list is recorded as a declared-absent axis and the '
                    f'workbook reports the column as not in use, rather than showing '
                    f'you a constant nobody decided on.')
            if vals and "unspecified" not in vals:
                # Not an error: the method requires the escape value, so it is added
                # rather than demanded. A coder with no basis to choose must have
                # somewhere to put the finding, or they will choose anyway.
                vals = vals + ["unspecified"]
            if not vals:
                absent.append(name)
            out[name] = vals

    with _collecting(problems):
        if "level_referred" in cfg:
            vals = _as_list("level_referred", cfg["level_referred"], may_be_empty=True)
            if not vals:
                absent.append("level_referred")
            elif "unspecified" not in vals:
                vals = vals + ["unspecified"]
            out["level_referred"] = vals

    for name in ("about", "title"):
        with _collecting(problems):
            v = cfg[name]
            if not isinstance(v, str) or _placeholder(v, name):
                raise SettingsError(
                    f"{name} still holds the template text. Write your own: "
                    + ("one paragraph saying what this study is about — it becomes the "
                       "ROLE section of the coding prompt, and it is what tells the model "
                       "what it is reading." if name == "about" else
                       "a short title for the study."))
            out[name] = v.strip()

    for name, default in (("topic", out.get("title") or ""),):
        with _collecting(problems):
            v = cfg.get(name)
            if not isinstance(v, str) and v not in (None, ""):
                # str() of a list stores its Python repr — "['x']" as the topic —
                # and that reaches the Results prose with brackets in it.
                raise SettingsError(f"{name} must be a single string, not a "
                                    f"{type(v).__name__}: {v!r}")
            out[name] = (v or default).strip()
        # Optional. The folder name is normally folded out of the title, which works
        # for any Latin-script language; a title in Cyrillic, Greek or Chinese folds
        # to nothing and the researcher names the folder themselves.
    with _collecting(problems):
        if cfg.get("study_folder"):
            folder = str(cfg["study_folder"]).strip()
            if _placeholder(folder, "study_folder") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", folder):
                raise SettingsError(
                    f"study_folder {folder!r} is not usable as a folder name. Use "
                    f"letters, digits, '-', '_' and '.', starting with a letter or "
                    f"digit — for example \"my-study\".")
            out["study_folder"] = folder
    with _collecting(problems):
        loc = cfg.get("locale")
        if not isinstance(loc, str) and loc not in (None, ""):
            raise SettingsError(f"locale must be a single string, not a "
                                f"{type(loc).__name__}: {loc!r}")
        out["locale"] = (loc or "en").strip()
        # A locale with no pack makes every stage fail at import, long after this
        # file was written and with nothing pointing back to it.
        packs = sorted(x.stem for x in (HERE / "locales").glob("*.json"))
        if packs and out["locale"] not in packs:
            raise SettingsError(
                f"locale {out['locale']!r} has no language pack, so the reports "
                f"cannot be written in it.\n\nAvailable: {', '.join(packs)}.\n"
                f"Quotations are always reproduced in the source's own language "
                f"whatever this is set to; it only decides the prose around them.")

    with _collecting(problems):
        if "id_pattern" in cfg:
            pat = cfg["id_pattern"]
            if not isinstance(pat, str) or _placeholder(pat, "id_pattern"):
                raise SettingsError("id_pattern must be a regular expression, for example "
                                    '"^CZ[0-9]{2}$"')
            try:
                re.compile(pat)
            except re.error as e:
                raise SettingsError(
                    f"id_pattern {pat!r} is not a valid regular expression — {e}\n\n"
                    f"Common shapes:\n"
                    f"    two letters then two digits   ^CZ[0-9]{{2}}$     (CZ01)\n"
                    f"    letters, underscore, digits   ^PL_[0-9]+$      (PL_1, PL_12)\n"
                    f"    a fixed prefix and a number   ^INT-[0-9]{{3}}$   (INT-004)")
            out["id_pattern"] = pat

    if problems:
        # The relative path where it is one: the caller has usually just named
        # the file, and an absolute path repeated inside its own error is noise
        # in front of the thing the reader has to act on.
        shown = p.relative_to(HERE) if p.is_relative_to(HERE) else p
        head = (f"{shown}: {len(problems)} setting(s) need attention."
                if len(problems) > 1 else f"{shown}: one setting needs attention.")
        raise SettingsError(head + "\n\n"
                            + "\n\n".join(f"  {i}. {m}" for i, m in
                                           enumerate(problems, 1)))

    out["axes_not_in_use"] = absent
    out["_source"] = str(p)
    return out


def describe(s: dict) -> str:
    """A plain-language summary, for the confirmation the wrapper prints."""
    lines = [f"  site code        {', '.join(s['country'])}",
             f"  transcript lang  {', '.join(s['transcript_lang'])}",
             f"  report language  {s['locale']}"]
    for name in OPTIONAL_AXES:
        vals = s.get(name)
        if vals is None:
            lines.append(f"  {name:<16} (the generic default)")
        elif name in s.get("axes_not_in_use", ()):
            lines.append(f"  {name:<16} not in use — declared absent")
        else:
            lines.append(f"  {name:<16} {', '.join(vals)}")
    lines.append(f"  interviewee ids  {s.get('id_pattern') or '(not declared — stage 0 '
                                                             'cannot trust a code match)'}")
    return "\n".join(lines)
