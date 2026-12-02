#!/usr/bin/env python3
"""
locale_packs.py — the words the reports are written in, separated from the counts.

Two documents come out of this pipeline: a per-interview report (stage 3) and a
Results section (stage 4). Sentences are not literals in the source: a study
conducted in Czech, whose team writes in Czech, gets both documents in Czech
from a pack.

The rule that makes this safe
-----------------------------
    Counts stay numeric and computed in Python. A pack supplies only the words
    around them.

That is the whole guarantee of this method restated for translation. `count_phrase`
still decides that 11 of 15 is 'most' using cuts fixed in code; the pack only says
how 'most' is spelled. No pack can change a number, drop a warning, or soften a
status — the templates receive values the code computed and place them.

The cuts are deliberately NOT translatable. If a study could move them, two
corpora could describe the same ratio with different words and nothing would be
comparable across studies — which is the one thing a cross-country project cannot
afford.

Plurals
-------
Appending "s" is wrong in most of the world, and wrong in a way that is
embarrassing rather than dangerous: '2 nálezy' is right, '2 nálezs' is not. Seven CLDR rule families cover every language this project is
likely to meet, in about forty lines and with no dependency; `babel` would bring
a large package and a data file to answer the same question.

A pack declares its family once. A plural message is an object keyed by CLDR
category, and a category the family never produces is simply absent.

Nothing here is machine-readable output. Workbook column names, sheet names and
the `verification_code` token stay English, always: they are the contract stage 4
reads, and translating a contract is how a corpus silently rejects itself.
"""

import json
from pathlib import Path
from string import Template
from typing import Dict, Optional

HERE = Path(__file__).resolve().parent
PACK_DIR = HERE / "locales"
FALLBACK = "en"


class LocaleError(Exception):
    """A pack that cannot be used. Fatal — a half-translated report is worse than
    an untranslated one, because the gaps are invisible to a reader who trusts it."""


# --------------------------------------------------------------------------- #
# Plural categories
#
# The CLDR integer rules, for integers only. Every count this pipeline prints is
# a whole number of findings, respondents or interviews, so the fractional cases
# ('v != 0') that make the published rules long are not reachable here and are
# left out rather than written and never exercised.
# --------------------------------------------------------------------------- #

def _cat_one_other(n):            # en, de, nl, sv, tr, hu, es, it, pt
    return "one" if n == 1 else "other"


def _cat_other(n):                # ja, zh, ko, th, vi, id — no plural at all
    return "other"


def _cat_french(n):               # fr, pt-BR: 0 and 1 both take the singular
    return "one" if n in (0, 1) else "other"


def _cat_czech(n):                # cs, sk
    if n == 1:
        return "one"
    if 2 <= n <= 4:
        return "few"
    return "other"


def _cat_polish(n):               # pl
    if n == 1:
        return "one"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "few"
    return "many"


def _cat_russian(n):              # ru, uk, sr, hr, bs
    if n % 10 == 1 and n % 100 != 11:
        return "one"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "few"
    return "many"


def _cat_arabic(n):               # ar
    if n == 0:
        return "zero"
    if n == 1:
        return "one"
    if n == 2:
        return "two"
    if 3 <= n % 100 <= 10:
        return "few"
    if 11 <= n % 100 <= 99:
        return "many"
    return "other"


PLURAL_RULES = {
    "one_other": _cat_one_other,
    "other_only": _cat_other,
    "french": _cat_french,
    "czech": _cat_czech,
    "polish": _cat_polish,
    "russian": _cat_russian,
    "arabic": _cat_arabic,
}


# --------------------------------------------------------------------------- #

class Pack:
    def __init__(self, cfg: dict, source: Optional[Path]):
        self.source = source
        self.id = cfg.get("locale", "?")
        rule = cfg.get("plural_rule", "one_other")
        if rule not in PLURAL_RULES:
            raise LocaleError(
                f"{source}: plural_rule {rule!r} is not one of {sorted(PLURAL_RULES)}")
        self.plural_rule = rule
        self._cat = PLURAL_RULES[rule]
        self._msg: Dict[str, object] = {
            k: v for k, v in cfg.get("messages", {}).items() if not k.startswith("_")}
        self._numbers: Dict[str, str] = {
            k: v for k, v in cfg.get("numbers", {}).items() if not k.startswith("_")}
        self._countries: Dict[str, str] = cfg.get("countries", {})
        self._languages: Dict[str, str] = cfg.get("languages", {})

    # -- names and small numbers --------------------------------------------- #

    def word(self, n: int) -> str:
        """A small number spelled out, for prose. 'the four thematic units'.

        Falls back to the digit above the table, which is where prose wants a
        digit anyway.
        """
        return self._numbers.get(str(n), str(n))

    def country(self, code: str) -> str:
        """A site code as a reader's name for it: PL -> Poland.

        Vocabulary values stay codes everywhere they are DATA — in the records,
        the workbook and the manifest — so nothing here can change what a
        validator compares. This is the display side only.
        """
        return self._countries.get(code, code)

    def language(self, code: str) -> str:
        return self._languages.get(code, code)

    # -- lookup -------------------------------------------------------------- #

    def has(self, key: str) -> bool:
        return key in self._msg

    # Variables every message may use without the caller passing them. What a
    # study calls its sections goes here: the pack supplies the SENTENCE and the
    # study supplies the NOUN, so "Unit 2" stops heading a table in a study that
    # has no units. A pack for an inflected language that needs the noun in an
    # oblique case should write its own word rather than use these.
    defaults: dict = {}

    def t(self, key: str, **vars) -> str:
        """One message, with $placeholders filled from `vars`.

        substitute(), never safe_substitute(): a pack that misspells a
        placeholder must fail here, while somebody is looking at it, rather than
        put a literal '$total' in the middle of a Results section.
        """
        raw = self._msg.get(key)
        if raw is None:
            raise LocaleError(f"locale {self.id!r} has no message {key!r}")
        if isinstance(raw, dict):
            raise LocaleError(f"{key!r} is a plural message — use n() and pass a count")
        merged = {**self.defaults, **vars}
        return Template(raw).substitute(**merged) if merged else raw

    def n(self, key: str, count: int, **vars) -> str:
        """A message whose wording depends on a count. `$n` is the count itself.

        Falls back through 'other', which every family produces, so a pack that
        omits a rare category degrades to a form that is merely clumsy rather
        than raising in the middle of writing a document.
        """
        raw = self._msg.get(key)
        if raw is None:
            raise LocaleError(f"locale {self.id!r} has no message {key!r}")
        if not isinstance(raw, dict):
            raise LocaleError(f"{key!r} is not a plural message — use t()")
        form = raw.get(self._cat(count)) or raw.get("other")
        if form is None:
            raise LocaleError(f"{key!r} in {self.id!r} has no 'other' form")
        return Template(form).substitute(n=count, **{**self.defaults, **vars})

    # -- the quantifier scale ------------------------------------------------ #
    #
    # The cuts are in synthesize, in code. What is here is only their names.

    def quantifier(self, name: str) -> str:
        return self.t(f"quantifier.{name}")


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    out.update({k: v for k, v in over.items() if not k.startswith("_")})
    return out


def load(locale_id: str = FALLBACK, pack_dir: Optional[Path] = None) -> Pack:
    """Load a pack, filling any gap from `en`.

    The fallback is not politeness. A translation lands one section at a time,
    and a run that died halfway through a document because a heading had not been
    translated yet would make people stop translating. An untranslated string is
    visible and fixable; a crashed run three stages in is neither.
    """
    d = pack_dir or PACK_DIR
    path = d / f"{locale_id}.json"
    if not path.exists():
        raise LocaleError(
            f"no locale pack {locale_id!r} in {d}. Available: "
            f"{', '.join(sorted(p.stem for p in d.glob('*.json'))) or 'none'}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if locale_id != FALLBACK:
        base = json.loads((d / f"{FALLBACK}.json").read_text(encoding="utf-8"))
        cfg["messages"] = _merge(base.get("messages", {}), cfg.get("messages", {}))
    return Pack(cfg, path)


def untranslated(locale_id: str, pack_dir: Optional[Path] = None):
    """Keys a pack has not translated yet — what the fallback is covering for."""
    d = pack_dir or PACK_DIR
    base = json.loads((d / f"{FALLBACK}.json").read_text(encoding="utf-8"))["messages"]
    if locale_id == FALLBACK:
        return []
    own = json.loads((d / f"{locale_id}.json").read_text(encoding="utf-8")).get("messages", {})
    return sorted(k for k in base if not k.startswith("_") and k not in own)
