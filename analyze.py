#!/usr/bin/env python3
"""
analyze.py — the whole pipeline, as a short sequence of commands.

Who this is for
---------------
A researcher who has interviews and research questions, and who does not
program. Everything here is already possible with the individual stages; what
was missing was a path through them that does not require knowing six scripts,
twenty flags, an environment variable and a JSON schema before anything happens.

    python3 analyze.py                        # where am I, and what do I run next?
    python3 analyze.py check                  # is everything ready? spends nothing
    python3 analyze.py models                 # which models can I use from here?
    python3 analyze.py questions              # research questions -> a coding frame
    python3 analyze.py approve                # read the frame, then confirm it
    python3 analyze.py prepare                # number the transcripts, show the speakers
    python3 analyze.py speakers --confirm     # confirm who is who, once
    python3 analyze.py estimate               # what a run would cost. Spends nothing
    python3 analyze.py run --model gemini-vertex-pro
    python3 analyze.py status                 # what is coded, what is missing

Two of those stop and wait for a person, on purpose. Both are places where
getting it wrong produces no error and a confident wrong number:

  * the coding frame decides what every count in the paper MEANS;
  * the speaker table decides whose words count as evidence at all.

Neither can be checked by software afterwards. `approve` and `speakers
--confirm` are where a human says yes, and what they said yes to is recorded.

How it runs the stages
----------------------
Each stage runs as a SUBPROCESS with $STUDY_CONFIG in its environment, never as
an import. That is deliberate: every stage binds study-derived constants at
import time, and `normalize_guide` has to run before a study config exists at
all. A subprocess gets a clean interpreter and the right study, and no `--study`
flag has to be threaded through six scripts.

Nothing here replaces the stages. Anything unusual — one interview across five
models, a re-code with --force, three overlap thresholds — still means reading
STAGES.md. That is the honest claim: this covers the normal run.
"""

__version__ = "1.0.0"

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import unicodedata
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent

TRANSCRIPTS = HERE / "transcripts"
RESEARCH = HERE / "research"
QUESTIONS = RESEARCH / "questions.txt"
SETTINGS = RESEARCH / "study_settings.json"
TEMPLATE = RESEARCH / "study_settings.example.json"
WORK = HERE / "work"
PREPARED = WORK / "prepared"
REGISTER = WORK / "register.csv"
INTAKE_REPORT = WORK / "intake.json"
ANALYSIS = HERE / "analysis"
STUDIES = HERE / "studies"
KEY_FILE = HERE / "api_keys.env"
KEY_TEMPLATE = HERE / "api_keys.example.env"
LAST_ERROR = WORK / "last_error.txt"

OK, WARN, BAD = "  ok  ", " note ", " STOP "

# The three packages every stage imports. Stated once: `check` lists them and
# every command that runs a stage refuses early when one is missing, so the
# researcher reads a sentence with the fix in it instead of a ModuleNotFoundError
# traceback out of a subprocess.
PACKAGES = (("docx", "python-docx"), ("openpyxl", "openpyxl"), ("pydantic", "pydantic"))

# Where keys come from, by provider, when a config does not name its own variable.
DEFAULT_KEY_ENV = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
                   "openai": "OPENAI_API_KEY"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def say(mark: str, text: str) -> None:
    print(f"[{mark}] {text}")


def fail(msg: str, code: int = 1):
    print(f"\n{msg}", file=sys.stderr)
    raise SystemExit(code)


def rel(p: Path) -> str:
    """A path to show. Falls back to the absolute one rather than raising —
    this is used inside failure reporting, where a crash is the worst outcome."""
    try:
        return str(Path(p).relative_to(HERE))
    except ValueError:
        return str(p)


def rule(title: str = "") -> None:
    print("\n" + (f"── {title} " + "─" * max(0, 70 - len(title))) if title else "─" * 72)


def python_cmd() -> str:
    """How to type THIS interpreter: `python3` on macOS/Linux, `python` on Windows,
    or whatever a virtual environment calls it. Used in every fix this file
    prints, so `pip install` lands in the Python that is actually running."""
    name = Path(sys.executable).name
    return name[:-4] if name.lower().endswith(".exe") else (name or "python3")


# Every "next:" line and every fix names the command exactly as it can be typed
# here — `python analyze.py ...` on Windows, where `python3` usually does not exist.
RUN = f"{python_cmd()} analyze.py"


def pip_hint() -> str:
    return f"{python_cmd()} -m pip install -r requirements.txt"


def console_safe() -> None:
    """Never die on a character the terminal cannot show.

    The pipeline prints dashes, arrows and box-drawing lines, and quotes
    transcripts in any language. A Windows terminal on a legacy code page, or
    output redirected to a file, cannot encode some of them — and Python's
    default answer is a UnicodeEncodeError that stops a run halfway through.
    Replacing the character with '?' is always the better failure.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def load_key_file(path: Path = None) -> dict:
    """Read API keys from api_keys.env into the environment. Returns what it did.

    An `export` lasts for one terminal window; a researcher who opens a new one
    tomorrow meets "key not set" again and has no idea why it worked yesterday.
    A file in the project folder is set once. It is in .gitignore, and
    `ignore_rules.py` asserts it stays there.

    A key already set in the environment wins over the file, so an explicit
    `export` still means what it says. Values are never printed — the return
    value names the variables, and says which lines could not be read, by line
    number only.
    """
    p = Path(path) if path else KEY_FILE
    done = {"loaded": [], "ignored_env": [], "bad_lines": []}
    if not p.is_file():
        return done
    try:
        text = p.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        done["bad_lines"].append(0)
        return done
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[len("export "):].strip()
        name, eq, value = s.partition("=")
        name, value = name.strip(), value.strip()
        if not eq or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            done["bad_lines"].append(n)
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1].strip()
        if not value:
            continue                       # the template's empty line: nothing to set
        if (os.environ.get(name) or "").strip():
            done["ignored_env"].append(name)
            continue
        os.environ[name] = value
        done["loaded"].append(name)
    return done


def missing_packages() -> list:
    return [pkg for mod, pkg in PACKAGES if importlib.util.find_spec(mod) is None]


def require_packages() -> None:
    """Stop before a stage runs if a package it imports is not installed."""
    miss = missing_packages()
    if miss:
        fail(f"{', '.join(miss)} {'is' if len(miss) == 1 else 'are'} not installed, "
             f"and the pipeline cannot run without {'it' if len(miss) == 1 else 'them'}. "
             f"Install the three packages it needs:\n\n"
             f"    {pip_hint()}\n\n"
             f"If that answers 'externally-managed-environment', make a virtual "
             f"environment first — the README's Install section shows how.")


def save_last_error() -> Path:
    """Write the traceback of an unexpected failure to work/last_error.txt."""
    try:
        LAST_ERROR.parent.mkdir(parents=True, exist_ok=True)
        LAST_ERROR.write_text(
            f"analyze.py {' '.join(sys.argv[1:])}\n"
            f"Python {sys.version.split()[0]} on {sys.platform}\n\n"
            + traceback.format_exc(), encoding="utf-8")
        return LAST_ERROR
    except OSError:
        traceback.print_exc()
        return None


def slug(text: str, words: int = 4) -> str:
    """A folder name from a study title. ASCII, lowercase, hyphen-separated.

    Diacritics are FOLDED rather than dropped: 'Změna pracovní zátěže' has to
    become 'zmena-pracovni-zateze', not 'zm-na-pracovn-z'. The researchers this
    is for write Czech, Slovak and Polish titles, and a folder name that has had
    its vowels removed is not a folder name anyone can recognise.

    A title in a script with no ASCII fold at all — Cyrillic, Greek, Chinese —
    yields nothing, and the caller is told to name the folder itself rather than
    being given a directory called 'study'.
    """
    # Characters with no canonical decomposition, so NFKD leaves them alone.
    # Without these a Polish 'Łódź' folds to 'odz'.
    pre = text.translate(str.maketrans({
        "\u0141": "L", "\u0142": "l",   # Ł ł
        "\u0110": "D", "\u0111": "d",   # Đ đ
        "\u00d8": "O", "\u00f8": "o",   # Ø ø
        "\u0131": "i", "\u00df": "ss",  # ı ß
        "\u00c6": "AE", "\u00e6": "ae", "\u0152": "OE", "\u0153": "oe",
    }))
    folded = "".join(c for c in unicodedata.normalize("NFKD", pre)
                     if not unicodedata.combining(c))
    parts = re.findall(r"[a-z0-9]+", folded.lower())
    return "-".join(parts[:words])


def load_settings():
    import settings as _settings
    try:
        return _settings.load(SETTINGS)
    except _settings.SettingsError as e:
        fail(str(e))


# Set by --study. Every path the wrapper derives — the config, the draft, the
# approval record, analysis/<study>/<model>/ — goes through study_dir(), so one
# override here redirects all of them together. That matters: a --study that
# moved the config but not the output folder would write an arm's coding into
# the source study's folder, where stage 1's resume would then skip it as
# already coded and the numbers would be reported as the arm's.
_STUDY_OVERRIDE = None


def set_study_override(path) -> None:
    """Point the wrapper at a study folder other than the settings' own."""
    global _STUDY_OVERRIDE
    if path is None:
        return
    p = Path(path)
    if p.is_file() or p.suffix == ".json":
        p = p.parent
    if not (p / "study.json").is_file():
        fail(f"--study {path}: no study.json there.\n\n"
             f"Name a study folder, or the study.json inside it:\n\n"
             f"    --study studies/<name>")
    # Absolute, like the settings-resolved path: every stage runs as a
    # subprocess and a relative path would resolve against ITS cwd.
    _STUDY_OVERRIDE = p.resolve()


def study_dir(s: dict) -> Path:
    if _STUDY_OVERRIDE is not None:
        return _STUDY_OVERRIDE
    name = s.get("study_folder") or slug(s["title"])
    if not name:
        fail(f'the title {s["title"]!r} contains no letters this can make a folder '
             f'name from.\n\nAdd a "study_folder" line to '
             f'{SETTINGS.relative_to(HERE)} naming one yourself, for example:\n\n'
             f'    "study_folder": "my-study"')
    return STUDIES / name


def study_config(s: dict) -> Path:
    return study_dir(s) / "study.json"


def draft_config(s: dict) -> Path:
    return study_dir(s) / f"{study_dir(s).name}.draft.json"


def ambient_study_check(ambient, study) -> str:
    """Refuse to silently discard a STUDY_CONFIG the caller set.

    The wrapper sets STUDY_CONFIG for every stage from its own resolution, so
    one already in the environment is about to be overwritten. Overwriting it
    quietly is how running a comparison arm becomes re-running its source study
    while LOOKING correct: the stage banners do name the study actually used,
    but two arms differ by one word in a path and the eye slides over it. It
    cost a full re-run of a 19-interview corpus to find out.

    Returns the message it would fail with, or "" when there is nothing to
    refuse — so the decision is testable without running a stage.
    """
    if not ambient:
        return ""
    if Path(ambient).resolve() == Path(study).resolve():
        return ""
    named = Path(ambient)
    named = named.parent if named.suffix == ".json" else named
    return (f"STUDY_CONFIG is set in the environment, and it is not the study this "
            f"wrapper resolved:\n\n"
            f"    STUDY_CONFIG  {ambient}\n"
            f"    resolved      {study}\n\n"
            f"analyze.py takes the study from {SETTINGS.relative_to(HERE)} "
            f"('study_folder'), not from the environment, so your setting would "
            f"have been ignored and the run would have coded the wrong frame.\n\n"
            f"To run a different study or a comparison arm, name it:\n\n"
            f"    {RUN} <command> --study {named} ...\n\n"
            f"Or unset STUDY_CONFIG to use the one your settings name.")


def stage(args_list, *, study: Path = None, quiet: bool = False, check: bool = True):
    """Run one stage as a subprocess, with the study named in its environment."""
    env = dict(os.environ)
    if study is not None:
        problem = ambient_study_check(os.environ.get("STUDY_CONFIG"), study)
        if problem:
            fail(problem)
        env["STUDY_CONFIG"] = str(study)
    # The stage keeps its terminal's encoding but replaces what that encoding
    # cannot show, for the reason console_safe() gives. setdefault: a caller that
    # chose an encoding (the wrapper test asks for UTF-8) keeps it.
    env.setdefault("PYTHONIOENCODING", ":replace")
    # The stage leaves the "next:" line to the wrapper (core.under_wrapper).
    env["VERIQUALTOOL_WRAPPER"] = "1"
    cmd = [sys.executable, str(HERE / args_list[0])] + [str(a) for a in args_list[1:]]
    if not quiet:
        shown = " ".join([python_cmd(), args_list[0]] + [str(a) for a in args_list[1:]])
        print(f"\n$ {shown}\n", flush=True)
    r = subprocess.run(cmd, env=env,
                       capture_output=quiet, text=True, errors="replace")
    if check and r.returncode:
        if quiet:
            print(r.stdout or "", file=sys.stderr)
            print(r.stderr or "", file=sys.stderr)
        fail(f"{args_list[0]} stopped with exit code {r.returncode}. The lines just "
             f"above say why. Nothing already finished was undone, so once it is "
             f"fixed, running the same command again carries on from there.",
             r.returncode)
    return r


def confirm(question: str, word: str = "yes") -> bool:
    """A typed confirmation, never a bare y/n.

    This is the one place the pipeline asks a person to take responsibility for
    something software cannot check. A keystroke is too cheap for that; typing
    the word is a record that someone was present and meant it.
    """
    print(f"\n{question}")
    try:
        got = input(f"Type {word!r} to confirm, anything else to stop: ").strip()
    except EOFError:
        got = ""
    return got.lower() == word.lower()


def sha_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def approval_path(s: dict) -> Path:
    return WORK / f"{study_dir(s).name}.approval.json"


def read_approval(s: dict) -> dict:
    p = approval_path(s)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def write_approval(s: dict, **fields) -> None:
    p = approval_path(s)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = read_approval(s)
    doc.update(fields)
    doc["_what"] = ("What a person confirmed, and the SHA-256 of exactly what they "
                    "were shown. Recomputed before every run: if the frame or the "
                    "speaker table has changed since, the confirmation is asked for "
                    "again. It records that a yes was given and what it was given "
                    "about — NOT that it was informed. That is unobservable.")
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def config_sha(cfg: Path) -> str:
    return hashlib.sha256(cfg.read_bytes()).hexdigest()


def prepared_ids() -> list:
    return sorted(p.stem for p in PREPARED.glob("*.txt")) if PREPARED.is_dir() else []


def speaker_table_sha() -> str:
    """The canonical form of what `prepare` showed, so a change re-asks.

    `why` is deliberately NOT in it. Confirming the speakers writes the labels
    into the study's `text.roles`, which is the whole point — and that changes
    how the NEXT prepare derives them, from `sole non-interviewer` to `named`.
    Hashing the derivation would therefore make every confirmation invalidate
    itself on the following run, which trains a researcher to click past the one
    stop that matters.

    The PREPARED FILE LIST is in it, and that is not redundant with the intake
    report: a prepared transcript whose source has been deleted — consent
    withdrawn, wrong file — is still on disk and is still what stage 1 reads.
    Hashing only the report would leave that invisible to every check.
    """
    if not INTAKE_REPORT.exists():
        return ""
    d = json.loads(INTAKE_REPORT.read_text(encoding="utf-8"))
    canon = {
        "files": [{"file": r["file"], "respondent": r["respondent"],
                   "speakers": [x["label"] for x in r["speakers"]]}
                  for r in d.get("files", [])],
        "prepared": prepared_ids(),
    }
    return sha_of(json.dumps(canon, sort_keys=True, ensure_ascii=False))


def sweep_prepared(keep_ids) -> list:
    """Delete prepared transcripts whose source is gone. Returns what it removed.

    `prepare` writes into a folder it does not own exclusively: the files from
    the previous run are still there. A transcript the researcher has since
    deleted — most importantly one whose consent was withdrawn — therefore stays
    in `work/prepared/`, and stage 1 reads the FOLDER, not the intake report. It
    would be coded, quoted in the workbook and quoted in the Results document,
    and every stop in between would show a table it does not appear in.
    """
    if not PREPARED.is_dir():
        return []
    keep = set(keep_ids)
    gone = [p for p in sorted(PREPARED.glob("*.txt")) if p.stem not in keep]
    for p in gone:
        p.unlink()
    return [p.name for p in gone]


def model_key(model: str) -> str:
    """The config's name, used as the output folder.

    NOT Path(model).stem. A model config name is not a filename with an
    extension — many of the shipped ones carry a version number, and
    pathlib reads everything after its last dot as a suffix to be stripped:
    `gemini-3.1-pro` would become `gemini-3`, and `openrouter-qwen3.8-27b` and
    `openrouter-qwen3.8` — a 28B model and a 2.4-trillion-parameter one, which
    the config file itself warns not to confuse — would both become
    `openrouter-qwen3` and share one output folder. Stage 1 skips an interview
    whose output exists, so the second run would write nothing while `status`
    reported it complete.

    Only a real `.json` is removed, so `--model model_configs/foo.json`,
    `--model foo.json` and `--model foo` all key the same folder.
    """
    name = Path(model).name
    return name[:-5] if name.endswith(".json") else name


def out_root(s: dict, model: str) -> Path:
    """analysis/<study>/<model config>/ — keyed on the CONFIG, not the study alone.

    Stage 1 skips an interview whose output already exists, so a fixed folder
    would make the second `run --model B` a silent no-op that reported the first
    model's coding as the second model's result.
    """
    return ANALYSIS / study_dir(s).name / model_key(model)


# Stated here rather than imported: this file must be runnable before a study
# exists, and importing core loads one. selfcheck asserts the two lists
# agree, so they cannot drift.
TRANSCRIPT_EXTS = (".txt", ".md", ".text", ".docx")
LEGACY_EXTS = (".doc", ".rtf", ".odt", ".pdf")


def transcripts_present():
    """(readable, needs_converting) by extension. Names only, never contents."""
    if not TRANSCRIPTS.is_dir():
        return [], []
    files = sorted(p for p in TRANSCRIPTS.iterdir()
                   if p.is_file() and not p.name.startswith("."))
    readable = [p for p in files if p.suffix.lower() in TRANSCRIPT_EXTS
                and p.name != "README.md"]
    legacy = [p for p in files if p.suffix.lower() in LEGACY_EXTS]
    return readable, legacy


# --------------------------------------------------------------------------- #
# check — the doctor. Spends nothing, and is the first thing to run.
# --------------------------------------------------------------------------- #

def cmd_check(args) -> int:
    rule("Can this project run?")
    problems = 0

    v = sys.version_info
    ok = v >= (3, 9)
    say(OK if ok else BAD, f"Python {v.major}.{v.minor}.{v.micro}"
                           + ("" if ok else " — 3.9 or newer is needed"))
    problems += 0 if ok else 1

    missing = missing_packages()
    for _, pkg in PACKAGES:
        if pkg in missing:
            say(BAD, f"{pkg} is NOT installed — run:  {pip_hint()}")
            problems += 1
        else:
            say(OK, f"{pkg} is installed")
    if missing and sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        print("        If installing is refused with 'externally-managed-environment', "
              "make a\n        virtual environment first — the README's Install section "
              "shows the two commands.")

    rule("Your three folders")
    readable, legacy = transcripts_present()
    if not TRANSCRIPTS.is_dir():
        TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
        say(WARN, f"created {TRANSCRIPTS.relative_to(HERE)}/ — put your interviews in it "
                  f"(.txt or .docx), with the interviewee marked by a code such as CZ01")
        problems += 1
    elif not readable:
        say(BAD, f"{TRANSCRIPTS.relative_to(HERE)}/ has no .txt or .docx files in it")
        problems += 1
    else:
        say(OK, f"{len(readable)} interview file(s) in {TRANSCRIPTS.relative_to(HERE)}/")
    if legacy:
        say(BAD, f"{len(legacy)} file(s) cannot be read: "
                 f"{', '.join(p.name for p in legacy[:6])}"
                 + ("..." if len(legacy) > 6 else ""))
        print("        Open each in Word or LibreOffice and 'Save As' .docx, or:")
        print(f"        soffice --headless --convert-to docx --outdir {TRANSCRIPTS} "
              f"{TRANSCRIPTS}/*.doc")
        problems += 1

    RESEARCH.mkdir(parents=True, exist_ok=True)
    if QUESTIONS.exists():
        n = len([l for l in QUESTIONS.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")])
        say(OK if n else BAD, f"{QUESTIONS.relative_to(HERE)} — {n} research question(s)")
        problems += 0 if n else 1
    else:
        say(BAD, f"{QUESTIONS.relative_to(HERE)} is missing — write your research "
                 f"questions there, ONE PER LINE")
        problems += 1

    if not SETTINGS.exists():
        if TEMPLATE.exists():
            shutil.copy(TEMPLATE, SETTINGS)
            say(WARN, f"created {SETTINGS.relative_to(HERE)} from the template")
            print()
            print("    This is the one file only you can fill in: the site code, the")
            print("    languages, the group and time-frame categories your counts are")
            print("    broken down by, and the shape of your interviewee codes. Every")
            print("    key has a '_' comment beside it saying what it decides.")
            print()
            print(f"    Open {SETTINGS.relative_to(HERE)}, fill it in, then run this again.")
            return 1
        say(BAD, f"{SETTINGS.relative_to(HERE)} is missing and so is the template")
        return 1

    import settings as _settings
    try:
        s = _settings.load(SETTINGS)
        say(OK, f"{SETTINGS.relative_to(HERE)} is complete")
        print()
        print(_settings.describe(s))
        if s.get("axes_not_in_use"):
            print(f"\n    {', '.join(s['axes_not_in_use'])} declared absent — the "
                  f"workbook will report those columns as not in use rather than "
                  f"showing you a constant.")
        if not s.get("id_pattern"):
            say(WARN, "no id_pattern declared — stage 0 cannot trust a code it finds "
                      "in a transcript and may fall back to who spoke most")
    except _settings.SettingsError as e:
        # Reported, not returned on. This is a doctor: stopping at the first
        # complaint means the model config and the ignore rules are checked only
        # after the settings file is perfect, which is several runs later.
        say(BAD, f"{SETTINGS.relative_to(HERE)} needs attention:")
        print()
        for line in str(e).splitlines():
            print(f"    {line}")
        problems += 1

    rule("The model")
    report_key_file()
    if args.model:
        problems += check_model(args.model)
    else:
        print(f"    (pass --model NAME to check a model too; `{RUN} models` lists "
              f"them and says which ones are ready to use)")

    rule("Your data cannot be committed by accident")
    try:
        import ignore_rules as ig
        leaks = list(ig.scan(HERE))
        if leaks:
            say(BAD, f"{len(leaks)} file(s) holding interview material are NOT ignored:")
            for rel, why in leaks[:8]:
                print(f"        {rel}  ({why})")
            problems += 1
        else:
            say(OK, "no interview material in this folder is committable")
    except Exception as e:
        say(WARN, f"could not check the ignore rules ({e})")

    rule()
    if problems:
        print(f"{problems} thing(s) need attention before you can start.")
        return 1
    # The model checked here is the one to draft with: without --model, `questions`
    # falls back to the native Gemini default and asks for a key the user may not have.
    model = f" --model {args.model}" if args.model else ""
    print(f"Everything is ready.\n\nnext:  {RUN} questions{model}")
    return 0


def check_model(name: str) -> int:
    """Does this model config resolve, and is there a way to authenticate?"""
    import providers as pv
    try:
        spec, path = pv.load_profile(name)
    except pv.ProviderError as e:
        say(BAD, f"model config {name!r}:")
        for line in str(e).splitlines():
            print(f"        {line}")
        return 1
    say(OK, f"{path.name} — {spec.get('provider')}:{spec.get('model')}")

    mode = spec.get("auth_mode", "api_key")
    if spec.get("provider") == "gemini" and mode == "google_adc":
        try:
            prov = pv.build({**spec, "api_key": ""})
            prov._token()
            say(OK, "Google credentials resolve (no key is stored anywhere)")
        except Exception as e:
            say(BAD, f"Google credentials did not resolve: {str(e).splitlines()[0]}")
            print("        gcloud auth application-default login")
            return 1
        return 0

    env = key_env_of(spec)
    if env and not (os.environ.get(env) or "").strip():
        if env in os.environ:
            say(BAD, f"{env} is set in this shell but empty")
            print("        Something is exporting it blank — a dotfile, or an earlier")
            print("        `export` with nothing after the `=`.")
        else:
            say(BAD, f"{env} is not set — no key for this model was found")
        created = ensure_key_file()
        if KEY_FILE.exists():
            print(f"\n        Paste your key into {rel(KEY_FILE)}"
                  + (" (just created for you)" if created else "")
                  + ", on this line:\n")
        else:
            print(f"\n        Make a plain-text file called {KEY_FILE.name} in "
                  f"{HERE.name}/, holding this line:\n")
        print(f"            {env}=your-key-here\n")
        print("        It is read every time, so it is set once. It is in .gitignore and")
        print("        never leaves your computer — but do not send the folder to anyone")
        print("        with the key still in it. Or set it for this terminal only:")
        print(f"            export {env}=...            # macOS / Linux")
        print(f'            $env:{env} = "..."          # Windows PowerShell')
        return 1
    if env:
        src = " (from api_keys.env)" if env in _KEYS.get("loaded", ()) else ""
        say(OK, f"{env} is set{src}")
    return 0


def key_env_of(spec: dict):
    """The environment variable a model config reads its key from, or None."""
    if spec.get("api_key_env"):
        return spec["api_key_env"]
    base = str(spec.get("base_url") or "")
    if re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])[:/]", base):
        return None                       # a server on this machine needs no key
    return DEFAULT_KEY_ENV.get(spec.get("provider"))


def ensure_key_file() -> bool:
    """Create api_keys.env from its template if there is none. True if created."""
    if KEY_FILE.exists() or not KEY_TEMPLATE.is_file():
        return False
    try:
        shutil.copy(KEY_TEMPLATE, KEY_FILE)
        return True
    except OSError:
        return False


# What load_key_file did when this process started, so `check` can say where a
# key came from without reading the file a second time.
_KEYS: dict = {}


def report_key_file() -> None:
    if not KEY_FILE.is_file():
        return
    d = _KEYS or {}
    if d.get("loaded"):
        say(OK, f"{rel(KEY_FILE)} sets {', '.join(d['loaded'])}")
    if d.get("ignored_env"):
        say(WARN, f"{', '.join(d['ignored_env'])} also set in this terminal — that "
                  f"value is used, not the one in {rel(KEY_FILE)}")
    if d.get("bad_lines"):
        say(WARN, f"{rel(KEY_FILE)}: line(s) {', '.join(map(str, d['bad_lines']))} "
                  f"are not NAME=value and were skipped")
    if not any(d.get(k) for k in ("loaded", "ignored_env", "bad_lines")):
        say(WARN, f"{rel(KEY_FILE)} has no key filled in yet")


def require_model(name: str) -> None:
    """Stop before the stage runs if the model cannot be reached.

    check_model already says exactly what is wrong and how to fix it, but only
    `check` ever called it. Every other command that names a model went straight
    to the stage, so a missing key surfaced as an HTTP 401 traceback out of
    urllib — from a wrapper whose entire purpose is that a researcher never has
    to read one. The model is checked here, before any folder is made and before
    anything is sent.
    """
    rule("The model")
    if check_model(name):
        fail("Fix the above, then run this command again. Nothing was sent and "
             "nothing was changed.")


def require_model_named(args, verb: str) -> None:
    """A command that spends money names its model explicitly — never a default.

    Which model coded a corpus is part of the result, so it is not picked for
    the researcher. Without this check, forgetting --model would end in argparse's
    one-line usage error; this says what the choices are instead.
    """
    if getattr(args, "model", None):
        return
    rule("Which model?")
    list_models(brief=True)
    fail(f"`{verb}` needs to be told which model to use, for example:\n\n"
         f"    {RUN} {verb} --model gemini-vertex-pro\n\n"
         f"`{RUN} models` shows every choice and which ones have a key set.")


# --------------------------------------------------------------------------- #
# models — what can be used from here. Spends nothing, reads configs only
# --------------------------------------------------------------------------- #

# Named in the listing because they are the documented paths, not because the
# others are worse: the primary model, its no-cloud-project fallback, and the
# cheap open model the benchmark configuration was screened on.
SUGGESTED = {
    "gemini-vertex-pro": "the primary path: Gemini Pro on your own Google Cloud project",
    "gemini-3.1-pro": "the same model with a personal Gemini API key",
    "openrouter-gemma-4-31b": "open weights, cents per corpus; the benchmark's screen model",
}


def model_rows() -> list:
    """(name, provider:model, key variable or None, ready?, note) for each config."""
    import providers as pv
    rows = []
    for f in sorted(pv.PROFILE_DIR.glob("*.json")):
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            rows.append((f.stem, "unreadable", None, False, str(e).splitlines()[0]))
            continue
        if not isinstance(raw, dict):
            continue
        spec = {k: v for k, v in raw.items() if not k.startswith("_")}
        what = f"{spec.get('provider')}:{spec.get('model')}"
        if spec.get("provider") == "gemini" and spec.get("auth_mode") == "google_adc":
            ready = all((os.environ.get(v) or "").strip()
                        for v in ("VERTEX_PROJECT", "VERTEX_LOCATION"))
            rows.append((f.stem, what, "gcloud login + VERTEX_PROJECT/VERTEX_LOCATION",
                         ready, SUGGESTED.get(f.stem, "")))
            continue
        env = key_env_of(spec)
        ready = env is None or bool((os.environ.get(env) or "").strip())
        rows.append((f.stem, what, env, ready, SUGGESTED.get(f.stem, "")))
    return rows


def list_models(brief: bool = False) -> None:
    rows = model_rows()
    if brief:
        rows = [r for r in rows if r[0] in SUGGESTED] or rows
    width = max((len(r[0]) for r in rows), default=10)
    for name, what, env, ready, note in rows:
        mark = "ready" if ready else "no key"
        print(f"  {name:<{width}}  [{mark:^6}]  {what}")
        if note:
            print(f"  {'':<{width}}            {note}")
    if brief:
        print(f"\n  ...and {len(model_rows()) - len(rows)} more: {RUN} models")


def cmd_models(args) -> int:
    rule("Models you can use")
    print("Each is one file in model_configs/. Name it with --model.\n")
    list_models()
    rows = model_rows()
    needs = sorted({r[2] for r in rows if not r[3] and r[2]})
    if needs:
        print("\n'no key' means the variable it reads is not set. Put the key in "
              f"{KEY_FILE.name} (see the README), then run this again:")
        for env in needs:
            print(f"    {env}")
    print("\nCost differs by more than a hundredfold between models. Before a whole "
          "corpus:\n"
          f"    {RUN} estimate --model <name>          spends nothing\n"
          f"    {RUN} run --model <name> --only <id>   one interview, cents")
    print("\nmodel_configs/README.md explains every setting and how to add a model.")
    return 0


# --------------------------------------------------------------------------- #
# next — where am I? The default when no command is given
# --------------------------------------------------------------------------- #

def progress() -> list:
    """Every step of a normal run, done or not, as (label, done, detail, command).

    Reads file state only, never interview text, and never raises: this is what
    a researcher who has lost track runs, so a half-built project is the input
    it exists for, not an error.
    """
    steps = []

    def add(label, done, detail, command):
        steps.append((label, bool(done), detail, command))

    s, settings_problem = None, ""
    try:
        import settings as _settings
        s = _settings.load(SETTINGS)
    except Exception as e:                     # SettingsError, or anything odd
        settings_problem = str(e).splitlines()[0] if str(e) else type(e).__name__
    add("settings filled in", s is not None,
        rel(SETTINGS) if s else (settings_problem or "not filled in yet")[:90],
        f"{RUN} check")

    try:
        n_q = len([l for l in QUESTIONS.read_text(encoding="utf-8-sig").splitlines()
                   if l.strip() and not l.strip().startswith("#")])
    except OSError:
        n_q = 0
    add("research questions written", n_q, f"{rel(QUESTIONS)} ({n_q})" if n_q
        else f"{rel(QUESTIONS)}: one question per line", f"{RUN} check")

    readable, legacy = transcripts_present()
    add("interviews in transcripts/", readable and not legacy,
        f"{len(readable)} file(s)" + (f", {len(legacy)} to convert to .docx" if legacy else ""),
        f"{RUN} check")

    if s is None:
        return steps

    try:
        final, draft = study_config(s), draft_config(s)
    except SystemExit:                          # a title no folder name can be made from
        return steps
    a = read_approval_safe(s)
    add("coding frame drafted", final.exists() or draft.exists(),
        rel(final if final.exists() else draft), f"{RUN} questions --model <name>")
    approved = final.exists() and a.get("frame_sha256") == config_sha(final)
    add("coding frame approved", approved,
        "" if approved or not final.exists() else "edited since it was approved",
        f"{RUN} approve" + ("" if not final.exists() or draft.exists()
                            else " --force-reapprove"))
    n_prep = len(prepared_ids())
    add("transcripts prepared", n_prep and INTAKE_REPORT.exists(),
        f"{n_prep} prepared", f"{RUN} prepare")
    try:
        sp_ok = bool(a.get("speakers_sha256")) and a["speakers_sha256"] == speaker_table_sha()
    except Exception:
        sp_ok = False
    add("speakers confirmed", sp_ok, "", f"{RUN} speakers --confirm")

    root = ANALYSIS / study_dir(s).name
    coded = [d for d in sorted(root.glob("*/coded")) if any(d.glob("*.jsonl"))] \
        if root.is_dir() else []
    add("interviews coded", coded,
        ", ".join(d.parent.name for d in coded),
        f"{RUN} estimate --model <name>   then   {RUN} run --model <name> --only <id>")
    results = [d for d in sorted(root.glob("*/results")) if any(d.glob("*.docx"))] \
        if root.is_dir() else []
    add("workbook and analysis written", results,
        ", ".join(d.parent.name for d in results), f"{RUN} run --model <name>")
    return steps


def read_approval_safe(s: dict) -> dict:
    try:
        return read_approval(s)
    except (OSError, json.JSONDecodeError):
        return {}


def next_command(steps) -> str:
    for label, done, detail, command in steps:
        if not done:
            return command
    return f"{RUN} status"


def cmd_next(args) -> int:
    rule("Where you are")
    steps = progress()
    for i, (label, done, detail, command) in enumerate(steps, 1):
        print(f"  [{'x' if done else ' '}] {i}. {label:<30} {detail}")
    print(f"\nnext:  {next_command(steps)}")
    if any(not d for _, d, _, _ in steps[:3]):
        print(f"\n`{RUN} check` looks at each of these in detail and says how to fix it.")
    print(f"\nEvery command: {RUN} --help")
    return 0


# --------------------------------------------------------------------------- #
# questions / approve — the coding frame, and the one place a person reads it
# --------------------------------------------------------------------------- #

def cmd_questions(args) -> int:
    require_packages()
    if not QUESTIONS.exists():
        fail(f"{QUESTIONS.relative_to(HERE)} is missing. Write your research questions "
             f"there, one per line, then run this again.")
    s = load_settings()
    sdir = study_dir(s)
    draft, final = draft_config(s), study_config(s)
    if final.exists() and not args.force:
        fail(f"{final.relative_to(HERE)} already exists.\n\n"
             f"That is your approved coding frame. Re-generating it would change what "
             f"every count in your study means, and any interviews already coded under "
             f"it would no longer be comparable.\n\n"
             f"Pass --force if you mean to replace it.")
    sdir.mkdir(parents=True, exist_ok=True)

    cmd = ["normalize_guide.py", "--from-lines", QUESTIONS, "--settings", SETTINGS,
           "--study-id", study_dir(s).name, "--out", draft, "--force"]
    if args.no_definitions:
        cmd.append("--no-definitions")
    else:
        # Only when a model is named. Without --model the stage falls back to
        # its own default provider, and naming a guess here would report on a
        # config that is not the one about to be used.
        if args.model:
            cmd += ["--profile", args.model]
            require_model(args.model)
    stage(cmd)

    rule("Read this before approving it")
    show_frame(draft)
    print()
    print("These definitions decide what every count in your paper means. A wrong one")
    print("produces no error — it produces a confident wrong number.")
    print(f"\nEdit {draft.relative_to(HERE)} if anything is wrong, then:")
    print(f"\nnext:  {RUN} approve")
    return 0


def show_frame(cfg: Path) -> None:
    d = json.loads(cfg.read_text(encoding="utf-8"))
    guide = d.get("guide", {})
    items = guide.get("questions") or [q for sec in guide.get("sections", [])
                                       for q in sec.get("questions", [])]
    mode = (d.get("_provenance") or {}).get("definitions_mode", "model")
    print(f"\n{len(items)} question(s), as {'you wrote them' if mode == 'verbatim' else 'read from your file'}:\n")
    for q in items:
        print(f"  {q['id']}  {q.get('label', '')}")
        asked = q.get("as_asked", "")
        if asked:
            print(f"      your line   {asked}")
        definition = q.get("definition", "")
        if definition and definition != asked:
            print(f"      drafted     {definition}")
        for k in ("include", "exclude"):
            if q.get(k):
                print(f"      {k:<11} {q[k]}")
        print()
    if mode == "verbatim":
        print("  (--no-definitions: every definition is your own line. Nothing was invented.)")


def cmd_approve(args) -> int:
    s = load_settings()
    draft, final = draft_config(s), study_config(s)

    # Approving an ALREADY-approved config is the recovery path for the ordinary
    # thing a researcher does: read the frame, notice a definition is wrong, edit
    # studies/<study>/study.json, and find that the run refuses. Without this
    # branch every door is shut — `approve` says "already approved", `questions`
    # would replace the frame wholesale, and the flag named in the refusal
    # would do nothing at all.
    reapprove = final.exists() and not draft.exists()
    if reapprove and not args.force_reapprove:
        fail(f"{final.relative_to(HERE)} is already approved.\n\n"
             f"If you have EDITED it and want to approve the edited version:\n\n"
             f"    {RUN} approve --force-reapprove\n\n"
             f"Otherwise run `{RUN} prepare` next.")
    if not (draft.exists() or reapprove):
        fail(f"no draft at {draft.relative_to(HERE)} — run "
             f"`{RUN} questions` first.")
    source = final if reapprove else draft

    rule("The coding frame you are about to approve"
         if not reapprove else "The coding frame as it now stands")
    show_frame(source)
    import settings as _settings
    print(_settings.describe(s))

    print("\nWhat you are confirming:")
    print("  * these questions, in this order, with these identifiers;")
    print("  * these definitions as the rule for what belongs under each;")
    print("  * these categories as the buckets every count will fall into.")
    print("\nNone of it can be checked by software afterwards. A wrong definition")
    print("produces no error, and the numbers it produces will look exactly like")
    print("correct ones.")

    if not (args.yes or confirm("Have you read the frame above?", "yes")):
        print("\nNothing was changed.")
        return 1

    d = json.loads(source.read_text(encoding="utf-8"))
    d["review_status"] = "reviewed"
    d.pop("_comment", None)
    final.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if draft.exists():
        draft.unlink()

    # A re-approval keeps the speaker confirmation: it was about the transcripts
    # and the labels, which this command did not touch. Making the researcher
    # confirm them again for an unrelated edit is how a stop stops being read.
    write_approval(s, frame_sha256=config_sha(final),
                   frame_approved_questions=len(
                       d["guide"].get("questions")
                       or [q for sec in d["guide"].get("sections", [])
                           for q in sec.get("questions", [])]))
    print(f"\n{'re-approved' if reapprove else 'approved'} -> "
          f"{final.relative_to(HERE)}")
    print(f"  config sha256 {config_sha(final)[:16]}")
    if reapprove and read_approval(s).get("speakers_sha256"):
        print("\n  the speaker confirmation is unchanged — it was about the "
              "transcripts, not the frame")
        print(f"\nnext:  {RUN} run --model <name>")
    else:
        print(f"\nnext:  {RUN} prepare")
    return 0


# --------------------------------------------------------------------------- #
# prepare / speakers — who is who, and the second place a person has to look
# --------------------------------------------------------------------------- #

def cmd_prepare(args) -> int:
    require_packages()
    s = load_settings()
    cfg = study_config(s)
    if not cfg.exists():
        fail(f"no approved coding frame at {cfg.relative_to(HERE)} — run "
             f"`{RUN} questions` then `approve`.")
    readable, legacy = transcripts_present()
    if not readable:
        fail(f"no readable interviews in {TRANSCRIPTS.relative_to(HERE)}/. "
             f"Run `{RUN} check`.")
    PREPARED.mkdir(parents=True, exist_ok=True)

    cmd = ["prepare.py", "--in", TRANSCRIPTS, "--out", PREPARED,
           "--register", REGISTER, "--report", INTAKE_REPORT, "--tables", "--strict"]
    if args.roles:
        roles = Path(args.roles)
        if not roles.exists():
            fail(f"{roles} does not exist. One row per file:\n\n"
                 f"    file,respondent,interviewer\n"
                 f"    INT_01.docx,CZ01,Interviewer\n")
        cmd += ["--roles", roles]
    r = stage(cmd, study=cfg, check=False)

    rule("Who is who")
    data = json.loads(INTAKE_REPORT.read_text(encoding="utf-8")) if INTAKE_REPORT.exists() else {}

    # Before anything is shown, reconcile the folder with what was just read.
    swept = sweep_prepared(f["interview_id"] for f in data.get("files", []))
    if swept:
        print(f"removed {len(swept)} prepared transcript(s) whose source is no longer "
              f"in {TRANSCRIPTS.relative_to(HERE)}/:")
        for name in swept:
            print(f"    {name}")
        print("    Stage 1 reads the prepared folder, so leaving them there would "
              "have coded an interview\n    that is not in your corpus and that "
              "nothing below would have shown you.\n")
    guessed = data.get("guessed_from_volume", [])
    broken = [f["file"] for f in data.get("files", []) if f.get("problem")]

    if broken:
        print(f"{len(broken)} file(s) could not be read properly:")
        for f in data["files"]:
            if f.get("problem"):
                print(f"    {f['file']}: {f['problem']}")
        print()
    if guessed:
        print(f"{len(guessed)} file(s) had the respondent chosen by WHO SPOKE MOST:")
        for f in data["files"]:
            if f.get("why") == "volume":
                labels = ", ".join(f"{x['label']} ({x['char_share']:.0%})"
                                   for x in f["speakers"])
                print(f"    {f['file']}: chose {f['respondent']!r} — {labels}")
        print()
        print("That is the weakest signal there is, and it fails in the worst")
        print("direction: an interviewer reading out a long guide outweighs a terse")
        print("respondent, and picking the interviewer makes THEIR words the")
        print("admissible evidence for your whole corpus. No later stage can detect it.")
        print()
        print("Name the roles for those files and re-run:")
        print(f"    1. write {(WORK / 'roles.csv').relative_to(HERE)} with a header line")
        print("           file,respondent,interviewer")
        print("       and one row per file named above;")
        print(f"    2. {RUN} prepare --roles work/roles.csv")
        return 2
    if r.returncode:
        return r.returncode

    for f in data.get("files", []):
        labels = ", ".join(f"{x['label']}{' *' if x['label'] == f['respondent'] else ''}"
                           for x in f["speakers"])
        print(f"  {f['file']:<32} {f['interview_id']:<14} {labels}")
    print("\n  * = the respondent. Everything they said is quotable evidence;")
    print("      everything anyone else said is not.")
    print(f"\nnext:  {RUN} speakers --confirm")
    return 0


def cmd_speakers(args) -> int:
    s = load_settings()
    cfg = study_config(s)
    if not INTAKE_REPORT.exists():
        fail(f"run `{RUN} prepare` first.")
    data = json.loads(INTAKE_REPORT.read_text(encoding="utf-8"))

    rule("Confirm who is who")
    respondents, interviewers = set(), set()
    for f in data["files"]:
        for x in f["speakers"]:
            (respondents if x["label"] == f["respondent"] else interviewers).add(x["label"])
        print(f"  {f['file']:<32} respondent: {f['respondent']}")
    print(f"\n  respondent labels  {', '.join(sorted(respondents)) or '(none)'}")
    print(f"  everyone else      {', '.join(sorted(interviewers)) or '(none)'}")
    print("\nEverything the respondent said is quotable evidence. Everything anyone")
    print("else said is excluded from every count. If this table is wrong, every")
    print("figure in your results is drawn from the wrong person's words.")

    if not args.confirm:
        print("\nRun again with --confirm once you have checked it.")
        return 0
    if not (args.yes or confirm("Is this table right?", "yes")):
        print("\nNothing was changed.")
        return 1

    # This command is about to CHANGE study.json, which means it has to re-stamp
    # the frame hash afterwards or the next run would refuse. That re-stamp is
    # an approval, and this command never shows the frame — so it must first
    # establish that the frame it is about to bless is the one that was read.
    prior = read_approval(s)
    if not prior.get("frame_sha256"):
        fail("this coding frame has not been approved yet.\n\n"
             f"    {RUN} approve\n\n"
             "Confirming the speakers writes into the study config, so it would "
             "otherwise stamp an approval for a frame nobody has seen.")
    if prior["frame_sha256"] != config_sha(cfg):
        fail(f"{cfg.relative_to(HERE)} has changed since it was approved.\n\n"
             f"    approved  {prior['frame_sha256'][:16]}\n"
             f"    now       {config_sha(cfg)[:16]}\n\n"
             f"Read the frame again before confirming anything else:\n\n"
             f"    {RUN} approve --force-reapprove")

    # Write the confirmed labels into the study, so the second run is silent
    # rather than asking again — and so the judgement becomes a provenanced
    # config fact rather than something a person repeated from memory.
    d = json.loads(cfg.read_text(encoding="utf-8"))
    roles = d.setdefault("text", {}).setdefault("roles", {})
    roles["_comment"] = ("Confirmed with `analyze.py speakers --confirm`. These are "
                         "the labels a person checked against the speaker table; "
                         "every later stage uses them instead of re-guessing from "
                         "the label text.")
    roles["respondent"] = sorted(set(roles.get("respondent") or []) | respondents)
    roles["researcher"] = sorted(set(roles.get("researcher") or []) | interviewers)
    cfg.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_approval(s, frame_sha256=config_sha(cfg),
                   speakers_sha256=speaker_table_sha(),
                   speakers_confirmed_files=len(data["files"]))
    print(f"\nconfirmed. {cfg.relative_to(HERE)} now records the labels.")
    print(f"  config sha256 {config_sha(cfg)[:16]}")
    print(f"\nnext:  {RUN} estimate --model <name>     ({RUN} models lists them)")
    return 0


# --------------------------------------------------------------------------- #
# estimate / run / status — the part that spends money, and the recovery from it
# --------------------------------------------------------------------------- #

def guard_approvals(s: dict, cfg: Path) -> None:
    """Re-check what a person confirmed, and ask again if it has moved.

    Provenance a paper can cite, not a lock. Both SHAs are recomputed here; a
    mismatch says WHAT changed and sends you back to the stop that covered it,
    rather than surfacing as a refusal somebody has to diagnose.
    """
    a = read_approval(s)
    if not a.get("frame_sha256"):
        fail("this coding frame has not been approved.\n\n"
             f"    {RUN} approve")
    if a["frame_sha256"] != config_sha(cfg):
        fail(f"{cfg.relative_to(HERE)} has changed since it was approved.\n\n"
             f"    approved  {a['frame_sha256'][:16]}\n"
             f"    now       {config_sha(cfg)[:16]}\n\n"
             f"The coding frame decides what every count means, so the confirmation "
             f"does not carry over to a different one. Read the edited frame and "
             f"approve it:\n\n"
             f"    {RUN} approve --force-reapprove\n\n"
             f"Your speaker confirmation is kept — that was about the transcripts.")
    if not a.get("speakers_sha256"):
        fail("the speaker table has not been confirmed.\n\n"
             f"    {RUN} prepare\n"
             f"    {RUN} speakers --confirm")
    if a["speakers_sha256"] != speaker_table_sha():
        fail("the transcripts have changed since the speakers were confirmed — a "
             "file was added, removed or re-prepared.\n\n"
             "The confirmation was about a particular set of files and labels, so "
             "it does not carry over. Look at the table again:\n\n"
             f"    {RUN} prepare\n"
             f"    {RUN} speakers --confirm")


def cmd_estimate(args) -> int:
    require_packages()
    require_model_named(args, "estimate")
    s = load_settings()
    cfg = study_config(s)
    if not cfg.exists():
        fail(f"run `{RUN} questions` then `approve` first.")
    if not PREPARED.is_dir() or not any(PREPARED.glob("*.txt")):
        fail(f"run `{RUN} prepare` first.")
    require_model(args.model)
    out = out_root(s, args.model)
    rule(f"What a run with {model_key(args.model)} would send")
    print("No generation call is made and nothing is charged.\n")
    stage(["code_interviews.py", "--transcripts", PREPARED, "--out", out / "coded",
           "--register", REGISTER, "--profile", args.model, "--dry-run"], study=cfg)
    print("\nRun ONE interview before the corpus:")
    print(f"    {RUN} run --model {args.model} --only <interview id>")
    return 0


def cmd_run(args) -> int:
    require_packages()
    require_model_named(args, "run")
    s = load_settings()
    cfg = study_config(s)
    if not cfg.exists():
        fail(f"run `{RUN} questions` then `approve` first.")
    if not PREPARED.is_dir() or not any(PREPARED.glob("*.txt")):
        fail(f"run `{RUN} prepare` first.")
    require_model(args.model)
    guard_approvals(s, cfg)

    out = out_root(s, args.model)
    coded, reports, results = out / "coded", out / "reports", out / "results"
    out.mkdir(parents=True, exist_ok=True)

    rule(f"Stage 1 — coding with {model_key(args.model)}")
    cmd = ["code_interviews.py", "--transcripts", PREPARED, "--out", coded,
           "--register", REGISTER, "--profile", args.model]
    if args.only:
        cmd += ["--only", args.only]
    if args.scope:
        cmd += ["--scope", args.scope]
    # Passed on only when given, so a run without them builds exactly the
    # command it always did. getattr, so a caller that builds its own Namespace
    # need not know these exist.
    # Windows of 8000 and a gap round are stage 1's defaults;
    # --whole and --no-gaps are how a run turns them off.
    if getattr(args, "window", None) is not None:
        cmd += ["--window", args.window]
    if getattr(args, "whole", False):
        cmd.append("--whole")
    if getattr(args, "fill_gaps", False):
        cmd.append("--fill-gaps")
    if getattr(args, "no_gaps", False):
        cmd.append("--no-gaps")
    if getattr(args, "gap_min_tokens", None) is not None:
        cmd += ["--gap-min-tokens", args.gap_min_tokens]
    if getattr(args, "retry_empty", None) is not None:
        cmd += ["--retry-empty", args.retry_empty]
    if args.force:
        cmd.append("--force")
    stage(cmd, study=cfg)
    stamp_manifest(coded, s, cfg)
    if next(coded.glob("*.jsonl"), None) is None:
        return nothing_coded(coded, args.model)

    rule("Stage 2 — validating the records")
    stage(["validate.py", coded, "--transcripts", PREPARED,
           "--merge", out / "all_findings.csv"], study=cfg, check=False)

    rule("Stage 3 — the workbook")
    stage(["report.py", coded, "--transcripts", PREPARED, "--out", reports],
          study=cfg)

    rule("Stage 4 — the Results document")
    # check=False: stage 4 refuses outright when NOTHING was verified, which is
    # a result about the run rather than a failure of it. The workbook and the
    # per-interview reports are already written and are worth having either way.
    syn_rc = stage(["synthesize.py", reports, "--out", results,
                    "--profile", args.model], study=cfg, check=False).returncode

    rule("What you have")
    workbook = next(reports.glob("*_summary_table.xlsx"), None)
    analysis = next(results.glob("*.docx"), None) if results.is_dir() else None
    print(f"  Excel workbook           "
          f"{workbook.relative_to(HERE) if workbook else 'NOT WRITTEN'}")
    print(f"  Word analysis            "
          f"{analysis.relative_to(HERE) if analysis else 'NOT WRITTEN'}")
    print(f"  per-interview reports    {reports.relative_to(HERE)}")
    print(f"  coded records            {coded.relative_to(HERE)}")
    if analysis is not None and syn_rc:
        # The file exists, so the `analysis is None` branch below stays silent —
        # and a Results document whose grouping calls all failed would be listed
        # here as a finished deliverable with nothing said about it. A non-zero exit
        # from a stage that still wrote its output means degraded, not absent.
        print(f"\n  ! Stage 4 finished with exit {syn_rc}: that document is INCOMPLETE.")
        print("    The reason is printed above and is written into the document's")
        print("    first page. Its counts and quotations are real; some or all of")
        print("    the analytical text is missing. Do not circulate it as final.")
    if analysis is None:
        print(f"\n  ! Stage 4 did not write an analysis (exit {syn_rc}). The reason is")
        print("    printed above — most often that no quotation could be verified,")
        print("    which the workbook's 'Run integrity' sheet quantifies. The workbook")
        print("    and the per-interview reports are still there.")
    left = left_incomplete(coded)
    if left:
        # Stages 2-4 each say so too, but scrolled past; this is the last screen.
        opts = "".join(f" {flag} {val}" for flag, val in (
            ("--window", getattr(args, "window", None)),
            ("--scope", getattr(args, "scope", None)),
            ("--gap-min-tokens", getattr(args, "gap_min_tokens", None)),
            ("--retry-empty", getattr(args, "retry_empty", None))) if val is not None)
        opts += " --whole" if getattr(args, "whole", False) else ""
        opts += " --fill-gaps" if getattr(args, "fill_gaps", False) else ""
        opts += " --no-gaps" if getattr(args, "no_gaps", False) else ""
        print(f"\n  ! {len(left)} interview(s) are NOT in the workbook or the analysis: "
              f"{', '.join(left)}.")
        print("    A call to the model failed and their coding did not finish, so every")
        print("    count above is over the interviews that did. Finish each, then the")
        print("    workbook and the analysis are rebuilt with it:")
        for iid in left:
            print(f"\n      {RUN} run --model {args.model}{opts} --only {iid}")
    print("\n  Read the 'Run integrity' sheet of the workbook first: it says how much")
    print("  of this was checked against a transcript, and whether any column you are")
    print("  about to count is the same value in every row.")
    print(f"\nnext:  {RUN} status")
    return 0


def left_incomplete(coded: Path) -> list:
    """Interviews this coded folder holds only a partial coding of: an
    <id>.jsonl.incomplete with no finished <id>.jsonl beside it. The same rule as
    core.incomplete_codings, restated because the wrapper does not import core
    (importing it loads a study, and the wrapper runs before one exists)."""
    if not coded.is_dir():
        return []
    done = {re.sub(r"(\.repaired)+$", "", f.stem) for f in coded.glob("*.jsonl")
            if not f.name.startswith((".", "_"))}
    left = {f.name[:-len(".jsonl.incomplete")] for f in coded.glob("*.jsonl.incomplete")
            if not f.name.startswith((".", "_"))}
    return sorted(left - done)


def nothing_coded(coded: Path, model: str) -> int:
    """Stage 1 wrote no records at all. Stop here, saying so in plain language.

    Every later stage ends in `no files matched` and stage 3 exits non-zero, so
    the wrapper's own last words would be a bare exit code — throwing away the
    diagnosis stage 1 just printed and leaving a novice to work out from an
    empty folder that the model, not the pipeline, is what failed. A run that
    codes nothing is a result about the model, and it is the commonest result on
    a reasoning model whose output cap is too low to reach its first record.
    """
    rule("Nothing was coded")
    print("The model returned no usable record for any interview, so there is no\n"
          "workbook and no analysis to write. The reason is printed above, per\n"
          "interview, by the coding stage — this is a result about the model, not\n"
          "a failure of the pipeline.\n")
    try:
        d = json.loads((coded / "_run_manifest.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        d = {}
    for r in d.get("interviews") or []:
        print(f"  {r.get('interview_id')}: {r.get('outcome') or 'no outcome recorded'}")
    raw = sorted(coded.glob("*.raw.txt"))
    if raw:
        print("\n  What the model actually sent is kept, unparsed and never counted:")
        for f in raw:
            print(f"      {rel(f)}")
    print(f"\n  manifest    {rel(coded / '_run_manifest.json')}")
    try:                          # the real path, so a renamed folder cannot drift
        import providers as pv
        cfg_path = rel(pv.load_profile(model)[1])
    except Exception:
        cfg_path = f"{model}.json"
    print(f"  config      {cfg_path}")
    print("\nIf the cap was reached while the model was still reasoning, raise\n"
          "`max_tokens` in that config. The cap is a ceiling, not a charge — only\n"
          "tokens actually generated are billed. Lowering the model's reasoning\n"
          "instead changes the model under test, so record it if you do.\n"
          "\nNo interview file was written, so nothing is skipped on a re-run:\n"
          f"\n    {RUN} run --model {model}"
          + (" --only <interview id>" if len(d.get("interviews") or []) == 1 else ""))
    return 1


def stamp_manifest(coded: Path, s: dict, cfg: Path) -> None:
    """Record what was confirmed, beside what was produced."""
    man = coded / "_run_manifest.json"
    if not man.exists():
        return
    try:
        d = json.loads(man.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    a = read_approval(s)
    d["approval"] = {
        "frame_sha256": a.get("frame_sha256"),
        "speakers_sha256": a.get("speakers_sha256"),
        "_what": ("The coding frame and the speaker table a person confirmed before "
                  "this run. Records that a yes was given and what it was given "
                  "about; not that it was informed, which is unobservable."),
    }
    man.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cmd_status(args) -> int:
    s = load_settings()
    root = ANALYSIS / study_dir(s).name
    expected = sorted(p.stem for p in PREPARED.glob("*.txt")) if PREPARED.is_dir() else []
    rule(f"{s['title']}")
    if not expected:
        print(f"  no prepared transcripts — run `{RUN} prepare`")
        return 0
    print(f"  {len(expected)} prepared interview(s)\n")
    if not root.is_dir():
        print(f"  nothing coded yet.\n\n  next:  {RUN} run --model <name>")
        return 0

    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        coded = model_dir / "coded"
        done = sorted(p.stem for p in coded.glob("*.jsonl")
                      if not p.name.endswith(".repaired.jsonl"))
        missing = [i for i in expected if i not in done]
        man = coded / "_run_manifest.json"
        model = "(no manifest)"
        if man.exists():
            try:
                d = json.loads(man.read_text(encoding="utf-8"))
                model = f"{d.get('provider')}:{d.get('model')}"
            except (json.JSONDecodeError, OSError):
                pass
        print(f"  {model_dir.name}")
        print(f"      {len(done)} of {len(expected)} coded   {model}")
        if missing:
            print(f"      missing: {', '.join(missing[:8])}"
                  + ("..." if len(missing) > 8 else ""))
            print(f"      finish:  {RUN} run --model {model_dir.name}")
        else:
            wb = next((model_dir / "reports").glob("*_summary_table.xlsx"), None) \
                if (model_dir / "reports").is_dir() else None
            doc = next((model_dir / "results").glob("*.docx"), None) \
                if (model_dir / "results").is_dir() else None
            print(f"      workbook: {wb.relative_to(HERE) if wb else 'not built'}")
            print(f"      analysis: {doc.relative_to(HERE) if doc else 'not built'}")
        print()
    return 0


# --------------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    """Run one command, and turn every way it can end into plain language.

    A researcher who does not program cannot read a traceback, and should not
    have to: Ctrl-C is a normal way to stop a long run, and an unexpected error
    is reported in one paragraph with the details saved to a file.
    """
    console_safe()
    if sys.version_info < (3, 9):
        print(f"This needs Python 3.9 or newer; this is {sys.version.split()[0]}.\n"
              f"The README's Install section says where to get it.", file=sys.stderr)
        return 1
    global _KEYS
    _KEYS = load_key_file()
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("\n\nStopped. Everything that had finished is kept: an interview "
              "already coded is\nskipped next time, so running the same command "
              "again carries on from here.", file=sys.stderr)
        return 130
    except Exception as e:                      # SystemExit is not an Exception
        where = save_last_error()
        print(f"\nSomething unexpected went wrong: {type(e).__name__}: {e}\n",
              file=sys.stderr)
        print("If the message names a file, check that it is not open in another "
              "program\n(Excel, Word) and that the folder can be written to, then "
              "run the command again.", file=sys.stderr)
        if where is not None:
            print(f"The technical details are in {rel(where)} — include that file "
                  f"if you report\nthis. Nothing already coded was lost.", file=sys.stderr)
        return 1


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="analyze.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # --study on every subcommand, via a parent parser, so it can be written
    # after the command like every other flag.
    ap.add_argument("--version", action="version", version=f"VeriQualTool {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--study", metavar="PATH", default=None,
                        help="use this study folder instead of the one named in "
                             "research/study_settings.json — a comparison arm, say. "
                             "It keys the output folder too, so two studies never "
                             "share one")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("next", parents=[common],
                       help="where am I, and what do I run next? (the default)")
    p.set_defaults(fn=cmd_next)

    p = sub.add_parser("check", parents=[common], help="is everything ready? spends nothing")
    p.add_argument("--model", help="also check this model config resolves")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("models", parents=[common],
                       help="the models you can use, and which have a key set")
    p.set_defaults(fn=cmd_models)

    p = sub.add_parser("questions", parents=[common], help="research questions -> a draft coding frame")
    p.add_argument("--no-definitions", action="store_true",
                   help="use each line literally; invent nothing and call no model")
    p.add_argument("--model", help="model config to draft the definitions with")
    p.add_argument("--force", action="store_true",
                   help="replace an already-approved coding frame")
    p.set_defaults(fn=cmd_questions)

    p = sub.add_parser("approve", parents=[common], help="read the coding frame, then confirm it")
    p.add_argument("--yes", action="store_true",
                   help="skip the typed confirmation — for scripted runs only")
    p.add_argument("--force-reapprove", action="store_true",
                   help="approve a frame that was edited after being approved")
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("prepare", parents=[common], help="number the transcripts and show the speakers")
    p.add_argument("--roles", help="work/roles.csv: file,respondent,interviewer")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("speakers", parents=[common], help="confirm who is the respondent in each file")
    p.add_argument("--confirm", action="store_true", help="write the confirmation")
    p.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    p.set_defaults(fn=cmd_speakers)

    p = sub.add_parser("estimate", parents=[common], help="what a run would send. Spends nothing")
    p.add_argument("--model", help="a name in model_configs/ — see `analyze.py models`")
    p.set_defaults(fn=cmd_estimate)

    p = sub.add_parser("run", parents=[common], help="code, validate, report and write up")
    p.add_argument("--model", help="a name in model_configs/ — see `analyze.py models`")
    p.add_argument("--only", help="one interview, by id or file name")
    p.add_argument("--scope", default=None, metavar="each|UNIT[,UNIT...]",
                   help="code each interview in several focused calls instead of one. "
                        "'each' sends one call per question (or per section, if your "
                        "guide has them). Costs N times the input tokens and usually "
                        "returns more findings; output is whatever the model returns")
    p.add_argument("--window", type=int, default=None, metavar="CHARS",
                   help="code each transcript in windows of whole turns, about CHARS "
                        "characters each, one call per window (default 8000). Long "
                        "interviews get more calls instead of thinner coverage. See "
                        "code_interviews.py --help for how to choose a size")
    p.add_argument("--whole", action="store_true",
                   help="send each transcript in one call instead of windows")
    p.add_argument("--fill-gaps", action="store_true",
                   help="after each coding, ask the model about the stretches of "
                        "respondent speech no quote lies in: code each one, or dismiss "
                        "it as not substantive. On by default; --no-gaps skips it")
    p.add_argument("--no-gaps", action="store_true",
                   help="skip that gap round")
    p.add_argument("--gap-min-tokens", type=int, default=None, metavar="N",
                   help="the shortest stretch the gap round lists, in tokens (default 40)")
    p.add_argument("--retry-empty", type=int, default=None, metavar="N",
                   help="ask a call that came back empty again, up to N more times "
                        "(default 0: never)")
    p.add_argument("--force", action="store_true", help="recode interviews already done")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", parents=[common], help="what is coded, what is missing, what to run")
    p.set_defaults(fn=cmd_status)

    args = ap.parse_args(argv)
    set_study_override(getattr(args, "study", None))
    if not args.cmd:
        # No command is the commonest thing a researcher who has lost their
        # place types. Tell them where they are rather than printing the help.
        return cmd_next(args)
    return args.fn(args)

if __name__ == "__main__":
    sys.exit(main())
