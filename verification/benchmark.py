#!/usr/bin/env python3
"""
benchmark.py — code a benchmark corpus and compare it with its human coding.

    python3 verification/benchmark.py
        the corpora, and whether each is ready to run

    python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b --show
        print every command a run would make, and make none

    python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b --pilot IP4
        one interview first — cents, and it catches a model that cannot code at all

    python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b
        the whole corpus

    python3 verification/benchmark.py bologna --model gemini-3.1-pro --model openrouter-gemma-4-31b
        two models, one table

    python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b \
            --batch 2026-09-29 --compare-only
        the comparison again over a batch already coded: no model is called

Works the same on Windows, macOS and Linux, and runs from any folder.

What a run is
-------------
The configuration the Bologna screen chose, applied the same way to every corpus
so that no corpus gets a configuration picked from its own results:

    for each model, --replicates times (default 2):
        1. code every interview in windows of --window characters (default 8000;
           --whole sends each interview in one call instead);
        2. a gap round derived from that coding: the model is shown the stretches
           of respondent speech no quote covers and codes or dismisses each one
           (--no-gaps skips it);
    then ONE comparison against the human coding, every configuration an arm,
    its replicates pooled per interview — and read once more as a union: which
    of the coder's segments every replicate found, and what they find together.

Why a batch
-----------
The same model id, served on different days, has drifted by about five points of
coverage on the Bologna corpus with nothing else changed. Arms are therefore
comparable only within one sitting. Every folder a run writes goes under

    analysis/<study>/benchmark/<batch>/

and the batch defaults to TODAY'S DATE. The same command again on the same day
resumes: stage 1 skips an interview already coded, so an interrupted run carries
on. The same command tomorrow starts a new batch instead of quietly pooling two
days into one arm. To finish an older batch, name it: --batch 2026-09-28.

More than one comparison of a batch
----------------------------------
The comparison is a reading of the codings, and a batch can be read more than
once without coding anything again: --compare-only. Each reading that departs
from the default writes files of its own, so none replaces another:

    compare.txt, arms.csv, per_interview.csv              the default
    compare-exact.txt, ...                                --exact-reference
    compare-overlap30.txt, ...                            --min-overlap 0.3

--exact-reference leaves an edited human quotation unlocated instead of
anchoring it at its verbatim runs (METHODS.md §3). Report both where the
reference has many.

What it never does
------------------
It reads no transcript and prints no quotation: it hands each stage its folders
and shows what the stages print. The comparison's tables are counts, shares and
agreement figures; the files it writes under analysis/ are gitignored.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # verification/
ROOT = HERE.parent                               # the project root
# The pipeline's modules are siblings in the project root. Python puts the
# script's own folder on the import path, not the working directory.
sys.path.insert(0, str(ROOT))

import analyze as az                             # noqa: E402  (after the path fix)
import providers as pv                           # noqa: E402

DEFAULT_WINDOW = 8000
DEFAULT_REPLICATES = 2

# Article batches: the runs a paper reports. Named article-<date>, fingerprinted
# when they start, frozen while they run, and listed in one index.
ARTICLE_PREFIX = "article-"
ARTICLE_INDEX = Path("analysis") / "article_index.json"
# Not part of the pipeline a run executes, so a change to them does not unfreeze
# an article batch: the test suites, and the docs.
NOT_PIPELINE = re.compile(r"^(fixtures_test.*|wrapper_test|selfcheck)\.py$")


# --------------------------------------------------------------------------- #
# The corpora: one folder each, described by its benchmark.json
# --------------------------------------------------------------------------- #

class Corpus:
    """One verification/<name>/ folder, read from its benchmark.json."""

    def __init__(self, folder: Path, doc: dict):
        self.name = folder.name
        self.folder = folder
        self.doc = doc
        self.title = str(doc.get("title") or folder.name)
        self.study = folder / str(doc.get("study") or "")
        self.prepared = folder / str(doc.get("prepared") or "prepared")
        self.register = folder / str(doc.get("register") or "register.csv")
        self.pilot = doc.get("pilot")

    def ids(self) -> list:
        """Prepared interview ids — file names only, never their text."""
        return sorted(p.stem for p in self.prepared.glob("*.txt")) \
            if self.prepared.is_dir() else []

    def problems(self) -> list:
        out = []
        if not self.doc.get("study") or not self.study.is_file():
            out.append(f"no study config at {rel(self.study)}")
        if not self.ids():
            out.append(f"no prepared transcripts in {rel(self.prepared)} — the corpus "
                       f"README says how to set it up")
        if not self.register.is_file():
            out.append(f"no register at {rel(self.register)}")
        return out

    def study_id(self) -> str:
        try:
            d = json.loads(self.study.read_text(encoding="utf-8"))
            return str((d.get("study") or {}).get("id") or self.study.parent.name)
        except (OSError, json.JSONDecodeError):
            return self.study.parent.name


def rel(p) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def corpora() -> dict:
    out = {}
    for f in sorted(HERE.glob("*/benchmark.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as e:
            doc = {"_unreadable": str(e)}
        out[f.parent.name] = Corpus(f.parent, doc if isinstance(doc, dict) else {})
    return out


def list_corpora() -> int:
    az.rule("Benchmark corpora")
    for name, c in corpora().items():
        probs = c.problems()
        print(f"  {name:<14} {'ready' if not probs else 'NOT READY'}   {c.title}")
        if probs:
            for p in probs:
                print(f"  {'':<14}   - {p}")
        else:
            print(f"  {'':<14}   {len(c.ids())} prepared interviews")
    print("\nEach folder's README.md says what the corpus is and how to set it up.")
    print(f"\n  {az.python_cmd()} verification/benchmark.py <corpus> --model <name> --show")
    return 0


# --------------------------------------------------------------------------- #
# Provenance of an article batch: what produced it, and that it did not change
# --------------------------------------------------------------------------- #

def sha256_of(path) -> "str | None":
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None


def corpus_sha(folder: Path) -> "str | None":
    """corpus_sha.py's digest, computed the same way so the two can be compared."""
    if not folder.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(folder.glob("*.txt")):
        h.update(f.name.encode("utf-8"))
        h.update(f.read_bytes())
    return h.hexdigest()


def reference_file(corpus: Corpus) -> "Path | None":
    """The human coding the comparison reads, as the study config names it."""
    try:
        ref = (json.loads(corpus.study.read_text(encoding="utf-8"))
               .get("reference") or {}).get("path")
    except (OSError, json.JSONDecodeError):
        return None
    return (corpus.study.parent / ref).resolve() if ref else None


def profile_path(model) -> "Path | None":
    """The model config a name resolves to — load_profile's lookup, without its
    $VAR expansion, which needs an environment a hash does not."""
    p = Path(model)
    for c in (p, pv.PROFILE_DIR / p.name, pv.PROFILE_DIR / f"{p.name}.json"):
        if c.is_file():
            return c.resolve()
    return None


def pipeline_files() -> list:
    """Every file a run executes or reads as instructions. The test suites are
    not among them: a test changed mid-batch changes nothing that was run."""
    files = [p for p in ROOT.glob("*.py") if not NOT_PIPELINE.match(p.name)]
    files.append(HERE / "benchmark.py")
    for sub in ("prompt_tmpl", "locales"):
        files += [p for p in (ROOT / sub).rglob("*") if p.is_file()]
    if (ROOT / "prompt_shas.json").is_file():
        files.append(ROOT / "prompt_shas.json")
    return sorted(set(p.resolve() for p in files))


def fingerprint(corpus: Corpus, models) -> dict:
    """Hashes of everything an article batch's figures depend on.

    Taken when the batch starts and again whenever it is resumed. A batch whose
    code, configs, reference or transcripts changed half-way is two batches
    under one name, and its arms are not comparable — so it refuses to resume.
    """
    ref = reference_file(corpus)
    return {
        "pipeline": {rel(p): sha256_of(p) for p in pipeline_files()},
        "profiles": {m: sha256_of(profile_path(m)) for m in models},
        "study_config": sha256_of(corpus.study),
        "benchmark_json": sha256_of(corpus.folder / "benchmark.json"),
        "reference": sha256_of(ref) if ref else None,
        "register": sha256_of(corpus.register),
        "corpus": corpus_sha(corpus.prepared),
    }


def fingerprint_changes(old: dict, new: dict) -> list:
    """What differs between two fingerprints, by name only."""
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) or isinstance(b, dict):
            a, b = a or {}, b or {}
            out += [f"{k}: {f}" for f in sorted(set(a) | set(b)) if a.get(f) != b.get(f)]
        elif a != b:
            out.append(k)
    return out


def git_state(paths) -> dict:
    """The commit a batch ran from, and which of ITS files differ from it."""
    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True,
                               text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "uncommitted": None, "why": "not a git checkout"}
    names = sorted({rel(p) for p in paths if p})
    st = git("status", "--porcelain", "--untracked-files=all", "--", *names) or ""
    return {"commit": commit, "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted": [line[3:] for line in st.splitlines() if line.strip()]}


def article_paths(corpus: Corpus, models) -> list:
    """The files whose committed state an article batch must run from."""
    return (pipeline_files() + [profile_path(m) for m in models]
            + [corpus.study, corpus.folder / "benchmark.json"])


def update_index(root: Path, corpus: Corpus, models, status: str, **extra) -> None:
    """One line per article batch in analysis/article_index.json: where it is,
    what it ran, and whether it has been compared yet."""
    p = ROOT / ARTICLE_INDEX
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        doc = {}
    doc.setdefault("_what", "Article batches: the runs a paper reports. Written by "
                            "verification/benchmark.py --article; each folder's batch.json "
                            "holds its full provenance.")
    now = datetime.datetime.now().isoformat(timespec="seconds")
    e = doc.setdefault("batches", {}).setdefault(root.as_posix(), {"started": now})
    e.update({"corpus": corpus.name, "study": corpus.study_id(), "folder": root.as_posix(),
              "models": list(models), "status": status, "updated": now, **extra})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_article_mark(root: Path, corpus: Corpus, args, tag: str) -> None:
    """ARTICLE.md beside the results: what this folder is, readable without tools."""
    try:
        rec = json.loads((ROOT / root / "batch.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        rec = {}
    art = rec.get("article") or {}
    git = art.get("git") or {}
    fp = art.get("fingerprint") or {}
    lines = [
        f"# Article batch — {corpus.title}", "",
        "These results were produced for publication by `verification/benchmark.py "
        "--article`. Every folder beside this file was coded in this batch, from the "
        "commit below, with the code, configs, reference and transcripts frozen: the "
        "batch refuses to resume if any of them changes.", "",
        f"- batch: `{root.as_posix()}`",
        f"- started: {rec.get('started')}; resumed: {', '.join(rec.get('resumed') or []) or 'never'}",
        f"- git commit: `{git.get('commit')}` on `{git.get('branch')}`"
        + (f" — **uncommitted at start: {', '.join(git['uncommitted'])}**"
           if git.get("uncommitted") else " (clean)"),
        f"- models: {', '.join(rec.get('models') or [])}",
        f"- replicates: {rec.get('replicates')}; window: {rec.get('window')}; "
        f"gap round: {rec.get('gap_round')}",
        f"- interviews: " + (f"a declared subset of {len(rec['subset'])}: "
                             f"{', '.join(rec['subset'])}" if rec.get("subset")
                             else "all prepared"),
        f"- transcripts sha256: `{fp.get('corpus')}`",
        f"- human reference sha256: `{fp.get('reference')}`",
        f"- study config sha256: `{fp.get('study_config')}`", "",
        "Readings of this batch (each a comparison against the human coding):", ""]
    for c in rec.get("comparisons") or []:
        lines.append(f"- `{c.get('output')}` — {c.get('at')}")
    lines += ["", "The human coding is the reference for every figure. The arms table's "
                  "baseline arm is only the arm the others are paired against, not a "
                  "reference."]
    (ROOT / root / "ARTICLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# The plan: every command, built before anything runs
# --------------------------------------------------------------------------- #

def reading(min_overlap=None, exact_reference=False) -> str:
    """The suffix of a comparison's files: '' for the default reading of a
    batch, and a name of its own for every other, so none overwrites another."""
    return (("-exact" if exact_reference else "")
            + (f"-overlap{round(100 * min_overlap)}" if min_overlap is not None else ""))


def plan(corpus: Corpus, models, replicates=DEFAULT_REPLICATES, window=DEFAULT_WINDOW,
         gaps=True, only=None, batch=None, min_overlap=None, exact_reference=False,
         subset=None):
    """[(kind, label, argv)] — the whole run, in order, and the batch folder.

    Paths are relative to the project root, which is where every stage runs, so
    the commands printed are the commands a person could type.
    """
    batch = batch or datetime.date.today().isoformat()
    tag = batch + (f"-pilot-{only}" if only else "")
    root = Path("analysis") / corpus.study_id() / "benchmark" / tag
    cfg = f"w{window}" if window else "whole"
    common = ["--transcripts", rel(corpus.prepared), "--register", rel(corpus.register)]
    # Both named explicitly, never left to stage 1's defaults: the batch record
    # and the printed commands then say what ran whatever the defaults become.
    # A declared subset limits every coding step to those interviews; the
    # comparison then reads only interviews every folder coded.
    shape = (["--window", str(window)] if window else ["--whole"]) \
        + (["--only", only] if only else []) \
        + ([a for i in (subset or []) if not only for a in ("--only", i)])

    steps, arms = [], []
    for model in models:
        key = az.model_key(model)
        base, filled = [], []
        for r in range(1, replicates + 1):
            out = (root / f"{key}-{cfg}-r{r}").as_posix()
            # --no-gaps: the gap round runs as its own step into its own folder,
            # so the coding before it survives as an arm of its own.
            steps.append(("code", f"{key}, {cfg}, replicate {r}",
                          ["code_interviews.py", *common, "--profile", model, *shape,
                           "--no-gaps", "--out", out]))
            base.append(out)
            if gaps:
                gout = (root / f"{key}-{cfg}-gaps-r{r}").as_posix()
                # The same --window as the coding it fills: a gap call repeats the
                # call that made the coding, and stage 1 warns when they differ.
                steps.append(("gaps", f"{key}, {cfg}, replicate {r}, gap round",
                              ["code_interviews.py", *common, "--profile", model, *shape,
                               "--fill-gaps-only", out, "--out", gout]))
                filled.append(gout)
        arms.append((f"{key}-{cfg}", base))
        if gaps:
            arms.append((f"{key}-{cfg}-gaps", filled))

    compare = ["compare.py", "--transcripts", rel(corpus.prepared), "--reference"]
    if min_overlap is not None:
        compare += ["--min-overlap", str(min_overlap)]
    if exact_reference:
        compare.append("--exact-reference")
    for label, folders in arms:
        compare += ["--arm", f"{label}={','.join(folders)}"]
    tag = reading(min_overlap, exact_reference)
    compare += ["--baseline", arms[0][0],
                "--arms-csv", (root / f"arms{tag}.csv").as_posix(),
                "--per-interview", (root / f"per_interview{tag}.csv").as_posix()]
    steps.append(("compare", "comparison with the human coding", compare))
    return steps, root


def shown(argv, study: Path) -> str:
    """One command as it would be typed, on this platform."""
    def q(a):
        a = str(a)
        return f'"{a}"' if any(c in a for c in " ;&|()<>*?'") else a
    prefix = (f"$env:STUDY_CONFIG=\"{rel(study)}\"; " if os.name == "nt"
              else f"STUDY_CONFIG={rel(study)} ")
    return prefix + " ".join([az.python_cmd()] + [q(a) for a in argv])


# --------------------------------------------------------------------------- #
# Running it
# --------------------------------------------------------------------------- #

def run_step(argv, study: Path, log: Path = None) -> int:
    env = {**os.environ, "STUDY_CONFIG": str(study.resolve())}
    env.setdefault("PYTHONIOENCODING", ":replace")
    cmd = [sys.executable, str(ROOT / argv[0])] + [str(a) for a in argv[1:]]
    if log is None:
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode
    # The comparison is the result, so it is kept as well as shown.
    log.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as p, \
            open(log, "w", encoding="utf-8") as fh:
        for line in p.stdout:
            sys.stdout.write(line)
            fh.write(line)
    return p.returncode


def read_batch_record(root: Path) -> dict:
    try:
        return json.loads((ROOT / root / "batch.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_batch_record(root: Path, corpus: Corpus, args, steps, article=None) -> None:
    """What this batch was asked to do, beside what it produced."""
    p = ROOT / root / "batch.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = read_batch_record(root)
    doc = {
        # Present on article batches only: the commit, the fingerprint taken
        # when the batch started, and every resume's re-check of it.
        **({"article": article} if article else {}),
        "corpus": corpus.name,
        "study_config": rel(corpus.study),
        "models": list(args.model),
        "replicates": args.replicates,
        "window": None if args.whole else args.window,
        "gap_round": not args.no_gaps,
        "only": args.pilot_id,
        "subset": args.subset_ids,
        "started": prev.get("started") or datetime.datetime.now().isoformat(timespec="seconds"),
        "resumed": (prev.get("resumed") or []) + (
            [datetime.datetime.now().isoformat(timespec="seconds")] if prev else []),
        "commands": [shown(a, corpus.study) for _, _, a in steps],
        # Every comparison made of this batch so far; see record_comparison.
        "comparisons": prev.get("comparisons") or [],
        "_what": ("Written by verification/benchmark.py. Every folder beside this file "
                  "was coded in this batch; arms are comparable only within one."),
    }
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def coded_count(argv) -> tuple:
    """(interviews with a finished coding in a step's --out, interviews it was
    asked for). File names only. A step can exit 0 and code nothing: one
    interview whose every call failed is not a host that is down, so stage 1
    carries on, and the folder is found empty only by the comparison."""
    try:
        out = ROOT / argv[argv.index("--out") + 1]
        tr = ROOT / argv[argv.index("--transcripts") + 1]
    except (ValueError, IndexError):
        return 0, 0
    only = [argv[i + 1] for i, a in enumerate(argv) if a == "--only"]
    want = len(only) if only else len(list(tr.glob("*.txt")))
    return len(list(out.glob("*.jsonl"))) if out.is_dir() else 0, want


def run_parallel(steps, study: Path, root: Path) -> list:
    """Run each model's steps in order, the models side by side.

    One sitting is what makes arms comparable, and eight models one after
    another on a 58-interview corpus is not one sitting. Each model is its own
    endpoint with its own rate limits, so running them together costs nothing
    in comparability and saves most of the wall-clock. A model's steps stay in
    order: its gap round reads the coding before it. Each step's output goes to
    logs/<step>.log; the console gets one line per step started and finished.
    A model that fails stops at that step; the others carry on.

    Returns [(label, returncode, log)] for every step that ran.
    """
    groups: dict = {}
    for kind, label, argv in steps:
        model = argv[argv.index("--profile") + 1]
        groups.setdefault(model, []).append((label, argv))
    logs = ROOT / root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    done, lock = [], threading.Lock()
    procs, stopping = [], threading.Event()

    def say(msg):
        with lock:
            print(f"  {datetime.datetime.now():%H:%M:%S}  {msg}", flush=True)

    def chain(model, items):
        for label, argv in items:
            log = logs / (re.sub(r"[^A-Za-z0-9.-]+", "_", label).strip("_") + ".log")
            say(f"start   {label}")
            t0 = time.time()
            env = {**os.environ, "STUDY_CONFIG": str(study.resolve())}
            env.setdefault("PYTHONIOENCODING", ":replace")
            cmd = [sys.executable, str(ROOT / argv[0])] + [str(a) for a in argv[1:]]
            with open(log, "w", encoding="utf-8") as fh:
                fh.write(f"$ {shown(argv, study)}\n\n")
                fh.flush()
                with lock:
                    if stopping.is_set():
                        return
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                            stderr=subprocess.STDOUT)
                    procs.append(proc)
                rc = proc.wait()
                if stopping.is_set():
                    return
            got, want = coded_count(argv)
            short = not rc and want and got < want
            say(f"{'FAILED ' if rc else 'SHORT  ' if short else 'done   '} {label}  "
                f"({(time.time() - t0) / 60:.1f} min){'' if not rc else f'  exit {rc}'}"
                + (f"  {got} of {want} interview(s) coded" if want else "")
                + f"  -> {rel(log)}")
            with lock:
                done.append((label, rc, log))
            if rc:
                return

    threads = [threading.Thread(target=chain, args=(m, items), daemon=True)
               for m, items in groups.items()]
    for t in threads:
        t.start()
    try:
        # Joined with a timeout so Ctrl-C reaches this thread at once.
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=1)
    except KeyboardInterrupt:
        # Stage 1 reads Ctrl-C as "give up this interview" and goes on to the
        # next, which is right when a person runs it and wrong here: the
        # processes would carry on, and keep spending, with no console. Stop
        # every one; what each finished is on disk, and a re-run carries on.
        stopping.set()
        with lock:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        raise
    return done


def resume_command(corpus: Corpus, args, root: Path) -> str:
    """The command that carries a stopped batch on from where it stopped."""
    out = [az.python_cmd(), "verification/benchmark.py", corpus.name,
           *sum((["--model", m] for m in args.model), []),
           "--batch", args.batch or root.name.split("-pilot-")[0]]
    if args.pilot_id:
        out += ["--pilot", args.pilot_id]
    if getattr(args, "subset_ids", None):
        out += ["--subset", ",".join(args.subset_ids)]
    if args.whole:
        out.append("--whole")
    elif args.window != DEFAULT_WINDOW:
        out += ["--window", str(args.window)]
    if args.no_gaps:
        out.append("--no-gaps")
    if args.replicates != DEFAULT_REPLICATES:
        out += ["--replicates", str(args.replicates)]
    if args.min_overlap is not None:
        out += ["--min-overlap", str(args.min_overlap)]
    if args.exact_reference:
        out.append("--exact-reference")
    if args.compare_only:
        out.append("--compare-only")
    for flag in ("article", "parallel", "allow_dirty"):
        if getattr(args, flag, False):
            out.append("--" + flag.replace("_", "-"))
    return " ".join(out)


def record_comparison(root: Path, command: str, log: str) -> None:
    """Add one comparison to the batch record: which command wrote which file.
    A batch is coded once and may be read many times."""
    p = ROOT / root / "batch.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        doc = {}
    doc.setdefault("comparisons", []).append({
        "at": datetime.datetime.now().isoformat(timespec="seconds"),
        "output": log, "command": command})
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    az.console_safe()
    ap = argparse.ArgumentParser(
        prog="verification/benchmark.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", nargs="?", help="a folder under verification/ with a "
                                              "benchmark.json (bologna, sa-sc, ...)")
    ap.add_argument("--model", action="append", default=[],
                    help="a name in model_configs/; repeat for several models")
    ap.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES,
                    help=f"runs of each configuration (default {DEFAULT_REPLICATES}). "
                         f"Two is the least that gives the comparison a noise floor")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, metavar="CHARS",
                    help=f"code in windows of about CHARS characters "
                         f"(default {DEFAULT_WINDOW})")
    ap.add_argument("--whole", action="store_true",
                    help="send each interview in one call instead of windows")
    ap.add_argument("--no-gaps", action="store_true", help="skip the gap round")
    ap.add_argument("--pilot", nargs="?", const="", default=None, metavar="ID",
                    help="one interview only: the corpus's declared pilot, or the id given")
    ap.add_argument("--batch", metavar="NAME",
                    help="the batch folder (default: today's date). Name an earlier "
                         "one to finish it")
    ap.add_argument("--min-overlap", type=float, default=None,
                    help="span overlap that counts as the same evidence (the comparison's "
                         "default is 0.5; report 0.3 and 0.7 beside it)")
    ap.add_argument("--exact-reference", action="store_true",
                    help="leave an edited human quotation unlocated instead of anchoring "
                         "it at its verbatim runs. Written beside the default comparison "
                         "as compare-exact.txt")
    ap.add_argument("--compare-only", action="store_true",
                    help="code nothing: run the comparison again over a batch already "
                         "coded. Needs no key and calls no model")
    ap.add_argument("--show", action="store_true",
                    help="print every command and run none")
    ap.add_argument("--article", action="store_true",
                    help="an article batch: named article-<date>, refused on uncommitted "
                         "pipeline/config changes, fingerprinted at start, refused on "
                         "resume if anything changed, and listed in "
                         "analysis/article_index.json with an ARTICLE.md beside its results")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="with --article: start despite uncommitted changes (recorded)")
    ap.add_argument("--subset", metavar="ID,ID,...",
                    help="code only these interviews: a subset declared before the run "
                         "(recorded in batch.json, and frozen in an article batch)")
    ap.add_argument("--parallel", action="store_true",
                    help="run the models side by side, each model's steps in order")
    args = ap.parse_args(argv)

    if not args.corpus:
        return list_corpora()
    known = corpora()
    corpus = known.get(args.corpus)
    if corpus is None:
        az.fail(f"no corpus called {args.corpus!r}. The corpora are: "
                f"{', '.join(known) or '(none)'}.")
    if not args.model:
        az.fail(f"name the model to benchmark: --model <name>. "
                f"`{az.RUN} models` lists them.")
    if args.replicates < 1:
        az.fail("--replicates must be 1 or more")
    if not args.whole and args.window < 2000:
        az.fail("--window must be at least 2000 characters (or use --whole)")

    args.pilot_id = None
    if args.pilot is not None:
        args.pilot_id = args.pilot or corpus.pilot
        if not args.pilot_id:
            az.fail(f"{corpus.name} declares no pilot interview. Name one: --pilot ID, "
                    f"one of {', '.join(corpus.ids()[:12]) or '(none prepared yet)'}")
        if corpus.ids() and args.pilot_id not in corpus.ids():
            az.fail(f"{args.pilot_id!r} is not a prepared interview of {corpus.name}. "
                    f"The ids are: {', '.join(corpus.ids())}")

    args.subset_ids = ([i.strip() for i in args.subset.split(",") if i.strip()]
                       if args.subset else None)
    if args.subset_ids and corpus.ids():
        unknown = [i for i in args.subset_ids if i not in corpus.ids()]
        if unknown:
            az.fail(f"--subset names interviews {corpus.name} does not have: "
                    f"{', '.join(unknown)}")
    if args.article:
        if args.batch and not args.batch.startswith(ARTICLE_PREFIX):
            az.fail(f"an article batch is named {ARTICLE_PREFIX}<something>; "
                    f"{args.batch!r} is not")
        args.batch = args.batch or ARTICLE_PREFIX + datetime.date.today().isoformat()
    steps, root = plan(corpus, args.model, args.replicates,
                       None if args.whole else args.window, not args.no_gaps,
                       args.pilot_id, args.batch, args.min_overlap, args.exact_reference,
                       args.subset_ids)
    tag = reading(args.min_overlap, args.exact_reference)
    coded = [a[a.index("--out") + 1] for k, _, a in steps if k != "compare"]
    if args.compare_only:
        steps = [st for st in steps if st[0] == "compare"]

    az.rule(f"{corpus.title}")
    print(f"  study      {rel(corpus.study)}")
    print(f"  models     {', '.join(args.model)}")
    print(f"  runs       {len(coded)} "
          f"({args.replicates} replicate(s) × {'2 configurations' if not args.no_gaps else '1 configuration'}"
          f" × {len(args.model)} model(s))"
          + (f", interview {args.pilot_id} only" if args.pilot_id else "")
          + (" — already coded; the comparison only" if args.compare_only else ""))
    print(f"  output     {root.as_posix()}/")

    if args.show:
        az.rule("The commands, in order (nothing was run)")
        for kind, label, a in steps:
            print(f"\n# {label}\n{shown(a, corpus.study)}")
        return 0

    probs = corpus.problems()
    if probs:
        az.fail("This corpus is not ready:\n\n" + "\n".join(f"    - {p}" for p in probs)
                + f"\n\nverification/{corpus.name}/README.md says how to set it up.")
    if az.missing_packages():
        az.require_packages()
    if args.compare_only:
        missing = [f for f in coded if not (ROOT / f).is_dir()]
        if missing:
            az.fail(f"--compare-only reads a batch that is already coded, and "
                    f"{len(missing)} of its {len(coded)} folders are not there:\n\n"
                    + "\n".join(f"    - {f}" for f in missing[:8])
                    + "\n\nName the batch with --batch, and give the same --model, "
                      "--replicates and --window (or --whole, --no-gaps, --pilot) "
                      "it was coded with.")
    else:
        az._KEYS = az.load_key_file()
        for model in args.model:
            az.require_model(model)
        article = None
        if args.article:
            prev = read_batch_record(root)
            fp = fingerprint(corpus, args.model)
            if prev.get("article"):
                changed = fingerprint_changes(prev["article"].get("fingerprint") or {}, fp)
                if (prev.get("subset") or None) != (args.subset_ids or None):
                    changed.append("the --subset of interviews")
                if changed and args.pilot_id:
                    # A pilot exists to find what must be fixed; freezing it
                    # would block the fix it found. Re-fingerprinted, and said.
                    print("\nnote: this is a PILOT batch, and these have changed since it "
                          "started:\n" + "\n".join(f"    - {c}" for c in changed)
                          + "\n  It carries on with the new files; its batch.json "
                            "records both. A full article batch would refuse.")
                    prev["article"].setdefault("refingerprinted", []).append(
                        {"at": datetime.datetime.now().isoformat(timespec="seconds"),
                         "changed": changed,
                         "git": git_state(article_paths(corpus, args.model))})
                    prev["article"]["fingerprint"] = fp
                    changed = []
                if changed:
                    az.fail("this article batch was started from different files, and "
                            "these have changed since:\n\n"
                            + "\n".join(f"    - {c}" for c in changed)
                            + "\n\nRestore them, or start a new article batch.")
                article = prev["article"]
            else:
                git = git_state(article_paths(corpus, args.model))
                if git.get("uncommitted") and not args.allow_dirty:
                    az.fail("an article batch runs from committed files, and these are "
                            "not committed:\n\n"
                            + "\n".join(f"    - {f}" for f in git["uncommitted"])
                            + "\n\nCommit them first (or pass --allow-dirty; it is recorded).")
                article = {"purpose": "article pilot" if args.pilot_id else "article",
                           "git": git, "fingerprint": fp,
                           "python": platform.python_version(),
                           "platform": platform.platform()}
            update_index(root, corpus, args.model,
                         "pilot" if args.pilot_id else "coding")
        write_batch_record(root, corpus, args, steps, article)
        print("\nArms are comparable only within one batch. Run everything below in one "
              "sitting;\nif it is interrupted, the same command today carries on.")
    if args.parallel and not args.compare_only:
        az.rule(f"Coding: {len(args.model)} model(s) side by side")
        done = run_parallel([st for st in steps if st[0] != "compare"], corpus.study, root)
        failed = [(lb, rc, lg) for lb, rc, lg in done if rc]
        if failed:
            az.fail("these steps stopped:\n\n"
                    + "\n".join(f"    - {lb} (exit {rc}): {rel(lg)}" for lb, rc, lg in failed)
                    + "\n\nWhat finished is kept. Once fixed, this carries on:\n\n    "
                    + resume_command(corpus, args, root), 1)
        steps = [st for st in steps if st[0] == "compare"]
    for i, (kind, label, a) in enumerate(steps, 1):
        az.rule(f"{i}/{len(steps)}  {label}")
        print(f"$ {shown(a, corpus.study)}\n", flush=True)
        log = ROOT / root / f"compare{tag}.txt" if kind == "compare" else None
        rc = run_step(a, corpus.study, log)
        if kind != "compare" and not rc:
            got, want = coded_count(a)
            if want and got < want:
                print(f"\n  ! SHORT: {got} of {want} interview(s) coded in "
                      f"{a[a.index('--out') + 1]} — the stage's output above says why.")
        if kind == "compare" and not rc:
            record_comparison(root, shown(a, corpus.study), f"compare{tag}.txt")
            if read_batch_record(root).get("article"):
                write_article_mark(root, corpus, args, tag)
                update_index(root, corpus, args.model,
                             "pilot" if args.pilot_id else "compared",
                             readings=[c.get("output") for c in
                                       read_batch_record(root).get("comparisons") or []])
        if rc:
            resume = [az.python_cmd(), "verification/benchmark.py", corpus.name,
                      *sum((["--model", m] for m in args.model), []),
                      "--batch", args.batch or root.name.split("-pilot-")[0]]
            if args.pilot_id:
                resume += ["--pilot", args.pilot_id]
            if args.whole:
                resume.append("--whole")
            elif args.window != DEFAULT_WINDOW:
                resume += ["--window", str(args.window)]
            if args.no_gaps:
                resume.append("--no-gaps")
            if args.replicates != DEFAULT_REPLICATES:
                resume += ["--replicates", str(args.replicates)]
            if args.min_overlap is not None:
                resume += ["--min-overlap", str(args.min_overlap)]
            if args.exact_reference:
                resume.append("--exact-reference")
            if args.compare_only:
                resume.append("--compare-only")
            az.fail(f"step {i} ({label}) stopped with exit code {rc}; the reason is "
                    f"printed above. What finished is kept. Once it is fixed, this "
                    f"carries on from the step that stopped:\n\n    {' '.join(resume)}",
                    rc)
    compare = steps[-1][2]
    az.rule("Done")
    print(f"  the comparison      {(root / f'compare{tag}.txt').as_posix()}")
    print(f"  arms, one row each  {(root / f'arms{tag}.csv').as_posix()}   "
          f"(against {compare[compare.index('--baseline') + 1]})")
    print(f"  per interview       {(root / f'per_interview{tag}.csv').as_posix()}")
    print(f"  what was run        {(root / 'batch.json').as_posix()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nStopped. What finished is kept; the same command today carries on "
              "from here.", file=sys.stderr)
        sys.exit(130)
