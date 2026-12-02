#!/usr/bin/env python3
"""
wrapper_test.py — drive analyze.py end to end, on invented material.

What this is
------------
The quickstart in the README, executed. Every command a researcher is told to
run is run here, in order, against four interviews written for this file and a
model that never leaves the machine. If the quickstart stops working, this fails
rather than a reader discovering it.

Why it builds a copy of the project
-----------------------------------
`analyze.py` is rooted at its own folder: `transcripts/`, `research/`, `work/`,
`analysis/` are siblings of the script. Driving it in place would put test data
in the working project. So the source files — and nothing else — are copied into
a temporary directory, which also proves the project is relocatable.

The model
---------
A local HTTP server speaking the OpenAI-compatible shape, returning coded records
built from the transcripts it is given. No network, no key, no cost. It is not a
model: it is a fixture that lets the PLUMBING be tested — which is the part a
wrapper is.

    python3 wrapper_test.py
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Everything the pipeline is, and nothing it has produced.
SOURCE_FILES = ["analyze.py", "bootstrap_study.py", "compare.py", "ignore_rules.py",
                "locale_packs.py", "normalize_guide.py", "prepare.py", "prompt.py",
                "providers.py", "qda_import.py", "report.py", "code_interviews.py",
                "settings.py", "study.py", "synthesize.py", "core.py",
                "validate.py", "requirements.txt", ".gitignore"]
SOURCE_DIRS = ["prompt_tmpl", "locales", "model_configs"]

QUESTIONS = """\
How has your workload changed in the last five years?
What has been the hardest part of that change to manage?
Which of those changes do you expect to continue?
What would you change if it were up to you?
"""

SETTINGS = {
    "country": ["TS"],
    "transcript_lang": ["en"],
    "groups": ["managers", "frontline_staff"],
    "time_frames": ["before_2020", "current", "future"],
    "id_pattern": "^TS[0-9]{2}$",
    "about": "Invented interviews with people about how their work changed, written "
             "for this test. They describe no real organisation and no real person.",
    "title": "Wrapper test study",
    "locale": "en",
}

# Four interviews, invented. Each has the interviewer first so the role hints
# settle the table without reaching the who-spoke-most branch.
TURNS = [
    ("Interviewer", "How has your workload changed in the last five years?"),
    ("{iid}", "It has roughly doubled since {year}, and we did not get more people."),
    ("Interviewer", "What has been the hardest part of that to manage?"),
    ("{iid}", "The hardest part was explaining to everyone why it had to happen at all."),
    ("Interviewer", "Which of those changes do you expect to continue?"),
    ("{iid}", "All of it will continue, because nobody is going to undo any of it now."),
    ("Interviewer", "And what would you change, if it were up to you?"),
    ("{iid}", "I would change how the decisions get made, with more time to prepare."),
]


class Check:
    def __init__(self):
        self.failed = []

    def __call__(self, name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            self.failed.append(name)
            if detail:
                for line in str(detail).splitlines()[:12]:
                    print(f"          {line}")
        return ok


# --------------------------------------------------------------------------- #
# The stub model
# --------------------------------------------------------------------------- #

class StubModel(ThreadingHTTPServer):
    """An OpenAI-compatible endpoint that codes from the transcript it is sent.

    It quotes the transcript VERBATIM, because that is the one thing the whole
    pipeline is built to check: a stub that invented its quotations would make
    every run report 100% unverified and prove nothing about the plumbing.
    """
    allow_reuse_address = True
    calls = 0          # every request
    coding_calls = 0   # stage 1 only — stage 4 calls this stub too


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "stub/model", "context_length": 200000,
                              "top_provider": {"max_completion_tokens": 32000},
                              "pricing": {"prompt": "0", "completion": "0"},
                              "parameters": ["temperature", "top_p", "seed"]}]})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        text = "\n".join(m.get("content", "") for m in req.get("messages", []))
        self.server.calls += 1
        # Stage 4 calls this same endpoint, once per sub-question. A numbered
        # turn in the prompt is what distinguishes a transcript being CODED
        # from a set of findings being written up.
        if re.search(r"^\[\d+\]", text, re.M):
            self.server.coding_calls += 1
        self._send({"choices": [{"message": {"content": code_from(text)},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 200}})


TURN_RE = re.compile(r"^\[(\d+)\]\s*([^:]{1,60}?):\s*(.*)$")


def code_from(prompt_text: str) -> str:
    """Build coded records by quoting respondent turns out of the prompt itself."""
    iid = "TS01"
    m = re.search(r"interview_id:\s*(\S+)", prompt_text)
    if m:
        iid = m.group(1)
    respondent = None
    m = re.search(r"^# respondent:\s*(.+)$", prompt_text, re.M)
    if m:
        respondent = m.group(1).strip()

    codes = re.findall(r"^-?\s*`?(\d+)`?\s", prompt_text, re.M)
    codes = sorted({c for c in codes if c.isdigit() and len(c) == 1}) or ["1"]

    turns = []
    for line in prompt_text.splitlines():
        t = TURN_RE.match(line)
        if t and (respondent is None or t.group(2).strip() == respondent):
            turns.append((int(t.group(1)), t.group(3).strip()))
    turns = [t for t in turns if len(t[1]) > 30][:len(codes)]

    out = [{"schema": "veriqualtool-1", "record_type": "profile", "interview_id": iid,
            "interview_id_source": "from_overrides", "country": "TS",
            "transcript_lang": "en", "settings_uncertain": [],
            "settings_derivation": "given in the overrides block",
            "consent_recording": "not_in_transcript",
            "consent_quotation": "not_in_transcript",
            "years_experience": "not stated", "work_share_stated": "not stated",
            "position_description": "not stated", "transcript_quality": "clean"}]
    for i, (turn_no, quote) in enumerate(turns):
        code = codes[i % len(codes)]
        out.append({"schema": "veriqualtool-1", "record_type": "finding", "interview_id": iid,
                    "country": "TS", "finding_id": f"{iid}-{code}-{i + 1:02d}",
                    "unit": "_", "subq": code,
                    "finding": "The respondent describes a change in how the work is done.",
                    "quote": quote, "quote_en": quote, "quote_loc": f"turn {turn_no:03d}",
                    "claim_type": "experience", "stance": "mixed",
                    "level_referred": "unspecified", "time_frames": ["current"],
                    "groups": ["managers" if i % 2 else "frontline_staff"],
                    "actors": [], "programmes_laws": [], "figures": [],
                    "is_solution": False, "flags": []})
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in out)


# --------------------------------------------------------------------------- #
# The project copy
# --------------------------------------------------------------------------- #

def build_project(root: Path, port: int) -> Path:
    proj = root / "project"
    proj.mkdir()
    for name in SOURCE_FILES:
        shutil.copy(HERE / name, proj / name)
    for name in SOURCE_DIRS:
        shutil.copytree(HERE / name, proj / name)
    shutil.copytree(HERE / "studies" / "_scaffold", proj / "studies" / "_scaffold")

    (proj / "model_configs" / "stub.json").write_text(json.dumps({
        "_comment": "A local stub used by wrapper_test.py. Not a model.",
        "provider": "openai-compatible",
        "model": "stub/model",
        "base_url": f"http://127.0.0.1:{port}/v1",
        "api_key_env": "STUB_API_KEY",
        "max_tokens": 8192,
        "max_continuations": 8,
        "sleep": 0,
    }, indent=2) + "\n", encoding="utf-8")

    (proj / "research").mkdir()
    (proj / "research" / "questions.txt").write_text(QUESTIONS, encoding="utf-8")
    (proj / "research" / "study_settings.json").write_text(
        json.dumps(SETTINGS, indent=2) + "\n", encoding="utf-8")
    shutil.copy(HERE / "research" / "study_settings.example.json",
                proj / "research" / "study_settings.example.json")

    tdir = proj / "transcripts"
    tdir.mkdir()
    for i, year in enumerate(("2019", "2020", "2021", "2018"), 1):
        iid = f"TS{i:02d}"
        body = "\n".join(f"{a.format(iid=iid)}: {b.format(iid=iid, year=year)}"
                         for a, b in TURNS)
        (tdir / f"{iid}.txt").write_text(body + "\n", encoding="utf-8")
    # One file nothing can read, to prove `check` names it rather than skipping it.
    (tdir / "old_format.doc").write_bytes(b"not a real .doc")
    return proj


def run(proj: Path, *argv, expect=0, drop_env=()):
    env = {**os.environ, "STUB_API_KEY": "stub", "PYTHONIOENCODING": "utf-8"}
    env.pop("STUDY_CONFIG", None)
    for name in drop_env:
        env.pop(name, None)
    r = subprocess.run([sys.executable, "analyze.py", *[str(a) for a in argv]],
                       cwd=proj, env=env, capture_output=True, text=True)
    if expect is not None and r.returncode != expect:
        print(f"\n--- analyze.py {' '.join(map(str, argv))} "
              f"exited {r.returncode}, expected {expect} ---")
        print(r.stdout[-3000:])
        print(r.stderr[-2000:])
    return r


def main() -> int:
    chk = Check()
    server = StubModel(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    root = Path(tempfile.mkdtemp(prefix="vqt_wrapper_"))
    try:
        proj = build_project(root, port)

        print("\nanalyze.py check — the doctor")
        r = run(proj, "check", "--model", "stub", expect=1)
        chk("check names the unreadable .doc rather than skipping it",
            "old_format.doc" in r.stdout, r.stdout[-800:])
        chk("... and says how to convert it", "convert-to docx" in r.stdout)
        chk("... and reports the four readable interviews",
            "4 interview file(s)" in r.stdout, r.stdout[-800:])
        chk("... and reads back the settings in plain language",
            "site code" in r.stdout and "managers" in r.stdout)
        chk("... and gets as far as the ignore rules despite the .doc",
            "committable" in r.stdout, r.stdout[-500:])

        # A form of fifteen lines, edited by someone who does not program: every
        # problem in it has to come back in ONE pass, or filling it in is six
        # runs of fixing one line at a time.
        broken = json.loads((proj / "research" / "study_settings.json").read_text())
        broken.update({"country": ["XX"], "about": "...", "locale": "fr",
                       "id_pattern": "^CZ[0-9{2}$"})
        (proj / "research" / "study_settings.json").write_text(
            json.dumps(broken, indent=2), encoding="utf-8")
        r = run(proj, "check", expect=1)
        for needle in ("country still contains", "about still holds",
                       "has no language pack", "not a valid regular expression"):
            chk(f"every problem is reported at once — {needle!r}",
                needle in r.stdout, r.stdout[-1400:])
        (proj / "research" / "study_settings.json").write_text(
            json.dumps(SETTINGS, indent=2) + "\n", encoding="utf-8")
        (proj / "transcripts" / "old_format.doc").unlink()
        r = run(proj, "check", "--model", "stub", expect=0)
        chk("with the .doc removed, check passes and says what is next",
            "Everything is ready" in r.stdout and "analyze.py questions" in r.stdout,
            r.stdout[-600:])

        print("\nanalyze.py questions — refused before a key is spent on")
        # What this pins: `questions --model X` with no key must not go
        # straight to the stage and die with an HTTP 401 traceback out of
        # urllib. Every command that names a model checks it first.
        r = run(proj, "questions", "--model", "stub", expect=1,
                drop_env=("STUB_API_KEY",))
        chk("questions --model stops on the missing key, not on a traceback",
            "STUB_API_KEY is not set" in r.stdout and "Traceback" not in r.stderr,
            r.stdout[-500:] + r.stderr[-500:])
        chk("... and nothing was written while the key was missing",
            next((proj / "studies").rglob("*.draft.json"), None) is None)

        print("\nanalyze.py questions — the coding frame")
        r = run(proj, "questions", "--no-definitions")
        chk("questions builds a frame with no model call at all",
            "no model was called" in r.stdout, r.stdout[-900:])
        draft = next((proj / "studies").rglob("*.draft.json"), None)
        chk("... and writes a DRAFT, which the loader refuses", draft is not None)
        chk("... and shows every question as the researcher wrote it",
            all(q.strip() in r.stdout for q in QUESTIONS.strip().splitlines()),
            r.stdout[-1500:])

        print("\nanalyze.py run — refused before anything is approved")
        r = run(proj, "run", "--model", "stub", expect=1)
        chk("a run before approval is refused, naming the command that fixes it",
            "approve" in r.stderr and "first" in r.stderr, r.stderr[-500:])

        print("\nanalyze.py approve")
        r = run(proj, "approve", "--yes")
        cfg = next((proj / "studies").rglob("study.json"), None)
        cfg = next((p for p in (proj / "studies").rglob("study.json")
                    if p.parent.name != "_scaffold"), None)
        chk("approve turns the draft into the study config", cfg is not None and cfg.exists())
        chk("... and the draft is gone, so there is one frame, not two",
            not list((proj / "studies").rglob("*.draft.json")))
        chk("... and the config is no longer a draft",
            json.loads(cfg.read_text())["review_status"] == "reviewed")

        print("\nanalyze.py prepare — the speaker table")
        r = run(proj, "prepare")
        chk("prepare numbers every interview", "4 transcript(s) prepared" in r.stdout,
            r.stdout[-900:])
        chk("... and shows who the respondent is in each",
            "the respondent. Everything they said" in r.stdout)
        report = json.loads((proj / "work" / "intake.json").read_text(encoding="utf-8"))
        chk("... and none of them was guessed from who spoke most",
            report["guessed_from_volume"] == [], report["guessed_from_volume"])

        print("\nanalyze.py run — refused before the speakers are confirmed")
        r = run(proj, "run", "--model", "stub", expect=1)
        chk("a run before the speaker table is confirmed is refused",
            "has not been confirmed" in r.stderr, r.stderr[-500:])

        print("\nanalyze.py speakers --confirm")
        r = run(proj, "speakers", "--confirm", "--yes")
        chk("confirming writes the labels into the study config",
            "now records the labels" in r.stdout, r.stdout[-600:])
        roles = json.loads(cfg.read_text())["text"]["roles"]
        chk("... naming the respondents", sorted(roles["respondent"])
            == ["TS01", "TS02", "TS03", "TS04"], roles)
        chk("... and everyone else as the interviewer",
            roles["researcher"] == ["Interviewer"], roles)

        print("\nanalyze.py estimate — spends nothing")
        for verb in ("estimate", "run"):
            r = run(proj, verb, "--model", "stub", expect=1, drop_env=("STUB_API_KEY",))
            chk(f"{verb} --model stops on the missing key once everything else is ready",
                "STUB_API_KEY is not set" in r.stdout and "Traceback" not in r.stderr,
                r.stdout[-500:] + r.stderr[-500:])

        r = run(proj, "estimate", "--model", "stub")
        chk("estimate reports without coding anything",
            "would send" in r.stdout, r.stdout[-900:])
        chk("... and gives a TOTAL, not only a per-interview line",
            "input tokens in total" in r.stdout and "4 interview(s)" in r.stdout,
            r.stdout[-900:])
        chk("... and says what the figure does not include",
            "OUTPUT IS NOT IN THAT FIGURE" in r.stdout
            or "no published price" in r.stdout, r.stdout[-900:])
        chk("... and wrote no coded records",
            not list((proj / "analysis").rglob("*.jsonl")))

        print("\nanalyze.py run — the whole thing")
        calls_before = server.coding_calls
        r = run(proj, "run", "--model", "stub")
        def coded_files():
            return sorted(p for p in (proj / "analysis").rglob("coded/*.jsonl")
                          if not p.name.endswith(".repaired.jsonl"))
        coded = coded_files()
        chk("run codes every interview", len(coded) == 4,
            [p.name for p in coded] or r.stdout[-1500:])
        chk("... into a folder keyed on the model config",
            all("stub" in p.parts for p in coded), [str(p) for p in coded[:2]])
        wb = sorted((proj / "analysis").rglob("*_summary_table.xlsx"))
        chk("... and writes the Excel workbook", len(wb) == 1, [p.name for p in wb])
        doc = sorted((proj / "analysis").rglob("results/*.docx"))
        chk("... and the Word analysis", len(doc) == 1, [p.name for p in doc])
        chk("... and says so, naming both by path rather than claiming success",
            "Excel workbook" in r.stdout and "NOT WRITTEN" not in r.stdout,
            r.stdout[-700:])
        chk("... having actually called the model once per interview",
            server.coding_calls - calls_before == 4,
            f"{server.coding_calls - calls_before} coding call(s)")

        from openpyxl import load_workbook
        book = load_workbook(wb[0])
        chk("the workbook has the Run integrity sheet, ahead of Profiles",
            "Run integrity" in book.sheetnames
            and book.sheetnames.index("Run integrity") < book.sheetnames.index("Profiles"),
            book.sheetnames)
        cells = [str(c) for row in book["Run integrity"].iter_rows(values_only=True)
                 for c in row if c is not None]
        chk("... and reports quotations verified against the transcripts",
            any(c == "Verified" for c in cells) and "0" != cells[cells.index("Verified") + 1],
            cells[:24])
        chk("... and names the axes the counts are broken down by",
            all(a in cells for a in ("groups", "time_frames", "level_referred")), cells)

        man = json.loads(next((proj / "analysis").rglob("_run_manifest.json"))
                         .read_text(encoding="utf-8"))
        chk("the run manifest records what a person confirmed",
            man.get("approval", {}).get("frame_sha256")
            and man["approval"].get("speakers_sha256"), man.get("approval"))
        chk("... and the transcripts it read, as an absolute path too",
            man.get("transcripts_resolved"), man.get("transcripts"))

        print("\nanalyze.py status")
        r = run(proj, "status")
        chk("status reports the run as complete", "4 of 4 coded" in r.stdout,
            r.stdout[-800:])
        chk("... and points at the workbook and the analysis",
            "workbook:" in r.stdout and "analysis:" in r.stdout)

        print("\nrecovery — an interrupted run, and a second model")
        for p in coded[:2]:
            p.unlink()
        r = run(proj, "status")
        chk("status sees the missing interviews and gives the command to finish",
            "2 of 4 coded" in r.stdout and "analyze.py run --model stub" in r.stdout,
            r.stdout[-700:])
        calls_before = server.coding_calls
        r = run(proj, "run", "--model", "stub")
        chk("re-running codes only what is missing",
            server.coding_calls - calls_before == 2,
            f"{server.coding_calls - calls_before} coding call(s) for 2 missing")
        chk("... and the folder is complete again",
            len(coded_files()) == 4)

        shutil.copy(proj / "model_configs" / "stub.json",
                    proj / "model_configs" / "stub2.json")
        r = run(proj, "run", "--model", "stub2")
        folders = sorted(p.name for p in (proj / "analysis").iterdir()
                         for p in p.iterdir() if p.is_dir())
        chk("a second model writes to its own folder, not over the first",
            sorted(folders) == ["stub", "stub2"], folders)

        # A VERSIONED name. Both of these would collapse to "stub-1" under
        # Path(name).stem, which is how gemini-3.1-pro would become gemini-3 and how
        # openrouter-qwen3.8 and openrouter-qwen3.8-27b would share a
        # folder. The names above are dotless, so they cannot catch it.
        for name in ("stub-1.5", "stub-1.5-mini"):
            shutil.copy(proj / "model_configs" / "stub.json",
                        proj / "model_configs" / f"{name}.json")
            run(proj, "run", "--model", name)
        folders = sorted(p.name for p in (proj / "analysis").iterdir()
                         for p in p.iterdir() if p.is_dir())
        chk("a versioned model name is not truncated at its first dot",
            "stub-1.5" in folders and "stub-1.5-mini" in folders
            and "stub-1" not in folders, folders)
        chk("... so two configs differing after the dot cannot share a folder",
            len(set(folders)) == len(folders) == 4, folders)

        print("\nthe approval is about a particular frame, not a general yes")
        d = json.loads(cfg.read_text(encoding="utf-8"))
        items = d["guide"]["questions"]
        items[0]["definition"] = "something else entirely"
        cfg.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        r = run(proj, "run", "--model", "stub", expect=1)
        chk("editing the approved frame re-triggers the confirmation",
            "has changed since it was approved" in r.stderr, r.stderr[-600:])

        # Confirming the SPEAKERS must not silently approve a frame nobody read.
        # It rewrites study.json, so it has to re-stamp the frame hash — and that
        # re-stamp is an approval issued by a command that shows no frame.
        r = run(proj, "speakers", "--confirm", "--yes", expect=1)
        chk("... and confirming the speakers cannot approve it instead",
            "has changed since it was approved" in r.stderr, r.stderr[-600:])

        # The recovery the refusal names has to exist.
        r = run(proj, "approve", expect=1)
        chk("plain approve on an edited frame points at the flag that works",
            "--force-reapprove" in r.stderr, r.stderr[-400:])
        r = run(proj, "approve", "--force-reapprove", "--yes")
        chk("approve --force-reapprove shows the edited frame and re-approves it",
            "something else entirely" in r.stdout and "re-approved" in r.stdout,
            r.stdout[-900:])
        chk("... and keeps the speaker confirmation, which the edit did not touch",
            "speaker confirmation is unchanged" in r.stdout, r.stdout[-400:])
        r = run(proj, "run", "--model", "stub")
        chk("... so the run proceeds without confirming the speakers again",
            r.returncode == 0, r.stderr[-400:])

        print("\na withdrawn transcript must not reach the analysis")
        (proj / "transcripts" / "TS04.txt").unlink()
        r = run(proj, "prepare")
        chk("prepare removes the prepared copy whose source is gone",
            "removed 1 prepared transcript" in r.stdout and "TS04" in r.stdout,
            r.stdout[-900:])
        chk("... and shows a three-interview table",
            "3 transcript(s) prepared" in r.stdout, r.stdout[-600:])
        chk("... and the prepared folder really has three files",
            len(list((proj / "work" / "prepared").glob("*.txt"))) == 3,
            [p.name for p in (proj / "work" / "prepared").glob("*.txt")])
        r = run(proj, "speakers", "--confirm", "--yes")
        out3 = proj / "analysis" / "wrapper-test-study" / "stub3"
        shutil.copy(proj / "model_configs" / "stub.json",
                    proj / "model_configs" / "stub3.json")
        calls_before = server.coding_calls
        r = run(proj, "run", "--model", "stub3")
        chk("the withdrawn interview is not coded",
            server.coding_calls - calls_before == 3
            and not (out3 / "coded" / "TS04.jsonl").exists(),
            f"{server.coding_calls - calls_before} coding call(s); "
            f"{sorted(p.name for p in (out3 / 'coded').glob('*.jsonl'))}")
        r = run(proj, "status")
        chk("... and status counts three, not four",
            "3 prepared interview(s)" in r.stdout, r.stdout[-700:])

        print("\nnothing in the finished project is committable except the source")
        sys.path.insert(0, str(proj))
        for mod in ("ignore_rules",):
            sys.modules.pop(mod, None)
        import ignore_rules as ig
        leaks = list(ig.scan(proj, ig.load(proj / ".gitignore")))
        chk("no interview material in a finished project is committable",
            not leaks, "\n".join(f"{a} ({b})" for a, b in leaks[:10]))
    finally:
        server.shutdown()
        shutil.rmtree(root, ignore_errors=True)

    print()
    if chk.failed:
        print(f"{len(chk.failed)} check(s) FAILED:")
        for n in chk.failed:
            print(f"  - {n}")
        return 1
    print("the quickstart works end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
