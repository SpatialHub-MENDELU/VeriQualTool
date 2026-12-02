# VeriQualTool

**Verified qualitative coding.** VeriQualTool codes semi-structured interviews against your
own research questions with a large language model, **checks every quotation against the
source transcript**, and produces an Excel workbook, one Word report per interview and a
Word analysis of the whole corpus. A quotation it cannot find in the transcript, inside a
respondent's own turn, is refused as evidence — not flagged, refused.

Any language. Any research questions. You do not need to program: you need to open a
terminal and paste a command, and each command tells you the next one.

Developed at [SpatialHub](https://github.com/SpatialHub-MENDELU), Mendel University in Brno.
Released under the MIT licence.

## Contents

- [Quick start](#quick-start)
- [What it refuses to do](#what-it-refuses-to-do)
- [How it works](#how-it-works)
- [How well it works](#how-well-it-works)
- [Before you start: installation](#before-you-start-installation)
- [Your three folders](#your-three-folders)
- [The run, step by step](#the-run-step-by-step)
- [Choosing a model](#choosing-a-model)
- [What you get, and what to cite](#what-you-get-and-what-to-cite)
- [When something goes wrong](#when-something-goes-wrong)
- [Going further](#going-further)

---

## Quick start

You bring two things: **your interviews** and **your research questions**.

```bash
git clone https://github.com/SpatialHub-MENDELU/VeriQualTool.git
cd VeriQualTool
python3 -m venv .venv && source .venv/bin/activate    # once (Windows: see below)
python3 -m pip install -r requirements.txt            # once
python3 analyze.py check                              # creates the folders below, spends nothing
```

Then:

1. **Put your interviews in `transcripts/`**: one `.txt` or `.docx` file per interview, with
   the interviewee's turns labelled by a code such as `CZ01` ([Your three folders](#your-three-folders)).
2. **Write your research questions in `research/questions.txt`**, one per line.
3. **Fill in `research/study_settings.json`**, which `check` wrote for you: your site code,
   languages and the categories your counts are broken down by.
4. **Get a key for the model.** `python3 analyze.py check --model NAME` creates
   `api_keys.env` and says which line to paste the key into
   ([Installation, step 4](#4-put-your-key-in-api_keysenv)).

And run, one step at a time:

```bash
python3 analyze.py check --model openrouter-gemma-4-31b    # everything ready?
python3 analyze.py questions --model openrouter-gemma-4-31b
python3 analyze.py approve                                 # you read the coding frame, and say yes
python3 analyze.py prepare
python3 analyze.py speakers --confirm                      # you confirm who the respondent is
python3 analyze.py run --model openrouter-gemma-4-31b
```

The results land in `analysis/<your study>/<model>/`. `python3 analyze.py` on its own tells
you where you are and what to run next.

---

## What it refuses to do

This is the part worth reading first, because it is what the tool is for.

A language model asked to quote a document will sometimes produce a quotation that is not in
it. It will be close to the wording, attributed to the right person, and wrong, and nothing
in the output looks different. So the model's quotations are never trusted here:

1. every quote a model writes is **searched for in the transcript**, character by
   character, after normalising typography and whitespace;
2. what reaches the report is **the passage copied out of your file by this code**,
   never the model's reproduction of it;
3. a quote found in the **interviewer's** turn is refused, because the interviewer's
   words are not evidence about the respondent;
4. a quote that cannot be found is **excluded from every count**, and the workbook says
   how many there were. So is a quote with no word in it: an empty one, or a bare `…`;
5. every number — coverage, totals, per-question counts — is **computed in Python** from
   the records that survived. The model is never asked for a count.

The model proposes. The code verifies. A person approves twice. That is the whole design.

![The pipeline: the model proposes, the code verifies, a person approves twice](docs/methodology.svg)

---

## How it works

VeriQualTool is a chain of small stages. Each one is a Python script that reads files,
writes files and prints the command for the next stage. `analyze.py` is a wrapper that runs
them in order for the normal case; every stage can also be run on its own (`STAGES.md`).

### The stages at a glance

| Stage | Script | Input → output | Model? | Person? |
|---|---|---|---|---|
| −1 | `normalize_guide.py` | your questions (or an interview guide) → a draft coding frame, `studies/<id>/study.json` | drafts one-sentence definitions (optional) | **approves the frame** |
| 0a | `qda_import.py` | an existing ATLAS.ti / MAXQDA / NVivo / QualCoder project (`.qdpx`) → transcripts + a reference coding *(optional)* | no | — |
| 0 | `prepare.py` | raw transcripts → numbered turns, one file per respondent, and a speaker table | no | **confirms the respondent** |
| 1 | `code_interviews.py` | numbered transcripts → coded records, one `.jsonl` per interview | **codes** | — |
| 2 | `validate.py` | coded records → schema check, quotation verification, coverage, a flat CSV | no | — |
| 2.5 | `compare.py` | several codings → agreement between models, or with a human coding *(optional)* | no | — |
| 2.6 | `support.py` | verified findings → does each finding say what its quote says? *(optional)* | a second model judges | reads the flags |
| 3 | `report.py` | verified records → one Word report per interview + the Excel workbook | no | — |
| 4 | `synthesize.py` | the workbook → the Word analysis (Results text and counted appendices) | **writes the prose** | reads it |

The model is called in three places only: drafting definitions (−1, optional), coding (1) and
writing the Results prose (4). Everything that decides what counts as evidence, and every
number, is code.

### Stage −1: from research questions to a coding frame

Your lines in `research/questions.txt` become the **coding frame**, a study config at
`studies/<id>/study.json`. Each question gets an identifier by counting (never from the
model), its wording is checked character for character against your file, and a model
drafts a one-sentence `definition` of what belongs under it. Your `research/study_settings.json`
adds the site code, the transcript languages, the interviewee id pattern and the categories
(`groups`, `time_frames`) every finding is classified by.

The tool then **stops**. You read the frame, edit it if needed, and type `yes` to
`python3 analyze.py approve`. The definitions decide what every count in your paper means,
and a wrong one produces no error, only a confident wrong number. The approval records what
was approved, by its hash. Prefer your own wording? `--no-definitions` calls no model at all.
An existing interview guide (`.docx`) can be turned into a frame too (`STAGES.md`, *Stage −1*).

### Stage 0: numbering the turns and finding the respondent

`prepare.py` reads `.txt` or `.docx` files (speaker labels such as `CZ01:` on the same line
as the speech, or a two-column Word table) and rewrites each as numbered turns:

```
# respondent: CZ01

[001] Interviewer: How has your workload changed in the last five years?
[002] CZ01: It has roughly doubled since 2019, and we did not get more people.
```

The number gives every quotation an address (`turn 002`). The `# respondent:` header records
who the respondent is, decided from evidence in this order: you named the roles, the label
matches your `id_pattern`, it is the only non-interviewer, or — a guess — who spoke most. A
guess is refused: the tool names the files and asks you to name the roles
(`--roles roles.csv`), because an interviewer reading out a long guide can win that
comparison and their words would then become the evidence. You confirm the speaker table
with `python3 analyze.py speakers --confirm`. No model call, no cost.

### Stage 1: coding

`code_interviews.py` sends each transcript with an assembled prompt — the method, your coding
frame, your categories and a worked example — at temperature 0. The model returns JSON lines:

- one **profile** record per interview (who the respondent is, as far as the transcript says);
- **finding** records: one claim per record, with the research question it answers (`subq`),
  a one-sentence `finding`, a verbatim `quote`, its English translation `quote_en`, its
  address `quote_loc`, and classifications such as `claim_type`, `stance`, `level_referred`,
  `groups`, `time_frames`, `actors` and `is_solution`;
- **note** records for things the frame does not cover.

By default each interview is coded in **windows of about 8,000 characters** (whole turns, a
question never separated from its answer), because a model writes about the same amount per
call whatever it is given, so long interviews would otherwise be coded more thinly. After the
windows, a **gap round** shows the model the stretches of respondent speech no quote covers
and asks whether anything there belongs to the frame. `--whole` and `--no-gaps` turn these
off; `--window CHARS` changes the size. A call that fails is retried; an interview that still
does not finish is kept as `<id>.jsonl.incomplete`, left out of every count and named.
A re-run skips interviews already coded, so an interrupted run carries on where it stopped.

### Stage 2: validation and quotation verification

`validate.py` checks every record against the schema and the closed vocabularies, then
**verifies every quotation** (`verify_findings` in `core.py`):

1. **Index-preserving normalisation.** Transcript and quote are both normalised (whitespace,
   quotation marks, dashes, optionally Latin diacritics) while a map back to the original is
   kept. The search runs on the normalised text, and what is returned is the slice of the
   *original* file, with its own accents and punctuation.
2. **Turn attribution.** A quote located in the interviewer's turn is refused.
3. **Drop and count.** A quote that is not found is never repaired or paraphrased into a
   match. It is excluded and counted.

Every finding ends in one of five states:

| State | Meaning | Counted as evidence? |
|---|---|---|
| `verified` | located in a respondent turn | yes |
| `verified_redacted` | located, in a passage the transcript marks as anonymised | yes |
| `interviewer_turn` | located, but in the interviewer's words | **no** |
| `not_found` | not in the transcript, or the quote has no letter or digit | **no** |
| `no_transcript` | no transcript was found for this interview | **no** (unless `--allow-unchecked`, which the workbook then states) |

The verification function reads nothing from the coding frame, so it behaves the same for
every study. Stage 2 also reports the **coverage of respondent speech**: how much of each
interview the verified quotes take in, with a warning when coverage falls as interviews get
longer. It writes `<id>.repaired.jsonl` (quotes replaced by the exact transcript text) and a
flat CSV of all findings.

### Stages 2.5 and 2.6: optional checks

- **`compare.py`** sets codings side by side: several models on one corpus, or a model against
  a human coding imported with `qda_import.py`. It matches passages by character spans and
  reports recall, the share of speech each side marked, placement above chance (Yule's Q) and
  label agreement (AMI, Krippendorff's alpha). `METHODS.md` §3 explains every figure and why a
  human coder who marked less than the model is not a level to chase.
- **`support.py`** asks a second model, finding by finding, whether the claim stays inside its
  quote (`supported`, `overreach`, `unsupported`, `contradicted`) and whether `quote_en` is a
  faithful translation. It is diagnostic only: it changes no finding and no count. Use a judge
  from a different model family than the coder.

### Stages 3 and 4: the workbook, the reports and the analysis

`report.py` writes one Word report per interview (each finding with its verbatim quote,
translation, turn number and coding; refused quotes in red) and `<study>_summary_table.xlsx` with five
sheets: **Findings**, **Coverage** (interviews × research questions), **Run integrity**,
**Profiles** and **Validation**. `--expect` guards the denominator, so a silently missing
interview cannot put a wrong base under every percentage.

`synthesize.py` writes the Word analysis: one model call per research question, given only the
verified findings, producing Results text with respondents grouped by substance, block
quotations with the original beneath, and endnotes naming every respondent behind each count.
The counts in it are inserted by code, and its three appendices — solutions, distributions,
and the evidence audit — involve no model call at all. Reports are written in English or Czech
(`locales/`); quotations stay in the source language.

### Reproducibility

Every run writes `_run_manifest.json`: the model id actually served, the date, the
SHA-256 of the study config and of the prompt sent, token counts and options. The assembled
prompt of every shipped study is pinned in `prompt_shas.json`, so a change to the method shows
up as a failing test rather than a silent difference. `METHODS.md` §5–7 covers prompt versions,
re-running, and the wording for a methods section.

---

## How well it works

It has been checked against three published interview studies that people had already coded,
in three languages and three fields:

| Corpus | Interviews | Human coding |
|---|---|---|
| Bologna — research data in the arts and humanities | 19, Italian | grounded theory, QualCoder |
| sa-sc — software architecture and source code | 8, English | grounded theory, MAXQDA |
| AI-ImpactSK — AI adoption in enterprises | 58, Slovak | thematic analysis against a 24-code codebook |

With an inexpensive open model (Gemma 4 31B at bf16), 93–98% of the model's quotations are
found word for word in the transcript; those that are not are refused, and none was invented
speech. The model finds 82–95% of the passages the human coders marked and places its codes
above chance. It marks more of the speech than a sparse human coder does, which is reported
rather than hidden. `verification/README.md` holds the full tables, their limits, and one
command that repeats each comparison (`verification/benchmark.py`). The transcripts themselves
are not in this repository: each corpus README says where to download the deposit.

---

## Before you start: installation

You need this once per computer: **this folder**, **Python**, the **three packages** the
tool uses, and **a key** for the model you choose. About ten minutes.

### 1. Get this folder, and install Python 3.9 or newer

Clone the repository:

```bash
git clone https://github.com/SpatialHub-MENDELU/VeriQualTool.git
```

or download it as a ZIP from [its GitHub page](https://github.com/SpatialHub-MENDELU/VeriQualTool)
(**Code → Download ZIP**) and unpack it. Everything below happens inside that folder.

Download Python from [python.org/downloads](https://www.python.org/downloads/).

- **Windows:** in the installer, tick **"Add python.exe to PATH"** before clicking Install.
- **macOS:** run the installer from python.org. The `python3` that comes with the Xcode tools
  also works.

### 2. Open a terminal in this folder

- **macOS:** in Finder, right-click (or Control-click) this folder → **New Terminal at Folder**.
  If that item is missing, turn it on in System Settings → Keyboard → Keyboard Shortcuts →
  Services.
- **Windows:** open this folder in File Explorer, click in the address bar, type
  `powershell` and press Enter.

Everything below is typed in that window.

> **Windows:** type `python` wherever this README says `python3`. The commands that
> `analyze.py` prints for you are already written the right way for your computer.

### 3. Install the packages, in a virtual environment

A virtual environment is a private copy of Python for this folder, so nothing you install
touches the rest of your computer. Create it once, then install into it:

<table>
<tr><th>macOS / Linux</th><th>Windows (PowerShell)</th></tr>
<tr><td>

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

</td><td>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

</td></tr>
</table>

Three packages: `python-docx`, `openpyxl`, `pydantic`.

**Each time you open a new terminal**, run the middle line again (`source .venv/bin/activate`
or `.venv\Scripts\Activate.ps1`). The prompt then starts with `(.venv)`.

If Windows refuses to run `Activate.ps1`, open **Command Prompt** instead of PowerShell and
use `.venv\Scripts\activate.bat`.

### 4. Put your key in `api_keys.env`

Every model except one on your own machine needs a key. Run:

```bash
python3 analyze.py models
```

It lists the models and says which ones already have a key. Then run `check` with the model
you chose:

```bash
python3 analyze.py check --model gemini-3.1-pro
```

When the key is missing, `check` creates **`api_keys.env`** in this folder from its template
(`api_keys.example.env`) and says which line to fill in. Open it in any text editor, paste
your key after the `=`, and save:

```
GEMINI_API_KEY=AIza...your key...
```

It is read every time, so it is set once. `.gitignore` covers it, so it is never committed.
It is still a password: do not send the folder to anyone with the key in it. (A key set in
the terminal with `export` or `$env:` takes precedence over the file.)

Where keys come from is in [Choosing a model](#choosing-a-model).

---

## Your three folders

```
transcripts/     your interviews        .txt or .docx, one file per interview
research/        your study             questions.txt + study_settings.json
model_configs/   the models             one file per model. Already filled in
```

A fresh copy of the repository has no `transcripts/` folder and no settings file:
`python3 analyze.py check` creates both and tells you what to put in them.

Nothing you put in the first two is ever committed to git: `.gitignore` covers them at any
depth, and `python3 ignore_rules.py` checks it without needing a repository.

### transcripts/

One file per interview, `.txt` or `.docx`. **Mark the interviewee with a code** — `CZ01`,
`PL_1`, `INT-004` — and use it as their speaker label:

```
Interviewer: How has your workload changed in the last five years?
CZ01: It has roughly doubled since 2019, and we did not get more people.
Interviewer: What has been the hardest part of that to manage?
CZ01: The hardest part was explaining to everyone why it had to happen.
```

A two-column Word table (speaker in the left cell, speech in the right) works too. An
old-format `.doc` does not: `analyze.py check` names each one and tells you how to convert
it.

Already coded your interviews in ATLAS.ti, MAXQDA, NVivo or QualCoder? Export a REFI-QDA
project (`.qdpx`), and `qda_import.py` writes both the transcripts and your coding out of it.
Your coding can then be compared with the model's (`STAGES.md`, *Stage 0a*).

### research/questions.txt

Your research questions or topics, **one per line**:

```
How has your workload changed in the last five years?
What has been the hardest part of that change to manage?
Which of those changes do you expect to continue?
What would you change if it were up to you?
```

The order is the order they get identifiers in. The identifiers are assigned by counting,
never by the model.

### research/study_settings.json

The handful of decisions no software can make for you: your site code, the languages, the
categories your counts are broken down by, and the shape of your interviewee codes.
`analyze.py check` writes it on the first run, pre-filled with comments beside every key.
`research/README.md` explains every key.

The ones to get right are **`groups`** and **`time_frames`**. They are the buckets every
count in your paper falls into. A generic placeholder validates, codes and reports without a
single error, and gives you a column that is the same in every row: it looks like a
measurement and is not one. If your study has no such axis, write `[]`. That is a real
answer, and the workbook reports it as one.

Edit it in a plain-text editor (TextEdit in plain-text mode, Notepad, VS Code), not in Word.
Word replaces straight quotes with curly ones, and the file then stops being valid. If it is
not valid, `check` names the line.

---

## The run, step by step

Lost your place? `python3 analyze.py` with nothing after it (or `python3 analyze.py next`)
shows a checklist of the steps below, ticks the ones that are done, and prints the next
command.

```
── Where you are ───────────────────────────────────────────────────────
  [x] 1. settings filled in             research/study_settings.json
  [x] 2. research questions written     research/questions.txt (8)
  [x] 3. interviews in transcripts/     19 file(s)
  [x] 4. coding frame drafted           studies/cz-labour/study.json
  [x] 5. coding frame approved
  [ ] 6. transcripts prepared           0 prepared
  ...
next:  python3 analyze.py prepare
```

Two of the steps stop and wait for you. Both are places where a mistake produces no error,
only a confident wrong number.

### `check` — is everything ready?

`python3 analyze.py check` spends nothing. It checks Python, the packages, your three
folders, your model and its key, and whether any file holding interview material could be
committed by mistake. On the first run it writes `research/study_settings.json` from the
template and stops.

```
[  ok  ] 19 interview file(s) in transcripts/
[  ok  ] research/questions.txt — 8 research question(s)
[  ok  ] research/study_settings.json is complete
  site code        CZ
  transcript lang  cs, en
  groups           managers, frontline_staff, unspecified
  interviewee ids  ^CZ[0-9]{2}$
```

### `questions` → `approve` — **the first stop**

`python3 analyze.py questions --model NAME` turns your lines into a coding frame:
- each question gets an identifier;
- its wording is checked character for character against your file;
- a one-sentence `definition` is drafted, saying what belongs under it.

Then it stops and shows you the frame.

**Read it.** Those definitions decide what every count in your paper means, and a wrong one
produces no error — it produces a confident wrong number. Edit the draft if anything is
wrong. Then `python3 analyze.py approve` shows it again and asks you to type `yes`.

Prefer your own words to a drafted definition? `python3 analyze.py questions
--no-definitions` uses each line as it is and calls no model at all.

### `prepare` → `speakers --confirm` — **the second stop**

`python3 analyze.py prepare` does two things:
- it numbers every turn in every transcript, so a quotation has an address;
- it works out who the respondent is in each file.

Then it shows you the table.

**Read this one too.** Everything the respondent said is quotable evidence; everything
anyone else said is excluded from every count. If the tool could only tell the
respondent by who spoke *most*, it refuses to go on and names the files. An interviewer
reading out a long guide can win that comparison, and picking the interviewer would make
their words the evidence for your whole corpus. No later stage can detect that.

Fix it by naming the roles per file:

```bash
python3 analyze.py prepare --roles work/roles.csv
```

```
file,respondent,interviewer
INT_01.docx,CZ01,Moderator
```

`python3 analyze.py speakers --confirm` writes the confirmed labels into your study config,
so the next run does not ask again.

### `estimate` → `run` — the part that spends money

```bash
python3 analyze.py estimate --model gemini-vertex-pro
python3 analyze.py run --model gemini-vertex-pro --only CZ01   # one interview first
python3 analyze.py run --model gemini-vertex-pro
```

`estimate` makes no call to the model. Run **one** interview before the corpus: it costs
cents, and it catches a badly marked transcript before the whole batch is sent.

`run` does the rest into `analysis/<your study>/<model>/`:
- code the interviews (stage 1);
- validate the records and verify every quotation (stage 2);
- build the workbook and the per-interview reports (stage 3);
- write the analysis (stage 4).

Stopped it with Ctrl-C, or lost the connection? Run the same command again. Interviews
already coded are skipped, so it carries on where it stopped.

### `status` — what is coded, what is missing

```bash
python3 analyze.py status
```

```
  gemini-vertex-pro
      17 of 19 coded   gemini:gemini-3.1-pro-preview
      missing: CZ08, CZ15
      finish:  python3 analyze.py run --model gemini-vertex-pro
```

---

## Choosing a model

One file in `model_configs/` is one model, fully specified. `python3 analyze.py models` lists
them all and says which have a key set.

| `--model` | what it is | what it needs |
|---|---|---|
| `gemini-vertex-pro` | Gemini Pro on your own Google Cloud project | a Google Cloud project with billing; `python3 -m pip install -r requirements-vertex.txt`; `gcloud auth application-default login`; `VERTEX_PROJECT` and `VERTEX_LOCATION` in `api_keys.env` |
| `gemini-3.1-pro` | the same model on a personal key: the simplest start | `GEMINI_API_KEY`, from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `openrouter-gemma-4-31b` | an open model at a few cents per corpus, the one the benchmarks were screened on (they ran at bf16; the profile now runs at fp8, the precision still served) | `OPENROUTER_API_KEY`, from [openrouter.ai/keys](https://openrouter.ai/keys) |
| any other `openrouter-*` | more models behind the same key, for comparing models | `OPENROUTER_API_KEY` |
| `anthropic-*` | Claude models on Anthropic's own API | `ANTHROPIC_API_KEY` |

Other things you can do:
- **Run the model on your own machine, with no data leaving it:** write a config pointing at
  a local server (Ollama, vLLM). `model_configs/README.md` shows how, and documents every
  key.
- **Use Vertex instead of a personal key** when interview data should stay inside your
  institution's cloud account and its data-handling terms, rather than under a personal
  key's.

Whichever you choose, the interviews are sent to that provider. Check that your consent
terms and your institution's rules allow it, or use a local model.

**What it costs.**

| | measured / estimated |
|---|---|
| Gemini 3.1 Pro, one call per interview, `--whole --no-gaps` (measured) | about **$0.43 per interview**, roughly $8.60 for twenty; about 73% of it is the model's reasoning |
| Gemini Pro in windows, the default (estimate) | **2–3×** that. Each window is a separate call, and a reasoning model reasons afresh on every call |
| `openrouter-gemma-4-31b` (measured) | cents for a whole corpus: four full runs of eight interviews cost $0.16 in all |

These are measurements and estimates, not quotes: `estimate` spends nothing, and one
interview gives you the real number.

---

## What you get, and what to cite

```
analysis/<study>/<model>/
    coded/                    one .jsonl per interview, plus _run_manifest.json
    reports/                  one .docx per interview + the Excel workbook (<study>_summary_table.xlsx)
    results/                  the Word analysis (<study>_results_synthesis.docx)
    all_findings.csv          every finding, flat
```

**Read the Excel workbook's *Run integrity* sheet before any other.** It says:
- how much of the workbook was checked against a transcript;
- how many records were rejected;
- whether any finding identifier was used twice;
- for each category column, whether it carries information or is the same value in every
  row.

For a paper you need:
- the model id and the date;
- the study config SHA-256 and the prompt SHA-256 (both in `_run_manifest.json`);
- the verified-quotation percentage;
- the number of findings excluded, and why.

`METHODS.md` has the wording.

Three things to state plainly, because the tool cannot:

- **A verified quotation is a *located* quotation, not a correctly interpreted one.** The
  characters are in the transcript, in a respondent's turn. Whether the finding attached
  to them is a fair reading is yours to judge.
- **The coding frame was read by a person, or it was not.** The confirmation records that a
  yes was given and what it was given about. It cannot record that it was informed.
- **The categories are research design.** The settings file refuses blanks and
  placeholders. It cannot tell you the categories you chose are the right ones.

**Cite the tool** with `CITATION.cff` (GitHub's *Cite this repository* button uses it).

---

## When something goes wrong

Every stop prints what went wrong and the command that fixes it. The common ones:

**`python3: command not found`**, or the Microsoft Store opens. On Windows the command is
`python`, not `python3`. If `python` is not found either, Python is not installed or was
installed without "Add python.exe to PATH": run the installer again and tick it.

**`externally-managed-environment`** when installing. Your system Python refuses packages
installed into it directly. Make the virtual environment in
[Installation, step 3](#3-install-the-packages-in-a-virtual-environment); it exists for exactly this.

**`No module named docx`** (or `openpyxl`, `pydantic`). The packages are not installed in the
Python you are running, usually because the virtual environment is not active in this
terminal. Activate it (the prompt starts with `(.venv)`) or run
`python3 -m pip install -r requirements.txt`.

**`GEMINI_API_KEY is not set`** (or another key). Put it in `api_keys.env`, as in
[Installation, step 4](#4-put-your-key-in-api_keysenv). `python3 analyze.py models` shows which keys are found.

**"Something unexpected went wrong"**, with the details saved to `work/last_error.txt`.
Check that no file the message names is open in Excel or Word, then run the command again.
If it happens again, send `work/last_error.txt` with your report. It holds the error and the
command, not your interviews.

**"no speaker labels found"**: the transcript has no `Name: text` lines. Check that the
speaker labels are on the same line as the speech, or that the file is a two-column table.
An old-format `.doc` cannot be read at all: save it as `.docx`.

**"the respondent was chosen by who SPOKE MOST"**: nothing in the file named a respondent and
nothing matched your `id_pattern`. Declare `id_pattern` in `research/study_settings.json`, or
name the roles per file with `--roles`.

**An interview is missing from the workbook.** A call to the model failed twice in a row
(the host timed out, say), so that interview's coding did not finish. It is kept as
`<id>.jsonl.incomplete`, left out of every count, and named at the end of `run`, on the
first row of the workbook's *Run integrity* sheet and on the first page of the Results
document. Finish it with the command `run` prints, which is the same command with
`--only <id>`:

```bash
python3 analyze.py run --model NAME --only interview03
```

Give it the same options as the first run (`--window`, `--whole`, `--no-gaps`). The workbook
and the analysis are then rebuilt with all interviews.

**A lot of quotations were not found.** Look at the workbook's *Run integrity* sheet first:
- if `Never checked` is high, the transcripts were not found: run `prepare` again;
- if `Not in the transcript` is high, the model is reproducing rather than quoting: try
  another model.

`compare.py --diagnose` explains which of the two it is.

**The codings look thin, or long interviews are coded less than short ones.** After
validating, `run` prints a *Coverage of respondent speech* table. It says how much of each
interview the quotes take in, and warns when coverage falls as interviews get longer.
Windows and the gap round ([Stage 1](#stage-1-coding)) are on by default; `--window CHARS`
changes the window size, and `--retry-empty 2` asks again when a call came back with nothing.
`STAGES.md` says how to choose a window size without a human reference. `METHODS.md` says
why a human coder who marked less than the model is not a level to chase.

**Anything else:** `python3 analyze.py check` re-runs every precondition, and each stage
prints the exact command to fix what it found. Bugs and questions: open an issue on
[GitHub](https://github.com/SpatialHub-MENDELU/VeriQualTool/issues) — never attach
transcripts or keys.

---

## Going further

| Document | What it covers |
|---|---|
| `METHODS.md` | the verification method, agreement with a human coding, Krippendorff's alpha, what "closer to the human coder" means, the coverage rule, languages and scripts, reproducibility, what to write in a methods section |
| `STAGES.md` | every stage and every flag, for driving them directly |
| `model_configs/README.md` | every model-config key, and how to add a model |
| `research/README.md` | every setting, and what an empty list means |
| `verification/README.md` | the comparisons with published human codings: results, limits, and how to repeat them |

The wrapper covers the normal run. Anything unusual means reading `STAGES.md`, for example:
- one interview across five models;
- a re-code with `--force`;
- three overlap thresholds against a human coding.

That is deliberate, and it is why the stages stay runnable on their own.

### What is in this repository

| | |
|---|---|
| `analyze.py` | the wrapper: one command per step, each naming the next |
| `normalize_guide.py`, `bootstrap_study.py`, `settings.py`, `study.py` | your questions and settings turned into a coding frame (`studies/<id>/study.json`) |
| `prepare.py`, `qda_import.py` | stage 0: numbered transcripts, from your files or from a QDA project |
| `code_interviews.py`, `prompt.py`, `prompt_tmpl/`, `providers.py`, `model_configs/` | stage 1: the coding, the prompt it sends and the models it can call |
| `validate.py`, `core.py` | stage 2: record checks and quotation verification |
| `compare.py` | stage 2.5: models side by side, and against a human coding |
| `support.py` | stage 2.6, optional: whether each finding says what its quotation says |
| `report.py`, `synthesize.py`, `locale_packs.py`, `locales/` | stages 3 and 4: the workbook, the per-interview reports and the Word analysis |
| `studies/` | the template a new study config starts from (`_scaffold`), and a filled-in example for an invented study (`example`), which the tests run on |
| `prompt_shas.json` | the hash every shipped study's assembled prompt is pinned to |
| `research/` | the template for your settings, and a guide to it and to your questions |
| `verification/` | the comparisons with published human codings: configs, READMEs, `benchmark.py` and its tools |
| `fixtures/`, `fixtures_test*.py`, `selfcheck.py`, `wrapper_test.py`, `ignore_rules.py` | the tests, and the invented corpus they run on |
| `recover_reasoning.py` | recovers a coding that a host returned in the reasoning field |
| `docs/` | the diagram at the top of this page |
| `METHODS.md`, `STAGES.md` | the method and every stage |
| `requirements.txt`, `requirements-vertex.txt`, `api_keys.example.env` | the packages to install, and the template for your keys |
| `CHANGELOG.md`, `CITATION.cff`, `LICENSE` | the release notes, how to cite the tool, and its licence |

`transcripts/`, `work/` and `analysis/` appear as you work. None of them, and nothing you
put in `research/`, is ever committed.

### Checking the code still does what it says

```bash
python3 selfcheck.py --all-studies      # both suites, under every shipped study
python3 fixtures_test.py                # invented corpus, end to end
python3 wrapper_test.py                 # the quick start above, executed
python3 ignore_rules.py                 # no interview material is committable
```

Run all four before committing a change. None of these touches a real interview.
`wrapper_test.py` runs the commands in this README against four invented transcripts and a
local stub model, so the quick start is a test rather than prose. The version is printed by
`analyze.py` with `--version`.

### Limits worth knowing before you start

- **Reports come out in English or Czech.** Quotations are always in the source's own
  language. The surrounding prose falls back to English until someone writes a locale pack;
  `locales/` has two.
- **Diacritic folding is Latin-only by default.** A Cyrillic, Arabic, Devanagari or Hebrew
  corpus must widen it deliberately, because folding those marks conflates letters that are
  not the same letter. `METHODS.md` explains how.
- **Vertex AI setup happens outside this repository**: a Google Cloud project, billing,
  and one `gcloud auth application-default login`. The personal-key config exists so that
  nobody without a Google Cloud project is blocked.

### Licence

The code and documentation are under the MIT licence (`LICENSE`): free for any use,
commercial included, as long as the copyright notice travels with them. The files in
`verification/ai-impactsk/data/` are the AI-ImpactSK deposit's own metadata, under its
CC-BY-4.0 licence; cite the deposit when you use them.

### Affiliation

VeriQualTool is developed by Jaromír Landa at [SpatialHub](https://github.com/SpatialHub-MENDELU),
Mendel University in Brno.
