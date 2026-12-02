# STAGES.md — driving the stages directly

`analyze.py` covers the normal run. This is everything under it: what each stage does,
every flag it takes, and the cases the wrapper deliberately does not cover — one
interview across five models, a re-code with `--force`, three overlap thresholds against
a human coding, a corpus that is already coded by hand.

## Which study a stage runs

Every stage reads one study config, and which one is decided by `$STUDY_CONFIG`:

```bash
export STUDY_CONFIG=studies/my-study/study.json      # macOS / Linux
$env:STUDY_CONFIG = "studies\my-study\study.json"    # Windows PowerShell
```

Unset, it resolves to `studies/_scaffold/study.json` — a template that loads, assembles
a prompt and passes every check, and that **every coding stage refuses to run under**.
That refusal is the point: if an unset variable fell back to a real study, your interviews
would be coded against it, and every count in the resulting workbook would be computed over
a stranger's coding frame with no warning anywhere.

`analyze.py` sets the variable itself, per subprocess, so nothing it runs depends on
what is in your shell.

## The stages, in order

| | | |
|---|---|---|
| −1 | `normalize_guide.py` | research questions or an interview guide → a draft study config |
| 0a | `qda_import.py` | an existing hand-coded corpus → a reference CSV *(optional)* |
| 0 | `prepare.py` | raw transcripts → numbered turns, and the speaker table |
| 1 | `code_interviews.py` | numbered transcripts → coded records, one `.jsonl` per interview |
| 2 | `validate.py` | coded records → schema check, quote check, a flat CSV |
| 2.5 | `compare.py` | several models, and agreement with a human coding *(optional)* |
| 2.6 | `support.py` | does each finding say what its quote says? a judge model's verdicts *(optional)* |
| 3 | `report.py` | coded records → per-interview `.docx` + the Excel workbook |
| 4 | `synthesize.py` | the workbook → the Word analysis |

Every stage prints the command for the next one. `--help` on any of them is the
authoritative flag list; what follows is what the flags are *for*.

---

## Stage −1 — a coding frame, from questions or from a guide document

Two inputs, one output. Either a flat list of research questions:

```bash
python3 normalize_guide.py --from-lines research/questions.txt \
    --settings research/study_settings.json \
    --study-id my-study --out studies/my-study/my-study.draft.json
```

or an interview guide document, which the model reads:

```bash
python3 normalize_guide.py --in guide.docx \
    --settings research/study_settings.json \
    --study-id my-study --out studies/my-study/my-study.draft.json
```

| | |
|---|---|
| `--from-lines FILE` | one research question per line. **The file owns the wordings and the order, the code assigns the identifiers, and the model is asked only what each question means** — never for anything that could renumber or reword a corpus |
| `--no-definitions` | with `--from-lines`, use each line literally. No model call is made at all |
| `--settings FILE` | `research/study_settings.json`: the site code, the languages, the category vocabularies, the interviewee code shape. Replaces `--country` / `--lang` / `--locale` |
| `--from-json FILE` | re-run the id assignment and the wording check on a proposal already saved, without paying again |
| `--check FILE` | load an existing config and print what every stage will see in it |

The output is always a **draft**, and `study.py` refuses to load a config whose
`review_status` begins `draft`. That gate is not removable: the identifiers and
definitions in it decide every count downstream. `analyze.py approve` satisfies it with
a typed confirmation rather than by editing JSON, which is the same gate met differently.

## Stage −1, the long form — turning an interview guide into a study config

Everything after this reads `studies/<id>/study.json`: the coding frame, the
vocabularies, the coverage rule, the language settings. `studies/example/` is a
filled-in one, for an invented study. For a **new** study, stage −1 drafts one from the
guide document.

```powershell
python normalize_guide.py --in .\guide.docx --study-id watermgmt --country CZ --lang cs --out .\studies\watermgmt\study.draft.json
```

The idea is the one the whole pipeline is built on, applied to the guide instead of
the transcript: **`as_asked` is to the guide what `quote` is to the transcript.**
Every question wording the model returns is located in the source document by the
same index-map search that verifies a quotation, and what gets stored is the
document's own text, not the model's reproduction. A wording that cannot be found is
kept but listed by code, because a paraphrased question wording silently re-scopes a
code for every interview in the corpus.

Four things this stage will not do:

- it writes `study.draft.json` and nothing else, and will not overwrite one without `--force`;
- it sets `review_status` to `draft — not reviewed`, and **`load_study()` refuses a
  config in that state** — a generated frame cannot code a corpus until a person has
  read it and changed that line;
- it assigns every id by counting. The model is not given a field to put an id in, so it
  cannot renumber a corpus between runs;
- it puts the model's vocabulary proposals in `_suggestions`, which every consumer
  ignores. The vocabularies are the buckets every count in your paper falls into.

With no guide document — an oral guide is a legitimate input — pass
`--no-source-verification` and every wording is recorded as unverified rather than
presented as checked.

To see what the pipeline makes of a config you already have:

```powershell
python normalize_guide.py --check .\studies\example\study.json
```

---

## Stage 0a — import a corpus that is already coded (optional)

Some corpora arrive with their human coding attached, as a QualCoder `.qda` or
REFI-QDA `.qdpx` project. Those are worth seeking out, because of what such a
project stores. It does **not** store a coded segment as a quotation. It stores a
pair of character offsets into the source text plus a cached copy of the substring
they select:

```sql
seltext == substr(fulltext, pos0 + 1, pos1 - pos0)
```

A reference built from offsets cannot have been retyped, tidied, elided or
re-punctuated on its way into a spreadsheet. The question that dominates a
reference built from a published quotation table — *can this be located in the
transcript at all* — is settled before the import begins, by arithmetic rather
than by search. On the `bologna-ah` corpus it comes out at 874 of 874.

```bash
python3 qda_import.py --qda ./verification/bologna/Analysis_GTM/Analysis_GTM.qda \
    --out-transcripts ./verification/bologna/raw \
    --out-reference ./verification/bologna/studies/bologna-ah/reference_gtm.csv \
    --researcher-regex '^\s*\*' \
    --researcher-label Intervistatrice --respondent-label Intervistato \
    --verify-against ./verification/bologna/Analysis_GTM/Interview_transcripts
```

The import refuses to proceed if any segment fails that equality, because a
project whose offsets no longer address its own sources would yield a reference
pointing at the wrong passages *while still looking verbatim*. Two differences are
tolerated and named rather than silently absorbed: an empty selection, and a
selection cached with `U+2029 PARAGRAPH SEPARATOR` where the source has a newline,
which is a Qt editor artefact of equal length.

**The transcripts are written out of the database, not copied off the disk.** The
published `.txt` files in a deposit are usually not the text the offsets address —
a BOM, CRLF line endings — and each such difference displaces every later offset
by a growing amount. In the Bologna deposit that reaches 57 characters by the end
of a file: enough to return the wrong sentence, never enough to raise anything.
`--verify-against` measures the gap and reports it.

A QDA project has no idea who is speaking. Where the interviewer's turns carry a
typographic marker, name it with `--researcher-regex` and the export becomes
role-aware; without it each transcript is written as one unattributed turn, and
role checks downstream report `unknown` rather than guessing. A segment running
from an interviewer turn into a respondent turn has no span inside any one turn,
so it can carry no offsets and cannot enter a span-overlap comparison. Those are
counted and reported here, before a model runs, so the reference's usable size is
known in advance instead of appearing later as an unexplained shortfall.

Two things are dropped, loudly, with a count: empty selections, and segments whose
code was deleted from the codebook without its applications (27 of them in the
Bologna deposit). Neither is a fault in the import, and neither is hidden.

**A REFI-QDA project (`--qdpx`).** ATLAS.ti, MAXQDA, NVivo and QualCoder all export
the REFI-QDA exchange format, a `.qdpx` zip of an XML project and each source's plain
text. A project kept in a program's own format (`.atlproj`, `.mx24`, `.nvp`) is
exported from inside the program first; those formats are undocumented, and reading
one directly would mean guessing at offsets.

```bash
python3 qda_import.py --qdpx ./verification/sa-sc/Complementary_Material/sa.qdpx \
    --sources '^Interview Transcript' --id-from '(IP\d+)' \
    --respondent-regex '^\s*(IP\d+|[A-Z][a-z]+|[\u4e00-\u9fff]{1,3})\s*[:：]' \
    --researcher-regex '^\s*(Our survey results|I?Q\s*\d|\d+(\.\d+)*[.)]\s)' \
    --keep-script LATIN \
    --out-transcripts ./verification/sa-sc/raw \
    --out-reference ./verification/sa-sc/studies/sa-sc/reference_gt.csv
```

A `.qdpx` stores a selection's positions and no copy of its text, so the equality
above cannot be checked. Two checks stand in for it, and either failing stops the
import with nothing written: every selection must lie inside its source, and at
least 85% must start and end between words. A coder's selections almost always do,
while positions read under the wrong convention cut words, more and more of them
along a file. The import prints the share for each convention the file could be
using — a CRLF counted as one character or two (`--offsets`), an end position meant
as the character after the selection or its last (`--end`) — and names the one that
fits when the default does not. Where a program writes the start of a selection's
text into its `name`, that is compared as well.

A project can hold more than the interviews: a survey's answers, memos, a
questionnaire. `--sources` keeps the sources whose names match and `--id-from` takes
each interview id from a source's name. The import lists the speaker labels that
recur at line starts and a per-interview line layout, as counts, so the speakers can
be settled without opening a file: `--researcher-regex` for a typographic marker, as
above; `--as-is` when every turn already carries a label such as `Interviewer:`,
which stage 0 then reads itself; or `--respondent-regex` when only the answers are
labelled — a labelled line opens a respondent turn, which runs on over the answer's
further paragraphs until a line matching `--researcher-regex` (by default one opening
with a question number). A line of 25 characters or more recurring word for word in
at least half the interviews ends an answer as well: it is the interviewer's script,
a preamble read out before a question, whatever its wording. Each turn is written
as `Researcher:` or `Respondent:`, and the answer's own label (the part of the match
up to its colon) is dropped from the speech: a label met again inside a turn reads
to stage 0 as another speaker, and it can be a participant's name. A human quotation
that began on a label is trimmed to match, and an answer that is a label and nothing
else — a question left unanswered — is named and not written. The report then says
how many lines went where, and how many of the coder's segments lie inside
respondent turns: a segment in an interviewer turn, or crossing one, means the split
is wrong. A bilingual transcript whose coder coded one language is reduced to it
with `--keep-script` (LATIN, CYRILLIC, CJK ...); every segment kept is moved onto the
new text and still selects the same characters.
Non-text sources and selections carrying no code are counted, not imported, and the
share of each transcript inside a coded segment is printed — how densely the coder
marked, which decides how much a comparison against this reference can say.

Nothing in this stage prints a quotation or a line of transcript. Its output is
counts, speaker labels and source names. It then hands off to stage 0 exactly like
any other raw folder.

---

## Stage 0 — number the turns

**Flags, and what they are for**

| | |
|---|---|
| `--strict` | exit non-zero if any file needs attention. The default stays 0 whatever happened, so a benchmark script can report and carry on; `analyze.py` passes this |
| `--report FILE.json` | one row per file: status, chosen respondent, **how it was chosen**, every label with its turn count and share of the words, and any problem. This is the speaker table, machine-readable |
| `--roles FILE.csv` | `file,respondent,interviewer`, **per file**. `--speakers` applies one list to the whole batch, which is wrong for any corpus whose labels differ between files — it leaves those files with none of their own and pushes them into the who-spoke-most branch |
| `--tables` | read two-column Word tables, speaker in the left cell. Off by default: it changes how a transcript parses, so a corpus asks for it |

The value to look at in the report is `why`. `told`, `named`, `sole non-interviewer` and
`code shape` are evidence. **`volume` is a guess**, and it is the one that fails in the
worst direction.

When the labels share a line with the speech (`Respondent: Yes`), what follows the label
is speech, whatever it looks like. A one-word answer that is itself a speaker's label
(`Researcher`, given as one's role) or ends in a colon stays in the answer, and three
identical short answers are not a speaker. A turn left with a label and no speech is
dropped and counted in the file's note, never silently.


```powershell
python prepare.py --in D:\path\to\raw --out .\prepared --register .\register.csv --country PL
```

Converts your transcripts into `[001] Researcher: …` / `[002] PL_1: …` form, names each
output file after the respondent code, and writes the register that stage 1 uses to
assign `interview_id` and `country`.

Each prepared file starts with a line recording the decision this stage made:

```
# respondent: PL_1

[001] Researcher: Dziękuję bardzo. To zacznijmy od pierwszego bloku...
[002] PL_1: No więc tak, przez ostatnie lata...
```

That header is what makes every later stage use the roles **you checked here**, rather than
re-guessing from the label text. It is why a transcript whose interviewer is called
something unusual — `Osoba A`, `Speaker 1` — is still processed correctly.

**Read the speaker table it prints for every file before going further.** It shows each
label, how many turns it got, and which role it was given. If a label was read as speech,
or the wrong speaker was taken as the respondent, every quote check downstream is
corrupted — and this is the only place you can see it. Two situations are flagged with `!`:

- **only one speaker detected** — the interviewer's label was read as speech and their
  turns are now inside the respondent's. Fix with
  `--speakers "Researcher,PL_1"`.
- **no label recognised as the interviewer** — every turn would count as respondent
  speech. Fix with `--respondent PL_1`, naming the respondent; everyone else becomes the
  interviewer.

This stage makes no API call and costs nothing. Add `--dry-run` to inspect without writing.

## Stage 1 — code each interview

Dry run first — prints token estimates, checks the model id and that each interview
fits the context window, and calls no model:

```powershell
python code_interviews.py --transcripts .\prepared --out .\coded --register .\register.csv --thinking-budget 40960 --dry-run
```

Then for real:

```powershell
python code_interviews.py --transcripts .\prepared --out .\coded --register .\register.csv --thinking-budget 40960
```

One call per interview, temperature 0. Writes one `<interview_id>.jsonl` per interview
containing a `profile` record, `finding` records, and `note` records.

**Why `--thinking-budget 40960`.** On the native Gemini path an explicit budget is the only
measured basis for byte-identical re-runs (`METHODS.md` §6). The flag is Gemini-only, and
without it the default is 0, which pro models generally refuse; the run then falls back to
dynamic thinking and records that it did. Google has deprecated thinking budgets: models
after the 3.x line return 400 for one, and take `--thinking-level` instead.

Already-coded files are skipped. Add `--force` to recode them.

#### Running the same interview on several models

Which model does the coding is a **run profile**, never the study config: a study
definition has to stay portable, and a file carrying an endpoint and the name of an API
key variable is not something to publish beside an interview guide. `model_configs/` holds one
JSON file per benchmark cell.

```powershell
$env:OPENROUTER_API_KEY = "..."
python code_interviews.py --profile openrouter-llama-3.3-70b --transcripts .\prepared --out .\coded_llama --register .\register.csv --only PL_1
python code_interviews.py --profile openrouter-gpt-4o        --transcripts .\prepared --out .\coded_gpt4o --register .\register.csv --only PL_1
```

`--only` takes a file name, a file stem or an interview id, and repeats. **One model per
`--out` directory**: the output file is named for the interview, not for the model, so two
models writing to one directory would overwrite each other — and the second would be
skipped as already coded.

Then run stage 2 over each folder, and **stage 2.5 across all of them at once**
(`compare.py`, below). None of them makes an API call.

Do not read verifiability on its own. It is the share of a model's quotations this code
could find in the transcript inside a respondent turn — a measure of faithfulness, and one
that **rewards silence**: a model that emits three findings and gets two verified scores
67%, a model that emits thirteen and gets twelve scores 92%, and nothing in those two
numbers says the first model ignored most of the interview. Verifiability, yield, guide
coverage and agreement with a human coding are four different questions, and stage 2.5
puts them on one line.

Before the first call, the run checks the endpoint's own catalogue: that the model id
exists, that `--max-tokens` fits what the model can return, and that the prompt plus this
transcript fits the context window. That last check is the important one. Input truncation
is the only failure this pipeline cannot see afterwards — the model codes what it received,
the findings look ordinary, and every quotation from the missing tail comes back NOT IN
TRANSCRIPT, indistinguishable from fabrication and charged to that model in the comparison.

**The set to run.** Five cells spanning the axis that matters for a methods paper: how far
down the price and openness scale verifiability survives.

| Profile | Model | $/Mtok in-out | Why it is in the design |
|---|---|---|---|
| `openrouter-gpt-6-astra` | `openai/gpt-6-astra` | 10.00 / 50.00 | frontier closed weights — the upper bound |
| `openrouter-claude-opus-5` | `anthropic/claude-opus-5` | 5.00 / 25.00 | a second frontier family, so a frontier result is not one vendor's |
| `openrouter-gemini-3.1-pro` | `google/gemini-3.1-pro-preview` | 2.00 / 12.00 | the only cell with a *measured* determinism basis |
| `openrouter-qwen3.8` | `qwen/qwen3.8-2.4t-a95b` | 2.00 / 6.00 | open weights, flagship tier, historically the stronger family on non-English text |
| `openrouter-deepseek-v4-pro` | `deepseek/deepseek-v4-pro-0813` | 1.05 / 3.15 | open weights, a different lineage — the data-sovereignty cell |

The whole 58-interview corpus costs roughly **$25 across all five**. Cost is not what limits this design; it is worth running the full corpus
rather than a sample.

Also present, as the **2024 anchor** — the same protocol against
two-year-old models, which is the generational comparison the paper can make for free:

| Profile | Model | Notes |
|---|---|---|
| `gemini-3.1-pro` | `gemini-3.1-pro-preview`, native | the same model *not* through the aggregator — the control that says whether the transport matters |
| `openrouter-gpt-4o` | `openai/gpt-4o` | 2024 proprietary baseline |
| `openrouter-llama-3.3-70b` | `meta-llama/llama-3.3-70b-instruct` | 2024 open-weights baseline |
| `openrouter-qwen-2.5-72b` | `qwen/qwen-2.5-72b-instruct` | **32K context on this endpoint, not 128K.** Likely refused by the context check for a full interview |
| `openrouter-qwen3-235b` | `qwen/qwen3-235b-a22b-2507` | the Qwen-family cell that fits — 262K context |
| `openrouter-deepseek-v3` | `deepseek/deepseek-chat` | 2024 open-weights, non-reasoning |
| `openrouter-claude-sonnet-4.5` | `anthropic/claude-sonnet-4.5` | sends no `top_p` and no `seed` — Anthropic accepts neither |

**Open-weight set — models a research group can host itself.** Served through OpenRouter,
so a result describes the weights on whichever host served them, not local hardware; the
same profiles pointed at Ollama or vLLM give the genuinely local run. Sizes and licences are
from each model's Hugging Face card.

| Profile | Model | Size, licence | Hostable on |
|---|---|---|---|
| `openrouter-gemma-4-31b` | `google/gemma-4-31b-it` | 31B, Apache-2.0 | laptop, 32–64 GB |
| `openrouter-mistral-small-4` | `mistralai/mistral-small-2603` | 119B, Apache-2.0 | one 80 GB GPU / 128 GB Mac |
| `openrouter-deepseek-v4-flash` | `deepseek/deepseek-v4-flash-0731` | 304B, MIT | server-class only |

`openrouter-qwen3.8` and `openrouter-deepseek-v4-pro` above are the 2.4T and 1.65T
flagships and are not hostable; this set takes each family at a size that is.
`python3 verification/benchmark.py bologna --model <profile> ...` runs it on `bologna-ah`;
`verification/bologna/README.md` has the commands.

**Every one of these profiles pins its host and its precision.** An aggregator routes one
model id to many hosts, and they do not serve the same weights: Gemma 4 31B is served at
fp4 by some and bf16 by others, gpt-oss-120b at fp4, fp8, bf16 and fp16. An unpinned batch
of nineteen interviews was spread across six hosts for Gemma 4 31B and eight for
gpt-oss-120b, at mixed precisions, which is not one measurement. Each profile therefore
carries

```json
"extra_body": { "provider": { "order": ["DeepInfra"], "allow_fallbacks": false,
                              "quantizations": ["fp8"] } }
```

| Profile | Pinned host | Precision |
|---|---|---|
| `openrouter-gemma-4-31b` | DeepInfra | **fp8** — the benchmarks in `verification/` ran at bf16 on Novita, which left OpenRouter in late 2026 |
| `openrouter-deepseek-v4-flash` | DeepInfra | **fp8** — this model has no bf16 endpoint |
| `openrouter-mistral-small-4` | Mistral | **not published** — cannot be pinned |

Every pinned endpoint accepts a seed. `allow_fallbacks` is false deliberately: if the host
is unavailable the run fails rather than quietly coding at another precision — and it does
fail, which is the cost of the guarantee: a Gemma batch pinned to Crusoe aborted four
consecutive interviews on HTTP 429 from a shared upstream pool. Where a model has a second
endpoint at the same precision, move the pin rather than widening it; where it does not,
adding the second host to `order` keeps the precision fixed and makes the split visible per
interview, which is the weaker but honest option.

**Pinning does not buy determinism, and one model shows why.** Three pilots of
gpt-oss-20b (a profile since removed: its pinned host left OpenRouter) on the same interview — same host, same precision, same seed, same
prompt — gave 6,821 reasoning tokens and 15 records; then the whole 65,536-token cap spent on
hidden reasoning with no content at all and `finish=length`; then 25,372 tokens and 33
records. One round in three returned nothing. The seed is advisory and this host does not
appear to honour it, which is exactly what the manifest's `determinism_basis` says rather
than claiming otherwise. Report that failure rate rather than lowering the model's reasoning
effort until it passes: tuning each model until it succeeds measures the tuning.

**A pin goes stale.** The precisions on offer for one model id change without notice:
DeepSeek V4 Flash lost its only bf16 endpoint between two runs, and the pinned batch failed
with `No endpoints found for the request with quantization: bf16` rather than silently
coding at fp4. That is the guarantee working. Re-check before a run:

```bash
curl -s https://openrouter.ai/api/v1/models/<vendor>/<model>/endpoints
```

One model in the set is pinned at a different precision from the rest, and that is a
difference in the measurement rather than in the model — say so when reporting it. The manifest
records the host that served **each interview**, not just the batch, so a folder that did
mix hosts says so per interview.

**Check the profiles before you spend anything:**

```bash
python3 code_interviews.py --check-profiles
```

It reads the endpoint's live catalogue — free, no key needed — and holds every profile in
`model_configs/` up against it. It catches the three ways a profile goes stale, all of which are
otherwise silent: a **retired model id**, a **`max_tokens` above the model's output cap**
(clamped by one host, rejected by another, so two runs of "the same" profile differ), and a
**sampling key the model does not accept**. That last one is the subtle one. An aggregator
DROPS a parameter the model has no support for and still returns 200 — so a profile can
send `temperature: 0` to a model that takes no temperature, and the run manifest records a
control the request never carried. A profile can say `"temperature": null` or
`"seed": null` to send neither, and the determinism basis then reads what is true.

`python code_interviews.py --provider openrouter --list-models` prints what the endpoint serves
now, with context windows, output caps and prices. Prices come from that catalogue, not
from a table in this repository: a model with no published price reports its cost as
unknown rather than borrowing a neighbour's rate.

**Routing is not pinned by default.** One model id on an aggregator can be served by
several upstream hosts at different quantisations, so two runs of the same profile are not
automatically the same run. Each run records which hosts served it in
`_run_manifest.json`; pin them afterwards in the profile's `extra_body`:

```json
"extra_body": {"provider": {"order": ["Fireworks"], "allow_fallbacks": false}}
```

**Pinning the host does not pin the build.** A host can change what runs behind one model id,
and that moves the measurement by itself: one configuration on one host pinned at one quantisation, same prompt,
coded about five points less of a corpus's respondent speech eight days apart. Each manifest
row therefore records `served_model` as well: the model id the endpoint answered with
(Gemini's `modelVersion`), with the endpoint's `system_fingerprint` beside it when it sends
one. Stage 2.5 prints them as `model build`, and warns with `!!` when one model id was
answered by different builds across the runs compared. Many endpoints return only the
requested id; their record then cannot show a change either way, which is why configurations
to be compared are run in one batch (`METHODS.md` §3).

What the manifest will not do is claim a reproducibility basis the run did not have. Only
the native Gemini path has a measured one — an explicit thinking budget. No budget is
invented for a provider that has none, a `seed` is recorded as advisory because most hosts
ignore it, a run with only a temperature says `temperature_only`, and a run with none of
the three says so in as many words. A run whose every call failed never asked for a budget,
so it reports `not established: no call completed` rather than a refusal that was never
issued.

**The manifest is written after every interview, not at the end of the run.** A run killed
part-way — a rate limit, a Ctrl-C — leaves its codings on disk, and written this way each one
has a row naming the model, prompt and host behind it. A later run skips them as `already
coded`, so without those rows the folder would read as complete with no provenance for them.

A folder also states what it cannot account for. `unattested` lists codings no row
explains, and stage 2.5 reports attestation beside the host:

```
  google/gemma-4-31b-it
    served by   Crusoe 10, no manifest row 8  (of 18 coded interviews)
    ATTESTED    10 of 18 coded interviews. 8 have no row in the manifest, so nothing records the model, prompt or host that produced them: interview01, interview02, interview03, interview04, interview05, interview08, ...
```

The breakdown counts interviews, so it partitions the folder: `no manifest row` and `host
not recorded` are different states and are named differently. A model served by its own
vendor has no upstream host, so it gets no breakdown rather than a column of blanks.

The codings are still usable; what is missing is the record of how they were made. Recode with
`--force` if that provenance has to be citable. A folder whose manifest has no per-interview
rows is not accused of anything — it is reported as not recorded per interview, which is a
different statement.

Resuming a folder also warns when **the routing changed** between runs. A host serves one
model id at one quantisation, so a folder half-coded under a pin and half without it holds
two measurements.

#### When the codings look thin: windows, a gap round, retries

Three options for a coding that takes in less of the interview than it could. The first two
are **on by default** — windows of 8,000 characters and a gap round, the configuration every
benchmark corpus is run with. `--whole` and `--no-gaps` turn them off, and `--fill-gaps` states
the gap round explicitly; a run with `--whole` and `--no-gaps` sends each transcript in one
call and asks nothing further. `--retry-empty` is off by default. A run with `--scope` has
neither windows nor a gap round, since neither combines with it; a run with a pinned `--prompt`
is not windowed, and does have a gap round unless `--no-gaps` is given. Read stage 2's coverage
table first — it says whether the problem is long interviews, which is what `--window` is
for — and read `METHODS.md` §3 before judging the
result against a human coding. A human coder who marked less than the model is not a
level to chase with either of the first two.

**`--window CHARS` — a long interview in several calls.**

```bash
python3 code_interviews.py --transcripts ./prepared --out ./coded_w16k --register ./register.csv --window 16000
```

A model writes about the same amount per call whatever it is given, so the share of a long
interview it takes in thins out: on the Bologna benchmark Gemini covered 88% of the
human-coded text on the shortest interviews and 45% on the longest third. `--window` cuts
each transcript into windows of whole turns, about CHARS characters each, codes each in a
call of its own, and merges them into one `<id>.jsonl` — profile, then findings, then
notes, with finding ids renumbered in order. A finding that came back without its `subq`
field is numbered under the code its own id names, and the run says how many there were;
the field itself is left for stage 2 to restore. A finding with no code at all keeps the
id it came with, and no renumbered finding is given that id. The cuts follow rules, not the count alone:

- a turn is never cut, so a turn longer than CHARS is a window of its own;
- a window never ends on an interviewer turn — a question travels with its answer — and
  closing interviewer-only turns join the window before them rather than become a call
  with nothing quotable in it;
- the transcript's header (the `# respondent:` line among it) goes into every window and
  counts toward its size; windows never overlap.

Each call's prompt names its turns (`turns: [041]-[078] of [001]-[160] (call 2 of 4)`), says
that no other call sees them so every substantive respondent passage must be coded, confines
the completeness sweep to the excerpt, and asks for the profile only from the window that
starts at the first turn. A transcript that fits in one window is sent in one call, with none
of this.

*Cost.* Every window re-sends the whole coding prompt, itself tens of thousands of
characters; the transcript is sent once in total. `--dry-run` estimates the windowed total
(`k windowed call(s)`) and checks the largest single call against the context. The minimum
is 2,000 — a guard against a typo, not a recommendation. Refused beside `--scope` (every unit
group against every window) and `--prompt` (a pinned prompt file cannot be told it is
reading an excerpt).

*Choosing CHARS without a human reference.* Code the **longest** interview at several
sizes — halving each time works: 32000, 16000, 8000 — each into its own `--out`, run stage 2
with `--transcripts` on each, and take the largest size below which the coverage it prints
stops rising. Smaller windows cost more and buy nothing once coverage has levelled off.
With a reference, also put the folders through stage 2.5 and read the density error beside
Q: a smaller window that raises coverage by pushing the model's share of the speech past
the human's has moved away from that coder, not towards it.

The manifest records `window_chars` for the run and `windows` (how many) on each row. A
folder already holding codings made at another window size, or without one, gets a `!`
warning, and those interviews are skipped as already coded with a note saying so. Use a new
`--out` per size.

**A call that fails at the endpoint is asked once more, always.** A timeout, a 5xx, a
dropped connection, or an aggregator's 200 with an error body and no choices (`NO_CHOICE 504
The operation was aborted`) is the host failing, not the model answering. Such a call, if it
returned nothing, is sent again once, unchanged (same request, same seed), after 20 seconds.
The log says so, and the manifest row records both attempts under `retries`, the first with
`"retried_because": "api_failure"`. A 4xx (credits, a wrong model id, a refused request) is
not retried, because it fails the same way again. A call that returned findings before it
failed is not re-asked either: what it returned is kept and the coding stays incomplete.
This retry is independent of `--retry-empty` and does not count against it.

**An interview that does not finish is named, not dropped.** If a call still fails, the
interview's coding is written as `<id>.jsonl.incomplete`, so that nothing reads a partial
coding as a finished one. Stages 2, 3 and 4 then name every such interview: stage 2 and 3 at
the end of their output, stage 3 on the first row of the workbook's *Run integrity* sheet
and in its `_manifest.json` (`left_incomplete`), stage 4 on the first page of the Results
document. Every count those stages print is over the interviews that finished.
`analyze.py run` ends by listing the command that finishes each one: the same `run` with
`--only <id>`. A finished `<id>.jsonl` replaces the partial one; the `.incomplete` file can
stay, since nothing reads it.

**`--retry-empty N` — calls that come back with nothing.**

A call is EMPTY when it returns no records at all, or no finding while it did not complete:
reasoning that ran to the output cap, the whole answer in the reasoning field,
`finish=stop` with no content. A complete call with a profile and no finding is an answer —
an interview with nothing to code — and is never retried. With `--retry-empty N` an empty
call is asked again as a fresh conversation, up to N more times; with `--seed`, attempt k is
sent seed + k − 1, so a retry is a new sample. Under `--window` or `--scope` only the call
that came back empty is asked again. Default 0, never. deepseek-v4-flash, the model closest
to the human coder on the Bologna benchmark, lost 6–7 of 19 interviews per run this way.

Every attempt is paid for and counted in the interview's tokens, and every unusable response
is kept: `<id>.raw.txt`, then `<id>.raw.2.txt`…; a window's as `<id>.raw.w3.txt`,
`<id>.raw.w3.2.txt`; a scope's as `<id>.raw.s2.txt`. None of those names matches `*.raw.txt`,
so `recover_reasoning.py` never mistakes one for a whole interview's answer. The manifest
records `retry_empty` for the run and, on each row, `retries` — every attempt of every call
that was asked again, with its outcome, records, tokens, seed and call — or null. Nothing is
recovered from reasoning text.

Report the retries with the results. A folder coded with them has fewer empty interviews by
construction, so its empty-call rate is not the model's — the point the gpt-oss-20b pilots
above make. A window that honestly holds nothing to code, closing thanks for instance, also
comes back empty and is asked again N times.

**`--fill-gaps` — a second look at what the coding left out.**

```bash
python3 code_interviews.py --transcripts ./prepared --out ./coded_gaps --register ./register.csv --fill-gaps
```

Left to itself a model does not look again — 37 of 38 Gemini codings of the Bologna benchmark
finished in a single round — and on that benchmark 81.5% of the respondent speech the model
left uncoded was speech the human coder had coded. After an interview's coding completes, the
gap round lists the stretches of respondent speech no quote lies in, each at
least `--gap-min-tokens N` long (default 40 tokens, converted at the study's
`text.chars_per_token` — 120 characters at 3.0), numbered `G01`, `G02`… and shown by turn and
opening and closing words. In the conversation it coded in — the same first turn, then its
own coding as its answer — the model gives each stretch one of two answers: code it as new
findings, or dismiss it with a one-line `gap_decision` as not substantive. A stretch that
gets neither is listed once more; what is still unanswered is counted and left. A windowed
coding gets one gap call per window holding a stretch, re-sending that window.

Dismissing is an ordinary answer, and the message says so. A model handed a passage tends to
code it, and coding everything drives chance-corrected agreement with a human coder below
zero, because that coder left text uncoded on purpose. So the round is judged on whether its
dismissals are *selective*, never on the coverage it adds.

What joins the coding: new findings, numbered on from each sub-question's highest id so no
first-round id changes, and new notes. What does not: `gap_decision` lines, a second
`profile`, and a new finding that repeats an existing one — same sub-question, and spans
overlapping by half the shorter or, for a quote the transcript does not contain, the same
words — which is dropped and counted. A new quote is located only to see which stretch it
answers; stage 2 verifies it like any other.

*Cost.* Each gap call re-sends the coding call's first turn (prompt and transcript, or
window) with the coding after it, so a round costs about one more coding call's input per
interview, plus its output and any re-ask; the tokens are added to the interview's total.
`--dry-run` cannot estimate it — what it sends depends on what the first round leaves. A gap
call too long for the context is not sent: its stretches count as unanswered and the coding
is kept as it was.

*When it runs.* Only after a coding that completed; an incomplete one gets
`note: no gap round` and is written as it stands. Ctrl-C during the round writes the coding as
`.jsonl.incomplete`, so a re-run codes that interview again. Refused beside `--scope`: no
scoped call saw the whole guide, so none of them is the one to ask. `--gap-min-tokens`
without a gap round, or below 1, is refused.

*What it writes.* `<out>/<id>.gaps.json`, beside the finished coding only, with no
transcript text: each stretch as `gap_id`, `turn`, `start`, `end` (offsets into the turn's
own text), `chars`, `answer` (`coded`, `dismissed` or `unanswered`) and `findings_added`,
and a `summary` of `listed`, `coded`, `dismissed`, `unanswered`, `findings_added`,
`outside_gap` (new findings quoting no listed stretch — kept), `duplicates_dropped`,
`profiles_dropped`, `density_before`, `density_after`, `min_chars` and `outcome`. One finding
overlapping two stretches counts toward both, so the per-stretch counts can add up to more
than `findings_added`. A `--force` recode that has no gap round removes the sidecar of the
coding it replaces. The manifest records `fill_gaps` (`{"min_tokens": N}`, or null) for the run
and the same summary as `gap_round` on each row — `{"skipped": why}` when the coding did not
finish. Stage 2.5 reads `.gaps.json` against a `--reference`: its gap-round table says how
much of the stretches the round coded, and of those it dismissed, the human coder marked —
whether the dismissals were selective.

**`--fill-gaps-only FROM_DIR`** codes nothing. It takes each interview's coding in FROM_DIR as
the first round, runs only the gap round, and writes the merged coding to `--out`, which must
be a different folder so the before/after pair survives:

```bash
python3 code_interviews.py --transcripts ./prepared --out ./coded_gaps --register ./register.csv --fill-gaps-only ./coded
```

The gap calls are the ones the gap round would have sent straight after coding, byte for
byte, so this is the cheap way to add a round to a folder already paid for, and here
`--dry-run` can estimate the first ask. Interviews FROM_DIR holds no finished coding of are
skipped. Pass the same `--window` as the run that made FROM_DIR, or none. A different window,
model, prompt or study is warned about — the model is shown that coding as its own earlier
answer — and `--prompt FROM_DIR/_prompt_used.md` pins the original prompt (see *Pinning a
prompt* below). The manifest's
`derived_from` names FROM_DIR and what its manifest says made it; the tokens here are the gap
calls' alone. A folder whose earlier interviews had a different gap round, or none, is warned
about as for windows.

**Through `analyze.py`.** `python3 analyze.py run --model NAME` passes `--window`, `--whole`,
`--fill-gaps`, `--no-gaps`, `--gap-min-tokens` and `--retry-empty` on to this stage, and only
when given, so a run without them gets this stage's defaults (windows of 8,000 and a gap
round). `analyze.py run` codes into one
`coded/` folder per model, so re-running it with a window or a gap round skips every
interview already coded there, with the `!` note — add `--force` to recode them, or drive
this stage directly into a new `--out` to keep both. `--fill-gaps-only` needs that second
folder, and is run here.

### Pinning a prompt

`--prompt FILE` sends a prompt file instead of assembling one from the study config. Pinned
to a run's `_prompt_used.md`, it sends what that run sent: assembly puts each interview's id
in four places — the OPTIONAL OVERRIDES block, the worked example, the example `finding_id`
and the rule for naming an interview the transcript does not name — and the pinned file gets
it in the same four. That holds when the file was written under the same `STUDY_CONFIG`
(even if the template has changed since), and the run says at its start whether it does. A file written
under another study config, or by hand, has nowhere certain for the id beyond its overrides
lines, so only those are filled; the run says so with `!`, and the manifest records it
(`prompt_pinned` for the run, `prompt_ids_placed` per interview). Such a prompt tells the
model the interview's id once and shows it the placeholder in the example, which is the
disagreement the worked example is retargeted to avoid. `--prompt` is refused beside
`--window` and `--scope`, which both rewrite the prompt per call.

## Stage 2 — validate

```powershell
python validate.py .\coded --transcripts .\prepared --merge .\coded\all.csv
```

Checks schema, closed vocabularies, coverage arithmetic — and, because `--transcripts` is
given, searches for every quotation in the source transcript. Two failures become visible
that are otherwise invisible:

- a quote **not in the transcript at all** — the finding has no evidence;
- a quote found **only in an interviewer turn** — the interviewer's words are never data.

Writes `<name>.repaired.jsonl` with exact transcript quotes and corrected `quote_loc`.
A quote that could not be located is left exactly as the model wrote it, so the repaired
file never launders an unverifiable claim into a verified-looking one. Each quotation is
checked on its own, by its position in the file, so two findings that share a
`finding_id` each get their own verdict, and neither is given the other's text.

Two more repairs, each printed with the line of the model's file it touched:

- **a `subq` the finding left out** is put back when the finding's own `finding_id` is a
  whole id under this interview's name naming a code on the list
  (`<interview_id>-<subq>-NN`), and its `unit` is that code's section. Only a field that
  is absent is restored: an empty or unknown `subq` is the model saying something, and
  stays an error. On a guide with a single section the `unit` rules nothing out, and the
  id decides alone. Without its code a finding counts in no sub-question — not in the
  coverage records, `all.csv` or any per-code figure. Coverage records the model wrote
  itself are rebuilt once a code is restored;
- **a `finding_id` an earlier finding already holds**, or no id at all, is given
  `<interview_id>-<subq>-NN`, one above the highest number of that sub-question, stepping
  over every id already in the file. The first holder keeps its id.

Verification messages name each finding by its line as well as its id, because two
findings can share an id and the repaired file may give one of them a new one. A line
that would not parse is kept in the repaired file as it was, for later stages to report.

The model's own `<name>.jsonl` is never changed, and the errors these repairs settle are
still reported, because they describe what the model wrote: the exit code is non-zero if
the model's file has an error, repaired or not, and stage 2.5's `schema err` column
counts from the original. `all.csv` is every finding as one flat table, for your own
cross-tabs in R, SPSS or Excel.

**Which stages read the repaired file.** Stages 2.5 and 3 both do, by one rule: given a
folder, each interview is read from `<name>.repaired.jsonl` where there is one, so the
restored codes and the fresh ids reach the comparison, the workbook and, through the
workbook, the Results document. Both stages still verify every quotation themselves. A
repaired file **older** than the model's `<name>.jsonl` repairs a coding that has since been
replaced — the interview was coded again after stage 2 ran — so the model's file is read
instead, with a note to run stage 2 again. A file named on its own is read as named. Stage
3's `_manifest.json` records which file each interview came from (`coding_files`).

**How much of each interview the coding takes in.** With `--transcripts`, the report ends
with one more table (the figures here are invented):

```
=== Coverage of respondent speech ===
interview  respondent chars  coded chars  coverage
iv01                  18204        10822     59.4%
iv02                  41377        12950     31.3%
...
corpus: 44.8% of 240311 respondent characters pooled | mean 52.0% | min 28.1% (iv07) - max 71.5% (iv04) | Spearman rho -0.71 between respondent characters and coverage (n=19)
```

Coverage is the share of the respondent's own speech that the coding's quotes take in, as a
union per turn: a passage three findings quote counts once. A quote not found, or found only
in an interviewer turn, covers nothing. It is measured on the records after repair and
verification — what `.repaired.jsonl` holds, and what stage 2.5 reads. *Pooled* weighs each
interview by its length, *mean* weighs them alike; the two differ exactly when coverage
depends on length.

The same figures, ids and numbers only, are written to `_coverage_density.json` in the
folder validated (for files from several folders, their deepest common one), replaced on
every run. A folder that cannot be written to costs the file and nothing else. Without
`--transcripts` one line says coverage was not measured and nothing is written, and the exit
code never depends on any of it. Every quote is located a second time for this, so
`--transcripts` takes a little longer.

Coverage has no target, and none is set: a coder working to a narrow frame codes little of
the speech and is right to. The level can only be judged against a human coder's own on the
same interviews, which is stage 2.5. What can be judged without one is the **gradient**.
When Spearman's rho between respondent characters and coverage is −0.5 or below, over at
least five interviews, stage 2 warns — `! coverage falls as interviews get longer` — and
names what stage 1 can still do, read from the folder's `_run_manifest.json`: `--window` and
`--fill-gaps` for a folder made with neither, a gap round on the folder itself for one
already windowed, windows for one already gap-filled, and a smaller window for one that had
both. That is the signature of a model writing about the same
amount per call, not of the interviews: on the Bologna benchmark the human coder took in 88%
of respondent speech in every interview, long or short (coefficient of variation 0.06), and
Gemini's coverage fell with length at rho −0.75.

## Stage 2.5 — compare models, and check against a human coding

Documented in `METHODS.md`, because reading its output correctly is a methods question
rather than a flag question. The flags themselves:

```bash
python3 compare.py coded_a coded_b --transcripts ./prepared \
    --reference --min-overlap 0.5 --csv out.csv --json out.json
```

Two things worth knowing before you run it:

- **Pass `--transcripts` explicitly.** Without it the folder is taken from each run's
  manifest, which records the path as it was typed. That resolves until something moves.
  When it does not resolve, every quotation is reported UNCHECKED rather than erroring —
  so a published verified-% can be recomputed from nothing. Against a human reference
  the stage refuses instead, and naming the folder removes the question.
- **Report three thresholds, not one.** The overlap threshold is the share of a span two
  codings must have in common before they count as the same evidence. It is a judgement.

**What `--reference` prints, in order.** First, notes on the reference itself. Then, per run,
a **scorecard**: how much of the speech each side marked, where the model's marking falls
given those amounts, how each side cut the text, and whether the model's codes track the
human's labels. Only then the recall, precision and coverage tables, under the heading
`diagnostics — these rise with the amount of text coded`, with coverage and text precision
beside their chance values (recall and precision have no closed-form one). The order is
deliberate: recall and coverage go up when a side marks more text, whatever it marks, and a
reader who stops at the first table should have seen the figures that do not. `METHODS.md`
§3 says how to read each one. The α legend says that 0 is chance only when both sides mark
the same amount.

The notes account for every human segment no figure includes. Segments that lie in
interviewer turns — the reference coding speech the model is forbidden to quote — are left
out of every figure and counted in a `!` line. Segments that locate nowhere are counted with
their share of the characters the human quoted, and the line names `--reference-only
--diagnose`. A segment that runs across turns — a question and its answer selected as one —
is cut exactly at the turn boundaries and its respondent parts compared as one segment; it
stays unlocated if anything else lies between the turns, or if the selection occurs twice.
An **edited** quotation — a filler dropped, a passage cut from the middle, a word of the
coder's own at the opening — is anchored at its verbatim runs when they cover at least 80%
of it in order, and compared as one segment; the header counts them. `--exact-reference`
leaves them unlocated. `METHODS.md` §3 gives the rule.
A finding id used twice in one coding is counted twice rather than collapsed, with a
warning; stage 3 looks findings up by id, so fix the ids.

`--json` carries all of it: the scorecard under `scorecard` (`pooled`,
`mean_over_interviews`, `per_interview`), and the counts above as
`human_segments_interviewer_turn`, `human_interviewer_turn_chars`,
`human_segments_split_across_turns`, `human_segments_edited`, `human_segments_unlocated`,
`human_unlocated_quote_chars` and `human_unlocated_chars_pct`.

`--csv` and `--json` also carry `no_quotation`, the findings whose quote is empty or only a
mark. The column comes after the diagnosis columns. `not_found` does not include
those findings, so `verified + interviewer_turn + not_found + no_quotation` equals
`checked`. Stages 2 and 3 record them as `not_found`, their one state for a quotation that
is not evidence.

**`--per-interview FILE.csv`** (needs `--reference`) writes the scorecard one row per (run,
interview), so a pooled figure can be traced to the interviews that make it. The columns are
fixed — `--help` lists them in order, and later versions only append. Shares are fractions of
that interview's respondent speech; an empty cell is a figure undefined there, such as Q
where one side marked nothing or everything.

**Is a difference bigger than the noise? `--arm`.** Two runs of one model and prompt do not
land in the same place on one interview, so one run each of two configurations cannot say
whether a window size, a gap round or a prompt change did anything. Run each configuration
at least twice, each into its own `--out`, and give each as an arm:

```bash
python3 compare.py --transcripts ./prepared --reference \
    --arm whole=coded_r1,coded_r2 --arm w16k=coded_w16k_r1,coded_w16k_r2 \
    --baseline whole --arms-csv arms.csv
```

An arm's folders are replicates of one configuration, pooled per interview. After every
folder's own report (labelled `ARM [folder]`), the arms block gives each arm's mean and its
**replicate SD** — how far two runs of it land apart on one interview — then each arm against
`--baseline` (default: the first `--arm`), paired interview by interview: the mean
difference, its 95% interval from resampling interviews, how many interviews moved up and
down with the sign test on that split, σ, the **minimum detectable effect** 2.8σ/√n, and a
verdict: `exceeds noise` (above the MDE, and the interval leaves out zero), `varies by
interview` (above the MDE, but the interval takes in zero) or `within noise`. The figures
compared are the model's share of the speech, passages per 1,000 characters, median quote
length and findings per interview; with `--reference`, also density error, Q, specificity,
specificity above chance (specificity less 1 − the model's share, its value at random
placement; its ceiling is the model's share, so read it beside that), α and α normalised
(while the model marks less than the human, the purity of its marking) — then `Yule's Q,
pooled` and `specificity above chance, pooled`, computed once from characters summed over
interviews, and last `AMI by category` and `AMI by code, shared segments`, over only the
human segments every folder of every arm labelled. The pooled and shared-segment rows have
one value per run, an interval that resamples interviews for every arm at once, and a
verdict from that interval alone. Between a gap-round arm and the arm it was run on
(`--fill-gaps-only`, recorded as `derived_from` in each folder's manifest) the shared-segment
rows say `inherited` instead: a gap round quotes only what the first round left, so on the
segments both labelled its labels are the first round's own, and the row compares a coding
with itself. An arm that is a gap round of any other arm is named under the tables, since its
AMI rows repeat that arm's. An arm run once has no noise floor, and the per-interview
verdicts say so rather than guessing one. Run every arm of a comparison in one batch: the
same configuration run on another day has landed further from itself than the MDE. `METHODS.md` §3 says what the MDE means for a
design, and why placement is judged on Q.

Only interviews coded in every folder of every arm are compared; the rest are listed with the
reason. A coding with no finding counts as no coding here, so an interview where one
replicate found nothing drops out rather than counting as a share of 0 — read that list.
Refused: positional folders beside `--arm` (a folder is a run of its own or an arm's
replicate, and which is not guessed), a malformed value, a label or a folder given twice, an
unknown `--baseline`, `--baseline` or `--arms-csv` without `--arm`, `--reference-only`,
`--all-interviews`, and an arm folder with no codings. Replicates that disagree on model,
prompt or study are warned about with `!!`, not refused; arms that differ by prompt on
purpose also trigger the usual `DIFFERENT prompts` warning, which is then expected.
`--arms-csv` writes one row per (arm, metric) — `arm, baseline, metric, n, mean_diff, ci_lo,
ci_hi, sign_p, sigma, mde, verdict`, shares as fractions, an empty verdict for no noise floor,
`inherited` on the shared-segment rows of a gap arm against its own first round, and empty `sign_p`, `sigma` and `mde` on the pooled and shared-segment rows (`q_pooled`,
`specificity_above_chance_pooled`, `ami_category_shared`, `ami_code_shared`) — and `--json`
gains an `arms` key.

**The union of replicates.** With `--arm` and `--reference`, a last block reads each arm
that was run at least twice as one coding made of all its runs: a human segment is found
when any run quotes it. For each such arm it prints how many segments every run found, how
many only some did and how many none did; the recall of one run and of the union, with the
two values the single runs allow (the best run's, had they missed the same segments, and 1 −
the product of their miss rates, had each missed independently); the share of one run's
misses that every run makes; and on how many of the segments every run found the runs gave
one code. A table then sets one run beside the union on recall, the human-marked text also
marked, the share of speech coded, pooled Q and specificity above chance, and the label
figures, with the union − one run differences and their intervals over interviews. Nothing
is coded again and no option is needed. A union has no replicates of its own, so it carries
no replicate SD, MDE or verdict. An arm whose replicates were checked against different
transcripts gets no union, and the block says so. `--json` gains a `union` key.
`METHODS.md` §3 says how to read it.

## Stage 2.6 — does each finding say what its quote says? (optional)

Stage 2 proves a quotation is in the transcript. It does not prove the `finding`
sentence written about it is true to it. This stage asks a second model, finding by
finding, whether the claim stays inside its quote, and — where there is one — whether
`quote_en` is a translation or a summary of it.

```bash
python3 support.py ./coded --transcripts ./prepared --profile openrouter-deepseek-v4-flash
python3 support.py ./coded --transcripts ./prepared --profile openrouter-deepseek-v4-flash --dry-run
```

Writes `coded/support/<id>.support.jsonl` (one line per finding) and
`_support_manifest.json` (judge, prompt SHA-256, counts, tokens). Re-running skips
interviews already judged by the same judge and prompt; `--force` judges them again.

Per finding:

| field | values |
|---|---|
| `claim` | `supported`, `overreach` (adds a detail, generalises, or is more certain than the respondent), `unsupported` (the quote does not speak to it), `contradicted`; empty when the judge gave no valid verdict |
| `issue` | `adds_detail`, `generalises`, `more_certain`, `wrong_actor_or_object`, `wrong_stance`, `other` |
| `translation` | `faithful`, `loose` (a paraphrase or summary), `altered` (meaning added, dropped or changed); empty where `quote_en` is the quote itself |
| `reason` | the judge's one line, naming the word or detail at issue |

Four things to keep in mind:

- **Diagnostic only.** No finding, status or count changes. A verdict is a model's
  opinion; read the flagged findings rather than citing the rate.
- **Judged on the quote alone**, as the coding prompt's rule 1 requires of the finding.
  Only findings whose quote was verified are judged.
- **Judge with another model family than the coder.** On the three public benchmarks
  (2026-10-18), Gemma 4 31B, Mistral Small 4 and DeepSeek V4 Flash each judged Gemma's
  and Mistral's codings. DeepSeek caught all but two of 817 planted faults and flagged
  22–30% of untouched findings, most of them real overreach on reading. Gemma caught 98%
  of planted faults but passed about four in five of those real ones. Mistral missed
  half the invented clauses. The stage warns when the judge is the coding model.
- **Validate the judge first.** `verification/support_benchmark.py` plants known faults
  (swapped claims, negations, invented clauses, swapped translations) among real
  findings and reports how many the judge catches, and which untouched findings it
  flags.

## Stage 3 — reports

```powershell
python report.py .\coded --transcripts .\prepared --out .\reports --expect PL_1..PL_15
```

Given a folder, it reads each interview from stage 2's `<name>.repaired.jsonl` where a fresh
one exists (see *Which stages read the repaired file* under stage 2), so run stage 2 first.

Produces:

- `reports\<id>_report.docx` — one per interview: profile, then unit → sub-question →
  each finding with its verbatim quote, English translation, turn number and full coding.
  Findings whose quotes failed verification are flagged in red and excluded from evidence.
- `reports\<study>_summary_table.xlsx` — five sheets: **Findings** (every finding, every
  field, plus verification status), **Coverage** (interviews × the guide's codes),
  **Run integrity**, **Profiles**, **Validation**.

  **Run integrity** is the sheet to read first. It says how much of the workbook was
  actually checked against a transcript, how many records stage 2 rejected, whether any
  finding id was used twice, and — for `groups`, `time_frames` and `level_referred` —
  whether the axis carries information or is the same value in every row. A vocabulary
  filled in with one placeholder value validates, codes and reports without a single
  error, and produces columns that look like measurements and are not.

  A finding whose quote was never checked against a transcript is **not** counted as
  evidence anywhere in the workbook — the same rule stage 4 applies. Pass
  `--allow-unchecked` to include it, and the workbook will say so on its face.

`--expect` guards the denominator: every figure in the Results is *n of TOTAL*, so a
silently missing interview would put a wrong base into the paper. It accepts a range
(`PL_1..PL_15`), a list (`PL_1,PL_2`), or a count (`15`).

## Stage 4 — Results synthesis

Dry run builds the document and all counted appendices without calling the model:

```powershell
python synthesize.py .\reports --out .\results --expect PL_1..PL_15 --dry-run
```

```powershell
python synthesize.py .\reports --out .\results --expect PL_1..PL_15
```

One call per code in the guide. Produces
`results\<study>_results_synthesis.docx`: the Results text with respondents grouped by
substance, exact counts, block quotations with the original beneath, endnote attribution
listing every respondent behind each count, and three appendices — **A** solutions,
**B** coverage and stance/claim-type/level distributions, **C** the evidence audit.

Appendices A–C involve no model call at all; they are counted from the coded data.

**Which model writes it is a run profile, the same as stage 1.**

```bash
python3 synthesize.py ./reports --out ./results --profile openrouter-gpt-6-astra
```

Nothing about cross-case synthesis is Gemini-specific, so a researcher holding one vendor's
key can both code a corpus and write it up. Without `--profile` it takes the native Gemini
path. Where an endpoint cannot take a JSON schema the
instruction asks for JSON in words instead, and the reply is validated against the schema
either way — a weaker structured-output tier costs a retry, never an unvalidated Results
section.

---
