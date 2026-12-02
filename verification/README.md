# Verification

The benchmark corpora: public interview studies that a person has already coded, used to
check that the pipeline does what it claims. Nothing here is needed to analyse your own
interviews.

The point of a benchmark corpus is that the same interviews exist twice: coded by a
person, and coded by this pipeline. So the comparison can be made, and anyone can repeat
it from one command.

| Folder | Interviews | Human coding | Status |
|---|---|---|---|
| [`bologna/`](bologna/README.md) | 19, Italian — research data in the arts and humanities | grounded theory, 259 codes, QualCoder | benchmarked |
| [`sa-sc/`](sa-sc/README.md) | 8, English — software architecture and source code | grounded theory, MAXQDA | benchmarked |
| [`ai-impactsk/`](ai-impactsk/README.md) | 58, Slovak — AI adoption in enterprises | thematic analysis against a fixed codebook of 24 codes, **AI-assisted first pass** reviewed by the authors | benchmarked |

Each folder's README says where the deposit comes from, how to set it up, how to run it,
and what it has shown so far.

**Provenance of the figures.** The figures in these folders were measured before the 1.0.0
release, on the dates they carry. Prompts sent today differ from those runs at least in the
record-format id, so a rerun will not match the prompt hash in those runs' manifests.

## One folder per corpus

Every corpus is laid out the same way, and moves as one folder:

```
verification/<corpus>/
    README.md          what it is, how to set it up, results so far
    benchmark.json     the four paths benchmark.py needs
    studies/<id>/      the study config, and the human coding beside it
    raw/               transcripts as imported
    prepared/          transcripts numbered by stage 0 — what the model reads
    register.csv       file -> interview id
    <the deposit>      as downloaded and unpacked
```

A study config finds its human coding relative to its own folder, so a corpus folder can be
moved without editing anything inside it. `study.find_study("<id>")` finds a config under
`studies/` or under any `verification/*/studies/`.

## Running a benchmark

One command, on Windows, macOS or Linux, from the project root:

```bash
python3 verification/benchmark.py
```

With no arguments it lists the corpora and says whether each is ready. Then:

```bash
python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b --show
```

`--show` prints every command the run would make and makes none. Without it:

1. the model codes every interview in windows of 8,000 characters;
2. a gap round follows: the model is shown the stretches of respondent speech that no quote
   covers, and codes or dismisses each one;
3. both steps are done twice (two replicates);
4. one comparison against the human coding follows, with each configuration as one arm.

This is the configuration the Bologna screen chose. Every corpus is run the same way, so
that no corpus gets a configuration picked from its own results. `--whole`, `--no-gaps`,
`--replicates N` and several `--model` flags change the design. `--pilot` codes one
interview first, which costs cents.

Everything is written to `analysis/<study>/benchmark/<batch>/`. The batch is today's date:

- **Same command, same day:** it resumes, and interviews already coded are skipped.
- **Same command, another day:** it starts a new batch. The same model, served on different
  days, has drifted by about five points of coverage, so arms are only compared within
  one sitting.
- **Resuming a batch:** pass `--batch NAME`.

`batch.json` in the batch folder records exactly what was run.

**What `compare.txt` holds**, in order:

| Block | What it answers |
|---|---|
| yield and verifiability | how many findings each run made, and how many quotations were found word for word |
| findings per code | where the runs put them |
| scorecard, one per run | against the coder: how much was marked, where, how it was cut, and whether the labels agree |
| diagnostics, and text coverage | recall, precision and the coder's text the model quoted, beside their chance values |
| gap round | whether the round dismissed what the coder left unmarked |
| quotations that could not be verified | why each failed, in counts |
| provenance | which model build and host served each run |
| arms | each configuration against the first, beside the noise between its replicates |
| the union of replicates | which of the coder's segments every run found, and what the runs find together |

`arms.csv` and `per_interview.csv` carry the arms table and the scorecard as figures.

**Reading a batch again.** The comparison is a reading of the codings, and a batch can be
read more than once without coding anything. `--compare-only` runs only the comparison: no
model is called and no key is needed. Give it the batch and the options the batch was coded
with:

```bash
python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b --batch ai-impactsk-full --compare-only
```

A reading that departs from the default writes files of its own beside `compare.txt`, so
none replaces another:

| Option | Files | What it changes |
|---|---|---|
| (none) | `compare.txt`, `arms.csv`, `per_interview.csv` | the default reading |
| `--min-overlap 0.3` | `compare-overlap30.txt`, … | the share of a span two codings must have in common |
| `--exact-reference` | `compare-exact.txt`, … | an edited human quotation stays unlocated instead of being anchored at its verbatim runs |

## Frozen batches

A batch whose figures go into a paper can be frozen with `benchmark.py --article`. It is
named `article-<date>` under `analysis/<study>/benchmark/`, starts only from committed files,
records the commit and a fingerprint of the code, model configs, study config, human reference
and transcripts in its `batch.json`, refuses to resume if any of them changed, and is listed in
`analysis/article_index.json` with an `ARTICLE.md` beside its results. With several models,
`--parallel` runs them side by side, each model's steps in order, one log per step under
`logs/`. Models run on different days carry serving drift between them; models in one batch
do not.

## Results at a glance

These results come from `openrouter-gemma-4-31b`, pinned to one host, coding each interview in
windows of 8,000 characters with and without a gap round, against the human coding as the
reference. Two replicates each; the ranges span them.

| | Bologna, windows + gap round | sa-sc, windows | sa-sc, windows + gap round | AI-ImpactSK, windows | AI-ImpactSK, windows + gap round |
|---|---|---|---|---|---|
| Share of respondent speech the coder marked | 87.7% | 30.9% | 30.9% | 14.2% | 14.2% |
| Share the model marked | 68.5% | 68% | 84% | 53% | 68% |
| Model quotations found word for word in the transcript | ~95% | 97–98% | 97–98% | 93–94% | 93–94% |
| Coder's segments the model also quoted (recall) | 82–88% | 88–89% | 93–95% | 82–83% | 87–88% |
| Placement above chance (Yule's Q, pooled) | ~0.43 | 0.35 | 0.24–0.35 | 0.64–0.65 | 0.53–0.58 |
| Label agreement (AMI) | ~0.31, by category | 0.57–0.58, by category | 0.55, by category | 0.65–0.67, by code | 0.63–0.64, by code |
| Same code on the passages both marked | — | — | — | 72–73% | 70–72% |

The AI-ImpactSK columns are over 510 of its 629 coder segments: the 355 that locate as one
span in a respondent's turn, and 155 edited quotations anchored at their verbatim runs
(`METHODS.md` §3). [`ai-impactsk/README.md`](ai-impactsk/README.md) gives the same table
without the edited ones. The two readings differ by a point or two on every row above.

Three results hold on all three corpora:

- **Faithfulness.** Nearly every quote is in the transcript. The ones that are not are two
  real passages from one answer joined together, or, on AI-ImpactSK, a placeholder the model
  wrote for a code the interview never raised. None is invented speech, and the check
  rejects all of them.
- **Recall.** The model finds most of what the coder marked: 82–95%.
- **Placement.** It marks above chance.

Where the coder's own codes can be compared directly, on AI-ImpactSK, the model gives a
passage the coder's code about three times in four, out of 24.

One result does not hold: **how much** to mark. The model marks between a half and
five sixths of the speech whichever coder it is compared with, while the three coders mark
88%, 31% and 14%. The gap round follows from that. It is the better configuration against a
coder who marks densely (Bologna), and against one who picks an excerpt per code
(AI-ImpactSK) it adds text without finding more of the coder's. It is reported both ways on
every corpus. The per-corpus READMEs say what each result does and does not mean.

## Reading a comparison honestly

- **One batch.** Arms are comparable only when they were run in one sitting. The replicate
  spread does not see an endpoint changing between days. Report the date of the batch with
  its figures.
- **The amount comes first.** Recall, precision and coverage all rise when a side marks
  more, whatever it marks. Placement is judged on Yule's Q and on figures set against their
  own chance value. `METHODS.md` §3 explains the scorecard.
- **No arm can reach 1.0.** The Bologna and sa-sc codings were built inductively in the
  coder's own frame (`frame: "own"`). They are compared with the guide the model codes
  against through a category map declared before any run. The contrast is between arms,
  never against a ceiling, and there is no second human coder to say where the ceiling is.
- **AI-ImpactSK is the same frame, and not an independent coder.** Its coding was drafted
  with AI assistance and reviewed by the authors. Agreement with it is reported as that. It
  is an upper bound on agreement with independent human coders, not an estimate of it.
- **A reference is not always a full marking.** A coder who picks one excerpt per code has
  not judged the rest irrelevant. Against such a reference, precision and specificity say
  little; recall, code agreement and AMI are the figures to read.
- **An edited reference is read two ways.** Where a coder typed and edited the quotations,
  report the comparison with edited quotations anchored and with `--exact-reference`.
- **The union is not the configuration's recall.** Every comparison ends with each arm's
  replicates read as one coding: which of the coder's segments both runs found, which only
  one did, and the union beside one run. The union can only add text, so its recall cannot
  be lower; read it beside the share of speech it marks and on Q, as the gap round is read
  (`METHODS.md` §3). The split is the result to report: misses both runs make are the
  frame's or the prompt's.
- **Three overlap thresholds.** The share of a span two codings must have in common is a
  judgement. Report `--min-overlap` 0.3, 0.5 and 0.7, not one of them.
- **Small n.** 19, 8 and 58 interviews. Report paired per-interview differences with their
  intervals, not a pooled percentage with a significance claim.
- **`verified %` is faithfulness, not correctness.** It says the quotation is in the
  transcript. It says nothing about whether the finding attached to it is a fair reading.
- **Pinned routing.** An aggregator serves one model id from several hosts at different
  precisions. The shipped model configs pin the host, and each run manifest records what
  actually served it.

## What can be committed

Only the study configs, `benchmark.json`, the READMEs, the scripts and
AI-ImpactSK's deposit metadata. Everything else is interview material or derived from it:

- the rest of the deposits, `raw/` and `prepared/`;
- the registers and the human codings;
- every output under `analysis/`.

`.gitignore` covers all of these at any depth. `python3 ignore_rules.py` checks that without
needing a repository, and should print *no data-bearing file in this tree is committable*.

## Tools

| | |
|---|---|
| `benchmark.py` | runs a corpus: coding, gap round, replicates, comparison; `--compare-only` reads a coded batch again |
| `corpus_sha.py` | one hash over a prepared folder, to prove arms read the same transcripts |
| `reparse_raw.py` | re-reads a window the parser lost, from the answer stage 1 kept, without calling the model |
| `support_benchmark.py` | plants known faults in findings, to test whether the `support.py` judge catches them |
