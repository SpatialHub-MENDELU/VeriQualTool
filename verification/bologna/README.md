# Bologna — 19 Italian interviews

**Source.**
- **Study:** Gualandi, Pareschi & Peroni (2022), *What do we mean by "data" in the arts and
  humanities?*, University of Bologna (FICLIT).
- **Deposit:** Zenodo [10.5281/zenodo.6123290](https://doi.org/10.5281/zenodo.6123290),
  CC0. Nineteen interviews in Italian, with the study's own QualCoder project.

**The guide the model codes against.** Ten prompts in eight sections. They were recovered
from the transcripts themselves: every transcript contains them word for word, marked
`**…**`.

**The human coding.**
- **Method:** grounded theory (Urquhart 2013), open coding in QualCoder 2.9: 874 segments
  under 259 codes in 8 root categories, built after the interviews.
- **Comparison:** on character spans. The coder's categories are mapped onto the guide by
  a category map declared in the config (`frame: "own"`).
- **Density:** the coder marked **87.7%** of what the respondents said, a very dense
  coding.

## What is here

| | |
|---|---|
| `Analysis_GTM/` | the deposit as unpacked: the QualCoder project and the transcripts |
| `raw/` | the transcripts as `qda_import.py` wrote them out of the project |
| `prepared/` | the same, numbered by stage 0: what the model reads |
| `register.csv` | file → interview id |
| `studies/bologna-ah/` | **the benchmark config**, with the human coding beside it (`reference_gtm.csv`) |
| `benchmark.json` | what `verification/benchmark.py` needs to run this corpus |

Only `studies/bologna-ah/study.json`, `benchmark.json` and this README can be committed. The
deposit, the transcripts, the register and `reference_gtm.csv` are interview material.

## Setting it up from the deposit

Run from the project root. A fresh copy holds only the config, `benchmark.json` and this
README; these steps build the rest.

1. Download the deposit and unpack it so that
   `verification/bologna/Analysis_GTM/Analysis_GTM.qda` exists.
2. Write the transcripts and the human coding out of the QualCoder project:

   ```bash
   python3 qda_import.py --qda verification/bologna/Analysis_GTM/Analysis_GTM.qda --out-transcripts verification/bologna/raw --out-reference verification/bologna/studies/bologna-ah/reference_gtm.csv --researcher-regex '^\s*\*' --researcher-label Intervistatrice --respondent-label Intervistato --verify-against verification/bologna/Analysis_GTM/Interview_transcripts
   ```

   The import checks each of the coder's 874 selections against the text it addresses.
   It refuses to write anything if one does not match. `STAGES.md`, *Stage 0a*, explains
   why the transcripts are taken from the project rather than from the `.txt` files in
   the deposit.
3. Number the turns and write the register:

   ```bash
   STUDY_CONFIG=verification/bologna/studies/bologna-ah/study.json python3 prepare.py --in verification/bologna/raw --out verification/bologna/prepared --register verification/bologna/register.csv
   ```

## Running it

```bash
python3 verification/benchmark.py bologna --model openrouter-gemma-4-31b --show
python3 verification/benchmark.py bologna --model openrouter-gemma-4-31b --pilot
python3 verification/benchmark.py bologna --model openrouter-gemma-4-31b
```

- **`--show`** prints the commands without running anything.
- **`--pilot`** codes `interview03` only. It is the longest transcript and has the most
  human segments (97), so a model that runs out of output room fails there if it fails
  anywhere.
- **The full run** is two replicates of windows of 8,000 characters, each followed by a gap
  round, then the comparison. `verification/README.md` explains the batch folder and why
  arms are compared only within one.

Several models in one table:

```bash
python3 verification/benchmark.py bologna --model gemini-3.1-pro --model openrouter-gemma-4-31b
```

Report the comparison at more than one overlap threshold. Once a batch is coded, read it
again with `--compare-only --batch <batch> --min-overlap 0.3`, and with `0.7`: no model is
called, and each writes its own `compare-overlap30.txt` beside `compare.txt`.

## What it has shown so far

**Gemini 3.1 Pro, one call per interview**, which `METHODS.md` §3 works through:
- **Amount:** it marked 58.6% of the respondents' speech, against the coder's 87.7%.
- **Recall and precision:** 74.8% and 93.4%. But random placement of the same amount scores
  74.8% recall too. Against a coder this dense, recall and precision mostly measure the
  amount.
- **Character-level α:** 0.023, against −0.11 for random placement and a ceiling of 0.258.

**A configuration screen with gemma-4-31b**, pinned to one host, ran 2026-09-19 to 27.
The best configuration was windows of 8,000 characters plus a gap round:

| | |
|---|---|
| share of respondent speech marked | 68.5% (coder 87.7%) |
| quotations verified word for word | ~95% |
| coder's segments the model also quoted | 82–88% |
| placement above chance, Yule's Q | ~0.43 |
| label agreement, AMI by category | ~0.31 (~0.42 on segments both labelled) |
| median quotation length | ~200 characters (coder 276), unmoved by any configuration tried |

**Serving drift.** The same model on the same host, with the same config, prompt, seed and
temperature, coded **4.8 points more** of the speech eight days later: 95% interval +2.2 to
+7.5, higher in 15 of the 19 interviews. A prompt differing by one word, run the same day,
moved it by −0.1. That is why arms are compared only within one batch.

No second human coded this corpus, so there is no human-to-human figure to set any of these
against.
