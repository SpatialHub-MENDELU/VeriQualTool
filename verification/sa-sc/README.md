# sa-sc — 8 English interviews on software architecture and source code

**Source.**
- **Study:** Tian, Liang & Ali Babar, *Relationships between Software Architecture and
  Source Code in Practice: An Exploratory Survey and Interview*, Information and Software
  Technology (2022), arXiv:2108.01018.
- **Deposit:** Zenodo [10.5281/zenodo.5089437](https://doi.org/10.5281/zenodo.5089437),
  CC-BY-4.0. Eight semi-structured interviews with software practitioners (IP1–IP8), in
  English. IP1 and IP2 were held in Chinese and translated by the authors.

**The guide the model codes against.** The paper's published instrument (its Appendix B):
22 questions in four parts, IQ1–IQ4. The definitions, include and exclude lines were
reviewed against the instrument on 2026-09-28, before any run.

**The human coding.**
- **Method:** grounded theory (open and selective coding) in MAXQDA 2018, by the first author
  and verified by the other two. 147 segments in the eight interviews, under 73 codes in 8
  root categories.
- **Density:** the coder marked **30.9%** of what the respondents said, a sparse,
  selective coding.
- **Category map:** the coder's categories are mapped onto the guide by a map declared from
  the question wording, once the import had named the categories and before any model run.

**Outside the reference.** The instrument's background part, IQ1, was never coded by the
human. The config declares it `reference.outside_reference`, so the model's
findings there are set aside and counted, never scored as misses or false hits.

## What is here

| | |
|---|---|
| `Complementary_Material/` | the deposit as it unzips, plus `sa.qdpx`, the MAXQDA project exported as REFI-QDA |
| `raw/` | the transcripts as `qda_import.py` wrote them |
| `prepared/` | the same, numbered by stage 0: what the model reads |
| `register.csv` | `IP1.txt`–`IP8.txt` → their ids |
| `studies/sa-sc/` | the config, with the human coding beside it (`reference_gt.csv`) |
| `benchmark.json` | what `verification/benchmark.py` needs to run this corpus |

Only `studies/sa-sc/study.json`, `benchmark.json` and this README can be committed.

## Setting it up from the deposit

Run from the project root. A fresh copy holds only the config, `benchmark.json` and this
README; these steps build the rest.

1. **Unzip the deposit** into `verification/sa-sc/Complementary_Material/`.
2. **Export the human coding.** It is `Data Labeling & Encoding.mx18`, MAXQDA's own
   undocumented format, which is not read directly. Open it in MAXQDA (the free trial
   will do) and export it as a REFI-QDA project into the same folder, as `sa.qdpx`.
3. **Look before importing.** A dry run writes nothing. It prints whether the positions
   fit the texts, the segments and the share marked per interview, the speaker labels and
   the line layout:

   ```bash
   python3 qda_import.py --qdpx verification/sa-sc/Complementary_Material/sa.qdpx --sources '^Interview Transcript' --id-from '(IP\d+)' --out-transcripts verification/sa-sc/raw --out-reference verification/sa-sc/studies/sa-sc/reference_gt.csv --dry-run
   ```

4. **Import.** In this deposit only the answers are labelled (`IPn:`, `Answer:`) and the
   questions are numbered. IP1 and IP2 hold each answer twice: the Chinese original under a
   name label, then the English translation. So:

   ```bash
   python3 qda_import.py --qdpx verification/sa-sc/Complementary_Material/sa.qdpx --sources '^Interview Transcript' --id-from '(IP\d+)' --respondent-regex '^\s*(IP\d+|[A-Z][a-z]+|[一-鿿]{1,3})\s*[:：]' --researcher-regex '^\s*(Our survey results|I?Q\s*\d|\d+(\.\d+)*[.)]\s)' --keep-script LATIN --out-transcripts verification/sa-sc/raw --out-reference verification/sa-sc/studies/sa-sc/reference_gt.csv
   ```

   What each part of this command handles:
   - **Roles.** Every turn is written as `Researcher:` or `Respondent:`, the labels the
     config declares. The answer labels are dropped from the speech, so the name labels
     reach neither a file nor the model.
   - **Unanswered questions.** Six answers are a label and nothing else (IP3 2, IP5 1,
     IP7 1, IP8 2). The import names them and writes no empty turn.
   - **`--keep-script LATIN`** drops the Chinese copies. The coder coded only the English
     translation, and a model shown both would code text the coder never looked at.
   - **Preambles.** The instrument's preambles, read out between answers, recur word for
     word in every interview, and that alone places them with the interviewer.
   - **`--sources`** leaves out the survey answers the project also holds.
5. **Number the turns:**

   ```bash
   STUDY_CONFIG=verification/sa-sc/studies/sa-sc/study.json python3 prepare.py --in verification/sa-sc/raw --out verification/sa-sc/prepared --id-from filename --strict
   ```

   Expect 21, 22, 20, 22, 15, 22, 21 and 20 respondent turns for IP1–IP8, and 0 files
   needing attention. The gaps below 22 are exactly the unanswered questions.

To read the coding frame question by question, with the instrument's wording as "your line":

```bash
python3 -c "from pathlib import Path; import analyze; analyze.show_frame(Path('verification/sa-sc/studies/sa-sc/study.json'))"
```

## Running it

```bash
python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b --show
python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b --pilot IP4
python3 verification/benchmark.py sa-sc --model openrouter-gemma-4-31b
```

The full run is two replicates of windows of 8,000 characters, each followed by a gap round,
then the comparison. With gemma-4-31b the four runs cost about $0.16 in all. On Gemini Pro,
expect roughly $45–90 for the same design on this corpus and Bologna together: windows
multiply the calls, and a reasoning model pays for its reasoning on every call. Code one
interview first and multiply.

## What it has shown so far

Measured 2026-09-28 with gemma-4-31b pinned to one host: two replicates of each
configuration, run in one session.

| | windows of 8,000 | + gap round |
|---|---|---|
| share of respondent speech marked (coder 30.9%) | 68% | 84% |
| quotations verified word for word | 97–98% | 97–98% |
| coder's segments the model also quoted | 88–89% | 93–95% |
| coder's marked text the model also marked | 78% (68% by chance) | — |
| placement above chance, Yule's Q pooled | 0.35 | 0.24–0.35 |
| label agreement, AMI by category (by code) | 0.57–0.58 (0.40) | 0.55 |

What carries over from Bologna:
- **Faithfulness.** The 9 unverified quotations are all two real passages from one answer
  joined together. None has a word changed.
- **Finding what the coder marked.** 89% of the coder's segments were found.
- **Labels.** Where both marked a passage, the model's question predicts the coder's
  category far above chance. Krippendorff's α reaches about 0.6 for the three categories
  that are each the topic of one question: interrelationships 0.62, cost-benefit 0.60,
  architectural concepts 0.57.

What does not carry over:
- **The amount.** The model marks about two thirds of the speech on both corpora. This
  coder marks 31% and Bologna's marks 88%, so the model over-marks here and under-marks
  there.
- **Choosing what to leave out.** Specificity above chance is 0.045, so the model's choice of
  what to leave out barely tracks the coder's. It codes every relevant statement, while
  this grounded-theory coder picked the key ones.
- **The gap round goes the wrong way here.** It adds 12.8 points of share without improving
  placement, and moves the model further from this sparse coder. It is an amount knob, not a
  placement one. Both arms are reported. Choosing per corpus from these numbers would be
  fitting to the reference.
- **Low α where the frames differ.** The coder filed by content across questions, while the
  guide files by question. The coder's largest category, *Approaches* (57 of 147
  segments), sits as much in the IQ2.1.1/IQ2.1.2 answers as in IQ3.1. Half of *Tools*
  and all of *Limitations* sit under IQ2.1.6. The declared map is kept, and any crosswalk read
  off these results is exploratory only.

Caveats:
- **Small n:** 8 interviews and one coder, verified by the co-authors rather than coded
  independently, so there is no human-to-human ceiling.
- **Detectable difference:** a difference in Q smaller than about 0.12 is below what this
  design can detect.
- **Six interviewer-turn quotations per run** are almost certainly background (IQ1)
  findings in IP5, whose background answers carry no label. IQ1 is outside the reference,
  so they touch no figure.
- **"host not recorded 2"** in a gap-round manifest means two interviews needed no gap call
  at all.
