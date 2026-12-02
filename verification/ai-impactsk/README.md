# AI-ImpactSK — 58 Slovak interviews on AI adoption

**Source.** AI-ImpactSK, *Adoption and Implementation of Artificial Intelligence in Slovak
Enterprises*. Zenodo [10.5281/zenodo.21891565](https://doi.org/10.5281/zenodo.21891565),
CC-BY-4.0. Interviews with Slovak enterprises and public organisations, in Slovak, with
English translations, the interview protocol, a codebook and the published human coding.

**The human coding.**
- **Method:** framework-based thematic analysis (Braun & Clarke) against a **fixed
  codebook** of 8 categories (A–H) and 24 themes. 629 segments, in `data/thematic_coding.csv`.
- **Why it matters:** it is the only benchmark corpus coded against a fixed frame rather
  than inductively. That is the way this pipeline is meant to be used, so it is the corpus
  that can test agreement without a crosswalk between two frames in the way.

**This is not an independent human coding.** The deposit's own README says so, twice:
- **Coding:** "Research team (AI-assisted)".
- **Limitations:** "Thematic coding is a first pass produced with AI assistance; the authors
  provide the final review and approval."

The transcription, the cleaning and the English translation were AI-assisted too. So
agreement with this reference is agreement with an author-reviewed, AI-assisted first pass,
and it must be reported as that, never as agreement with a human coder. What the corpus
still tests on its own terms:
- faithfulness and speaker handling in a third language;
- replicate stability;
- coding against a fixed codebook.

**Status: benchmarked 2026-09-29** — gemma-4-31b, all 58 interviews, windows and windows
plus the gap round, two replicates each. *What it has shown so far*, below, has the results.

Many of the coding's quotations do not locate as written: in interview F2_01, **0 of 12**.
*Which text did the coding quote?* says why, and how the comparison handles them.

## Which text did the coding quote?

Checked 2026-09-28 with `compare.py --reference-only --diagnose`, which prints counts
only:

```bash
STUDY_CONFIG=verification/ai-impactsk/studies/ai-impactsk/study.json python3 compare.py --reference-only --diagnose --transcripts verification/ai-impactsk/prepared --transcripts verification/ai-impactsk/data/transcripts_clean --transcripts verification/ai-impactsk/data/transcripts_verbatim --exclude '*_EN.txt'
```

**The cleaned Slovak rendering.** As written, 148 of the 629 quotations located in it, and 2
in the verbatim rendering. `prepared/`, built from the cleaned files, is the right text. The
two waves differ completely:

| | segments | located as written | why the rest did not |
|---|---|---|---|
| wave 1 (F1) | 238 | 148 (62%) | 89 of the 90 have 90%+ of their words in the interview and are covered by 2–3 verbatim runs: ordinary edited quotations, with a filler dropped or an aside cut |
| wave 2 (F2) | 391 | **0** | every one carries text at its opening that the transcript does not have. **209 locate once only the coder's framing marks are off.** About 50 more need 1–3 edge words trimmed, and about 128 are edited inside |

That is why interview F2_01 locates 0 of 12 as written.

Wave 2's framing marks are not speech. A human quotation that does not locate as written is
tried once more with only the quotation marks, ellipses and dashes at its two ends removed.
Words are never removed, and each such case is counted and printed (`METHODS.md` §3). The
offset-built references of Bologna and sa-sc locate as written, so the rule does not touch
them.

With that rule **357 of 629 (56.8%) locate**, 209 of them only once the marks are off. 354
are in respondent turns, 2 in interviewer turns and 1 in a redacted stretch.

**The other 272 are edited quotations**, and 2 rows with no quotation at all. They cannot be
located as one span. Leaving them out would have a second cost: the speech under them would
count as speech the coder had left unmarked, so a model quoting it would be charged with a
false positive.

So an edited quotation is **anchored at its verbatim runs** when those cover at least 80%
of it, in the transcript's order (`METHODS.md` §3, "The coder's edits"). Only the runs count
as marked, the segment counts once, and the report prints how many were anchored.

Measured on the batch of 2026-09-29: **156 of the 272 anchor**. With the 357 that locate as
one span, 513 of 629 (81.6%) are in the comparison; 3 lie in interviewer turns, so 510 are
compared. The other 116, 15.8% of the characters the coder quoted, are reworded too heavily
to anchor and stay out. To count them without coding anything:

```bash
STUDY_CONFIG=verification/ai-impactsk/studies/ai-impactsk/study.json python3 compare.py --reference-only --transcripts verification/ai-impactsk/prepared
```

`--exact-reference` on the comparison turns the rule off.

With these rules, interview F2_01 locates 5 of its 12. In a pilot of four runs, the model
covered all 5 in every run and gave each the coder's own theme code. That is too few segments
for AMI.

## What it has shown so far

The batch of 2026-09-29: gemma-4-31b pinned to one host, 58 interviews, two replicates of
each configuration. The ranges span the two replicates. The codings were made once and read
twice:

- **edited quotations anchored** (the default): 510 coder segments compared;
- **exact reference** (`--exact-reference`): the 355 that locate as one span.

| | windows | windows + gap round | windows, exact | windows + gap round, exact |
|---|---|---|---|---|
| Coder segments compared | 510 | 510 | 355 | 355 |
| Share of respondent speech marked: coder / model | 14.2% / 53% | 14.2% / 68% | 9.2% / 53% | 9.2% / 68% |
| Coder's segments the model also quoted (recall) | 82–83% | 87–88% | 83–84% | 87–89% |
| Coder's text the model quoted, in characters (by chance) | 81–82% (53%) | 86–87% (68%) | 83–84% (53%) | 87–89% (68%) |
| **Same code on the passages both marked** | **72–73%** | 70–72% | 73–74% | 72–73% |
| **Label agreement, AMI by code** (chance 0.01–0.03) | **0.65–0.67** | 0.63–0.64 | 0.65–0.68 | 0.64–0.66 |
| Placement, Yule's Q, pooled | 0.64–0.65 | 0.53–0.58 | 0.66–0.68 | 0.54–0.61 |
| Model findings on a passage the coder marked (precision) | 36–37% | 32% | 25–26% | 22% |

The model's side is the same in both readings: 23 findings per interview with windows and
27–28 with the gap round; 92.6–93.7% and 93.2–94.3% of quotations found word for word.

- **Labels.** When both marked a passage, the model gave it the coder's code a little under
  three times in four, out of 24 codes, and AMI is far above its permutation null. This is
  the only corpus here where the coder's own codes are compared directly, with no crosswalk.
- **The result does not depend on the reading.** Anchoring brings in 155 more segments, 44%
  more. Code agreement moves by about a point and AMI by 0.01, and recall by one to two
  points. The edited quotations are somewhat harder: with windows the model finds 77–79% of
  them and gives 68–70% of those the coder's code, against 83–84% and 73–74% for the ones
  that locate as one span. Precision rises by 11 points, because speech the coder did
  quote is not counted as speech the coder passed over. Q does not rise with it: 0.65
  against 0.67.
- **Faithfulness.** 92.6–94.3% of quotations verified. Of the 80–103 per run that were not
  found, 23–30 are not attempted quotations: the quote is empty, or is one and the same
  11-character word found nowhere in the transcript, under the rarely used codes (G1, G2,
  E2, E4, F2, D3). The model is recording "not discussed" as a finding, which the prompt
  forbids. The check rejected every one. Without them about 95% verify. The comparison
  counts the empty ones in a `no quote` column of their own, apart from `not found`: 21 in
  the first replicate and 6 in the second. The one-word ones, 9 and 17, are diagnosed as
  *no close passage*. The two replicates did the same thing in two forms. Of the findings
  that quote anything, 94.1–94.6% verified. No finding was verified on a quote that is only
  a punctuation mark; the verifier refuses such a quote outright. The rest are splices
  (two passages of one answer joined, 49–60 per run) and 6–13 quotations with a word
  changed; none is a heavy rewrite.
- **The amount, and what precision means here.** The coder picked about one excerpt per code
  per interview: 96% of the coder's passages are the first use of their code in that
  interview, about 11 per interview. The model reports all the evidence it finds, 23–28
  findings per interview, a third or more of them under a code it has already used.
  Precision of 32–37% follows from that difference and is not a quality figure on this
  corpus. Read recall, code agreement and AMI.
- **The gap round was not selective.** Within the stretches it was shown, it coded and
  dismissed coder-marked text at about the same rate (+0.5 and +2.3 points, both intervals
  across zero). Only 6.1–6.4% of that text is coder-marked, against 14.2% overall, because
  the first round had already found most of it. Against windows alone it adds 13.4 points
  of speech (95% CI 11.5 to 15.4) and 4.4 findings per interview, raises recall by about 5
  points, and lowers pooled Q by 0.09 (−0.15 to −0.03). The exact reading says the same. On
  Bologna, whose coder marked 88% of the speech, the same round was the better
  configuration. Report both on every corpus.
- **Replicates.** Two runs of one configuration agree closely in the pooled figures (recall
  82.5% and 81.6%, AMI 0.654 and 0.670) and land about 5 points of coverage apart on a
  single interview.
- **The two runs read as a union** (anchored reading, 510 segments; read 2026-09-30). With
  windows, both runs found 403 of the coder's segments, one run only found 31, and neither
  found 76. Taken together the two runs find 85.1%, against 82.1% for one: +3.0 points (95%
  CI +1.8 to +4.5). Had each run missed independently the union would reach 96.8%, and had
  they missed the same segments 82.5%; 83% of the segments one run misses, both miss. The
  misses are systematic, and running again finds few of them. With the gap round the split
  is 424 / 40 / 46, and the union finds 91.0% against 87.1%.
  - *Its own label noise.* On the segments both runs found, the two runs gave the same code
    94% of the time (379 of 403; 399 of 424 with the gap round). Agreement with the coder's
    code is 72%, so most of that gap is a stable difference between the model's reading and
    the coder's, and little of it is one run differing from the next.
  - *A second pass, two ways.* A second whole run adds 5.4 points of speech (53.0% to
    58.3%) and 3.0 of recall, and pooled Q does not move (+0.000, −0.030 to +0.034). The
    gap round adds 14.9 points of speech and 5.0 of recall, and lowers pooled Q by 0.09.
    The second run's text is placed as the first run's is; the gap round's is placed worse.
    On the label figures the union is a point lower than one run (71.0% same code, AMI
    0.650), over more and harder segments.
  - A union has no replicates of its own, so these carry intervals over interviews and no
    noise verdict. It is what two runs find together, not the configuration's recall.
- **Cost.** About $0.18 for one windows pass over the 58 interviews and $0.13 for its gap
  round: about $0.62 for the batch.

Three things limit what this corpus can say:
- **The reference is an AI-assisted first pass** (above). A language model agreeing with a
  coding that a language model drafted may share its habits. This is agreement with an
  author-reviewed, AI-assisted coding, and an upper bound on agreement with independent
  human coders, not an estimate of it.
- **116 of 629 segments are outside the comparison**, 16% of the characters the coder
  quoted. Their text counts as unmarked, so precision, specificity and Q remain somewhat
  understated. Counting them, the coder marked roughly 17% of the speech, not 14.2%.
- **An excerpt-per-code reference does not mark everything relevant.** Text the coder left
  unmarked is not text the coder judged irrelevant, so the placement figures are weak
  evidence here in either reading.

## Two frames, with colliding code ids

| Config | Frame | Codes |
|---|---|---|
| `studies/ai-impactsk/` | **the codebook**: what the coders found. The frame of the human coding | 8 categories, 24 themes, `A1`, `A2`, `B1`… |
| `studies/ai-impactsk-protocol/` | **the interview protocol**: what was asked | 6 sections, 14 questions, `A1`, `A2`, `B1`… |

Both use `A1`, `A2`, `B1`… for **different things**. A per-code count made in one frame
cannot be read against the other. Only the codebook frame allows a code-level comparison
with the human coding; the protocol frame can be compared on quotation spans only. The
benchmark runs the codebook frame.

## What is here

| | |
|---|---|
| `data/` | the deposit as unpacked. Only its `README.md`, `MANIFEST.txt`, `codebook.json`, `datapackage.json` and `CITATION.cff` can be committed |
| `prepared/` | the 58 Slovak transcripts, numbered by stage 0: what the model reads |
| `register.csv` | file → interview id |
| `studies/` | the two configs above. Both find `data/thematic_coding.csv` through `../../data/` |
| `benchmark.json` | what `verification/benchmark.py` needs to run this corpus: the codebook frame |

## Setting it up from the deposit

Run from the project root. A fresh copy holds only the configs, `benchmark.json`, this README
and the deposit's metadata; these steps build the rest.

1. **Unpack the deposit** into `verification/ai-impactsk/data/`, so that
   `data/thematic_coding.csv` and `data/transcripts_clean/` exist.
2. **Copy out the Slovak transcripts.** `transcripts_clean/` holds each interview twice,
   `*_clean.txt` (Slovak) and `*_clean_EN.txt` (English), so copy the Slovak ones only:

   ```bash
   mkdir -p verification/ai-impactsk/raw
   cp verification/ai-impactsk/data/transcripts_clean/*_clean.txt verification/ai-impactsk/raw/
   ```

   The pattern `*_clean.txt` does not match `*_clean_EN.txt`. Expect 58 files.
3. **Number the turns:**

   ```bash
   STUDY_CONFIG=verification/ai-impactsk/studies/ai-impactsk/study.json python3 prepare.py --in verification/ai-impactsk/raw --out verification/ai-impactsk/prepared --register verification/ai-impactsk/register.csv
   ```

## Running it

```bash
python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b --show
python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b --pilot F2_01_clean
python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b
```

The interview ids are the prepared file names (`python3 verification/benchmark.py` lists how
many there are). The human coding writes them as `F2.01`, and the comparison joins the two
spellings.

Things to check on the first run:
- the verified share and the interviewer-turn count, which say whether stage 0 found the
  speakers correctly;
- that the comparison reports every reference interview as matched.

58 interviews is also the largest corpus here, so run `--pilot` and estimate the cost first
(`python3 analyze.py models`, then one interview).

**Reading a batch again.** The comparison can be repeated over a batch already coded. It
calls no model and needs no key:

```bash
python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b --batch ai-impactsk-full --compare-only
python3 verification/benchmark.py ai-impactsk --model openrouter-gemma-4-31b --batch ai-impactsk-full --compare-only --exact-reference
```

The first writes `compare.txt` with edited quotations anchored. The second writes
`compare-exact.txt` beside it. The table above reports both.
