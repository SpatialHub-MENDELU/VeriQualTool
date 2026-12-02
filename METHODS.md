# METHODS.md — what the pipeline actually guarantees

This is the document to read before citing anything the pipeline produced, and the one
to quote in a methods section. `README.md` is how to run it; this is what it means.

Everything below is a property of the code, not of the model. Swapping the model changes
the findings; it does not change any of this.

---

## 1. The verification guarantee

A finding is admissible evidence only if its quotation was **located in the transcript,
inside a respondent's own turn**. That check is mechanical and has exactly three parts:

1. **Index-preserving normalisation.** The transcript and the candidate quotation are
   both normalised — whitespace collapsed, quotation marks and dashes unified, optionally
   diacritics folded — while keeping a map from every normalised character back to its
   position in the original. The search happens on the normalised text; **what is
   returned is the slice of the ORIGINAL**. So a match is always an exact substring of
   your file, with the source's own accents and punctuation, whatever the model wrote.
2. **Turn attribution.** The transcript is parsed into numbered turns with a speaker.
   A quotation located in an interviewer's turn is recorded as `interviewer_turn` and
   refused. This is the single failure the whole design exists to prevent: the
   interviewer's words are not evidence about the respondent, and once admitted they are
   indistinguishable from the respondent's.
3. **Drop and count.** A quotation that is not found is recorded as `not_found` and
   excluded from every count. It is never repaired, never paraphrased into a match, and
   never silently dropped: the workbook reports how many there were, per interview.

One thing is settled before the search: **a quotation must contain at least one letter or
digit**, in any script. A quote that is empty, or only a mark — an ellipsis, a full stop, a
dash — is `not_found` without being looked for. A mark is not something a respondent said,
but it is a substring of nearly every turn, so without this rule a quote of a bare `…` would
be located in the first respondent turn that trailed off, and its finding admitted. The
rule sits in the one function every stage uses to ask where a quotation lies
(`locate_quote`), so verification, coverage, the gap round and the comparison agree.

The function that does this — `verify_findings` in `core.py` — reads **nothing**
from the coding frame, the codes or any vocabulary. It cannot behave differently for one
study than for another, and that is asserted on every run.

### The five verification states

| | |
|---|---|
| `verified` | located in a respondent turn |
| `verified_redacted` | located, in a passage the transcript marks as redacted |
| `interviewer_turn` | located, but in the interviewer's words — **refused** |
| `not_found` | the characters are not in the transcript, or the quote has no letter or digit — **refused** |
| `no_transcript` | no transcript was resolved for this interview — **refused** |

`no_transcript` is refused by default in both the workbook and the Word analysis. Pass
`--allow-unchecked` to include it, and the workbook says so on its face.

### What it does not guarantee

A verified quotation is a **located** quotation, not a correctly interpreted one. The
characters are in the transcript and the speaker is the respondent. Whether the finding
attached to them is a fair reading of what they meant is a human judgement, and nothing
here makes it.

---

## 2. Counts, and where they come from

Every number in the outputs is computed in Python from the records that survived
verification. The model is never asked for a count, a percentage or a coverage level.

**Coverage** is the one derived category. It is defined by thresholds in the study
config — by default `0 → none`, `1–2 → partial`, `3 or more → full` — applied to the
number of *admissible* findings per question. The rule is generated from the same
thresholds into the prompt, the workbook, the Word analysis and the run manifest, so the
four cannot disagree.

**The denominator is the corpus roster**, taken from the workbook's Validation sheet, not
from the findings. An interview that produced no finding at all still counts in every
`n of N`. Pass `--expect` to state what the batch should contain, and a missing interview
is reported rather than quietly shrinking the base.

**The categorical axes are your research design.** `groups`, `time_frames` and
`level_referred` are closed vocabularies you declare, and the *Run integrity* sheet
reports for each one whether it carries information, has collapsed to a single value in
the data, or was declared absent. A vocabulary filled in with one placeholder value
validates, codes and reports without a single error, and produces a column that looks
like a measurement and is not. That sheet is the only place this is visible.

---

## 3. Comparing models, and agreement with a human coding

```bash
python3 compare.py coded_gpt4o coded_llama coded_gemini --reference
```

One row per model: findings, findings per interview, verified share, interviewer-turn,
not-found and no-quote counts, locator errors, guide codes covered, tokens and cost, and
which upstream host served the run. Then a per-code matrix, so you can see *where* two models disagree
rather than only that they do. `--csv` and `--json` write the same thing out.

Rows are labelled by model id, and by `model [folder]` — shortened at both ends in narrow
columns, so the part that disambiguates survives — when two folders hold the same model — which is what a pinned batch against an unpinned one, or two repeats of one profile
for reproducibility, look like. A model held by one folder keeps its bare id.

It refuses to let a prompt difference be read as a model difference: if two runs used
different study configs or different prompt SHA-256s, it says so before printing anything.
It says the same about codings whose provenance no manifest row records, because the study
and prompt checks cannot cover those.
Transcripts come from each run's own manifest, so a coding is never checked against the
wrong corpus. Where a `<name>.repaired.jsonl` exists it is read in preference to the raw
file, unless it is older than the raw file and so repairs a coding since replaced — the
same choice stage 3 makes. Either way the interview id comes from the **file name**, never
from the records, because a model that invents an id would otherwise have every quotation
reported as fabricated for a reason that is not its fault.

Three things it reports that a single run cannot:

**A finding that quotes nothing.** *Not found* is a quotation that was looked for and is not
in the transcript. *No quote* is a finding whose quote is empty or only a mark, so there was
nothing to look for. The second is usually a model recording that a code was **not**
discussed, which the prompt forbids: silence produces no finding. Neither is evidence and
both count against the verified share, which stays a share of all findings checked. They are
kept apart because "the model misquoted" and "the model quoted nothing" are different
failures with different remedies, and a note gives the verified share among the findings
that do quote. Every finding is in exactly one of verified, interviewer turn, not found and
no quote.

The test for *no quote* is the verifier's own (§1): no letter or digit. So a quote of a bare
ellipsis is counted here and is never verified, even where a respondent turn contains one.

**Frame-filling.** A model that never emits more than one finding for any one code is
working down the guide rather than reading the interview, even when every quotation
verifies. The prompt explicitly permits several findings per question; a flat matrix means
a respondent who said three distinct things about one question was recorded as having said
one, and the counts are less trustworthy than the verified share makes them look.

**How an unverified quotation fails.** Every quotation that does not locate is given a
diagnosis. It explains the failure and never reverses it: a quotation with one word
changed is still not evidence, because one word — a negation — can reverse what was said.

The prefix alone cannot tell a splice from an edit — a quotation with one word changed
half-way through also begins with real speech — so each one is aligned **word by word**
against the best-matching window of every likely turn (semi-global alignment, Sellers
1980, over folded words), and broken into its verbatim runs, located:

| diagnosis | what it means |
|---|---|
| characters only | every word matches one passage in order; punctuation differs — *at the edges* (a real passage wrapped in marks) or *inside* |
| spliced, marked | real passages joined, with an ellipsis at the cut — *within a turn* or *across turns* |
| spliced, seamless | real passages joined with nothing marking the join |
| word edits | one passage, at most 15% of its words substituted, added or left out |
| heavy rewrite | at least half the words align with one passage; the rest do not |
| no close passage | nothing in the interview comes near it |

A splice is two or more verbatim runs covering at least 80% of the quotation, taken from
different turns, out of order, or with at least 20 characters of transcript between them
that the quotation does not show. The table gives each quotation's word count, words
changed and substituted/added/left-out counts, and the report and CSV give counts per
class, so a model's unverified share can be read as what it is made of. The *longest real
prefix* is still shown beside it.

On the Gemini 3.1 Pro run over `bologna-ah`, the three unverified quotations were one
real passage wrapped in marks at the edges, one passage with a single word substituted,
and one seamless splice within a turn. The prefix alone would have called two of them
seamless splices.

**Agreement with human coding**, when the study declares one:

```json
"reference": {
  "path": "../../data/thematic_coding.csv",
  "source": "AI-ImpactSK, CC-BY-4.0, doi:10.5281/zenodo.21891565",
  "frame": "study",
  "columns": {"interview_id": "participant_id", "code": "theme_code",
              "label": "theme", "quote": "quote"}
}
```

Paths resolve against the study config's own folder. Nothing in the code knows what those
columns are called — every corpus has a different human coding, or none.

Agreement is measured on **character spans, not on labels**. Each human quotation is
located in the transcript by the same `recover_verbatim` machinery the models are held to,
and a model finding and a human segment count as the same evidence when their spans overlap
by at least half the shorter one (`--min-overlap`). That is what makes it work when the
humans coded in a **different frame** from the one the model was given — two coders who
quote overlapping passages found the same evidence, whatever they each called it. When the
frames do match, code agreement is reported as well, over exactly those matched spans.

Two deliberate asymmetries:

- The reference gets no free pass. Human quotations are run through the same verifier, and
  the share that could not be located is printed. Those are **excluded from recall** — a
  human quotation that is not in the transcript is a gap in the reference, not a model's
  miss, and counting it would import the reference's own transcription errors into every
  model's score. The same holds for a human segment that lies only in an interviewer turn:
  the reference coded speech the model is forbidden to quote. Both are left out of every
  denominator and counted on the page, with their share of the characters. A segment that
  runs from a question into its answer — ordinary in a QDA tool, where a coder selects text
  rather than turns — is not unlocated: it is cut exactly at the turn boundaries and its
  respondent parts are compared as one segment. Anything else between the turns, or a
  selection that occurs twice, leaves it unlocated.

  **The coder's framing marks.** A reference typed into a spreadsheet, not selected in a QDA
  tool, often frames each quotation with an opening quotation mark, a leading ellipsis or a
  dash. None of that is speech, so a human quotation that does not locate as written is tried
  once more with only those marks and whitespace removed from its two ends. Nothing else
  changes: never a word, and the rest must be at least 12 characters, so a short remnant
  cannot anchor by chance.

  Every quotation located this way is counted and printed as such. The `--diagnose` tables
  measure the case: on AI-ImpactSK's second wave, none of the 391 quotations locate as written
  and 209 locate once their edge marks are off. The offset-built references (Bologna, sa-sc)
  locate as written and never reach the second try, so the rule does not touch their figures.

  **The coder's edits.** The same kind of reference is also *edited*, the way quotations in
  qualitative work always have been: a filler dropped, an interviewer's "mhm" cut out of the
  middle and the two halves joined, a word of the coder's own at the opening. Such a
  quotation is not one string of the transcript and never will be. Left unlocated, it does
  two things to a comparison. It leaves the denominators, which is fair. And the speech
  under it is counted as speech the coder left unmarked, which is not: a model that quotes
  that passage is charged with a false positive, and precision, specificity and Q are
  understated. On AI-ImpactSK that is 272 of 629 segments.

  What an edited quotation still says exactly is where the coder was reading. So it is
  anchored at its **verbatim runs**, and at nothing else:

  - the quotation is covered left to right by its longest verbatim runs, each at least 12
    characters;
  - the runs placed must cover **at least 80%** of the quotation, its edge marks aside.
    Below that it is a paraphrase that reuses the interview's words, and it stays unlocated;
  - the runs must lie in the transcript in the quotation's order, each within two turns of
    the one before. An interviewer's turn may have been cut out between two runs; an hour of
    interview may not. A run that cannot be placed that way is left out and counts for
    nothing;
  - where the longest run occurs more than once, the placement that covers most of the
    quotation wins, then the most compact. A tie is refused.

  Two runs with no more transcript between them than the quotation has there, give or take
  20 characters, are one passage and are joined. A real cut stays a cut: the text the coder
  left out is not marked. The segment is still one segment. It is matched on all its parts
  taken together, never on one short run, and its characters enter coverage, α, Q and
  specificity as exactly the runs.

  Every segment anchored this way is counted and printed, per corpus and per interview
  (`human_segments_edited`). `--exact-reference` turns the rule off and leaves such
  quotations unlocated; where a reference has many edited quotations, report both. The two
  thresholds were not chosen on a reference: 80% cover and a 20-character join are what a
  *model's* unverified quotation is diagnosed with (the "spliced" rows above).
  The `--diagnose` tables measure the case: of AI-ImpactSK's
  270 unlocated quotations, 152 had at least 75% of their characters in verbatim runs of
  their own interview, 80 of them 90% or more, and none was found in another interview.
  `--reference-only` prints how many a reference anchors this way, before anything is
  coded. A reference whose every quotation already locates is untouched.

  Measured on one set of codings, with `--exact-reference` against without it: 156 of the 272
  anchor, which raises the compared segments from 355 to 510 and the coder's share of the
  speech from 9.2% to 14.2%. Recall moves from 83–84% to 82–83%, code agreement from 73–74% to
  72–73%, AMI by code by 0.01, and pooled Q from 0.66–0.68 to 0.64–0.65. Precision rises from
  25–26% to 36–37%, which is the false positives the unlocated quotations produce. The label
  figures of that corpus therefore do not rest on which of its quotations happen to be
  verbatim.

  The asymmetry is deliberate. A splice from a model is the failure this pipeline exists to
  catch, and stays inadmissible. The reference is not evidence. It is where a person looked.

  None of this ever applies to a model's quotation.
- Low precision is not necessarily error. A model finding that overlaps nothing a human
  marked is either a false positive or something the human coders passed over, and this
  script cannot tell you which. That is a judgement for the researcher.

**Recall says whether, coverage says how much.** The overlap test is measured against the
*shorter* span, so a 60-character quotation lying inside a 900-character human segment is a
100% match while quoting a fifteenth of what the coder marked. Where the human segments are
long — a grounded-theory coder marking whole answers — recall alone would overstate
agreement, and raising `--min-overlap` cannot fix it, because the ratio is already 1.0.

So a second table reports **span coverage**, in characters and with no threshold at all:

| column | what it is |
|---|---|
| covered % | characters of human-marked text that fall inside some model quotation |
| inside human % | characters the model quoted that the coder also marked |
| per segment % | the average segment's covered share — weights a short segment like a long one |
| median chars | human segment length beside model quotation length |

plus a distribution of human segments by covered share (0%, 1–24%, … 100%). Both sides are
taken as a **union** of spans within each turn: a passage carrying three codes is one
passage, and a model quoting it under two questions quoted it once. Summing instead would
let either side inflate the other's score by repeating itself.

Read the two tables together. Recall well above coverage, with the distribution piled up
in the low buckets, means the model points at the right passages but quotes a sliver of
each. Recall close to coverage, with the distribution at the two ends, means it takes whole
passages or none.

**Neither is corrected for chance, and that can matter more than anything above.** If the
human coder marked most of what the respondent said, a model quoting at random lands inside
marked text most of the time, and precision and coverage come out high for free. So the
report also gives, per model:

- **what chance would score** — the share of respondent speech the coder marked (the
  precision a random quoter would get) and the share the model quoted (the coverage it
  would get);
- **α chars** — Krippendorff's alpha, nominal, with every character of respondent speech as
  a unit that each side marked or not. 1 is perfect agreement. 0 is what random marking
  scores **only when both sides mark the same amount**; when the amounts differ, random
  marking scores below 0 and no placement at all can reach 1 (the scorecard, below, prints
  both bounds). Interviewer turns are left out of the continuum: nobody marks them, so
  including them would add certain agreement.

On `bologna-ah` this changes the reading completely. The coder marked **87.7%** of all
respondent speech. Gemini 3.1 Pro's 92.1% "inside human" is therefore 4.4 points above
chance, its 61.5% coverage 2.9 points above, and **α = 0.023** — against −0.11 for the same
amounts placed at random, and a ceiling of 0.258 that no model quoting 58.6% of the speech
could exceed. Recall 74.8% and precision 93.4% are real counts, but against a reference that
dense they do not show that the model and the coder picked out the same passages. What that
corpus *can* show is agreement by category — below — where each category covers a small
share of the text.

**What α chars is, exactly.** It is the character-level analogue of Krippendorff's unitizing
coefficient |uα (Krippendorff, Mathet, Bouvry & Widlöcher 2016, *Quality & Quantity* 50),
not |uα itself: the 2016 coefficient derives its expected disagreement from the lengths of
units and gaps, not from characters as independent units, and the two can differ. The
implementation is pinned by a test to the value the reference software's manual publishes
for its Ben/Gerry example (0.692). For a citable |uα, write the spans in that software's own
input format and run them through it:

```bash
python3 compare.py coded_x --reference --ualpha-csv ualpha.csv
```

One file per run: a `length=N,0,0,0` line, then `human,1,begin,end` and `model,1,begin,end`
over one continuum of respondent speech, with each side's units already merged because that
software refuses overlapping units. Open it in `uAlpha.jar` (Mathet's *Alpha reliabilities
for unitizing a continuum*) and report the |uα it prints.

**By the human coder's category.** Declare a coarse grouping of the human codes —

```json
"columns": { "interview_id": "interview_id", "code": "code", "quote": "quote",
             "category": "code_root" }
```

— and recall and coverage are broken down by it, lowest coverage first, with the share of
each category's covered text by the model code it was quoted under. That last column is a
crosswalk from the human's frame to the guide. A category no guide question asks about sits
at the top with its text quoted under whatever question the respondent happened to be
answering: that is the frame, not the model. On `bologna-ah`, *is this data?* is 76.9%
covered and quoted almost entirely under Q8 and Q7, *copyright and privacy* 72.1% under Q5,
and *research evaluation* — which none of the ten questions asks about — 24.1%.

**Alpha within each category.** Overall span alpha is swamped when the coder marked most of
the text; inside one category the marked share is small and chance no longer dominates. To
compute it, the study config must say which of the model's codes answer to each human
category:

```json
"category_map": {
  "copyright and privacy": { "codes": ["Q5"],
                             "rationale": "Q5 asks about privacy, IP and copyright." },
  "research evaluation":   { "codes": [], "rationale": "No question asks about it." }
}
```

For each category the human side is the text coded under it, the model side the text quoted
under its mapped codes, on the same continuum of respondent speech, and α is computed as
above. A category mapped to `[]` is reported with no α: nothing in the guide asks about it,
and a coefficient would only restate its size. Categories the map leaves out, and mapped
categories no human segment carries, are named. A code the guide does not have is refused
when the config loads.

**The part of the guide the human did not code.** The opposite case is a question no
category of the coder's answers to, because the coder never coded that part at all — an
interview's background questions, say. The model codes those answers like any other, and
what it marks there would count against it as text the human passed over, when the human
never looked. Declare that part, as code or section ids, beside the map:

```json
"outside_reference": ["IQ1"]
```

The model's findings under those codes are set aside before anything is compared. They
are neither hits nor misses, they appear in no figure, and the report counts them. Keep the
part in the guide: without a code for those answers, a model may stretch another code over
them. A code cannot be both mapped and outside — the config is refused. Only the
comparison with the reference changes; the run's own figures, such as its share of speech,
still include those findings. `sa-sc` declares its background part (IQ1) this way.

**The mapping must be declared, never read off the results.** A mapping chosen from the
crosswalk table would make every category α circular. Justify each entry from the question
wording and the coder's own category names, record that as the `rationale` (the report
prints it), and if the mapping was written after any results were seen, say so and have it
reviewed by someone who has not seen them. The `bologna-ah` mapping was written after the
crosswalk was displayed, and its config says exactly that.

On `bologna-ah`, with that caveat, Gemini 3.1 Pro against the single coder:

| category | model codes | α |
|---|---|---|
| is this data? and what is data? | Q7, Q8 | 0.718 |
| copyright and privacy | Q5 | 0.588 |
| materials | Q2, Q3A, Q3B | 0.273 |
| methodologies and workflows | Q3C, Q6 | 0.264 |
| statements on open science … | Q4, Q7 | 0.082 |
| general info on projects | Q1 | 0.027 |
| statements on technology, research evaluation | — | not computed |

Krippendorff's conventions are α ≥ 0.800 for data relied on and ≥ 0.667 as the floor for
tentative conclusions. These are model-versus-one-coder figures with no human–human
baseline, so they locate the model on no scale yet; a second coder on a subsample is what
would.

**Before any model runs: which rendering did the humans quote?** A published corpus often
ships more than one transcript of each interview — verbatim and cleaned, original and
translation — and the human coders quoted exactly one. Benchmark the models on the other and
recall has a ceiling below 100% that no model can reach: a quotation containing a filler
word the cleaning removed can never be matched by anyone.

```bash
python3 compare.py --reference-only \
    --transcripts data/transcripts_clean --transcripts data/transcripts_verbatim \
    --exclude '*_EN.txt'
```

No codings and no API calls. Every human quotation is located in each folder with the same
verifier, and the report gives, per folder, how many located; per quotation, whether it was
found in all folders, only some, or none; and for the unlocated ones, how much of their start
is in the file (none — paraphrase, translation or another source; 90%+ — an edit near the
end). The decisive number is the *only in X* rows. Raw transcripts are searched whole; a
prepared folder is searched turn by turn and also reports respondent versus interviewer.
Output is **counts and interview ids only** — no quotation text is printed or written.

A folder that holds a translation beside each original makes every id ambiguous, and the
join is refused rather than guessed: narrow it with `--match` or `--exclude`.

**When most of the reference does not locate, `--diagnose` says why.** A low located share
has four causes that look identical in the table above and call for four different decisions,
so the flag tells them apart:

```bash
python3 compare.py --reference-only --diagnose \
    --transcripts data/transcripts_clean --exclude '*_EN.txt'
```

Every unlocated quotation is first searched for in the **other** interviews. One found
verbatim somewhere else is not a coding problem at all — the ids are joined wrongly, and a
single repeated offset (`+1 x 118`) says so unmistakably. The rest are scored on **word
recall**: the share of the quotation's words that occur anywhere in its own interview.
Near 100% and not located means the same interview, reworded or edited after the coding was
done. Low means the quotations came from text this corpus does not contain — a paraphrase
column, a translation, or a rendering that was never published. Word recall is a *diagnosis*
and never evidence: it cannot verify a quotation and nothing it computes reaches a finding.

A second table gives, for each unlocated quotation, **how few whole words have to come off
its ends** before the rest locates verbatim — nothing but the coder's markers, one word at
the front, one at the end, or more. This is the column that decides whether the reference is
usable: a quotation that locates once its edges are trimmed has an unbroken run of real
transcript as its body, so its span is real speech and the overlap metric can be computed on
it. One that does not has alterations inside, and no amount of word recall makes it
anchorable. Nothing measured here is ever applied to a model's quotation.

A second table counts how few **verbatim runs of that same interview** it takes to cover
each unlocated quotation. Two or three long runs covering nearly all of it is an *edited*
quotation — a filler dropped, an interviewer's backchannel cut out of the middle, the two
halves joined — which is ordinary qualitative practice rather than fabrication. A dozen short
runs covering half of it is a paraphrase that reuses the interview's vocabulary. This runs on
the human reference only. It never runs on a model's quotation and never makes one
admissible: splicing two passages together is precisely what the prompt forbids the model to
do, and what this pipeline exists to catch.

A third table says where the quotation's own text sits **outside** those runs — words the
coder wrote that the respondent did not say — as an opening, an ending, or a word changed
mid-quote, with the altered opening measured in words. A clean elision appears in none of
these columns: what it drops is on the transcript side, so it shows only as a two-piece
cover. Text outside the runs is the coder's, and that is a different fact.

Rows are grouped by the leading component of the reference id — `F2.15` groups under `F2` —
because a failure confined to one wave, site or round is a different fact from one spread
evenly across the corpus, and the grouped table is where that becomes visible.

### What "closer to the human coder" is measured by

Tuning a configuration against a human coding — a window size, a gap round, a prompt — needs
a meaning of *closer* that the amount coded cannot fake, and recall, precision and text
coverage cannot supply one: all three rise when a side marks more text, whatever it marks.
On the Bologna benchmark the coder marked 87.7% of the respondent's speech and Gemini 58.6%;
Gemini's recall came out at 74.8% (75.3% on merged human units), and the same spans placed at
random score 74.8% on those units, 95% of placements falling between 72.1% and 77.7%. The
figure that read as agreement was the amount. So `--reference` leads with a
**scorecard** that keeps four questions apart, pooled over the corpus and per interview
(`--per-interview`), on the continuum α uses: respondent speech only, each side's marking a
union per turn.

**How much.** Each side's share of the respondent's speech, and the **density error** —
model minus human, in points — with a 95% interval from resampling interviews. The mean
absolute error over interviews sits beside it, because a corpus can come out even while every
interview is off, in opposite directions.

**Where.** Given those amounts, does the model mark what the human marked? On the characters'
2×2 table (both, human only, model only, neither):

- **Yule's Q**, from the odds ratio with 0.5 added to each cell. 0 is independence at the
  amounts observed, 1 is one side's marking lying wholly inside the other's. The odds ratio
  is unchanged by scaling either side's marking, so Q does not move because a side marks
  more — which makes it the figure to compare placement on between runs that coded different
  amounts. Its interval resamples interviews, never characters: the interview is what was
  sampled, and the hundred characters of one sentence are not a hundred observations.
- **Specificity** — of the text the human left unmarked, the share the model left unmarked
  too. It is the figure that falls when a model codes everything, and it falls whenever the
  model marks more, wherever it marks: at random placement it is 1 minus the model's share.
  **Specificity above chance** subtracts that, so 0 is random placement — but its ceiling is
  the model's share while the model marks less than the human, so at the same quality of
  placement it grows with the amount.
- **α beside its own chance value and ceiling.** At 87.7% against 58.6%, random placement
  scores −0.11 (`alpha_null`) and the best placement those amounts allow scores 0.258
  (`alpha_max`). `alpha_norm` puts the observed α between the two: 0 is chance, 1 the best
  the amounts allow. α is linear in the overlap, so this is also where the observed overlap
  sits between the one independence predicts and the largest possible. While the model marks
  less than the human, that makes `alpha_norm` the **purity** of the model's marking — the
  chance-corrected share of it that lies inside the human's.

`alpha_norm` and specificity above chance are one quantity — the overlap beyond what
independence predicts — divided by two different ceilings, and while the model marks less
than the human, specificity above chance = `alpha_norm` × the model's share. Neither is free
of the amounts, and they move apart as a model codes more: text added at any purity between
chance and the model's own lowers `alpha_norm` and can raise specificity above chance. On the
Bologna benchmark, windows with a gap round took Gemma from 40% to 68% of the speech; the
added text lay inside human-marked text 88.9% of the time against 87.7% by chance, and
`alpha_norm` fell from 0.41 to 0.28 while specificity above chance rose from 0.16 to 0.19 and
Q held. Report both beside the amount — `alpha_norm` as purity — and judge placement on Q.

**How cut.** Separate passages per 1,000 characters, median segment and quotation length,
the share of items whose code an earlier item in the interview already used, and the share
of coded text under two or more distinct codes. These describe granularity; neither value
is right, and they are what explains a Q or an α the amounts do not. The reuse share is
printed only when the human coded in the guide's own codes: it equals 1 − distinct codes /
items, so between a grounded-theory coder with 259 codes and a model with 10 it measures the
size of the two code lists, not how often a point recurs.

**Content.** Whether the model's code for a passage tracks the human's label for it:
**adjusted mutual information** (arithmetic-mean normalisation; Vinh, Epps & Bailey 2010,
*JMLR* 11) between the human's category, and code, for each segment and the code of the model
finding covering most of it, over the segments model quotations cover at least half of. 0
is chance, 1 the same partition, so it works across frames: it asks whether the two
partitions line up, not whether the labels match. Its null shuffles the model's labels among
the segments of the same interview, 200 times, never across interviews — across the corpus
the model would be credited for knowing which interview it was reading. AMI above the
null's 97.5th percentile is agreement about which passage is about what. It is taken over
the segments a run covered, so two runs that coded different amounts are scored on
different segments — the one that coded more reaches the segments the other skipped, which
are the harder ones. `--arm` compares arms on the segments every run labelled instead.

**Recall, precision and text coverage are diagnostics.** They are printed after the
scorecard, under a heading that says they rise with the amount of text coded, with coverage
and text precision beside their chance values (recall and precision have no closed-form
one). They show *how* a model quotes — high recall over low coverage is fragments of
the right passages — but none of them says, alone, that a configuration moved closer to the
coder.

**The human coder's density is a property of that coder, not a target.** A coder who marked
88% of the speech in every interview worked one way; a coder working to a narrow frame marks
far less of it and is equally right. The density error says how far the model's amount is
from *this* coder's; it does not say that coder's amount is correct. A smaller density error
is progress only when Q holds or rises with it — placement, not volume. Q is the criterion
because it is the one placement figure the amounts do not move; specificity falls with the
amount, specificity above chance can rise with it, and `alpha_norm` falls with any addition
less pure than the first picks (above). And a selective coder must not be chased with `--window` or `--fill-gaps`: both
exist to take in more text, and against a coder who marked little, more text raises recall
and coverage while it lowers specificity and pushes the density error past zero. A gap round
in particular is judged on whether its dismissals are selective — the stretches it dismisses
should be mostly text the coder left unmarked, the text it adds should lie inside the
coder's marking more often than chance, and Q should hold between the folders before and
after it — never on the coverage it adds. Stage 2.5 reads
the round's `<id>.gaps.json` against the reference and prints the human-marked share of the
stretches it coded and of those it dismissed; `coded - dismissed` above zero, with its
interval over interviews clear of it, is a selective round, and near zero is a round whose
dismissals took no account of what the coder marked. Stage 2's length gradient is the
one signal that needs no reference: coverage that falls as interviews get longer is the
model's output budget, whatever any coder did.

### Is a difference bigger than the noise?

Two runs of one model and prompt on one interview do not land in the same place — most hosts
treat the seed as advisory, and reasoning is sampled — so a difference between two
configurations run once each is as likely to be noise as an effect. `compare.py --arm`
puts the noise into the measurement (the command is in `STAGES.md`):

- **Replicates.** Each configuration is run at least twice, each into its own folder. An arm's
  *replicate SD* is the root of the mean, over interviews, of the variance between its runs
  on one interview: how far two runs of the same thing land apart on the same text. That is
  the noise floor, and it belongs to the configuration, not to its quality.
- **Paired per interview.** Each difference is one arm's replicate mean minus the
  baseline's on the *same* interview, then averaged over interviews. Interviews differ from
  each other far more than configurations do, and pairing makes each its own control. The
  95% interval resamples interviews. The sign test counts interviews that moved up against
  down and asks only about direction — eight interviews each higher by a hair give p = 0.008
  however small the hair — so it is printed beside the size of the difference, never
  instead of it.
- **Minimum detectable effect.** With σ the comparison's replicate noise (the root mean
  square of the arms' replicate SDs) and n interviews, MDE = 2.8 σ / √n is the smallest true
  difference n interviews show 80% of the time at the 5% level (2.8 = 1.96 + 0.84). It is
  exact for two arms of two runs each, conservative with more runs, and somewhat optimistic
  when an arm run once meets one run twice. A difference below it is `within noise`: not
  evidence of no effect, but a design too small to tell an effect that size from none. Only
  more interviews lower the MDE — halving it takes four times as many — while more
  replicates make σ better known, not smaller. Decide what size of difference would matter
  before running, and check the MDE reaches it.
- **The verdict needs both.** The MDE sees only replicate noise — one interview's runs
  scattering about their mean. It does not see interviews disagreeing about the effect,
  and they do: a window that lifts long interviews and lowers short ones can have a mean
  difference far above the replicate noise and no direction another set of interviews would
  keep. A difference is `exceeds noise` only when it is above the MDE *and* its 95% interval
  over interviews leaves out zero; above the MDE with an interval that takes in zero is
  `varies by interview`.
- **Pooled placement.** Q and specificity rest on the text the human left unmarked. Where the
  coder marked most of the speech that is a few hundred characters per interview, one
  interview's Q can swing by most of its range between two runs, and a mean of per-interview
  Q swings with it. With `--reference` the arms table therefore also gives `Yule's Q, pooled`
  and `specificity above chance, pooled`, computed once from characters summed over
  interviews (each arm's replicates averaged per interview), with an interval that resamples
  interviews and draws the same ones for both arms. A pooled figure is one number per run,
  so it has no replicate SD and no MDE; its verdict is the interval's alone, and the interval
  already carries the replicate noise, since each interview's difference contains it. Judge
  placement on `Yule's Q, pooled`; read `specificity above chance, pooled` beside the share
  of speech, since its ceiling is that share.
- **Content on shared segments.** The scorecard's AMI is over whatever each run covered, so
  an arm that codes more is scored on more, and harder, segments. The arms table gives
  `AMI by category` and `AMI by code` over only the human segments every folder of every arm
  labelled — each arm's value the mean of its replicates' — with an interval that resamples
  interviews for every arm at once and a verdict from that interval alone. A gap round
  keeps its first round's findings and quotes only what they left, so on segments both
  labelled a gap arm's labels are its first round's: against that arm the row compares a
  coding with itself, and says `inherited` rather than giving a verdict.
- **The union of replicates.** Everything above averages an arm's runs. The last block reads
  them as one coding instead — a human segment is found when *any* run quotes it — and
  answers two questions an average cannot.
  *Are the misses the same ones?* Segments are counted by how many runs found them. The
  union's recall lies between the best single run's (the runs miss the same segments) and 1
  − the product of the runs' miss rates (each misses independently), and both are printed
  beside it, with the share of one run's misses that every run makes. Misses that repeat
  belong to the frame or the prompt, and running again will not find them; misses that do
  not are sampling. On the segments every run found, the block also counts how often the
  runs gave one code: the model's agreement with itself, which is the noise any agreement
  with a human's label sits on.
  *What does a second whole coding buy?* One run is set beside the union on recall, the
  share of the human's marked text also marked, the share of speech coded, pooled Q and
  specificity above chance, with union − one run paired by interview. A union can only add
  text, so the first three cannot fall and rise for any added text, wherever it lies. It is
  an amount knob, like a gap round, and is judged the same way: on Q. Where an arm is a gap
  round of another, one run of it and the union of its parent are two ways of going over an
  interview a second time, and their columns are read side by side. A union has no
  replicates of its own, so it has no replicate SD, MDE or verdict, only an interval over
  interviews; and its label figures are over the segments it covered, which are more and
  harder than one run's. Report it as what two runs find together, never as the recall of
  the configuration.
- **One batch.** The replicate SD is measured on runs made back to back, and it does not
  see the endpoint changing between batches. On the Bologna benchmark, gemma-4-31b on one
  host pinned at bf16, same study config, same prompt, same seed and temperature coded 45.7% of the
  respondent speech per interview on one day and 40.9% eight days later (+4.8 points, 95%
  interval +2.2 to +7.5, higher in 15 of 19 interviews), while the day's two replicates sat
  within about three points of each other and a prompt differing by one word, run the same
  day, came out −0.1 (−2.6 to +2.1). A run on six hosts mixed agreed with the single-host
  one of its week: the host mix changed which passages were quoted — about half the
  findings identical against about 60% between same-day replicates — but not how much or
  how well. So the arms of a comparison are run in one batch, never against an archived
  folder, and a figure is reported with the date and host of its run. Each manifest row
  records the model build the endpoint names (`served_model`), and the comparison warns
  when one model id was answered by two; many endpoints name only the requested id, so the
  batch rule stays the guard.

An arm run once has no noise floor, and no verdict is given for its per-interview figures;
the pooled and shared-segment rows, which need none, still have one.

---

## 4. Language, script and folding

The built-in speaker labels and folding cover Czech, Slovak, Polish and Hungarian as well as
English. For Czech interviews the only change is the country code:

```powershell
python prepare.py --in D:\path\to\cz --out .\prepared_cz --register .\register_cz.csv --country CZ
```

Then run stages 1–4 exactly as above, with `--expect CZ01..CZ15` to match your codes.

What handles it:

- **Both transcript shapes.** Stage 0 accepts the speaker label on its own line, and
  the label inline at the head of the speech (`Robert: Jak dlouho...` / `CZ12: Já se
  tomu věnuji...`), which is how the Czech files arrive. It detects which shape a file
  uses and normalises the inline form before anything else runs.
- **An elapsed timestamp after the label** — `Researcher  0:04`, `Robert 1:02:33`,
  `Speaker 1 (00:04):`, `0:04 - 0:31` — is stripped. Without that, every label line is
  unique, no label recurs often enough to be detected, and the file reports
  `NO SPEAKER LABELS FOUND`.
- **An interviewer called by name.** No list of hints will contain every given name, so
  when no label matches the known interviewer words but the respondent's label is a
  project code, that code is taken as the respondent and every other label as the
  interviewer. Stage 0 says so in a note rather than treating it as a fault.
- `--expect` ranges keep zero-padding: `CZ01..CZ15` expands to `CZ01 … CZ15`, not
  `CZ1 … CZ15`. Give it the range your codes actually use, and the right count —
  `--expect CZ01..CZ24` for a batch of twenty-four.
- `country` and `transcript_lang` are closed vocabularies the study config declares, so a
  code your study uses has to be listed there.
- The coding prompt tells the model that output is English whatever the language of the
  transcript. Quotations are carried in both — `quote` in the original, `quote_en` translated.
- Respondent codes are recognised with or without a separator: `CZ01`, `PL_1`, `SK-03`, `HU12`.
- Interviewer labels are matched with diacritics stripped, so `Tazatel`, `Výzkumník`,
  `Moderátor`, `Kutató` and `Výskumník` are all recognised alongside `Researcher`.
- Quote matching folds Czech and Polish diacritics, quotation-mark styles (`„ "` vs `" "`),
  dashes and ellipses, so typography never causes a false rejection.
- The inflection-tolerant checks use a crude stem that handles Slavic case endings.
- Files are read as UTF-8-with-BOM first, so a Word or PowerShell export does not lose its
  first speaker label to an invisible byte-order mark.

**The one thing to watch:** an interviewer label the pipeline does not recognise would be
treated as a *respondent*, and interviewer turns would be admitted as evidence. Stage 0
detects this and prints `! no label was recognised as the interviewer`. Name the
respondent and everyone else becomes the interviewer:

```powershell
python prepare.py --in D:\path\to\cz --out .\prepared_cz --register .\register_cz.csv --country CZ --respondent CZ01
```

Verified on a Czech fixture end to end: diacritics matched exactly, a fabricated quote
caught, and a quote lifted from a `Tazatel` turn correctly rejected.

Keep each country in its own `prepared`/`coded`/`reports` folders and run them as separate
batches. `all.csv` and the workbook merge across countries if you later point stage 2 or 3
at several coded folders at once.

---

### Beyond the four languages

Language handling is declared in the study config, under `text`:

```json
"text": {
  "fold_scripts": ["LATIN"],
  "fold_overrides": {},
  "tokenizer": "prefix",
  "legacy_encodings": ["cp1250"],
  "locale": "en",
  "chars_per_token": 3,
  "id_pattern": "^(PL|CZ|SK|HU)[-_]?[A-Za-z0-9_-]{1,20}$",
  "roles": {
    "researcher": ["Entrevistador", "Moderadora"],
    "respondent": ["Entrevistado", "P01"]
  }
}
```

**`roles` is the most consequential setting in this file.** Stage 0 decides which speaker
is the respondent, and every later stage takes that as settled: `verify_findings` asks
whether a quotation is in the transcript *and in a respondent turn*, so if the roles are
swapped, both anti-fabrication checks pass on interviewer speech and the whole corpus is
coded from the wrong side of the conversation. The built-in label lists cover English,
Czech, Slovak, Polish and Hungarian. Outside those, no label is recognised, the choice
falls through to **who spoke the most** — which an interviewer reading out a long guide
wins — and stage 0 says so rather than reporting nothing to attend to. Labels you
declare here beat the built-ins on both sides, which is also how a corpus whose `R:` means
*respondent* escapes the built-in reading of `R` as *researcher*.

**`id_pattern`** is the shape of a respondent's own speaker code, for transcripts that
label the interviewed party by code rather than by role. It matters for the same reason:
an all-caps interviewer label matches a generic pattern just as well as `PL_1` does, so a
code-shape match is only treated as evidence when the study *declared* the shape.

**`chars_per_token`** backs the pre-send context check. The default 3 is pessimistic for
Latin script on purpose — an under-estimate is the one failure this check exists to
prevent, because a silently truncated input is invisible afterwards. A script with no
dedicated vocabulary entries needs a lower figure.

**`fold_scripts` decides where an accent may be ignored.** Folding Czech and Polish
diacritics is what stops a dropped accent turning a real quotation into a finding with
no evidence. That argument is about accents and it does not carry: in Cyrillic the same
combining marks separate **й** from **и** and **ё** from **е**; in Arabic they separate
**أ إ آ** from **ا**; in Devanagari and Hebrew they are the vowels. Folding those would
let a quotation "verify" against a passage that says something else, so a script that is
not listed keeps every mark — which is exactly how a strict matcher would behave.

The gate can only ever make matching *more* conservative, so listing nothing new changes
nothing. Because conservatism costs recall, a quotation that is not found is retried once
under a fold that ignores script, and stage 3 reports the count separately:
`N of the not-found quotes would match if diacritic folding were extended to every
script`. That is a folding decision showing itself as a folding decision, rather than
looking like a bad model.

The rest:

- **`tokenizer`** — `prefix` (the Slavic-friendly stem, the default), `identity`, or
  `char`, which is the only workable unit for Chinese and Japanese. This backs a warning
  and stage 4's quote lookup; it never touches the verbatim machinery, so the guarantee
  is unaffected by the choice.
- **`fold_overrides`** — extra single-character folds. Each entry is asserted to map
  exactly one character to exactly one character: a fold that expanded `ß` to `ss` would
  shift every index after it and hand back the wrong substring of the transcript, still
  looking verbatim. The check is at load time *and* where the index map is built.
- **Encoding.** A byte-order mark decides outright (UTF-8, UTF-16, UTF-32); otherwise
  UTF-8; only then the codecs you list, and a hit is announced. Nothing decodes, nothing
  is returned — the ladder does not end in `latin-1`, which never raises and would
  turn a mis-encoded file into silent mojibake and a workbook where 100% of quotations
  could not be found.
- **Fullwidth colon and caseless scripts.** `聞き手：…` opens a turn, and a speaker label
  in Han, Arabic, Hebrew or Devanagari is recognised — none of which has an uppercase
  letter to test for.

### Writing the reports in another language

`text.locale` names a pack in `locales/`. `en.json` is the English the reports are
written in by default; `cs.json` is a full Czech translation and
is there as proof the layer carries a real language.

The rule that makes this safe: **counts stay numeric and computed in Python, and a pack
supplies only the words around them.** No pack can change a number, drop a warning or
soften a status. The quantifier cuts — 0.85, 0.60, 0.40, 0.20, 0.08 — stay in code, so
two corpora cannot describe the same ratio with different words; only the *names*
(`most`, `several`) come from the pack.

Plurals are CLDR rule families rather than an appended `s`, so Czech gets
`1 rozhovor / 2 rozhovory / 5 rozhovorů`. A pack falls back to `en` key by key, so a
translation can land a section at a time.

Not localised, ever: workbook column names, sheet names, record field names, vocabulary
values, and the `verification_code` token. Those are the contract stage 4 reads by name,
and a translated contract is how a corpus silently rejects all of itself.

---

## 5. Prompt versions

There is one prompt: `prompt_tmpl/method.md.tmpl`, filled in from the study config by
`prompt.py`. Everything study-specific (the guide, the vocabularies, the worked example,
the tie-break lines) comes from the config, and everything else is the same for every
study. It is the prompt the three benchmarks were run with. Among its rules, splicing is a
breach however it is done, with `...`, with `…`, or with no marker at all, and a
respondent's answer continuing past a short interviewer interjection (turn N and turn N+2)
must be emitted as two findings rather than joined into one quotation.

Every run writes the prompt it sent to `_prompt_used.md` in its output folder, and its
SHA-256 to the run manifest. `prompt_shas.json` pins the assembled prompt of every shipped
study, and `selfcheck.py` fails when one moves, so a change to the template is made on
purpose and re-pinned with `python3 selfcheck.py --update-prompt-shas`.

To send an exact earlier prompt again, pin it with `--prompt` on stage 1:

```powershell
python code_interviews.py --transcripts .\prepared --out .\coded --register .\register.csv --prompt .\analysis\my-study\gemini\coded\_prompt_used.md
```

Code a whole corpus under one prompt. Mixing two within a corpus leaves you with material
coded two ways and a methods section that has to explain why.

A pinned file written under the study config in use takes each interview's id where
assembly puts it — the overrides block, the worked example, the example `finding_id` and
the rule for an unnamed interview — so pinning a run's `_prompt_used.md` re-sends that
run's prompt byte for byte. A file the config did not write has only its overrides lines
filled, and the run says so (`STAGES.md`, *Pinning a prompt*).

---

---

## 6. Reproducibility

The model proposes; the code verifies. Nothing the code could not confirm is allowed to
look confirmed.

1. Every `quote` is searched for in the prepared transcript. What reaches the page is the
   **exact substring copied out of your source file by the script**, not the model's
   reproduction of it.
2. A quote that cannot be found is never presented as evidence — the finding is marked and
   excluded from the Results section, then accounted for in Appendix C.
3. Quotes are matched per turn, so a quote traced to an interviewer turn is caught. The
   guide's rule that interviewer turns are never data becomes a mechanical check.
4. `quote_loc` in every report is the turn the quote was **actually** found in.
5. In stage 4 the model supplies only groupings and wording. Every count is computed in
   Python, every respondent is placed in exactly one group, and every quotation is
   re-checked against that respondent's own verified quotes before it is printed.

### The check

Code the same interview twice into different folders and compare:

```powershell
python validate.py --compare .\coded\PL_1.jsonl .\coded_run2\PL_1.jsonl
```

The line to watch is `presence/absence` — whether the two runs agree on *which*
sub-questions the respondent addressed. With `--thinking-budget 40960` the two runs should
be identical. Over a whole corpus, and on a provider with no measured determinism, two runs
of each configuration given to `compare.py --arm` measure that spread instead of
assuming it away (§3).

---

## 7. What to write in a methods section

A worked paragraph, with the places to substitute marked:

> Interviews were coded by *MODEL ID* through an open-source pipeline that verifies every
> quotation against the source transcript. The coding frame — *N* questions — was
> generated from the study's research questions and reviewed by the authors before use
> (study config SHA-256 *…*, prompt SHA-256 *…*, both recorded in the run manifest). A
> finding was admitted as evidence only where its quotation was located character-for-
> character inside a respondent's own turn in the transcript, and contained at least one
> letter or digit; *K* of *M* quotations (*P* %) were so located, and the remainder were
> excluded from all counts. Coverage,
> totals and per-question counts were computed from the admitted findings alone; the
> model was not asked for any count.

And what to add if you also ran a human comparison:

> Agreement with the existing human coding was computed on character spans of respondent
> speech: each side's share of that speech and their difference, Yule's Q and specificity
> on the characters' 2×2 table, and character-level Krippendorff's alpha beside its chance
> value and ceiling at the observed amounts. Recall and precision at three span-overlap
> thresholds (0.3, 0.5, 0.7) are reported as diagnostics. Differences between
> configurations are paired per interview and set against the spread between two runs of
> each, rather than read off a pooled percentage.

If the transcripts were coded in windows, with a gap round or with empty calls retried, say
so and give the window size, the gap threshold and the number of retries — the manifest
records all three. Each changes what was coded — how much of a long interview, or how many
interviews came back empty — which is its point.

If you ran stage 2.6 (`support.py`), report it as a check, not a measurement: name the
judge model, give its recall on the planted faults from `verification/support_benchmark.py`
on your corpus, and say how the flagged findings were then read.

State plainly what the pipeline cannot: that a located quotation is not a correctly
interpreted one, and that the categorical vocabularies are a design choice the authors
made.
