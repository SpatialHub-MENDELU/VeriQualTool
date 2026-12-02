# research/

Two files go here. Both are yours; neither is committed.

| | |
|---|---|
| `questions.txt` | your research questions or topics, **one per line** |
| `study_settings.json` | the handful of decisions software cannot make for you |

## questions.txt

One question or topic per line. Blank lines are ignored. Write them as you asked
them, or as you would ask them:

```
How has your organisation's workload changed in the last five years?
What has been the hardest part of that change to manage?
Which of those changes do you expect to continue?
What would you change if it were up to you?
```

The order is the order they get identifiers in, and the identifiers are assigned
by counting — never by the model. Line 1 is the first code, line 2 the second,
and the wording that reaches the coding frame is checked character-for-character
against the line you wrote.

By default the pipeline also drafts a one-sentence `definition` per question,
saying what belongs under it and what does not. **Read those before approving
them.** They decide what every count in your paper means, and a wrong one
produces no error — it produces a confident wrong number. If you would rather
supply nothing but your own words, pass `--no-definitions` and each line is used
literally.

## study_settings.json

`python3 analyze.py check` writes it from the template on its first run. Or copy the
template yourself, then fill it in:

```bash
cp research/study_settings.example.json research/study_settings.json
```

```powershell
Copy-Item research\study_settings.example.json research\study_settings.json
```

It is about twenty lines. Every key has a `_`-prefixed sibling explaining what
it decides, so the explanation is beside the thing it explains rather than in a
manual. The keys are the same names the study config uses — deliberately, so the
word you write here is the word in the error message, the workbook column and the
run manifest.

What it holds, and why none of it can be defaulted:

- **`country`, `transcript_lang`** — on every record. There is no study without them.
- **`groups`, `time_frames`** — the buckets every count in your paper falls into.
  A generic one-value placeholder validates, codes and reports without a single
  error, and gives you a column that is the same in every row. Choose them as
  carefully as you would choose a survey's answer options, and always keep
  `"unspecified"`: a coder with no basis to choose needs somewhere to put the
  finding, or they will choose anyway.

  If your study genuinely has no such axis, write `[]`. That is a real answer and
  it is recorded as one — the workbook reports the column as *not in use* rather
  than showing you a constant. A list holding only `"unspecified"` is refused,
  because that is the same column with nobody having decided anything.
- **`level_referred`** — optional; leave the key out for the generic
  national / regional / local scale.
- **`id_pattern`** — the shape of your interviewee codes, as a regular
  expression. This is the one that matters most and is easiest to skip.
  Declaring it is what lets stage 0 **trust** a code it finds in a transcript.
  Without it the pipeline falls back to whoever spoke most — and an interviewer
  reading out a long guide wins that comparison. Getting it wrong makes the
  interviewer's words the admissible evidence for your entire corpus, and no
  later stage can detect it.
- **`about`** — one paragraph, which becomes the ROLE section of the coding
  prompt. It is what tells the model what it is reading.
- **`study_folder`** — optional. Your study config goes in
  `studies/<folder>/`, and the name is normally folded out of the title, so
  *Změna pracovní zátěže* becomes `zmena-pracovni-zateze`. A title written in
  Cyrillic, Greek or Chinese folds to nothing — then name the folder here.

You are told about every problem in this file at once, by key, in plain language,
before any money is spent.

## What this cannot do for you

It can refuse a blank and it can refuse a placeholder. It cannot tell you the
categories you chose are the right ones for your corpus, and it cannot tell you
that a drafted definition matches the construct you have in mind. Those stay
yours.
