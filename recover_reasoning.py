#!/usr/bin/env python3
"""
recover_reasoning.py — salvage a coding the host put in the reasoning channel.

The failure
-----------
An OpenAI-compatible endpoint can return a complete JSONL coding in the
`reasoning` field with `content` empty, and still report `finish_reason: "stop"`.
Stage 1 then writes no file: it has nothing in the channel it reads. The
interview is skipped, the call is paid for, and the answer is sitting on disk in
`<id>.raw.txt` — which stage 1 writes precisely so a response it could not use is
not lost.

`providers.py` labels that response REASONING_ONLY whatever the host's
finish_reason says, so the diagnosis is visible at the time. This tool is for the
responses that were nonetheless written out unparsed: it reads the raw
files already written and turns the recoverable ones into `.jsonl`.

Why this is a separate, deliberate step
---------------------------------------
Promoting a model's chain of thought to its answer is a decision about what
counts as data, and it is the researcher's to make, not the pipeline's. So
nothing here happens during a run and nothing happens without `--write`. The
default is a report.

It also refuses unless the reasoning field holds ONE clean pass, COMPLETE to its
last record. A chain of thought may contain drafts the model then rejected, and
ingesting those would be ingesting work the model decided against. Five
structural tests separate the cases, and all five must pass:

  * every `finding_id` is unique           — drafts collide
  * ids run 01, 02, 03... within each subq — a redrafted pass has gaps
  * no two findings quote the same text    — a reconsidered passage repeats
  * the content channel really was empty   — otherwise this was not a misroute
  * the last record is a whole object      — see truncated_tail()

The last of those is the one that fires in practice. Hosts appear to cap the
reasoning string they return, so a misrouted answer usually arrives with its tail
cut off; recovering it would quietly under-count that interview. Override it with
--allow-truncated only where a short coding is better than none, and never in a
run whose purpose is to compare finding counts.

They are structural, so they hold for any study and any language. What they
cannot tell you is whether the model would have sent exactly this had the
channel been right; nothing can. A recovered interview is therefore recorded as
recovered, in `_recovered_from_reasoning.json` beside the coding.

Quotes are still verified against the transcript by stage 2, exactly as for any
other coding. This tool changes where a record came from, never whether it is
checked.

    python3 recover_reasoning.py <coded-folder>            # report only
    python3 recover_reasoning.py <coded-folder> --write    # write the .jsonl
"""

import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CONTENT_RE = re.compile(r"^===== round (\d+): content =====$")
REASONING_RE = re.compile(r"^===== round (\d+): reasoning field =====$")
SIDECAR = "_recovered_from_reasoning.json"


def sections(text):
    """The raw file split into ('content'|'reasoning', round, body) parts."""
    out, kind, rnd, buf = [], None, None, []
    for line in text.splitlines():
        m_c, m_r = CONTENT_RE.match(line), REASONING_RE.match(line)
        if m_c or m_r:
            if kind is not None:
                out.append((kind, rnd, "\n".join(buf)))
            kind = "content" if m_c else "reasoning"
            rnd, buf = int((m_c or m_r).group(1)), []
            continue
        buf.append(line)
    if kind is not None:
        out.append((kind, rnd, "\n".join(buf)))
    return out


def single_clean_pass(findings):
    """The four structural tests. Returns a list of reasons it is NOT one pass."""
    bad = []
    ids = [f.get("finding_id") for f in findings]
    dup = [i for i, n in collections.Counter(ids).items() if n > 1]
    if dup:
        bad.append(f"{len(dup)} finding_id(s) used more than once — a chain of "
                   f"thought that redrafted its answer, not one pass")
    seq = collections.defaultdict(list)
    for i in ids:
        if i and i.count("-") >= 2:
            _, subq, n = i.rsplit("-", 2)
            seq[subq].append(n)
    broken = [k for k, v in seq.items()
              if v != [f"{n:02d}" for n in range(1, len(v) + 1)]]
    if broken:
        bad.append(f"{len(broken)} sub-question(s) whose finding numbers are not "
                   f"01,02,03... in order — records are missing or reordered")
    qh = [hashlib.sha256((f.get("quote") or "").encode("utf-8")).hexdigest()
          for f in findings]
    if len(qh) != len(set(qh)):
        bad.append(f"{len(qh) - len(set(qh))} finding(s) quote text another "
                   f"finding already quoted — a passage the model reconsidered")
    return bad


def truncated_tail(reasoning: str) -> bool:
    """Is the LAST record-shaped line in the reasoning field incomplete?

    Measured on the run that prompted this tool: all six recoverable files ended
    mid-record. The host appears to cap the reasoning string it returns, so the
    answer's tail is simply gone — and unlike a truncated `content`, nothing
    upstream reports it, because the round was labelled a clean stop.

    This is refused by default rather than warned about. A short coding is
    invisible downstream: it looks exactly like an interview the model found less
    in, which is the one thing a run comparing finding counts must not be handed
    quietly. At least one finding is missing, and because the cut is in the
    serialised string there is no way to tell whether it is only one.
    """
    lines = [l.strip() for l in reasoning.splitlines() if l.strip().startswith("{")]
    if not lines:
        return False
    last = lines[-1]
    if not last.endswith("}"):
        return True
    try:
        json.loads(last)
    except Exception:
        return True
    return False


def examine(raw_path, clean_lines):
    """Everything decidable about one raw file. No transcript text is returned."""
    text = raw_path.read_text(encoding="utf-8", errors="replace")
    parts = sections(text)
    content = "\n".join(b for k, _, b in parts if k == "content").strip()
    reasoning = "\n".join(b for k, _, b in parts if k == "reasoning")
    lines = clean_lines(reasoning) if reasoning.strip() else []
    recs = []
    for l in lines:
        try:
            recs.append(json.loads(l))
        except Exception:
            pass
    findings = [r for r in recs if r.get("record_type") == "finding"]
    problems = []
    if content:
        problems.append(f"the content channel is not empty ({len(content):,} "
                        f"chars) — this response was not misrouted")
    if not reasoning.strip():
        problems.append("there is no reasoning field in this file")
    if not findings:
        problems.append("no finding records could be parsed from the reasoning field")
    problems += single_clean_pass(findings) if findings else []
    cut = truncated_tail(reasoning)
    if cut:
        problems.append("the LAST record is cut off mid-object — the answer's tail "
                        "was lost, so this coding is short by at least one finding "
                        "and there is no way to tell by how much. Recovering it "
                        "would put an under-counted interview into the corpus, "
                        "where it reads as one the model found less in. "
                        "--allow-truncated if you want it anyway")
    return {"raw": raw_path, "records": recs, "findings": findings,
            "lines": lines, "problems": problems,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "reasoning_chars": len(reasoning), "truncated": cut}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    write = "--write" in argv
    allow_cut = "--allow-truncated" in argv
    folder = Path([a for a in argv if not a.startswith("--")][0])
    if not folder.is_dir():
        sys.exit(f"no such folder: {folder}")

    # The parser is stage 1's own, so a recovered file is parsed by exactly what
    # would have parsed it live. Importing it needs a study, and the folder's
    # manifest names one.
    man = folder / "_run_manifest.json"
    if "STUDY_CONFIG" not in os.environ and man.is_file():
        sid = (json.loads(man.read_text(encoding="utf-8")) or {}).get("study_id")
        import study as _st
        cand = _st.find_study(sid)
        if cand is not None:
            os.environ["STUDY_CONFIG"] = str(cand)
    try:
        from code_interviews import clean_lines
    except Exception as e:                                   # pragma: no cover
        sys.exit(f"could not load stage 1's parser ({e}).\n\n"
                 f"Set STUDY_CONFIG to the study this folder was coded with.")

    raws = sorted(folder.glob("*.raw.txt"))
    if not raws:
        print(f"no *.raw.txt in {folder} — nothing was left unparsed here.")
        return 0

    ok, skipped = [], []
    print(f"{len(raws)} unparsed response(s) in {folder}\n")
    for raw in raws:
        iid = raw.name[:-len(".raw.txt")]
        target = folder / f"{iid}.jsonl"
        r = examine(raw, clean_lines)
        if allow_cut:
            r["problems"] = [p for p in r["problems"]
                             if not p.startswith("the LAST record is cut off")]
        if target.exists():
            r["problems"].insert(0, f"{target.name} already exists — this "
                                    f"interview already has a coding")
        head = (f"  {iid:<16} reasoning {r['reasoning_chars']:>7,} chars  "
                f"records {len(r['records']):>3}  findings {len(r['findings']):>3}")
        if r["problems"]:
            print(head + "   NOT RECOVERABLE")
            for p in r["problems"]:
                print(f"      - {p}")
            skipped.append(iid)
        else:
            subqs = len({f.get("subq") for f in r["findings"]})
            print(head + f"  subqs {subqs:>2}   one clean pass"
                  + ("  (TAIL TRUNCATED — under-counted)" if r.get("truncated") else ""))
            ok.append((iid, target, r))
    print()

    if not ok:
        print("nothing is recoverable here.")
        return 1
    if not write:
        print(f"{len(ok)} interview(s) could be recovered. Nothing was written.\n")
        print("Read the four tests in this file's docstring before you decide: "
              "this promotes\na model's chain of thought to its answer, which is "
              "a choice about what counts\nas data. Stage 2 still verifies every "
              "quote against the transcript.\n")
        print(f"    python3 {Path(__file__).name} {folder} --write")
        return 0

    note = {
        "_what": "Interviews whose coding was recovered from the model's reasoning "
                 "field because the host returned it there with content empty.",
        "_why_it_matters": "These records were not sent in the channel the API "
                           "designates for the answer. They passed four structural "
                           "tests for being one clean pass (unique finding_ids, "
                           "sequential numbering, no repeated quotes, empty content "
                           "channel), and every quote is verified against the "
                           "transcript by stage 2 as normal. Report them as "
                           "recovered if the count matters to a claim.",
        "tool": Path(__file__).name,
        "interviews": {},
    }
    existing = folder / SIDECAR
    if existing.is_file():
        try:
            note["interviews"] = (json.loads(existing.read_text("utf-8"))
                                  or {}).get("interviews", {})
        except Exception:
            pass
    for iid, target, r in ok:
        target.write_text("\n".join(r["lines"]) + "\n", encoding="utf-8")
        note["interviews"][iid] = {
            "records": len(r["records"]), "findings": len(r["findings"]),
            "raw_file": r["raw"].name, "raw_sha256": r["sha256"],
            "reasoning_chars": r["reasoning_chars"],
            "tail_truncated": bool(r.get("truncated")),
        }
        print(f"  wrote {target.name}  ({len(r['records'])} records, "
              f"{len(r['findings'])} findings)")
    existing.write_text(json.dumps(note, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"\n  provenance -> {existing.name}   "
          f"({len(note['interviews'])} interview(s) recorded as recovered)")
    if skipped:
        print(f"  left alone: {', '.join(skipped)}")
    print("\nnext: re-run stage 2 over this folder — every recovered quote is "
          "verified\nagainst its transcript exactly as any other coding is.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
