#!/usr/bin/env python3
"""
support_benchmark.py — can a judge catch a claim that does not match its quote?

support.py's verdicts are a model's opinion, and a rate of 'overreach' means
nothing until the judge has been shown to find overreach where it is known to be.
This plants known faults into real findings and asks the judge about them, mixed
in random order with the same findings untouched:

  swapped     the claim of another finding in the same interview, under a
              different code                               -> should be flagged
  negated     'Reports that X' turned into 'Denies that X' -> should be flagged
  added       the claim with an invented clause appended: a cause, an actor, a
              generalisation or a consequence the quote does not contain
                                                           -> should be flagged
  tr_swapped  (translated quotes only) the translation of another quote
                                                           -> translation flagged
  original    the finding as the model wrote it            -> mostly supported

Recall on the planted faults is the judge's floor for catching real ones. The
flag rate on the originals is an UPPER bound on its false alarms: some originals
really do overreach, and those are listed for a person to read.

    STUDY_CONFIG=verification/sa-sc/studies/sa-sc/study.json \\
      python3 verification/support_benchmark.py <coded folder> \\
        --transcripts verification/sa-sc/prepared --profile openrouter-gemma-4-31b \\
        --n 60 --out analysis/sa-sc/support-benchmark

Reads one coded folder of a public benchmark corpus. Writes items.jsonl (every
item and verdict) and summary.txt to --out.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import core as vc
import providers as pv
import support as sp

SEED = 20261016
# Plausible, specific and absent from any quote by construction: each adds one
# kind of content the support prompt names as overreach.
ADDITIONS = [
    ("cause", ", mainly because of budget cuts"),
    ("actor", ", as their manager decided"),
    ("generalises", ", and that this is the case in every project they have worked on"),
    ("consequence", ", which they say has doubled the time it takes"),
]
LEAD = re.compile(r"^(Reports|Argues|States|Says|Explains|Describes|Notes|Mentions|Confirms)"
                  r"\s+that\s+", re.I)


def negate(claim: str):
    m = LEAD.match(claim)
    return None if not m else "Denies that " + claim[m.end():]


def add(claim: str, rng):
    kind, clause = rng.choice(ADDITIONS)
    return kind, claim.rstrip(" .") + clause + "."


def build(files, tdir, n, rng):
    pool = []
    for f in files:
        iid = vc.base_id(Path(f).stem)
        recs, *_ = vc.load(f)
        finds = vc.findings_of(recs)
        tpath = vc.find_transcript(iid, tdir)
        if not tpath:
            continue
        turns = vc.parse_turns(vc.read_transcript(tpath))
        verifs = vc.verify_in_order(finds, turns)
        for it in sp.items_of(finds, verifs):
            it.update(iid=iid, subq=str(finds[it["index"]].get("subq", "")),
                      finding_id=str(finds[it["index"]].get("finding_id", "")))
            if it["claim"].strip():
                pool.append(it)
    rng.shuffle(pool)
    chosen = pool[:n]
    by_iid = defaultdict(list)
    for it in pool:
        by_iid[it["iid"]].append(it)
    items = []
    for it in chosen:
        base = dict(iid=it["iid"], finding_id=it["finding_id"], quote=it["quote"],
                    quote_en=it["quote_en"])
        items.append(dict(base, kind="original", claim=it["claim"]))
        other = [o for o in by_iid[it["iid"]] if o["subq"] != it["subq"]
                 and o["claim"] != it["claim"]]
        if other:
            items.append(dict(base, kind="swapped", claim=rng.choice(other)["claim"]))
        neg = negate(it["claim"])
        if neg:
            items.append(dict(base, kind="negated", claim=neg))
        kind, claim = add(it["claim"], rng)
        items.append(dict(base, kind="added", detail=kind, claim=claim))
        if it["quote_en"]:
            tr = [o for o in pool if o["quote_en"] and o["quote"] != it["quote"]]
            if tr:
                items.append(dict(base, kind="tr_swapped", claim=it["claim"],
                                  quote_en=rng.choice(tr)["quote_en"]))
    rng.shuffle(items)
    for k, it in enumerate(items, 1):
        it["n"] = k
    return items


def flagged(v):
    return bool(v) and v["claim"] != "supported"


def report(items, verdicts, judge_id):
    lines = [f"judge: {judge_id}   prompt: {sp.prompt_sha()[:12]}   items: {len(items)}", ""]
    by = defaultdict(list)
    for it in items:
        by[it["kind"]].append(it)
    lines.append(f"{'kind':12} {'n':>4} {'no verdict':>10} {'flagged':>8} {'rate':>6}   verdicts")
    for kind in ("original", "swapped", "negated", "added", "tr_swapped"):
        its = by.get(kind, [])
        if not its:
            continue
        vs = [verdicts.get(it["n"]) for it in its]
        none = sum(v is None for v in vs)
        if kind == "tr_swapped":
            fl = sum(1 for v in vs if v and v["translation"] == "altered")
            label = "translation altered"
        else:
            fl = sum(flagged(v) for v in vs)
            label = ""
        got = Counter(v["claim"] for v in vs if v)
        rate = fl / max(1, len(its) - none)
        lines.append(f"{kind:12} {len(its):4} {none:10} {fl:8} {100 * rate:5.1f}%   "
                     f"{dict(got)} {label}")
    added = by.get("added", [])
    if added:
        lines.append("")
        lines.append("added, by kind of invented content:")
        for kind, _ in ADDITIONS:
            its = [it for it in added if it.get("detail") == kind]
            fl = sum(flagged(verdicts.get(it["n"])) for it in its)
            lines.append(f"  {kind:12} {fl}/{len(its)}")
    orig = by.get("original", [])
    tr = [verdicts.get(it["n"]) for it in orig if it["quote_en"] and verdicts.get(it["n"])]
    if tr:
        lines.append("")
        lines.append(f"translations of the originals: {dict(Counter(v['translation'] for v in tr))}")
    lines.append("")
    lines.append("Originals flagged — read these: each is either a real overreach in the "
                 "coding or a false alarm by the judge.")
    for it in orig:
        v = verdicts.get(it["n"])
        if flagged(v):
            lines.append(f"  {it['iid']} {it['finding_id']}: {v['claim']}/{v['issue']} — {v['reason']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("coded")
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--profile"); ap.add_argument("--model"); ap.add_argument("--provider")
    ap.add_argument("--n", type=int, default=60, help="findings sampled (default 60)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files, _ = vc.pick_codings([f for f in vc.expand([a.coded], skip_repaired=False)
                                if vc.is_coding_file(f)])
    items = build(files, a.transcripts, a.n, random.Random(SEED))
    print(f"{len(items)} items: {dict(Counter(it['kind'] for it in items))}")
    if a.dry_run:
        return
    import synthesize as _syn
    prov, spec = _syn.resolve_provider(a.profile, a.provider, a.model, None, None, None, False)
    usage = pv.Usage()
    verdicts = sp.judge(prov, items, usage)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "items.jsonl", "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(dict(it, verdict=verdicts.get(it["n"])), ensure_ascii=False) + "\n")
    text = report(items, verdicts, f"{spec.get('provider')}:{spec.get('model')}")
    (a.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print("\n" + pv.cost_line(spec["provider"], spec["model"], usage))


if __name__ == "__main__":
    main()
