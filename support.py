#!/usr/bin/env python3
"""
support.py — does each finding say what its quotation says? (stage 2.6, optional)

Stage 2 proves that a quotation is in the transcript. It does not prove that the
sentence written about it — the `finding` — is true to it, and METHODS.md says so:
a located quotation is not a correctly interpreted one. This stage asks a model,
item by item, whether the claim stays inside its quote, and whether `quote_en` is a
translation or a summary of it.

What it is, and what it is not
------------------------------
* A DIAGNOSTIC. Its verdicts never change a finding, its verification status, or
  any count. They are written beside the coding, for a person to read.
* A second model's opinion, not a measurement. The verdicts are only as good as
  the judge, and the judge is named in the output; validate it on your own data
  before citing a rate (see verification/support_benchmark.py).
* Judged on the quotation ALONE. The coding prompt already tells the model that a
  finding may state only what its quoted passage states, so the quote is the right
  evidence, and sending the whole transcript would let the judge excuse a claim by
  something said elsewhere.
* Only findings whose quote was verified are judged. A claim about a quotation
  that is not in the transcript is already excluded from evidence.

Output, in --out (default <coded folder>/support/):
    <id>.support.jsonl      one line per finding, in the coding's order
    _support_manifest.json  judge, prompt sha, counts and token use

Usage
-----
    python3 support.py coded/ --transcripts prepared/ --profile openrouter-gemma-4-31b
    python3 support.py coded/ --transcripts prepared/ --profile ... --dry-run
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import core as vc
import providers as pv

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "prompt_tmpl" / "support.md.tmpl"

CLAIM = ("supported", "overreach", "unsupported", "contradicted")
ISSUE = ("", "adds_detail", "generalises", "more_certain", "wrong_actor_or_object",
         "wrong_stance", "other")
TRANSLATION = ("", "faithful", "loose", "altered")

# Items per request. Small enough that a judge keeps each item separate and a
# reply rarely needs a continuation; large enough that an interview of ~60
# findings is a handful of calls.
BATCH = 20

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "judgements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "claim": {"type": "string", "enum": list(CLAIM)},
                    "issue": {"type": "string", "enum": list(ISSUE)},
                    "translation": {"type": "string", "enum": list(TRANSLATION)},
                    "reason": {"type": "string"},
                },
                "required": ["n", "claim", "issue", "translation", "reason"],
            },
        },
    },
    "required": ["judgements"],
}


def instruction() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


def prompt_sha() -> str:
    return hashlib.sha256(instruction().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Pure parts — what is sent, and what is accepted back
# --------------------------------------------------------------------------- #

def needs_translation_check(quote: str, quote_en: str) -> bool:
    """A translation is judged only where there is one: the coding prompt has the
    model copy an English quote unchanged into both fields."""
    return bool(quote_en.strip()) and quote_en.strip() != quote.strip()


def items_of(findings: List[dict], verifs: List[vc.Verification]) -> List[dict]:
    """The judgeable findings, numbered from 1 in the coding's order.

    The quote sent is the verifier's — the exact transcript substring — not the
    model's copy of it, so the judge reads what the respondent actually said.
    """
    out = []
    for i, (f, v) in enumerate(zip(findings, verifs)):
        if not v.ok:
            continue
        en = str(f.get("quote_en", "") or "")
        out.append(dict(index=i, n=len(out) + 1, claim=str(f.get("finding", "") or ""),
                        quote=v.verbatim,
                        quote_en=en if needs_translation_check(v.verbatim, en) else ""))
    return out


def request_text(items: List[dict]) -> str:
    parts = []
    for it in items:
        block = [f"ITEM {it['n']}", f"CLAIM: {it['claim']}", f"QUOTE: {it['quote']}"]
        if it["quote_en"]:
            block.append(f"TRANSLATION: {it['quote_en']}")
        parts.append("\n".join(block))
    return ("\n\n".join(parts)
            + f"\n\nReturn one judgement for each of the {len(items)} items, as JSON.")


def parse_judgements(text: str, items: List[dict]) -> Tuple[Dict[int, dict], List[str]]:
    """Accept what the judge returned, item by item. (verdicts by n, problems).

    Nothing is coerced into a verdict. An entry with an unknown value, a number
    that was not asked about, or a second entry for one item is dropped and said
    so; the item is then asked again, and if it still has no valid entry it is
    recorded as having none — never as 'supported'.
    """
    problems: List[str] = []
    try:
        data = json.loads(text)
    except ValueError:
        s, e = text.find("{"), text.rfind("}")
        try:
            data = json.loads(text[s:e + 1]) if 0 <= s < e else None
        except ValueError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("judgements"), list):
        return {}, ["the reply is not the JSON object asked for"]
    want = {it["n"]: it for it in items}
    got: Dict[int, dict] = {}
    seen = Counter()
    for j in data["judgements"]:
        if not isinstance(j, dict):
            continue
        try:
            n = int(j.get("n"))
        except (TypeError, ValueError):
            problems.append(f"an entry with no usable item number: {j.get('n')!r}")
            continue
        seen[n] += 1
        if n not in want:
            problems.append(f"item {n} was not asked about")
            continue
        claim = str(j.get("claim", "")).strip().lower()
        issue = str(j.get("issue", "") or "").strip().lower()
        tr = str(j.get("translation", "") or "").strip().lower()
        if claim not in CLAIM:
            problems.append(f"item {n}: claim {claim!r} is not one of {', '.join(CLAIM)}")
            continue
        if issue not in ISSUE:
            issue = "other"
        if claim == "supported":
            issue = ""
        if not want[n]["quote_en"]:
            tr = ""          # no translation was shown, so none can be judged
        elif tr not in TRANSLATION or not tr:
            problems.append(f"item {n}: translation {tr!r} is not one of faithful, loose, altered")
            continue
        got[n] = dict(claim=claim, issue=issue, translation=tr,
                      reason=" ".join(str(j.get("reason", "") or "").split()))
    for n, k in seen.items():
        if k > 1 and n in got:
            problems.append(f"item {n} was answered {k} times; none of them is kept")
            del got[n]
    return got, problems


def summarise(rows: List[dict]) -> Counter:
    c = Counter()
    for r in rows:
        if r.get("judged") is False:
            c["not_judged"] += 1
            continue
        c["judged"] += 1
        c[f"claim:{r.get('claim') or 'no_verdict'}"] += 1
        if r.get("issue"):
            c[f"issue:{r['issue']}"] += 1
        if r.get("translation"):
            c[f"translation:{r['translation']}"] += 1
    return c


# --------------------------------------------------------------------------- #
# The model call
# --------------------------------------------------------------------------- #

def call(prov, user: str, usage: pv.Usage) -> str:
    resp = prov.generate(
        pv.GenRequest(messages=[pv.Msg("user", user)], system=instruction(),
                      json_schema=RESPONSE_SCHEMA, **pv.sampling_of(prov)),
        on_retry=lambda code, wait: print(f"    HTTP {code}, retrying in {wait}s"))
    for k in ("prompt", "output", "reasoning"):
        v = getattr(resp.usage, k)
        if v is not None:
            setattr(usage, k, (getattr(usage, k) or 0) + v)
    usage.reasoning_in_output = resp.usage.reasoning_in_output
    if resp.finish == "error" or not resp.text.strip():
        raise pv.ProviderError(f"no usable response (finish={resp.provider_finish!r})")
    return resp.text


def judge(prov, items: List[dict], usage: pv.Usage, log=print) -> Dict[int, dict]:
    """Judge every item, in batches, asking once more for any left without a verdict."""
    verdicts: Dict[int, dict] = {}
    for s in range(0, len(items), BATCH):
        todo = items[s:s + BATCH]
        for attempt in (1, 2):
            if not todo:
                break
            try:
                got, problems = parse_judgements(call(prov, request_text(todo), usage), todo)
            except pv.ProviderError as e:
                got, problems = {}, [str(e)]
            for p in problems:
                log(f"    ! {p}")
            verdicts.update(got)
            todo = [it for it in todo if it["n"] not in got]
            if todo and attempt == 1:
                log(f"    asking again about {len(todo)} item(s) left without a verdict")
    return verdicts


# --------------------------------------------------------------------------- #
# A coded folder
# --------------------------------------------------------------------------- #

def rows_for(findings, verifs, items, verdicts) -> List[dict]:
    by_index = {it["index"]: it for it in items}
    rows = []
    for i, (f, v) in enumerate(zip(findings, verifs)):
        row = dict(finding_id=str(f.get("finding_id", "")), position=i + 1,
                   subq=str(f.get("subq", "")), verification=v.status)
        it = by_index.get(i)
        if it is None:
            row.update(judged=False, why="quote not verified")
        else:
            j = verdicts.get(it["n"])
            row.update(judged=True, **(j or dict(claim="", issue="", translation="",
                                                 reason="no valid verdict from the judge")))
        rows.append(row)
    return rows


def coders_of(files) -> set:
    """The model ids that wrote these codings, from each folder's run manifest."""
    out = set()
    for d in {Path(f).parent for f in files}:
        try:
            m = json.loads((d / "_run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict) and m.get("model"):
            out.add(str(m["model"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("coded", nargs="+", help="coded folder(s) or .jsonl files")
    ap.add_argument("--transcripts", required=True, type=Path,
                    help="the prepared transcripts; only verified quotes are judged")
    ap.add_argument("--out", type=Path, help="default: <first coded folder>/support")
    ap.add_argument("--profile", help="run profile for the judge (model_configs/)")
    ap.add_argument("--provider"); ap.add_argument("--model"); ap.add_argument("--base-url")
    ap.add_argument("--api-key"); ap.add_argument("--timeout", type=int)
    ap.add_argument("--force", action="store_true",
                    help="judge again interviews already judged with this judge and prompt")
    ap.add_argument("--dry-run", action="store_true",
                    help="count what would be sent; no model call")
    a = ap.parse_args()

    files, notes = vc.pick_codings([f for f in vc.expand(a.coded, skip_repaired=False)
                                    if vc.is_coding_file(f)])
    for n in notes:
        print(f"note: {n}")
    first = Path(a.coded[0])
    out = a.out or ((first if first.is_dir() else first.parent) / "support")

    if not a.profile and not a.model:
        sys.exit("name the judge: --profile <model_configs name> or --model")
    import synthesize as _syn        # one provider resolution, shared with stage 4
    prov, spec = _syn.resolve_provider(a.profile, a.provider, a.model, a.base_url,
                                       a.api_key, a.timeout, a.dry_run)
    judge_id = f"{spec.get('provider')}:{spec.get('model')}"
    sha = prompt_sha()
    for c in coders_of(files):
        if c == spec.get("model"):
            print(f"! the judge is the model that did the coding ({c}). On the public "
                  f"benchmarks a judge passed most overreach a stricter judge from "
                  f"another family found; judge with a model from a different family.")

    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "_support_manifest.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        man = {}
    same_judge = man.get("judge") == judge_id and man.get("prompt_sha256") == sha
    done = set(man.get("interviews", {})) if same_judge and not a.force else set()
    if man and not same_judge:
        print(f"note: {out} was judged by {man.get('judge')} with prompt "
              f"{str(man.get('prompt_sha256'))[:12]}; every interview is judged again")
        man = {}

    usage = pv.Usage()
    total = Counter()
    per_iv = dict(man.get("interviews", {})) if same_judge else {}
    t0 = time.time()
    for k, f in enumerate(files, 1):
        iid = vc.base_id(Path(f).stem)
        records, _, errors, _, _ = vc.load(f)
        findings = vc.findings_of(records)
        tpath = vc.find_transcript(iid, a.transcripts)
        turns = vc.parse_turns(vc.read_transcript(tpath)) if tpath else []
        if not turns:
            print(f"[{k}/{len(files)}] {iid}: no transcript in {a.transcripts}; skipped")
            continue
        verifs = vc.verify_in_order(findings, turns)
        items = items_of(findings, verifs)
        if a.dry_run:
            n_tr = sum(bool(it["quote_en"]) for it in items)
            print(f"[{k}/{len(files)}] {iid}: {len(items)} of {len(findings)} findings "
                  f"would be judged ({n_tr} with a translation), "
                  f"{-(-len(items) // BATCH)} request(s)")
            total["would_judge"] += len(items)
            continue
        if iid in done:
            print(f"[{k}/{len(files)}] {iid}: already judged; skipped (--force to redo)")
            continue
        print(f"[{k}/{len(files)}] {iid}: judging {len(items)} of {len(findings)} findings")
        verdicts = judge(prov, items, usage)
        rows = rows_for(findings, verifs, items, verdicts)
        with open(out / f"{iid}.support.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = summarise(rows)
        total.update(c)
        per_iv[iid] = dict(c)
        man = dict(judge=judge_id, prompt_sha256=sha, batch=BATCH,
                   sampling=pv.sampling_of(prov), interviews=per_iv,
                   usage=dict(prompt=usage.prompt, output=usage.output,
                              reasoning=usage.reasoning),
                   _what="Diagnostic only: these verdicts change no finding and no count.")
        man_path.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    if a.dry_run:
        print(f"\n{total['would_judge']} findings would be judged by {judge_id}.")
        return
    allc = Counter()
    for c in per_iv.values():
        allc.update(c)
    j = allc["judged"] or 1
    print(f"\n{len(per_iv)} interview(s) judged by {judge_id} (prompt {sha[:12]}), "
          f"{time.time() - t0:.0f}s this run")
    print(f"  findings judged: {allc['judged']}  (not judged, quote not verified: "
          f"{allc['not_judged']})")
    for v in CLAIM + ("no_verdict",):
        print(f"  claim {v:13} {allc[f'claim:{v}']:6}  {100 * allc[f'claim:{v}'] / j:5.1f}%")
    tr = sum(allc[f"translation:{v}"] for v in TRANSLATION if v)
    if tr:
        for v in TRANSLATION[1:]:
            print(f"  translation {v:9} {allc[f'translation:{v}']:6}  "
                  f"{100 * allc[f'translation:{v}'] / tr:5.1f}%")
    if spec.get("provider") and spec.get("model"):
        print("  " + pv.cost_line(spec["provider"], spec["model"], usage))
    print(f"\nverdicts -> {out}  (diagnostic only; no finding or count was changed)")


if __name__ == "__main__":
    main()
