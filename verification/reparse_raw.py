#!/usr/bin/env python3
"""
reparse_raw.py — re-read a window the parser lost, from the answer it kept.

When a windowed call's answer parses to no records at all, stage 1 keeps the
answer verbatim as <id>.raw.w<N>.txt and codes the interview without that
window. If the parser was at fault rather than the model, those records are
recoverable without calling the model again: this reads each kept window with
the parser as it stands and, where it yields records, merges them into the
coding exactly as stage 1 merges windows (merge_windows: one profile, findings
renumbered per sub-question, notes after findings).

Nothing is overwritten silently. Without --write it only reports what it would
recover. With --write it keeps the coding as it was in <id>.jsonl.before-reparse
and records the re-read in the folder's _run_manifest.json under "reparsed", so
a comparison of the folder says what it is reading.

    STUDY_CONFIG=... python3 verification/reparse_raw.py CODED_DIR [--only ID ...] [--write]

Only first-round windows (<id>.raw.w<N>.txt) are read. A gap round's kept answer
belongs to a coding derived from this one; re-run that gap round for the
interview instead (--fill-gaps-only ... --only ID --force).

Prints counts only — no quotation text leaves this script.
"""

import argparse
import datetime
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import code_interviews as r1  # noqa: E402

WINDOW_RAW = re.compile(r"^(?P<id>.+)\.raw\.w(?P<w>\d+)\.txt$")
ROUND = re.compile(r"^===== round \d+: (content|reasoning field) =====$", re.M)


def round_contents(raw_text: str):
    """The model's content of each round in a kept answer, reasoning left out."""
    pieces = ROUND.split(raw_text)
    # split() with one group: [before, kind, body, kind, body, ...]
    return [body.strip("\n") for kind, body in zip(pieces[1::2], pieces[2::2])
            if kind == "content"]


def recover(raw_path: Path):
    lines = []
    for text in round_contents(raw_path.read_text(encoding="utf-8")):
        lines += r1.clean_lines(text)
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("coded", type=Path)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    found = []
    for raw in sorted(args.coded.glob("*.raw.w*.txt")):
        m = WINDOW_RAW.match(raw.name)
        if not m or (args.only and m["id"] not in args.only):
            continue
        found.append((m["id"], int(m["w"]), raw))
    if not found:
        print(f"no kept first-round window answers in {args.coded}")
        return 0

    log = []
    for iid, w, raw in found:
        target = args.coded / f"{iid}.jsonl"
        lines = recover(raw)
        kinds = {}
        for line in lines:
            rt = json.loads(line).get("record_type")
            kinds[rt] = kinds.get(rt, 0) + 1
        print(f"{raw.name}: {len(lines)} record(s) recovered "
              f"({', '.join(f'{v} {k}' for k, v in sorted(kinds.items())) or 'none'})")
        if not lines:
            continue
        if not target.exists():
            print(f"  ! {target.name} does not exist; nothing to merge into")
            continue
        existing = [l for l in target.read_text(encoding="utf-8").splitlines() if l.strip()]
        # The kept window comes first when it was the first window; otherwise it
        # follows the rest, which merge_windows numbers in that order.
        batches = [lines, existing] if w == 1 else [existing, lines]
        merged, dropped_profiles, renumbered = r1.merge_windows(batches, iid)
        print(f"  {target.name}: {len(existing)} -> {len(merged)} record(s); "
              f"{renumbered} finding id(s) renumbered, {dropped_profiles} extra profile(s) dropped")
        if not args.write:
            continue
        backup = target.with_name(target.name + ".before-reparse")
        if not backup.exists():
            shutil.copy2(target, backup)
        target.write_text("\n".join(merged) + "\n", encoding="utf-8")
        log.append({"interview": iid, "window": w, "raw": raw.name,
                    "records_recovered": len(lines), "records_before": len(existing),
                    "records_after": len(merged), "backup": backup.name,
                    "when": datetime.datetime.now().isoformat(timespec="seconds"),
                    "why": "the parser glued complete records onto a malformed line "
                           "above them; re-read with the current parser"})

    if log:
        mpath = args.coded / "_run_manifest.json"
        doc = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        doc.setdefault("reparsed", []).extend(log)
        mpath.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"recorded under 'reparsed' in {mpath}")
    elif not args.write:
        print("dry run: pass --write to merge")
    return 0


if __name__ == "__main__":
    sys.exit(main())
