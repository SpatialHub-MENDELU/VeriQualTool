#!/usr/bin/env python3
"""
corpus_sha.py — one hash over a folder of prepared transcripts.

Printed before the first arm of a benchmark and re-checked after every one,
which proves the arms read the same transcripts: "the transcripts were held
constant" is a claim, and a claim in a methods section should be a measurement.
Prints one hex digest and nothing else; no transcript text leaves this script.

    python3 verification/corpus_sha.py verification/bologna/prepared
"""

import hashlib
import sys
from pathlib import Path

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
    sys.exit("give one folder of prepared transcripts, e.g.\n"
             "    python3 verification/corpus_sha.py verification/bologna/prepared")
d = Path(sys.argv[1])
h = hashlib.sha256()
for f in sorted(d.glob("*.txt")):
    h.update(f.name.encode("utf-8"))
    h.update(f.read_bytes())
print(h.hexdigest())
