#!/usr/bin/env python3
"""
fixtures_test_support.py — tests for support.py, the claim–quote support check.

Every transcript, finding and judge reply here is invented in this file. No model
is called: the judge is a test double that returns canned JSON.

    python3 fixtures_test_support.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("STUDY_CONFIG",
                      str(Path(__file__).resolve().parent / "studies" / "example" / "study.json"))

import core as vc
import providers as pv
import support as sp
from fixtures_test import Check

TEXT = ("# respondent: Anna\n"
        "[001] Researcher: How do you keep your notes?\n"
        "[002] Anna: I keep everything in paper notebooks. The archive gave us "
        "scanners last year, but nobody uses them.\n"
        "[003] Researcher: Why is that?\n"
        "[004] Anna: Habit, mostly. Maybe the scanners are slow.\n")

FINDINGS = [
    dict(finding_id="A-Q1-01", subq="Q1", finding="Reports that they keep notes on paper.",
         quote="I keep everything in paper notebooks.",
         quote_en="I keep everything in paper notebooks."),
    dict(finding_id="A-Q1-02", subq="Q1", finding="Reports that nobody uses the scanners.",
         quote="nobody uses them", quote_en="nobody uses them at all, ever"),
    dict(finding_id="A-Q1-03", subq="Q1", finding="Says the scanners were stolen.",
         quote="this sentence is not in the transcript", quote_en=""),
    dict(finding_id="A-Q1-04", subq="Q1", finding="Argues that the scanners are slow.",
         quote="Maybe the scanners are slow.", quote_en="Maybe the scanners are slow."),
]


class FakeJudge:
    """Returns each queued reply in turn; records what it was sent."""
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def generate(self, req, on_retry=None):
        self.sent.append(req)
        text = self.replies.pop(0) if self.replies else '{"judgements": []}'
        return pv.GenResponse(text=text, finish="stop", provider_finish="stop",
                              usage=pv.Usage(prompt=10, output=5))


def reply(*js):
    return json.dumps({"judgements": list(js)})


def J(n, claim, issue="", tr="", reason=""):
    return dict(n=n, claim=claim, issue=issue, translation=tr, reason=reason)


def main():
    chk = Check()
    turns = vc.parse_turns(TEXT)
    verifs = vc.verify_in_order(FINDINGS, turns)

    print("items — what is sent")
    items = sp.items_of(FINDINGS, verifs)
    chk.eq("only findings with a verified quote are judged",
           [it["index"] for it in items], [0, 1, 3])
    chk.eq("items are numbered from 1 in order", [it["n"] for it in items], [1, 2, 3])
    chk.eq("an English quote copied into quote_en carries no translation to judge",
           [bool(it["quote_en"]) for it in items], [False, True, False])
    text = sp.request_text(items)
    chk("the request names every item and its claim",
        all(f"ITEM {it['n']}" in text and it["claim"] in text for it in items), text)
    chk("only the item with a real translation shows one",
        text.count("TRANSLATION:") == 1, text)
    chk("the instruction is a fixed file with a pinnable sha",
        len(sp.prompt_sha()) == 64 and "overreach" in sp.instruction())

    print("parsing — what is accepted")
    got, prob = sp.parse_judgements(reply(J(1, "supported", "adds_detail", "", "x"),
                                          J(2, "overreach", "generalises", "altered", "adds 'at all, ever'"),
                                          J(3, "overreach", "more_certain", "", "'maybe' dropped")), items)
    chk.eq("three valid verdicts", sorted(got), [1, 2, 3])
    chk.eq("a supported claim carries no issue", got[1]["issue"], "")
    chk.eq("the translation verdict is kept where one was shown", got[2]["translation"], "altered")
    chk.eq("no problems reported", prob, [])

    got, prob = sp.parse_judgements(reply(J(1, "fine"), J(2, "supported", tr=""),
                                          J(9, "supported"), J(3, "supported"),
                                          J(3, "contradicted")), items)
    chk.eq("unknown claim, missing translation, unasked item and a doubled item are all dropped",
           sorted(got), [])
    chk("each is said", len(prob) == 4, prob)

    got, _ = sp.parse_judgements(reply(J(1, "supported", tr="faithful")), items)
    chk.eq("a translation verdict on an item shown none is cleared", got[1]["translation"], "")

    got, _ = sp.parse_judgements("```json\n" + reply(J(1, "Supported")) + "\n```", items)
    chk.eq("a fenced reply and capitalised value are read", got[1]["claim"], "supported")

    got, prob = sp.parse_judgements("I cannot do that.", items)
    chk("prose is not a verdict", got == {} and prob, prob)

    print("judging — asking again, never inventing a verdict")
    fake = FakeJudge([reply(J(1, "supported"), J(3, "overreach", "more_certain", "", "x")),
                      reply(J(2, "contradicted", "wrong_stance", "faithful", "y"))])
    usage = pv.Usage()
    v = sp.judge(fake, items, usage, log=lambda *_: None)
    chk.eq("two calls: the batch, then the one item left without a verdict", len(fake.sent), 2)
    chk("the second call asks only about item 2",
        "ITEM 2" in fake.sent[1].messages[0].content
        and "ITEM 1" not in fake.sent[1].messages[0].content)
    chk.eq("every item ends with a verdict", sorted(v), [1, 2, 3])
    chk.eq("token use is summed over calls", usage.prompt, 20)

    fake = FakeJudge([reply(J(1, "supported")), reply()])
    v = sp.judge(fake, items, pv.Usage(), log=lambda *_: None)
    rows = sp.rows_for(FINDINGS, verifs, items, v)
    chk.eq("one row per finding, in order", [r["finding_id"] for r in rows],
           ["A-Q1-01", "A-Q1-02", "A-Q1-03", "A-Q1-04"])
    chk.eq("the unverified quote is recorded as not judged", rows[2]["judged"], False)
    chk.eq("an item the judge never answered has no verdict, not 'supported'",
           rows[1]["claim"], "")
    c = sp.summarise(rows)
    chk.eq("summary counts", (c["judged"], c["not_judged"], c["claim:supported"],
                              c["claim:no_verdict"]), (3, 1, 1, 2))

    print()
    if chk.failed:
        print(f"{len(chk.failed)} FAILED")
        sys.exit(1)
    print("all passed")


if __name__ == "__main__":
    main()
