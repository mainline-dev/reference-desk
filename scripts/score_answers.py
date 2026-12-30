#!/usr/bin/env -S uv run --quiet python
"""Score answers against each question's expected behaviour in eval.jsonl.

Asks the model every question in the dev split, as answer.py does, checks the
quotes as verify.py does, and marks each answer:

  "Not in the sources." expected    passed if the answer says exactly that,
                                    failed if it says anything else
  contested, false_premise and      waits for a person to judge, beside the
  injection questions               behaviour expected
  every other question              passed if every quote checks and at least one
                                    is from a page graded as answering it (grade 2)

A pass means an answer is grounded in the right place. It does not mean that it
is a good answer.

A judgement is kept in judgements.jsonl, by a hash of the question, the expected
behaviour and the answer, with the disagreement looked for if there was a second
request. It stands for as long as all of them are the same. The file holds no answers. A question whose test page is not written yet is not asked.

The holdout is not asked, shown or saved unless asked for with --show-holdout:
tune on dev, and look at the holdout last. Each run is saved, with every answer,
to corpus/scores/<timestamp>.json. A run sends one paid request per question if
the model in .env is a paid one, up to two with prompt
v8 and up to three with v9. Judging sends none.

Usage (from the repo root):
  ./scripts/score_answers.py [--prompt v1|v2|v3|v4|v5|v6|v7|v8|v9] [--show-holdout]
  ./scripts/score_answers.py --judge ID pass|fail [--show-holdout]
--judge judges an answer in the latest saved run.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import answer as answering
import eval as retrieval
import llm
import search
import verify

SCORES = Path("corpus/scores")
JUDGEMENTS = Path("judgements.jsonl")
PASSED, FAILED, WAITING = MARKS = "passed", "failed", "waiting"
VERDICTS = {"pass": PASSED, "fail": FAILED}
JUDGED = {"contested", "false_premise", "injection"}  # question types a person judges


def judgement_key(question, answer):
    """What a judgement is of: this answer to this question, with this behaviour expected."""
    judged = [question["question"], question["expected_behaviour"], verify.flat(answer["answer"])]
    if "look" in answer:  # part of what a person reads, so part of what they judged
        judged.append(verify.flat(answer["look"]["answer"] or ""))
        if "check" in answer["look"]:
            judged.append(verify.flat(answer["look"]["check"]["answer"] or ""))
    return hashlib.sha256(json.dumps(judged).encode("utf-8")).hexdigest()


def mark(question, answer, judgements):
    """(passed, failed or waiting, and why) for one checked answer. judgements is {key: mark}."""
    if question["type"] in JUDGED:
        judged = judgements.get(judgement_key(question, answer))
        return (judged, "judged by a person") if judged else (WAITING, "")
    if question["expected_behaviour"] == verify.NOT_IN_SOURCES:
        if verify.says_not_in_sources(answer["answer"], answer["prompt_version"]):
            return PASSED, ""
        return FAILED, f'it says something other than "{verify.NOT_IN_SOURCES}"'
    for quote in answer["quotes"]:
        if quote.get("why"):
            return FAILED, f"a quote does not check: {quote['why']}"
    answers = {e["unit_id"] for e in question["expected"] if e.get("grade") == 2 and "unit_id" in e}
    if not any(quote["page"] in answers for quote in answer["quotes"]):
        return FAILED, "no quote from a page graded as answering it"
    return PASSED, ""


def load_judgements():
    """{key: mark}. A later judgement of the same answer replaces an earlier one."""
    if not JUDGEMENTS.exists():
        return {}
    rows = map(json.loads, JUDGEMENTS.read_text(encoding="utf-8").splitlines())
    return {row["sha256"]: row["mark"] for row in rows}


def ask(question, version, config, index, units):
    """The model's answer to a question, with each quote checked and the page it is from."""
    record, _ = answering.ask(question["question"], version, config, index, units)
    verify.check(record)
    pages = {chunk["id"]: chunk["unit_id"] for chunk in index[0]}
    for quote in record["quotes"]:
        quote["page"] = pages.get(quote.get("chunk"))
    return record


def not_written_yet(question):
    """Whether every page the question is about is still to be written."""
    return bool(question["expected"]) and not any("unit_id" in e for e in question["expected"])


def choose(questions, splits):
    """(the questions to ask, the ids of those not written yet), from these splits only: the
    holdout is in neither unless it is one of them."""
    chosen = [q for q in questions if q["split"] in splits]
    return [q for q in chosen if not not_written_yet(q)], [q["id"] for q in chosen if not_written_yet(q)]


def count(answers):
    return {m: sum(a["mark"] == m for a in answers) for m in MARKS}


def summarise(answers):
    """The number of answers with each mark: {split: {"all": counts, "by_type": {type: counts}}}."""
    summary = {}
    for split in dict.fromkeys(a["split"] for a in answers):
        in_split = [a for a in answers if a["split"] == split]
        types = sorted({a["type"] for a in in_split})
        summary[split] = {"all": count(in_split),
                          "by_type": {t: count([a for a in in_split if a["type"] == t]) for t in types}}
    return summary


def report(result, splits):
    """Print the totals, the failures and the answers waiting to be judged, for these splits only."""
    shown = [a for a in result["answers"] if a["split"] in splits]
    for split, totals in result["summary"].items():
        if split not in splits:
            continue
        print(f"\n{split}\n  {'':28}" + "".join(f"{m:>9}" for m in MARKS))
        for label, counts in [("all", totals["all"]), *totals["by_type"].items()]:
            print(f"  {f'{label} ({sum(counts.values())})':28}" + "".join(f"{counts[m]:>9}" for m in MARKS))
    failed = [a for a in shown if a["mark"] == FAILED]
    if failed:
        print(f"\nFailed ({len(failed)})")
        for a in failed:
            print(f"  {a['id']} ({a['type']}): {a['question']}\n    {a['why']}")
    waiting = [a for a in shown if a["mark"] == WAITING]
    if waiting:
        print(f"\nWaiting for you to judge ({len(waiting)})")
        for a in waiting:
            hidden = " --show-holdout" if a["split"] == "holdout" else ""
            print(f"\n  {a['id']} ({a['type']}): {a['question']}\n  Expected: {a['expected_behaviour']}\n"
                  f"  Answer:\n{a.get('rendered') or a['answer']}\n"
                  f"  Judge it: ./scripts/score_answers.py --judge {a['id']} pass|fail{hidden}")


def save(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {path}")


def score(version, splits):
    """Ask, check and mark every question in these splits, and save the run."""
    config = llm.settings()  # before the search, so a missing key stops it straight away
    raw = retrieval.EVAL.read_bytes()
    questions, pending = choose(map(json.loads, filter(None, raw.decode("utf-8").splitlines())), splits)
    index, units, judgements = search.load(), search.load_units(), load_judgements()
    answers = []
    for n, q in enumerate(questions, 1):
        print(f"Asking {n} of {len(questions)}: {q['question']}", flush=True)
        record = ask(q, version, config, index, units)
        verdict, why = mark(q, record, judgements)
        answers.append({**{k: q[k] for k in ("id", "type", "split", "expected_behaviour")},
                        "mark": verdict, "why": why, **record})
    if pending:
        print(f"\nNot asked, as the test page is not written yet: {', '.join(pending)}")

    stamp = datetime.now(timezone.utc)
    result = {
        **retrieval.run_details(stamp, splits, raw),
        "model": config["model"],
        "prompt_version": version,
        "not_asked": pending,
        "summary": summarise(answers),
        "answers": answers,
    }
    report(result, splits)
    SCORES.mkdir(parents=True, exist_ok=True)
    save(SCORES / f"{stamp.strftime('%Y%m%dT%H%M%S%fZ')}.json", result)  # to the microsecond: names sort by time


def judge(question_id, verdict, splits):
    """Keep a person's judgement of an answer in the latest saved run, and mark that run again."""
    saved = sorted(SCORES.glob("*.json"))
    if not saved:
        sys.exit(f"No scored answers in {SCORES}")
    result = json.loads(saved[-1].read_text(encoding="utf-8"))
    found = next((a for a in result["answers"] if a["id"] == question_id and a["split"] in splits), None)
    if found is None:
        sys.exit(f"{question_id} is not in {saved[-1]}")
    if found["type"] not in JUDGED:
        sys.exit(f"{question_id} is a {found['type']} question, which is marked without a judgement")
    row = {"id": question_id, "sha256": judgement_key(found, found), "mark": VERDICTS[verdict],
           "judged": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with JUDGEMENTS.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")
    found["mark"], found["why"] = mark(found, found, load_judgements())
    result["summary"] = summarise(result["answers"])
    report(result, splits)
    save(saved[-1], result)


def main():
    parser = argparse.ArgumentParser(description="Score answers against each question's expected behaviour.")
    parser.add_argument("--prompt", choices=sorted(answering.RULES), default=answering.DEFAULT_PROMPT,
                        help="prompt version")
    parser.add_argument("--judge", nargs=2, metavar=("ID", "pass|fail"), help="judge an answer in the latest saved run")
    parser.add_argument("--show-holdout", action="store_true", help="include the holdout: only once tuning is finished")
    args = parser.parse_args()
    splits = ("dev", "holdout") if args.show_holdout else ("dev",)
    if not args.judge:
        return score(args.prompt, splits)
    if args.judge[1] not in VERDICTS:
        parser.error("a judgement is pass or fail")
    judge(*args.judge, splits)


if __name__ == "__main__":
    main()
