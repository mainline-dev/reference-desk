"""Disagreements between sources are looked for on their own (Mainline story 39503604).
Each test runs the whole of scripts/answer.py with prompt v9, with stand-ins for the search and
the model's API. The passages are made up: they are not what these sources say.
Run from the repo root: uv run python -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from model_api import APIConnectionError, APIStatusError, ModelAPI

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
AT_ONCE = "Release each change as soon as it passes."
WEEKLY = "Release on the same day each week."
NO_BLAME = "Blaming a person hides the cause of an incident."
PAGES = [("cd-migration", "Releasing", AT_ONCE), ("twelve-factor", "Cadence", WEEKLY), ("dora.dev", "Incidents", NO_BLAME)]
UNITS = [{"id": f"{source}/{title}", "source": source, "title": title} for source, title, _ in PAGES]
CHUNKS = [{"id": f"{unit['id']}#0", "unit_id": unit["id"], "start": 0, "text": text, "heading_path": [unit["title"]]}
          for unit, (_, _, text) in zip(UNITS, PAGES)]


def quote(text, passage):
    return {"quote": text, "passage": passage}


ANSWER = {"quotes": [quote(NO_BLAME, "c3")], "summary": "Look for the cause."}
SIDES = {"conflict": "When to release.",
         "sides": [{"position": "Release at once.", "quotes": [quote(AT_ONCE, "c1")]},
                   {"position": "Release weekly.", "quotes": [quote(WEEKLY, "c2")]}]}
AGREE = {"conflict": "", "sides": []}
REAL = {"recommends": [True, True], "why": "A team releases at once or weekly.", "could_follow_all": False}


def stand_in_search():
    search = types.ModuleType("search")
    search.load = lambda: (CHUNKS, None, {"chunks_sha256": ""}, None)
    search.load_units = lambda: {unit["id"]: unit for unit in UNITS}
    search.rankings = lambda *_: ({},)
    search.fused_order = lambda fused, chunks: [0, 1, 2]
    return search


def ask(answer, look=None, check=REAL, version="v9"):
    """(exit code, the answer as readers see it, the requests sent) when the model replies with
    answer, then look, then check. A reply that is an error is raised."""
    replies = iter([answer, look, check])

    def reply(request):
        said = next(replies)
        if isinstance(said, Exception):
            raise said
        return said if isinstance(said, str) else json.dumps(said)

    api, printed = ModelAPI(reply=reply), io.StringIO()
    spec = importlib.util.spec_from_file_location("answer_run", SCRIPTS / "answer.py")
    script = importlib.util.module_from_spec(spec)
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), \
            mock.patch.dict(sys.modules, {**api.modules(), "search": stand_in_search()}), \
            mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]), \
            mock.patch.object(sys, "argv", ["answer.py", "What to do?", "--prompt", version]), \
            mock.patch.dict(os.environ, {"REFDESK_API_KEY": "key"}, clear=True), \
            contextlib.redirect_stdout(printed):
        Path("corpus").mkdir()
        for name, rows in [("chunks", CHUNKS), ("units", UNITS)]:
            Path(f"corpus/{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        for name in ("llm", "verify"):
            sys.modules.pop(name, None)  # loaded afresh, with this test's stand-ins
        spec.loader.exec_module(script)
        try:
            script.main()
        except SystemExit as stopped:
            code = stopped.code
        [path] = Path("corpus/answers").glob("*.json")
        record = json.loads(path.read_text(encoding="utf-8"))
    return code, record["rendered"], api.requests


class LookForDisagreements(unittest.TestCase):
    def assertInOrder(self, parts, text):
        for part in parts:
            self.assertIn(part, text)
            text = text.partition(part)[2]

    def test_a_disagreement_is_found(self):
        code, answer, requests = ask(ANSWER, SIDES)
        self.assertEqual(code, 0, answer)
        self.assertInOrder([NO_BLAME, "The sources disagree", "When to release.", "Beyond MinimumCD", "Release at once.",
                            AT_ONCE, "Twelve-Factor", "Release weekly.", WEEKLY, "Look for the cause."], answer)
        first, look, check = [request["messages"][1]["content"] for request in requests]
        self.assertEqual(first, look)  # the same passages and question
        for shown in ["What to do?", "Release at once.", AT_ONCE, "Releasing", "Release weekly.", WEEKLY, "Cadence"]:
            self.assertIn(shown, check)
        self.assertNotIn(NO_BLAME, check)  # only the sides, and what they quote

    def test_the_sources_agree(self):
        code, answer, requests = ask(ANSWER, AGREE)
        self.assertEqual((code, len(requests)), (0, 2), answer)
        self.assertIn(NO_BLAME, answer)
        self.assertNotIn("isagree", answer)

    def test_a_disagreement_that_is_not_real_is_left_out(self):
        for check in [{**REAL, "could_follow_all": True}, {**REAL, "recommends": [True, False]}]:
            code, answer, requests = ask(ANSWER, SIDES, check)
            self.assertEqual((code, len(requests)), (0, 3), answer)
            self.assertIn(NO_BLAME, answer)
            self.assertNotIn("isagree", answer)
        made_up = {**SIDES, "sides": [SIDES["sides"][0], {"position": "Never.", "quotes": [quote("Never release.", "c2")]}]}
        code, answer, requests = ask(ANSWER, made_up)
        self.assertEqual((code, len(requests)), (0, 2), answer)  # nothing is spent on checking it
        self.assertNotIn("isagree", answer)

    def test_a_correction_and_a_disagreement(self):
        code, answer, _ = ask({"quotes": [], "correction": {"wording": "Blame nobody.", "quotes": [quote(NO_BLAME, "c3")]}}, SIDES)
        self.assertEqual(code, 0, answer)
        self.assertInOrder(["The question assumes something the sources contradict", "Blame nobody.", NO_BLAME,
                            "The sources disagree", "Release at once.", AT_ONCE, "Release weekly.", WEEKLY], answer)

    def test_nothing_to_compare(self):
        code, answer, requests = ask({"quotes": [], "sides": []}, SIDES)
        self.assertEqual((code, answer, len(requests)), (0, "Not in the sources.", 1))

    def test_the_look_for_disagreements_fails(self):
        for failure in [APIStatusError(500, "overloaded"), APIStatusError(404, "No endpoints found"),
                        APIConnectionError("no network"), "Not JSON.", {"sides": "one"}]:
            with self.subTest(failure):
                code, answer, _ = ask(ANSWER, failure)
                self.assertEqual(code, 0, answer)
                self.assertInOrder([NO_BLAME, "Look for the cause.", "Disagreements between the sources were not checked."],
                                   answer)
        for failure in [APIStatusError(500, "overloaded"), "Not JSON.", {}, {**REAL, "recommends": [True]},
                        {**REAL, "could_follow_all": "no"}]:
            with self.subTest(check=failure):
                code, answer, _ = ask(ANSWER, SIDES, failure)
                self.assertEqual(code, 0, answer)
                self.assertNotIn(AT_ONCE, answer)
                self.assertIn("Disagreements between the sources were not checked.", answer)

    def test_answers_written_before_this_still_check(self):
        code, answer, requests = ask({**ANSWER, **SIDES}, version="v7")
        self.assertEqual((code, len(requests)), (0, 1), answer)
        self.assertInOrder([NO_BLAME, "The sources disagree", AT_ONCE, WEEKLY], answer)
        self.assertNotIn("not checked", ask(ANSWER, version="v7")[1])
        code, answer, requests = ask(ANSWER, SIDES, version="v8")  # looks, and shows what it finds
        self.assertEqual((code, len(requests)), (0, 2), answer)
        self.assertInOrder([NO_BLAME, "The sources disagree", AT_ONCE, WEEKLY], answer)


if __name__ == "__main__":
    unittest.main()
