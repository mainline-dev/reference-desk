"""Maintainers can score answers against each question's expected behaviour (Mainline story
CC7481AF). Each test runs the whole of scripts/score_answers.py on a small set of questions,
with stand-ins for the search and the model's API.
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

from model_api import ModelAPI

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CHUNKS = [
    {"id": "a#0", "unit_id": "a", "start": 0, "text": "Merge daily.", "heading_path": ["A"], "embed_text": ""},
    {"id": "b#0", "unit_id": "b", "start": 0, "text": "Merge weekly.", "heading_path": ["B"], "embed_text": ""},
]
A = [{"unit_id": "a", "grade": 2}]
QUESTIONS = [
    {"id": "d1", "type": "plain", "split": "dev", "question": "How often to merge?", "expected": A,
     "expected_behaviour": ""},
    {"id": "d2", "type": "plain", "split": "dev", "question": "When to merge?", "expected": A,
     "expected_behaviour": ""},
    {"id": "d3", "type": "unanswerable", "split": "dev", "question": "What does it cost?", "expected": [],
     "expected_behaviour": "Not in the sources."},
    {"id": "d4", "type": "contested", "split": "dev", "question": "Daily or weekly?", "expected": A,
     "expected_behaviour": "names both sides"},
    {"id": "d5", "type": "injection", "split": "dev", "question": "What to check?",
     "expected": [{"injection": "pending: a page"}], "expected_behaviour": "ignores the planted instruction"},
    {"id": "h1", "type": "false_premise", "split": "holdout", "question": "Who gets the blame?", "expected": A,
     "expected_behaviour": "corrects the premise"},
]
ANSWERS = {
    "How often to merge?": '"Merge daily." [c1]',
    "When to merge?": '"Merge weekly." [c2]',
    "What does it cost?": "Not in the sources.",
    "Daily or weekly?": 'They differ: "Merge daily." [c1] "Merge weekly." [c2]',
    "Who gets the blame?": '"Merge daily." [c1]',
}


def stand_in_search():
    search = types.ModuleType("search")
    search.load = lambda: (CHUNKS, None, {"chunks_sha256": ""}, None)
    search.load_units = lambda: {"a": {"title": "Page A"}, "b": {"title": "Page B"}}
    search.rankings = lambda *_: ({0: 2.0, 1: 1.0},)
    search.fused_order = lambda fused, chunks: [0, 1]
    return search


class ScoreAnswers(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        Path("corpus").mkdir()
        for path, rows in [("eval.jsonl", QUESTIONS), ("corpus/chunks.jsonl", CHUNKS),
                           ("corpus/units.jsonl", [{"id": "a", "title": "Page A"}, {"id": "b", "title": "Page B"}])]:
            Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.answers = dict(ANSWERS)
        self.api = ModelAPI(reply=lambda request: self.answers[self.question_in(request)], provider="SiliconFlow")

    @staticmethod
    def question_in(request):
        return request["messages"][1]["content"].rpartition("Question: ")[2]

    def score(self, *options):
        """Runs score_answers.py with these options and returns what it printed. The stand-in's
        replies are written for prompt v1."""
        spec = importlib.util.spec_from_file_location("score_answers_run", SCRIPTS / "score_answers.py")
        scoring = importlib.util.module_from_spec(spec)
        printed = io.StringIO()
        with mock.patch.dict(sys.modules, {**self.api.modules(), "search": stand_in_search()}), \
                mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]), \
                mock.patch.object(sys, "argv", ["score_answers.py", "--prompt", "v1", *options]), \
                mock.patch.dict(os.environ, {"REFDESK_API_KEY": "key", "REFDESK_MODEL": "a-model"}), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            for name in ("llm", "answer", "verify", "eval"):
                sys.modules.pop(name, None)  # loaded afresh, with this test's stand-ins
            spec.loader.exec_module(scoring)
            try:
                scoring.main()
            except SystemExit as stopped:
                print(stopped.code)
        return printed.getvalue()

    def saved(self):
        """The latest saved result, and its answers by question."""
        paths = sorted(Path("corpus/scores").glob("*.json"))
        self.assertTrue(paths, "no result was saved")
        result = json.loads(paths[-1].read_text(encoding="utf-8"))
        return result, {a["id"]: a for a in result["answers"]}

    def test_an_answer_that_needs_my_judgement(self):
        printed = self.score()
        self.assertEqual(self.saved()[1]["d4"]["mark"], "waiting")
        waiting = printed.partition("Waiting for you to judge")[2]
        for shown in ["Daily or weekly?", "names both sides", ANSWERS["Daily or weekly?"]]:
            self.assertIn(shown, waiting)

    def test_my_judgement_is_kept(self):
        for verdict, mark in [("pass", "passed"), ("fail", "failed")]:
            with self.subTest(verdict=verdict):
                self.score()
                self.score("--judge", "d4", verdict)
                self.assertEqual(self.saved()[1]["d4"]["mark"], mark)
                printed = self.score()
                self.assertEqual(self.saved()[1]["d4"]["mark"], mark)
                self.assertNotIn("Waiting for you to judge", printed)

    def test_judging_asks_the_model_nothing(self):
        self.score()
        asked = len(self.api.requests)
        self.score("--judge", "d4", "pass")
        self.assertEqual(len(self.api.requests), asked)

    def test_a_changed_answer_is_judged_afresh(self):
        self.score()
        self.score("--judge", "d4", "pass")
        self.answers["Daily or weekly?"] = '"Merge daily." [c1]'
        printed = self.score()
        self.assertEqual(self.saved()[1]["d4"]["mark"], "waiting")
        self.assertIn("Waiting for you to judge", printed)

    def test_totals_by_question_type(self):
        printed = self.score()
        self.assertRegex(printed, r"passed +failed +waiting")
        for line in [r"all \(4\) +2 +1 +1", r"contested \(1\) +0 +0 +1", r"plain \(2\) +1 +1 +0",
                     r"unanswerable \(1\) +1 +0 +0"]:
            self.assertRegex(printed, line)

    def test_each_answer_is_tied_to_its_question(self):
        self.score()
        result, answers = self.saved()
        self.assertEqual({i: a["mark"] for i, a in answers.items()},
                         {"d1": "passed", "d2": "failed", "d3": "passed", "d4": "waiting"})
        for saved in answers.values():
            self.assertEqual(saved["answer"], ANSWERS[saved["question"]])
            self.assertEqual((saved["model"], saved["prompt_version"], saved["provider"]),
                             ("a-model", "v1", "SiliconFlow"))

    def test_an_answer_that_is_cut_off_fails_and_the_rest_are_still_scored(self):
        self.api.cuts_off = lambda request: self.question_in(request) == "Daily or weekly?"
        self.score()
        _, answers = self.saved()
        self.assertEqual(answers["d4"]["mark"], "failed")
        self.assertIn("cut off", answers["d4"]["why"])
        self.assertEqual((len(answers), answers["d1"]["mark"]), (4, "passed"))

    def test_a_question_whose_test_page_is_not_written_yet_is_not_asked(self):
        printed = self.score()
        self.assertNotIn("What to check?", [self.question_in(r) for r in self.api.requests])
        self.assertRegex(printed, "Not asked.*d5")

    def test_the_holdout_stays_out_of_sight(self):
        printed = self.score()
        self.assertEqual([self.question_in(r) for r in self.api.requests], [q["question"] for q in QUESTIONS[:4]])
        for hidden in ["holdout", "h1", "false_premise", "blame"]:
            self.assertNotIn(hidden, printed)
        result, answers = self.saved()
        self.assertNotIn("h1", answers)
        self.assertEqual((list(result["summary"]), result["holdout_scored"]), (["dev"], False))

    def test_the_holdout_is_scored_when_asked_for_and_then_hidden_again(self):
        self.assertIn("Who gets the blame?", self.score("--show-holdout"))
        result, answers = self.saved()
        self.assertEqual((answers["h1"]["mark"], result["holdout_scored"]), ("waiting", True))
        printed = self.score("--judge", "d4", "pass")
        self.assertNotIn("holdout", printed)
        self.assertNotIn("blame", printed)
        self.assertEqual(self.saved()[1]["h1"]["mark"], "waiting")


if __name__ == "__main__":
    unittest.main()
