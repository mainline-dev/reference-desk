"""Holdout questions stay out of sight while retrieval is tuned (Mainline story B2D1C239).
Each test runs the whole of scripts/eval.py on two questions, one of them held out, with
a stand-in for search.py: no corpus and no model.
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

EVAL = Path(__file__).resolve().parents[2] / "scripts" / "eval.py"

QUESTIONS = [
    {"id": "d1", "type": "plain", "split": "dev", "question": "a dev question",
     "expected": [{"unit_id": "a", "grade": 2}]},
    {"id": "h1", "type": "contested", "split": "holdout", "question": "a held out question",
     "expected": [{"unit_id": "b", "grade": 2}]},
]


def stand_in_search():
    """search.py's functions as eval.py calls them: every question finds page a, then page b."""
    search = types.ModuleType("search")
    search.asked = []

    def rankings(question, *_):
        search.asked.append(question)
        return None, None, {0: 1, 1: 2}, {0: 1, 1: 2}, {0: 2.0, 1: 1.0}

    search.load = lambda: ([{"unit_id": "a"}, {"unit_id": "b"}], None,
                           {"chunks_sha256": "", "model": "", "model_revision": ""}, None)
    search.load_units = lambda: {"a": {"title": "Page A"}, "b": {"title": "Page B"}}
    search.rankings = rankings
    search.fused_order = lambda fused, chunks, top=None: sorted(fused, key=fused.get, reverse=True)
    return search


def stand_in_experiments():
    """experiments.py with one variant, which finds pages as the stand-in search does."""
    experiments = types.ModuleType("experiments")
    experiments.NAMES = ["trial"]

    class Variant:
        timings, notes = [], {}

        def __init__(self, name, chunks, *_):
            self.chunks = chunks

        def orders(self, question):
            return {"bm25": [0, 1], "embeddings": [0, 1], "fused": [0, 1]}

    experiments.Variant = Variant
    return experiments


class Holdout(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        Path("eval.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS), encoding="utf-8")
        self.search = stand_in_search()

    def score_retrieval(self, *options):
        """Runs eval.py with these options and returns what it printed."""
        spec = importlib.util.spec_from_file_location("evaluation_run", EVAL)
        evaluation = importlib.util.module_from_spec(spec)
        printed = io.StringIO()
        with mock.patch.dict(sys.modules, {"search": self.search, "experiments": stand_in_experiments()}):
            spec.loader.exec_module(evaluation)
            evaluation.git = lambda *args: "c0ffee" if args[0] == "rev-parse" else ""
            with mock.patch.object(sys, "argv", ["eval.py", *options]), \
                    contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                try:
                    evaluation.main()
                    self.exit_code = 0
                except SystemExit as stopped:
                    self.exit_code = stopped.code
        return printed.getvalue()

    def saved_runs(self):
        return [json.loads(p.read_text(encoding="utf-8")) for p in Path("corpus/evals").glob("*.json")]

    def test_tuning_shows_nothing_about_the_holdout(self):
        printed = self.score_retrieval()
        self.assertIn("dev: all scored questions", printed)
        self.assertIn("d1", printed)
        self.assertNotIn("holdout", printed)
        self.assertNotIn("h1", printed)
        self.assertNotIn("contested", printed)

    def test_tuning_saves_nothing_about_the_holdout(self):
        self.score_retrieval()
        [run] = self.saved_runs()
        self.assertEqual([q["id"] for q in run["questions"]], ["d1"])
        self.assertEqual(list(run["summary"]), ["dev"])

    def test_holdout_scored_on_request(self):
        printed = self.score_retrieval("--show-holdout")
        totals, _, rest = printed.partition("holdout: all scored questions")[2].partition("holdout: by question type")
        by_type, _, one_by_one = rest.partition("holdout: question by question")
        self.assertIn("all (1)", totals)
        self.assertIn("contested (1)", by_type)
        self.assertRegex(one_by_one, r"h1 +contested +0\.50 +0\.50 +0\.50 +1\.00")

    def test_asking_leaves_a_record(self):
        self.score_retrieval("--show-holdout")
        [run] = self.saved_runs()
        self.assertIs(run["holdout_scored"], True)
        self.assertLess(datetime.now(timezone.utc) - datetime.fromisoformat(run["created"]), timedelta(minutes=1))
        self.assertEqual((run["git_commit"], run["git_dirty"]), ("c0ffee", False))
        self.assertIn("contested", run["summary"]["holdout"]["by_type"])
        self.assertEqual([q["id"] for q in run["questions"] if q["split"] == "holdout"], ["h1"])

    def test_a_tuning_run_is_recorded_as_leaving_the_holdout_unscored(self):
        self.score_retrieval()
        [run] = self.saved_runs()
        self.assertIs(run["holdout_scored"], False)

    def test_a_trial_change_cannot_be_scored_on_the_holdout(self):
        printed = self.score_retrieval("--variant", "trial", "--show-holdout")
        self.assertNotEqual(self.exit_code, 0)
        self.assertIn("the holdout cannot be scored for a trial change", printed)
        self.assertNotIn("all scored questions", printed)
        self.assertEqual(self.saved_runs(), [])


if __name__ == "__main__":
    unittest.main()
