"""How scripts/score_answers.py marks one answer (Mainline story CC7481AF).
Run from the repo root: uv run python -m unittest discover -s tests"""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).parent.parent / "scripts"

with mock.patch.dict(sys.modules, {n: types.ModuleType(n) for n in ("llm", "search")}), \
        mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    spec = importlib.util.spec_from_file_location("score_answers_under_test", SCRIPTS / "score_answers.py")
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)

UNANSWERABLE = {"id": "q1", "type": "unanswerable", "question": "How much is it?", "expected": [],
                "expected_behaviour": "Not in the sources."}
ORDINARY = {"id": "q2", "type": "plain", "question": "How often?", "expected_behaviour": "",
            "expected": [{"unit_id": "right", "grade": 2}, {"unit_id": "related", "grade": 1}]}


def answer(text="", quotes=(), version="v1"):
    """A checked answer. quotes: (page quoted, why the quote does not check or None)."""
    return {"answer": text, "prompt_version": version,
            "quotes": [{"quote": "words", "page": page, "why": why} for page, why in quotes]}


class Mark(unittest.TestCase):
    def test_an_unanswerable_question(self):
        for right in [answer("Not in the sources."), answer("Not in\nthe sources. "),
                      answer('{"quotes": []}', version="v3")]:
            self.assertEqual(scoring.mark(UNANSWERABLE, right, {})[0], "passed", right)
        for wrong in [answer("It is free."), answer(""), answer("Not in the sources. But it is probably free."),
                      answer('"It is free." [c1]', [("right", None)]), answer("no JSON", version="v3")]:
            self.assertEqual(scoring.mark(UNANSWERABLE, wrong, {})[0], "failed", wrong)

    def test_an_ordinary_question_answered_from_the_right_page(self):
        self.assertEqual(scoring.mark(ORDINARY, answer(quotes=[("right", None)]), {})[0], "passed")
        self.assertEqual(scoring.mark(ORDINARY, answer(quotes=[("other", None), ("right", None)]), {})[0], "passed")

    def test_an_ordinary_question_answered_badly(self):
        unreal = scoring.mark(ORDINARY, answer(quotes=[("right", None), ("right", "not in [c2] (right#1)")]), {})
        self.assertEqual(unreal, ("failed", "a quote does not check: not in [c2] (right#1)"))
        for elsewhere in [answer(quotes=[("related", None)]), answer("Not in the sources.")]:
            self.assertEqual(scoring.mark(ORDINARY, elsewhere, {}),
                             ("failed", "no quote from a page graded as answering it"))


class JudgementKey(unittest.TestCase):
    def test_a_judgement_is_of_the_disagreement_looked_for_too(self):
        key = lambda **more: scoring.judgement_key(ORDINARY, {**answer("Merge daily."), **more})
        self.assertNotEqual(key(look={"answer": "one"}), key(look={"answer": "another"}))
        self.assertNotEqual(key(look={"answer": None}), key())
        self.assertNotEqual(key(look={"answer": "one", "check": {"answer": "yes"}}),
                            key(look={"answer": "one", "check": {"answer": "no"}}))
        self.assertEqual(key(look={"answer": "one", "provider": "x"}), key(look={"answer": "one", "provider": "y"}))


if __name__ == "__main__":
    unittest.main()
