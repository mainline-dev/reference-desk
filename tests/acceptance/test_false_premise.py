"""Answers correct a question's false premise, with a quote (Mainline story 83190DFC).
Each test checks a reply to prompt v7, as answer.py and score_answers.py do.
The passages are made up: they are not what these sources say.
Run from the repo root: uv run python -m unittest discover -s tests"""
import json
import unittest

from saved_answer import verify

BLAME = "Blaming a person hides the cause of an incident."
BRANCHES = "The longer a branch lives, the less stable main is after the merge."
PASSAGES = [(BLAME, {"id": "dora.dev/incidents", "source": "dora.dev", "title": "Incidents"}),
            (BRANCHES, {"id": "cd-migration/branches", "source": "cd-migration", "title": "Branches"})]


def correction(wording, *quotes):
    return {"wording": wording, "quotes": [{"quote": quote, "passage": passage} for quote, passage in quotes]}


def ask(version="v7", **reply):
    """(exit code, the answer as readers see it, its record) when the model gives this reply."""
    code, _, record = verify(version, json.dumps({"quotes": [], "sides": [], **reply}), *PASSAGES[0], *PASSAGES[1:])
    return code, record["rendered"], record


class FalsePremise(unittest.TestCase):
    def assertInOrder(self, parts, text):
        for part in parts:
            self.assertIn(part, text)
            text = text.partition(part)[2]

    def test_blame_after_an_incident(self):
        code, answer, _ = ask(correction=correction("Look for the cause, and blame nobody.", (BLAME, "c1")))
        self.assertEqual(code, 0, answer)
        self.assertInOrder(["The question assumes something the sources contradict",
                            "Look for the cause, and blame nobody.", BLAME, "Incidents"], answer)

    def test_feature_branches_and_stability(self):
        code, answer, _ = ask(correction=correction("Long-lived branches make main less stable.", (BRANCHES, "c2")),
                              quotes=[{"quote": BLAME, "passage": "c1"}], summary="Merge often.")
        self.assertEqual(code, 0, answer)
        self.assertInOrder(["The question assumes something the sources contradict",  # before the rest of the answer
                            "Long-lived branches make main less stable.", BRANCHES, "Branches", BLAME, "Merge often."],
                           answer)

    def test_a_sound_question(self):
        for nothing in [{}, {"correction": None}, {"correction": ""}, {"correction": correction("")}]:
            with self.subTest(nothing):
                code, answer, _ = ask(quotes=[{"quote": BLAME, "passage": "c1"}], **nothing)
                self.assertEqual(code, 0, answer)
                self.assertNotIn("The question assumes", answer)
                self.assertEqual(ask(**nothing)[1], "Not in the sources.")

    def test_a_correction_with_no_quote(self):
        checked = [{"quote": BLAME, "passage": "c1"}]  # a quote elsewhere in the answer is no help
        for unquoted in [correction("Blame nobody."), "Blame nobody.",
                         correction("Blame nobody.", ("Never blame.", "c1"))]:
            with self.subTest(unquoted):
                code, answer, _ = ask(quotes=checked, correction=unquoted)
                self.assertEqual(code, 1, answer)
                self.assertRegex(answer, r"Flagged \(a correction with no checked quote\): .*Blame nobody\.")

    def test_answers_written_before_this_still_check(self):
        reply = {"quotes": [{"quote": BLAME, "passage": "c1"}], "summary": "Look for the cause."}
        code, answer, record = ask("v5", **reply)
        self.assertEqual((code, record["claims"]), (0, {"checked": 1, "unchecked": 1, "flagged": 0}))
        ignored = ask("v5", **reply, correction=correction("Blame nobody."))
        self.assertEqual((ignored[0], ignored[1], ignored[2]["claims"]), (code, answer, record["claims"]))


if __name__ == "__main__":
    unittest.main()
