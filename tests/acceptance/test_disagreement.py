"""Answers say when the sources disagree and name each source (Mainline story 4F8CE6B0).
Each test checks a reply to prompt v5, as answer.py and score_answers.py do.
The passages are made up: they are not what these sources say.
Run from the repo root: uv run python -m unittest discover -s tests"""
import json
import unittest

from saved_answer import verify


def page(source, unit, title):
    return {"id": f"{source}/{unit}", "source": source, "title": title, "url": f"https://example.org/{unit}",
            "licence": "CC BY 4.0", "attribution": f"The authors of {title}"}


AT_ONCE = "Release each change as soon as it passes."
WEEKLY = "Release on the same day each week."
RELEASES = [(AT_ONCE, page("cd-migration", "release", "Releasing")),
            (WEEKLY, page("twelve-factor", "cadence", "Cadence"))]
FLOOR = "Configure CI to fail if coverage drops below that number."
MANDATE = "Teams optimize for the number rather than for defect detection."
COVERAGE = [(FLOOR, page("cd-migration", "manual-testing", "Manual Testing Only")),
            (MANDATE, page("cd-migration", "mandates", "Code Coverage Mandates"))]


def side(position, *quotes):
    return {"position": position, "quotes": [{"quote": quote, "passage": passage} for quote, passage in quotes]}


def ask(passages, version="v5", **reply):
    """(exit code, the answer as readers see it, its record) when the model gives this reply."""
    if version == "v5":
        reply = {"conflict": "What to do.", **reply}
    code, _, record = verify(version, json.dumps(reply), *passages[0], *passages[1:])
    return code, record["rendered"], record


class Disagreement(unittest.TestCase):
    def assertInOrder(self, parts, text):
        for part in parts:
            self.assertIn(part, text)
            text = text.partition(part)[2]

    def test_both_sides_are_named(self):
        code, answer, _ = ask(RELEASES, quotes=[], sides=[side("Release at once.", (AT_ONCE, "c1")),
                                                          side("Release weekly.", (WEEKLY, "c2"))])
        self.assertEqual(code, 0, answer)
        self.assertInOrder(["The sources disagree", "Beyond MinimumCD", "Release at once.", AT_ONCE,
                            "Twelve-Factor", "Release weekly.", WEEKLY], answer)

    def test_two_pages_of_one_source_differ(self):
        code, answer, _ = ask(COVERAGE, quotes=[], sides=[side("Set a floor in CI.", (FLOOR, "c1")),
                                                          side("Set no target.", (MANDATE, "c2"))])
        self.assertEqual(code, 0, answer)
        self.assertInOrder(["Pages of Beyond MinimumCD disagree", "Manual Testing Only", "Set a floor in CI.", FLOOR,
                            "Code Coverage Mandates", "Set no target.", MANDATE], answer)

    def test_a_side_with_no_quote(self):
        shipped = side("Release at once.", (AT_ONCE, "c1"))
        for other in [side("Release weekly."), side("Release weekly.", ("Never release.", "c2")),
                      side("Release weekly.", (AT_ONCE, "c1"))]:  # none, a false one, and the first side's again
            code, answer, _ = ask(RELEASES, quotes=[], sides=[shipped, other])
            self.assertEqual(code, 1, answer)
            self.assertRegex(answer, r"Flagged \([^)]+\): The sources disagree")
        for reply in [{"sides": [shipped]}, {"sides": [], "disagreement": "They differ."}]:
            code, answer, _ = ask(RELEASES, quotes=[{"quote": AT_ONCE, "passage": "c1"}], **reply)
            self.assertEqual(code, 1, answer)
            self.assertIn("Flagged (", answer)

    def test_the_sources_agree(self):
        for nothing in [{}, {"sides": []}]:
            code, answer, _ = ask(RELEASES, quotes=[{"quote": AT_ONCE, "passage": "c1"}], summary="Release at once.", **nothing)
            self.assertEqual(code, 0, answer)
            self.assertNotIn("disagree", answer.lower())
        self.assertEqual(ask(RELEASES, quotes=[], sides=[])[1], "Not in the sources.")

    def test_answers_written_before_this_still_check(self):
        old = {"quotes": [{"quote": AT_ONCE, "passage": "c1"}], "disagreement": "They differ."}
        code, answer, record = ask(RELEASES, "v3", **old)
        self.assertEqual((code, record["claims"]), (0, {"checked": 1, "unchecked": 1, "flagged": 0}))
        self.assertIn("Disagreement, model's wording: They differ.", answer)
        self.assertEqual(ask(RELEASES, "v3", **old, sides=[side("Release.")])[1:], (answer, record | {
            "answer": json.dumps({**old, "sides": [side("Release.")]})}))


if __name__ == "__main__":
    unittest.main()
