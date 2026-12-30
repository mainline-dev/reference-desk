"""How scripts/verify.py lays out a structured (v3) answer, and credits a page with details missing.
Run from the repo root: uv run python -m unittest discover -s tests"""
import json
import unittest

from saved_answer import verify

TEXT = "Merge daily. Keep branches short."
PAGE = {"id": "a", "title": "Trunk", "url": "https://a.example/trunk", "licence": "CC BY 4.0", "attribution": "A, a.example"}
CREDIT = "  Trunk, https://a.example/trunk\n  CC BY 4.0. A, a.example"
ADAPTED = "The quotes are from text that was adapted for search: see SOURCES.md."


def record(quotes, page=PAGE, **wording):
    """The record of an answer with these quotes, [(quote, passage)]."""
    reply = {"quotes": [{"quote": quote, "passage": passage} for quote, passage in quotes], **wording}
    return verify("v3", json.dumps(reply), TEXT, page)[2]


class RenderedAnswer(unittest.TestCase):
    def test_quotes_then_summary_then_disagreement_then_the_note(self):
        answer = record([("Merge daily.", "c1"), ("Keep branches short.", "c1")],
                        disagreement="None differ.", summary="Merge often.")
        self.assertEqual(answer["rendered"], "\n\n".join([
            f'"Merge daily." [c1]\n{CREDIT}', f'"Keep branches short." [c1]\n{CREDIT}',
            "Summary, model's wording: Merge often.", "Disagreement, model's wording: None differ.", ADAPTED]))
        self.assertEqual(answer["claims"], {"checked": 2, "unchecked": 2, "flagged": 0})
        self.assertEqual(answer["quote_coverage"], 0.556)  # 5 of 9 words

    def test_a_flagged_quote_says_why_and_is_not_credited(self):
        answer = record([("Merge weekly.", "c1"), ("Merge daily.", "none"), ("Merge daily.", "c1")])
        self.assertEqual(answer["rendered"], "\n\n".join([
            'Flagged (not in [c1] (a#0)): "Merge weekly." [c1]',
            'Flagged (the quote has no passage number): "Merge daily."',
            f'"Merge daily." [c1]\n{CREDIT}', ADAPTED]))

    def test_wording_with_no_checked_quote_is_flagged_and_still_shown(self):
        answer = record([], summary="Merge often.")
        self.assertEqual(answer["rendered"], "Summary, model's wording: Merge often.")
        self.assertEqual(answer["claims"], {"checked": 0, "unchecked": 0, "flagged": 1})


class MissingDetails(unittest.TestCase):
    def credit(self, page):
        return record([("Merge daily.", "c1")], page)["rendered"].split("\n\n")[0].split("\n  ")[1:]

    def test_the_path_or_the_id_stands_in_for_a_missing_link(self):
        self.assertEqual(self.credit({**PAGE, "url": "", "path": "docs/trunk.md"})[0], "Trunk, docs/trunk.md")
        self.assertEqual(self.credit({"id": "a", "title": "Trunk"})[0], "Trunk, a")

    def test_the_heading_stands_in_for_a_missing_title(self):
        self.assertEqual(self.credit({"id": "a", "url": PAGE["url"]})[0], f"The page's heading, {PAGE['url']}")

    def test_a_missing_licence_or_attribution_shows_as_a_question_mark(self):
        self.assertEqual(self.credit({"id": "a", "title": "Trunk"})[1], "?. ?")


class Sides(unittest.TestCase):
    PAGES = [("One.", {"id": "cd-migration/a", "title": "Page A"}), ("Two.", {"id": "cd-migration/b", "title": "Page B"}),
             ("Three.", {"id": "dora.dev/c", "title": "Page C"})]

    def sided(self, *sides, **reply):
        sides = [{"position": position, "quotes": [{"quote": quote, "passage": passage} for quote, passage in quotes]}
                 for position, quotes in sides]
        return verify("v4", json.dumps({"quotes": [], "sides": sides, **reply}), *self.PAGES[0], *self.PAGES[1:])

    def test_a_source_on_two_sides_is_named_with_its_page(self):
        code, _, answer = self.sided(("A.", [("One.", 1)]), ("B.", [("Two.", 2)]), ("C.", [("Three.", 3)]))
        self.assertEqual(code, 0)
        for line in ["Beyond MinimumCD (Page A), model's wording: A.", "Beyond MinimumCD (Page B), model's wording: B.",
                     "DORA, model's wording: C."]:
            self.assertIn(line, answer["rendered"])

    def test_a_summary_may_rest_on_the_quotes_of_the_sides(self):
        code, _, answer = self.sided(("A.", [("One.", 1)]), ("C.", [("Three.", 3)]), summary="They differ.")
        self.assertEqual((code, answer["claims"]), (0, {"checked": 2, "unchecked": 4, "flagged": 0}))

    def test_a_side_with_no_position_is_flagged(self):
        code, _, answer = self.sided(("A.", [("One.", 1)]), ("", [("Three.", 3)]))
        self.assertEqual(code, 1)
        self.assertIn("Flagged (a side has no position)", answer["rendered"])

    def test_the_only_quoted_side_is_named_by_its_source(self):
        code, _, answer = self.sided(("A.", [("One.", 1)]), ("C.", []))
        self.assertEqual(code, 1)
        self.assertIn("Beyond MinimumCD, model's wording: A.", answer["rendered"])

    def test_sides_in_another_shape_are_flagged(self):
        for sides in ["They differ.", ["They differ."], [{"position": "A.", "quotes": "One."}]]:
            code, _, answer = verify("v4", json.dumps({"quotes": [], "sides": sides}), *self.PAGES[0])
            self.assertEqual((code, answer["claims"]["flagged"]), (1, 1))

class Conflict(unittest.TestCase):
    """Prompt v5 also asks what the sides conflict on."""

    def answer(self, **reply):
        sides = [{"position": f"{quote} is right.", "quotes": [{"quote": quote, "passage": passage}]}
                 for quote, passage in (("One.", 1), ("Three.", 3))]
        code, _, answer = verify("v5", json.dumps({"quotes": [], "sides": sides, **reply}),
                                 *Sides.PAGES[0], *Sides.PAGES[1:])
        return code, answer["rendered"]

    def test_the_answer_says_what_the_sides_conflict_on(self):
        code, answer = self.answer(conflict="Which one is right.")
        self.assertEqual(code, 0)
        self.assertIn("The sources disagree, model's wording: Which one is right.", answer)

    def test_sides_with_no_conflict_are_flagged(self):
        code, answer = self.answer()
        self.assertEqual(code, 1)
        self.assertIn("Flagged (it does not say what the sides conflict on): The sources disagree.", answer)

    def test_a_conflict_with_no_sides_is_no_disagreement(self):
        self.assertEqual(self.answer(sides=[], conflict="None."), (0, "Not in the sources."))

if __name__ == "__main__":
    unittest.main()
