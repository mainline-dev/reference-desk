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


if __name__ == "__main__":
    unittest.main()
