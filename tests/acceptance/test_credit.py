"""Answers credit each quote's source, link to the original and say the text was adapted
(Mainline story D34FBED6). Checks both ways an answer is shown: the report of an answer in
prose (v1), and the answer rendered from a structured reply (v3).
Run from the repo root: uv run python -m unittest discover -s tests"""
import json
import unittest

from saved_answer import verify

QUOTE = "Developers merge their work into trunk at least daily."
PAGE = {"id": "dora.dev/capabilities/trunk-based-development", "title": "Trunk-based development",
        "url": "https://dora.dev/capabilities/trunk-based-development/", "licence": "CC BY 4.0",
        "attribution": "DORA, Google LLC, dora.dev"}
ADAPTED = "adapted for search"


def shown(quotes):
    """The answer as shown, {prompt version: text}, when the model gives these quotes."""
    prose = " ".join(f'"{quote}" [c1]' for quote in quotes) or "Not in the sources."
    structured = json.dumps({"quotes": [{"quote": quote, "passage": "c1"} for quote in quotes]})
    return {"v1": verify("v1", prose, QUOTE, PAGE)[1], "v3": verify("v3", structured, QUOTE, PAGE)[2]["rendered"]}


class Credit(unittest.TestCase):
    def test_a_quote_is_credited(self):
        for version, answer in shown([QUOTE]).items():
            with self.subTest(version=version):
                credit = answer.partition(QUOTE)[2]
                for part in [PAGE["attribution"], PAGE["url"], PAGE["licence"]]:
                    self.assertIn(part, credit)

    def test_adaptation_is_stated(self):
        for version, answer in shown([QUOTE, QUOTE]).items():
            with self.subTest(version=version):
                self.assertEqual(answer.count(ADAPTED), 1, answer)

    def test_an_answer_that_shows_no_source_text_says_nothing_of_adapting_it(self):
        for quotes in [[], ["Developers merge weekly."]]:
            for version, answer in shown(quotes).items():
                with self.subTest(quotes=quotes, version=version):
                    self.assertNotIn(ADAPTED, answer)


if __name__ == "__main__":
    unittest.main()
