"""Quotes can come from a source's headings (Mainline story 4EFBC38E).
Run from the repo root: uv run python -m unittest discover -s tests"""
import json
import unittest

from saved_answer import verify

RULE = "A twelve-factor app never concerns itself with routing or storage of its output stream."
LOGS = {"id": "twelve-factor/logs", "source": "twelve-factor", "title": "XI. Logs", "url": "https://example.com/logs",
        "licence": "CC BY 4.0", "attribution": "Twelve-Factor App authors", "headings": ["XI. Logs", f"2\\. {RULE}"]}


class HeadingQuotes(unittest.TestCase):
    def test_a_heading_is_quoted(self):
        reply = json.dumps({"quotes": [{"quote": RULE, "passage": "c1"}], "sides": [], "summary": "Write to stdout."})
        code, printed, record = verify("v7", reply, "Each process writes to stdout.", LOGS)
        self.assertEqual((code, record["claims"]), (0, {"checked": 1, "unchecked": 1, "flagged": 0}), printed)
        for shown in (printed, record["rendered"]):
            self.assertIn(f'Heading: "{RULE}" [c1]', shown)
            self.assertIn("XI. Logs, https://example.com/logs", shown)
            self.assertIn("CC BY 4.0. Twelve-Factor App authors", shown)


if __name__ == "__main__":
    unittest.main()
