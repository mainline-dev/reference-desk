"""A checked quote is shown as its source has it (Mainline story 6018B497).
Run from the repo root: uv run python -m unittest discover -s tests"""
import json
import unittest

from saved_answer import verify

TYPED = "Quarantine the test - do not call it 'flaky'."
SOURCE = '**Quarantine the test** - do not call it "flaky".'
PASSAGE, PAGE = SOURCE.replace("do not", "do\nnot"), {"id": "a", "title": "Page A"}


class SourceText(unittest.TestCase):
    def test_readers_see_the_sources_own_text(self):
        code, printed, _ = verify("v1", f'"{TYPED}" [c1]', PASSAGE, PAGE)
        self.assertEqual(code, 0, printed)
        self.assertIn(SOURCE, printed)
        self.assertNotIn(TYPED, printed)
        reply = json.dumps({"quotes": [{"quote": TYPED, "passage": "c1"}]})
        code, printed, record = verify("v3", reply, PASSAGE, PAGE)
        self.assertEqual(code, 0, printed)
        self.assertIn(SOURCE, record["rendered"])
        self.assertNotIn(TYPED, printed)


if __name__ == "__main__":
    unittest.main()
