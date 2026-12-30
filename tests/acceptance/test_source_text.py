"""A checked quote is shown as its source has it (Mainline story 6018B497). Runs the whole of
scripts/verify.py on a saved answer.
Run from the repo root: uv run python -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify.py"
TYPED = "Quarantine the test - do not call it 'flaky'."
SOURCE = '**Quarantine the test** - do not call it "flaky".'


class SourceText(unittest.TestCase):
    def checked(self, version, answer):
        """(what verify.py prints for this answer, its record afterwards)."""
        spec = importlib.util.spec_from_file_location("verify_run", SCRIPT)
        verify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verify)
        chunk = {"id": "a#0", "unit_id": "a", "start": 0, "text": SOURCE.replace("do not", "do\nnot"), "heading_path": ["A"]}
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(printed):
            Path("corpus").mkdir()
            Path("corpus/chunks.jsonl").write_text(json.dumps(chunk) + "\n", encoding="utf-8")
            Path("corpus/units.jsonl").write_text(json.dumps({"id": "a", "title": "Page A"}) + "\n", encoding="utf-8")
            Path("answer.json").write_text(json.dumps(
                {"prompt_version": version, "chunks": ["a#0"], "answer": answer}), encoding="utf-8")
            self.assertEqual(verify.verify("answer.json"), 0, printed.getvalue())
            return printed.getvalue(), json.loads(Path("answer.json").read_text(encoding="utf-8"))

    def test_readers_see_the_sources_own_text(self):
        printed, _ = self.checked("v1", f'"{TYPED}" [c1]')
        self.assertIn(SOURCE, printed)
        self.assertNotIn(TYPED, printed)
        printed, record = self.checked("v3", json.dumps({"quotes": [{"quote": TYPED, "passage": "c1"}]}))
        self.assertIn(SOURCE, record["rendered"])
        self.assertNotIn(TYPED, printed)


if __name__ == "__main__":
    unittest.main()
