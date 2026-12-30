"""An answer's file records how it was served (Mainline story E2271AFD). Runs the whole of
scripts/answer.py with stand-ins for the search and the model's API.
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
from pathlib import Path
from unittest import mock

from model_api import ModelAPI

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def stand_in_search():
    chunk = {"id": "a#0", "unit_id": "a", "text": "Work integrates daily.", "heading_path": ["Trunk"]}
    search = types.ModuleType("search")
    search.load = lambda: ([chunk], None, {"chunks_sha256": ""}, None)
    search.load_units = lambda: {"a": {"title": "Trunk"}}
    search.rankings = lambda *_: ({0: 1.0},)
    search.fused_order = lambda fused, chunks: [0]
    return search


class AnswerRecord(unittest.TestCase):
    def saved_answer(self, api, **env):
        """Asks a question with these settings and returns the answer's file."""
        spec = importlib.util.spec_from_file_location("answer_run", SCRIPTS / "answer.py")
        answer = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), \
                mock.patch.dict(sys.modules, {**api.modules(), "search": stand_in_search()}), \
                mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]), \
                mock.patch.object(sys, "argv", ["answer.py", "How often?"]), \
                mock.patch.dict(os.environ, {"REFDESK_API_KEY": "key", **env}, clear=True), \
                contextlib.redirect_stdout(io.StringIO()):
            sys.modules.pop("llm", None)  # loaded afresh, with this test's API
            spec.loader.exec_module(answer)
            with mock.patch.object(answer.verify, "verify", return_value=0), self.assertRaises(SystemExit):
                answer.main()
            [path] = Path("corpus/answers").glob("*.json")
            return json.loads(path.read_text(encoding="utf-8"))

    def test_the_answer_records_how_it_was_served(self):
        hosted = self.saved_answer(ModelAPI(reply="an answer", provider="SiliconFlow"))
        self.assertEqual((hosted["zdr"], hosted["provider"]), (True, "SiliconFlow"))
        own = self.saved_answer(ModelAPI(reply="an answer"), REFDESK_ZDR="false",
                                REFDESK_BASE_URL="http://localhost:11434/v1")
        self.assertEqual((own["zdr"], own["provider"]), (False, None))


if __name__ == "__main__":
    unittest.main()
