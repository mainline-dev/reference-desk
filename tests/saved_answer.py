"""Runs the whole of scripts/verify.py on one saved answer, with a corpus of one passage."""
import contextlib
import importlib.util
import io
import json
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify.py"


def verify(version, answer, text, unit):
    """(exit code, what it prints, the answer's record afterwards) for a reply to this prompt
    version. text is the passage [c1], and unit is the page it is from."""
    spec = importlib.util.spec_from_file_location("verify_run", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    chunk = {"id": f"{unit['id']}#0", "unit_id": unit["id"], "start": 0, "text": text,
             "heading_path": ["The page's heading"]}
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(printed):
        Path("corpus").mkdir()
        Path("corpus/chunks.jsonl").write_text(json.dumps(chunk) + "\n", encoding="utf-8")
        Path("corpus/units.jsonl").write_text(json.dumps(unit) + "\n", encoding="utf-8")
        Path("answer.json").write_text(json.dumps(
            {"prompt_version": version, "chunks": [chunk["id"]], "answer": answer}), encoding="utf-8")
        code = script.verify("answer.json")
        return code, printed.getvalue(), json.loads(Path("answer.json").read_text(encoding="utf-8"))
