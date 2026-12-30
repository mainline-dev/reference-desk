"""Runs the whole of scripts/verify.py on one saved answer, with a corpus of a few passages."""
import contextlib
import importlib.util
import io
import json
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify.py"


def verify(version, answer, text, unit, *more):
    """(exit code, what it prints, the answer's record afterwards) for a reply to this prompt
    version. text is the passage [c1], and unit is the page it is from. more is the passages
    after it, each (text, unit). A unit's "headings" are those above its passage."""
    spec = importlib.util.spec_from_file_location("verify_run", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    passages = [(text, unit), *more]
    chunks = [{"id": f"{page['id']}#0", "unit_id": page["id"], "start": 0, "text": passage,
               "heading_path": page.get("headings", ["The page's heading"])} for passage, page in passages]
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(printed):
        Path("corpus").mkdir()
        Path("corpus/chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
        Path("corpus/units.jsonl").write_text("".join(json.dumps(u) + "\n" for _, u in passages), encoding="utf-8")
        Path("answer.json").write_text(json.dumps(
            {"prompt_version": version, "chunks": [c["id"] for c in chunks], "answer": answer}), encoding="utf-8")
        code = script.verify("answer.json")
        return code, printed.getvalue(), json.loads(Path("answer.json").read_text(encoding="utf-8"))
